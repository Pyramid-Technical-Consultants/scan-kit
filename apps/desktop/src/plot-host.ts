export type Plotter = import("@/wasm/scan_kit_plot.js").WebPlot;
type PlotModule = typeof import("@/wasm/scan_kit_plot.js");

// A canvas keeps the first context it is given, and StrictMode mounts twice,
// so each canvas gets one WebPlot for its lifetime. The entry carries the
// resolved plot so a free behind the cache's back (fatal retirement) can be
// evicted exactly — a promise alone can't be inspected synchronously, and
// evicting the wrong entry would orphan a live plot. `released` marks a
// pending create whose owner already let go — a later acquire reclaims it.
type PlotEntry = { promise: Promise<Plotter>; plot: Plotter | null; released: boolean };
const plotters = new WeakMap<HTMLCanvasElement, PlotEntry>();
const plotNodes = new WeakMap<Plotter, HTMLCanvasElement>();

// The generated glue has one set of exports. Calling its init once per canvas,
// in parallel, builds six modules and the last one replaces the others, so
// every plot draws into a heap that is already gone.
let plotModule: Promise<PlotModule> | null = null;
let plotWasm: PlotModule | null = null;

export function loadedPlotModule(): PlotModule | null {
  return plotWasm;
}

function loadPlotModule(): Promise<PlotModule> {
  if (plotModule == null) {
    plotModule = import("@/wasm/scan_kit_plot.js")
      .then(async (wasm) => {
        await wasm.default();
        plotWasm = wasm;
        return wasm;
      })
      .catch((error: unknown) => {
        plotModule = null;
        throw error;
      });
  }
  return plotModule;
}

export function plotterFor(node: HTMLCanvasElement): Promise<Plotter> {
  let entry = plotters.get(node);
  if (entry == null) {
    entry = { promise: null as unknown as Promise<Plotter>, plot: null, released: false };
    const held = entry;
    const promise = loadPlotModule().then(async (wasm) => {
      const plot = await wasm.WebPlot.create(node);
      console.info(`scan-kit plot backend: ${plot.backend()}`);
      // Both associations are set inside the create chain, so no consumer
      // can observe the plot before they exist.
      plotNodes.set(plot, node);
      held.plot = plot;
      // A release that landed while create was pending gave up on this
      // canvas — unless a later acquire reclaimed the entry, the plot is
      // orphaned the moment it exists. Free it here (freePlotter evicts the
      // entry) so the next acquire starts clean instead of racing a second
      // WebPlot onto the same canvas.
      if (held.released) {
        freePlotter(plot);
      }
      return plot;
    });
    held.promise = promise;
    plotters.set(node, held);
    // A rejected create (lost GL context, init failure) must not stay cached —
    // every later caller would get the same rejection and never recover.
    promise.catch(() => {
      if (plotters.get(node) === held) {
        plotters.delete(node);
      }
    });
  } else {
    // A pending create that was released behind our back is still this
    // canvas's one WebPlot — reclaim it rather than spawning a second.
    entry.released = false;
  }
  return entry.promise;
}

export function plotDragButton(button: number): boolean {
  return button === 0 || button === 2;
}

// free() consumes the Rust object — the generated glue nulls the pointer,
// so a second free passes 0 into the wasm shim. Retire-on-fatal frees the
// plot while its canvas promise is still cached here, and teardown would
// free it again. Every free goes through this set so ownership is
// single-ended no matter which path gets there first.
const freedPlots = new WeakSet<Plotter>();

export function freePlotter(plot: Plotter): void {
  if (freedPlots.has(plot)) {
    return;
  }
  freedPlots.add(plot);
  // Fatal retirement frees the plot while its canvas entry is still cached —
  // a later resize would reacquire the cached promise and call methods on
  // the freed zombie. Evict exactly this plot's entry so a reacquire creates
  // a fresh plot; an entry pointing at a newer plot is left alone.
  const node = plotNodes.get(plot);
  if (node != null) {
    plotNodes.delete(plot);
    const entry = plotters.get(node);
    if (entry != null && entry.plot === plot) {
      plotters.delete(node);
    }
  }
  try {
    plot.free();
  } catch {
    // A bricked instance can throw even while being freed.
  }
}

export function releasePlotter(node: HTMLCanvasElement): void {
  const entry = plotters.get(node);
  if (entry == null) {
    return;
  }
  if (entry.plot == null) {
    // Create still in flight — deleting the entry here would let a remount
    // start a second WebPlot on the same canvas. Keep it marked released;
    // the create chain frees the plot if nobody reclaims it first.
    entry.released = true;
    return;
  }
  plotters.delete(node);
  entry.promise.then((plot) => freePlotter(plot)).catch(() => {});
}

export function parseColor(value: string): [number, number, number, number] {
  const canvas = document.createElement("canvas");
  canvas.width = 1;
  canvas.height = 1;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (context == null) {
    return [0.145, 0.145, 0.145, 1];
  }
  // Stock shadcn tokens are oklch(). getComputedStyle keeps that form, and a
  // regex for rgb() was sending the fallback gray for every channel.
  context.fillStyle = value;
  context.fillRect(0, 0, 1, 1);
  const pixel = context.getImageData(0, 0, 1, 1).data;
  return [pixel[0] / 255, pixel[1] / 255, pixel[2] / 255, pixel[3] / 255];
}
