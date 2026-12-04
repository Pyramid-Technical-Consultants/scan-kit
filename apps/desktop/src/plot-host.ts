export type Plotter = import("@/wasm/scan_kit_plot.js").WebPlot;
type PlotModule = typeof import("@/wasm/scan_kit_plot.js");

// A canvas keeps the first context it is given, and StrictMode mounts twice,
// so each canvas gets one WebPlot for its lifetime.
const plotters = new WeakMap<HTMLCanvasElement, Promise<Plotter>>();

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
  let pending = plotters.get(node);
  if (pending == null) {
    pending = loadPlotModule().then(async (wasm) => {
      const plot = await wasm.WebPlot.create(node);
      console.info(`scan-kit plot backend: ${plot.backend()}`);
      return plot;
    });
    plotters.set(node, pending);
    // A rejected create (lost GL context, init failure) must not stay cached —
    // every later caller would get the same rejection and never recover.
    pending.catch(() => {
      if (plotters.get(node) === pending) {
        plotters.delete(node);
      }
    });
  }
  return pending;
}

export function plotDragButton(button: number): boolean {
  return button === 0 || button === 2;
}

export function releasePlotter(node: HTMLCanvasElement): void {
  const pending = plotters.get(node);
  if (pending != null) {
    plotters.delete(node);
    pending.then((plot) => plot.free()).catch(() => {});
  }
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
