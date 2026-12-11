import { beforeEach, describe, expect, it, vi } from "vitest";

const frees: Array<() => void> = [];

vi.mock("@/wasm/scan_kit_plot.js", () => ({
  default: async () => undefined,
  WebPlot: {
    create: async () => {
      const free = vi.fn();
      frees.push(free);
      return {
        free,
        backend: () => "test",
      };
    },
  },
}));

import { freePlotter, plotterFor, releasePlotter } from "@/plot-host";
import type { Plotter } from "@/plot-host";

function fakePlot() {
  return { free: vi.fn() } as unknown as Plotter;
}

describe("freePlotter", () => {
  it("frees a plot exactly once across repeated calls", () => {
    const plot = fakePlot();
    freePlotter(plot);
    freePlotter(plot);
    expect(plot.free).toHaveBeenCalledTimes(1);
  });

  it("still frees distinct plots independently", () => {
    const a = fakePlot();
    const b = fakePlot();
    freePlotter(a);
    freePlotter(b);
    expect(a.free).toHaveBeenCalledTimes(1);
    expect(b.free).toHaveBeenCalledTimes(1);
  });

  it("does not rethrow when a bricked instance throws in free", () => {
    const plot = fakePlot();
    vi.mocked(plot.free).mockImplementation(() => {
      throw new Error("recursive use of an object");
    });
    expect(() => freePlotter(plot)).not.toThrow();
  });
});

describe("releasePlotter", () => {
  beforeEach(() => {
    frees.length = 0;
  });

  it("does not free a plot a fatal-error path already freed", async () => {
    // The retire-on-fatal path frees the plot while its canvas promise is
    // still cached; teardown used to free the same object again — and the
    // generated glue passes a null pointer into the wasm shim on the second
    // free.
    const node = document.createElement("canvas");
    const plot = await plotterFor(node);
    expect(plot.free).toHaveBeenCalledTimes(0);
    freePlotter(plot);
    expect(plot.free).toHaveBeenCalledTimes(1);
    releasePlotter(node);
    // releasePlotter frees through the cached promise — flush it.
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(plot.free).toHaveBeenCalledTimes(1);
  });

  it("reacquiring after a fatal free creates a fresh plot, not the zombie", async () => {
    // The retire-on-fatal path frees behind the cache's back; a resize then
    // reacquires the canvas. The cached promise used to resolve to the freed
    // object — every method call landed in freed wasm memory.
    const node = document.createElement("canvas");
    const zombie = await plotterFor(node);
    freePlotter(zombie);
    const fresh = await plotterFor(node);
    expect(fresh).not.toBe(zombie);
    expect(vi.mocked(zombie.free).mock.calls.length).toBe(1);
    expect(vi.mocked(fresh.free).mock.calls.length).toBe(0);
  });

  it("a stale free never evicts a live plot's cache entry", async () => {
    // releasePlotter's free is async — a fresh acquire can land first. A
    // late free of the old plot must not evict the new plot's entry.
    const node = document.createElement("canvas");
    const old = await plotterFor(node);
    releasePlotter(node);
    const fresh = await plotterFor(node);
    expect(fresh).not.toBe(old);
    // Flush the async release-free of the old plot.
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(vi.mocked(old.free).mock.calls.length).toBe(1);
    const again = await plotterFor(node);
    expect(again).toBe(fresh);
  });

  it("still frees at teardown when no fatal path ran", async () => {
    const node = document.createElement("canvas");
    const plot = await plotterFor(node);
    releasePlotter(node);
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(plot.free).toHaveBeenCalledTimes(1);
  });

  it("reacquiring while create is pending reuses the same WebPlot", async () => {
    // StrictMode's mount-cleanup-mount lands while WebPlot.create is still
    // in flight. Deleting the cache entry on release used to let the second
    // mount start a second create on the same canvas — two wgpu surfaces
    // then raced surface.configure on one GPUCanvasContext.
    const node = document.createElement("canvas");
    const first = plotterFor(node);
    releasePlotter(node);
    const second = plotterFor(node);
    const [a, b] = await Promise.all([first, second]);
    expect(a).toBe(b);
    // One canvas, one create — frees collects one entry per WebPlot.create.
    expect(frees).toHaveLength(1);
  });

  it("frees a plot whose create outlived its release", async () => {
    // Nobody reclaimed the canvas — the orphaned plot must not leak a wgpu
    // device, and the next acquire starts clean.
    const node = document.createElement("canvas");
    const pending = plotterFor(node);
    releasePlotter(node);
    const plot = await pending;
    expect(plot.free).toHaveBeenCalledTimes(1);
    const fresh = await plotterFor(node);
    expect(fresh).not.toBe(plot);
    expect(frees).toHaveLength(2);
  });

  it("frees when the last release lands before create resolves", async () => {
    // Reclaim then release again while still pending — the final state is
    // released-and-unclaimed, so the resolved plot is freed, not kept.
    const node = document.createElement("canvas");
    const pending = plotterFor(node);
    releasePlotter(node);
    plotterFor(node);
    releasePlotter(node);
    const plot = await pending;
    expect(plot.free).toHaveBeenCalledTimes(1);
    expect(frees).toHaveLength(1);
  });
});
