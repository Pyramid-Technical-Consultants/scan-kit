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

  it("still frees at teardown when no fatal path ran", async () => {
    const node = document.createElement("canvas");
    const plot = await plotterFor(node);
    releasePlotter(node);
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(plot.free).toHaveBeenCalledTimes(1);
  });
});
