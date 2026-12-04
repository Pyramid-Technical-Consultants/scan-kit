import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, describe, expect, it, vi } from "vitest";

import { PlotCanvas } from "@/PlotCanvas";

const mocks = vi.hoisted(() => ({
  plots: [] as Array<{
    load: ReturnType<typeof vi.fn>;
    render: ReturnType<typeof vi.fn>;
    zoom: ReturnType<typeof vi.fn>;
    reset: ReturnType<typeof vi.fn>;
    dose_key: ReturnType<typeof vi.fn>;
  }>,
}));

vi.mock("@/wasm/scan_kit_plot.js", () => ({
  default: async () => undefined,
  WebPlot: {
    create: async () => {
      const plot = {
        backend: () => "test",
        load: vi.fn(),
        render: vi.fn(),
        resize: vi.fn(),
        pan: vi.fn(),
        zoom: vi.fn(),
        reset: vi.fn(),
        dose_key: vi.fn(() => true),
        free: vi.fn(),
      };
      mocks.plots.push(plot);
      return plot;
    },
  },
}));

let root: Root | null = null;

afterEach(() => {
  act(() => {
    root?.unmount();
  });
  root = null;
  document.body.replaceChildren();
  mocks.plots.length = 0;
});

async function flush(): Promise<void> {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
}

describe("PlotCanvas", () => {
  it("loads bytes and forwards orbit input to the wasm plot", async () => {
    const host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    const bytes = new Uint8Array([1, 2, 3]);
    await act(async () => {
      root?.render(<PlotCanvas bytes={bytes} />);
    });
    await flush();
    await flush();
    const plot = mocks.plots[0];
    expect(plot).toBeTruthy();
    expect(plot.load).toHaveBeenCalledWith(bytes);
    const canvas = document.querySelector("canvas");
    expect(canvas).toBeTruthy();
    await act(async () => {
      canvas?.dispatchEvent(new WheelEvent("wheel", { deltaY: -120, cancelable: true }));
      canvas?.dispatchEvent(new MouseEvent("dblclick", { cancelable: true }));
      canvas?.dispatchEvent(new KeyboardEvent("keydown", { key: "4", cancelable: true }));
    });
    expect(plot.zoom).toHaveBeenCalled();
    expect(plot.reset).toHaveBeenCalled();
    expect(plot.dose_key).toHaveBeenCalledWith("4", false);
  });
});
