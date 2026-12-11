import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, describe, expect, it, vi } from "vitest";

import { PlotCanvas } from "@/PlotCanvas";

const mocks = vi.hoisted(() => ({
  failCreates: 0,
  failLoad: false,
  plots: [] as Array<{
    load: ReturnType<typeof vi.fn>;
    render: ReturnType<typeof vi.fn>;
    pan: ReturnType<typeof vi.fn>;
    end_drag: ReturnType<typeof vi.fn>;
    zoom: ReturnType<typeof vi.fn>;
    reset: ReturnType<typeof vi.fn>;
    dose_key: ReturnType<typeof vi.fn>;
    free: ReturnType<typeof vi.fn>;
  }>,
}));

vi.mock("@/wasm/scan_kit_plot.js", () => ({
  default: async () => undefined,
  WebPlot: {
    create: async () => {
      if (mocks.failCreates > 0) {
        mocks.failCreates -= 1;
        throw new Error("no context yet");
      }
      const plot = {
        backend: () => "test",
        load: vi.fn(() => {
          if (mocks.failLoad) {
            throw new Error("recursive use of an object detected which would lead to unsafe aliasing in rust");
          }
        }),
        render: vi.fn(),
        resize: vi.fn(),
        pan: vi.fn(),
        end_drag: vi.fn(),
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
  mocks.failCreates = 0;
  mocks.failLoad = false;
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
      canvas?.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true, pointerId: 1, button: 2, clientX: 10, clientY: 10 }));
      canvas?.dispatchEvent(
        new PointerEvent("pointermove", { bubbles: true, pointerId: 1, buttons: 2, clientX: 18, clientY: 14, movementX: 8, movementY: 4 }),
      );
      canvas?.dispatchEvent(new PointerEvent("pointerup", { bubbles: true, pointerId: 1 }));
      canvas?.dispatchEvent(new MouseEvent("dblclick", { cancelable: true }));
      canvas?.dispatchEvent(new KeyboardEvent("keydown", { key: "4", cancelable: true }));
    });
    expect(plot.pan).toHaveBeenCalledWith(18, 14, 8, 4, 2, false);
    // The capture drop must reach the wasm side — a sticky pan_panel would
    // keep dragging panel 0 when the next gesture starts over panel 1.
    expect(plot.end_drag).toHaveBeenCalled();
    expect(plot.zoom).toHaveBeenCalled();
    expect(plot.reset).toHaveBeenCalled();
    expect(plot.dose_key).toHaveBeenCalledWith("4", false);
  });

  it("clears the error overlay when new bytes load cleanly", async () => {
    const host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    await act(async () => {
      root?.render(<PlotCanvas bytes={new Uint8Array([1, 2, 3])} />);
    });
    await flush();
    await flush();
    const plot = mocks.plots[0];
    expect(plot).toBeTruthy();
    // A non-fatal trap out of render leaves the overlay up.
    plot.render.mockImplementation(() => {
      throw new Error("surface lost");
    });
    const canvas = document.querySelector("canvas");
    await act(async () => {
      canvas?.dispatchEvent(new WheelEvent("wheel", { deltaY: -120, cancelable: true }));
    });
    await vi.waitFor(() => {
      expect(host.textContent).toContain("surface lost");
    });
    // New bytes load and render cleanly — the stale overlay must clear.
    plot.render.mockImplementation(() => undefined);
    await act(async () => {
      root?.render(<PlotCanvas bytes={new Uint8Array([4, 5, 6])} />);
    });
    await flush();
    await vi.waitFor(() => {
      expect(host.textContent ?? "").not.toContain("surface lost");
    });
  });

  it("retries a rejected plot create on the next resize", async () => {
    mocks.failCreates = 1;
    const resized: ResizeObserverCallback[] = [];
    const realObserver = globalThis.ResizeObserver;
    globalThis.ResizeObserver = class {
      constructor(callback: ResizeObserverCallback) {
        resized.push(callback);
      }
      observe() {}
      unobserve() {}
      disconnect() {}
    } as unknown as typeof ResizeObserver;
    const rectSpy = vi
      .spyOn(HTMLCanvasElement.prototype, "getBoundingClientRect")
      .mockImplementation(() => new DOMRect(0, 0, 200, 100));
    const host = document.createElement("div");
    document.body.append(host);
    try {
      root = createRoot(host);
      await act(async () => {
        root?.render(<PlotCanvas bytes={new Uint8Array([1, 2, 3])} />);
      });
      // The rejected create reports through the overlay — and nothing else
      // ever calls plotterFor again, so without the resize retry the canvas
      // would stay blank forever.
      await vi.waitFor(() => {
        expect(host.textContent).toContain("no context yet");
      });
      expect(mocks.plots).toHaveLength(0);
      await act(async () => {
        for (const callback of resized) {
          callback([], {} as ResizeObserver);
        }
      });
      await flush();
      await flush();
      expect(mocks.plots).toHaveLength(1);
      await vi.waitFor(() => {
        expect(mocks.plots[0]?.load).toHaveBeenCalled();
      });
    } finally {
      globalThis.ResizeObserver = realObserver;
      rectSpy.mockRestore();
    }
  });

  it("retires a plot when loading traps the wasm instance", async () => {
    mocks.failLoad = true;
    const host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    await act(async () => {
      root?.render(<PlotCanvas bytes={new Uint8Array([1, 2, 3])} />);
    });
    await flush();
    await flush();
    const plot = mocks.plots[0];
    expect(plot.load).toHaveBeenCalled();
    await flush();
    expect(plot.free).toHaveBeenCalled();
  });
});
