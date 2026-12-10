import { createRoot, type Root } from "react-dom/client";
import { act } from "react";
import { afterEach, expect, it, vi } from "vitest";

import { DoseBoard } from "./DoseBoard";

const freed: unknown[] = [];
vi.mock("@/plot-host", () => ({
  freePlotter: (plot: unknown) => {
    freed.push(plot);
  },
  plotDragButton: (button: number) => button === 0 || button === 2,
}));

let root: Root | null = null;

afterEach(() => {
  act(() => {
    root?.unmount();
  });
  root = null;
  document.body.replaceChildren();
});

function board() {
  const plots = { current: [null, null, null, null, null, null] };
  return (
    <DoseBoard
      shown
      controls={[]}
      resolved={{}}
      plots={plots}
      acquire={async () => {
        throw new Error("the canvas has no size");
      }}
      release={() => undefined}
      onChange={() => undefined}
      onAction={() => undefined}
      onReady={() => undefined}
      onInput={() => undefined}
      onError={() => undefined}
      renderChoice={() => null}
    />
  );
}

it("tries a canvas again after its plot failed to open", async () => {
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
    .spyOn(HTMLElement.prototype, "getBoundingClientRect")
    .mockImplementation(() => new DOMRect(0, 0, 200, 100));
  let attempts = 0;
  const ready: number[] = [];
  const errors: unknown[] = [];
  const plot = { solo: () => undefined, resize: () => undefined };
  const host = document.createElement("div");
  document.body.append(host);
  try {
    await act(async () => {
      root = createRoot(host);
      root.render(
        <DoseBoard
          shown
          controls={[]}
          resolved={{}}
          plots={{ current: [null, null, null, null, null, null] }}
          acquire={async () => {
            attempts += 1;
            if (attempts <= 6) {
              throw new Error("no context yet");
            }
            return plot as never;
          }}
          release={() => undefined}
          onChange={() => undefined}
          onAction={() => undefined}
          onReady={(panel) => ready.push(panel)}
          onInput={() => undefined}
          onError={(reason) => errors.push(reason)}
          renderChoice={() => null}
        />,
      );
    });
    expect(errors).toHaveLength(6);
    expect(ready).toEqual([]);
    await act(async () => {
      for (const callback of resized) {
        callback([], {} as ResizeObserver);
      }
    });
    expect(ready.sort()).toEqual([0, 1, 2, 3, 4, 5]);
  } finally {
    globalThis.ResizeObserver = realObserver;
    rectSpy.mockRestore();
  }
});


it("frees a plot whose initial setup traps so the retry opens fresh", async () => {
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
    .spyOn(HTMLElement.prototype, "getBoundingClientRect")
    .mockImplementation(() => new DOMRect(0, 0, 200, 100));
  // The first plot traps in its initial resize — a fatal wasm error. It must
  // be freed and never assigned to the slot, so the retry acquires a fresh
  // plot instead of resurrecting the zombie.
  const trapped = {
    solo: () => undefined,
    resize: () => {
      throw new Error("unreachable executed");
    },
  };
  const healthy = { solo: () => undefined, resize: () => undefined };
  let acquisitions = 0;
  const plots = { current: [null, null, null, null, null, null] };
  const ready: number[] = [];
  const host = document.createElement("div");
  document.body.append(host);
  try {
    await act(async () => {
      root = createRoot(host);
      root.render(
        <DoseBoard
          shown
          controls={[]}
          resolved={{}}
          plots={plots}
          acquire={async () => {
            acquisitions += 1;
            return (acquisitions <= 6 ? trapped : healthy) as never;
          }}
          release={() => undefined}
          onChange={() => undefined}
          onAction={() => undefined}
          onReady={(panel) => ready.push(panel)}
          onInput={() => undefined}
          onError={() => undefined}
          renderChoice={() => null}
        />,
      );
    });
    expect(freed.length).toBeGreaterThan(0);
    expect(freed).toContain(trapped);
    expect(plots.current.every((slot) => slot == null)).toBe(true);
    expect(ready).toEqual([]);
    const before = acquisitions;
    await act(async () => {
      for (const callback of resized) {
        callback([], {} as ResizeObserver);
      }
    });
    expect(acquisitions).toBeGreaterThan(before);
    expect(ready.sort()).toEqual([0, 1, 2, 3, 4, 5]);
  } finally {
    globalThis.ResizeObserver = realObserver;
    rectSpy.mockRestore();
  }
});

it("keeps one column fraction across every row", () => {
  const host = document.createElement("div");
  document.body.append(host);
  act(() => {
    root = createRoot(host);
    root.render(board());
  });
  const handles = [...host.querySelectorAll("[aria-label='Resize column']")];
  expect(handles).toHaveLength(3);
  expect(handles.map((handle) => handle.getAttribute("aria-valuenow"))).toEqual(["50", "50", "50"]);
  act(() => {
    handles[0]?.dispatchEvent(new KeyboardEvent("keydown", { bubbles: true, key: "ArrowRight" }));
  });
  const next = handles.map((handle) => handle.getAttribute("aria-valuenow"));
  expect(new Set(next).size).toBe(1);
  expect(Number(next[0])).toBeGreaterThan(50);
});
it("ignores a second pointer while one drag is in flight", async () => {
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
    .spyOn(HTMLElement.prototype, "getBoundingClientRect")
    .mockImplementation(() => new DOMRect(0, 0, 200, 100));
  type CellPlot = {
    panel: number;
    pan: ReturnType<typeof vi.fn>;
    end_drag: ReturnType<typeof vi.fn>;
    solo: (panel: number) => void;
    resize: () => void;
    zoom: () => void;
    reset: () => void;
    dose_key: () => boolean;
  };
  const cellPlots: CellPlot[] = [];
  const host = document.createElement("div");
  document.body.append(host);
  try {
    await act(async () => {
      root = createRoot(host);
      root.render(
        <DoseBoard
          shown
          controls={[]}
          resolved={{}}
          plots={{ current: [null, null, null, null, null, null] }}
          acquire={async () => {
            const plot: CellPlot = {
              panel: -1,
              pan: vi.fn(),
              end_drag: vi.fn(),
              solo: (panel: number) => {
                plot.panel = panel;
              },
              resize: () => undefined,
              zoom: () => undefined,
              reset: () => undefined,
              dose_key: () => false,
            };
            cellPlots.push(plot);
            return plot as never;
          }}
          release={() => undefined}
          onChange={() => undefined}
          onAction={() => undefined}
          onReady={() => undefined}
          onInput={() => undefined}
          onError={() => undefined}
          renderChoice={() => null}
        />,
      );
    });
    await act(async () => {
      for (const callback of resized) {
        callback([], {} as ResizeObserver);
      }
    });
    expect(cellPlots).toHaveLength(6);
    const canvas = host.querySelector("canvas");
    expect(canvas).not.toBeNull();
    const plot = cellPlots.find((cell) => cell.panel === 0);
    expect(plot).toBeTruthy();
    const down = (pointerId: number) =>
      new PointerEvent("pointerdown", { bubbles: true, pointerId, button: 0, clientX: 20, clientY: 20 });
    const move = (pointerId: number) =>
      new PointerEvent("pointermove", {
        bubbles: true,
        pointerId,
        clientX: 30,
        clientY: 30,
        movementX: 5,
        movementY: 2,
      });
    const up = (pointerId: number) => new PointerEvent("pointerup", { bubbles: true, pointerId });

    await act(async () => {
      canvas?.dispatchEvent(down(1));
      canvas?.dispatchEvent(move(1));
    });
    expect(plot?.pan).toHaveBeenCalledTimes(1);

    // Pointer 2 muscled into the drag: its down/move/up must not pan, and
    // its up must not end pointer 1's drag either.
    await act(async () => {
      canvas?.dispatchEvent(down(2));
      canvas?.dispatchEvent(move(2));
      canvas?.dispatchEvent(up(2));
      canvas?.dispatchEvent(move(2));
    });
    expect(plot?.pan).toHaveBeenCalledTimes(1);

    await act(async () => {
      canvas?.dispatchEvent(move(1));
    });
    expect(plot?.pan).toHaveBeenCalledTimes(2);

    await act(async () => {
      canvas?.dispatchEvent(up(1));
      canvas?.dispatchEvent(move(1));
    });
    expect(plot?.pan).toHaveBeenCalledTimes(2);
  } finally {
    globalThis.ResizeObserver = realObserver;
    rectSpy.mockRestore();
  }
});

it("right-drags zoom like a solo plot and ends the drag in wasm on pointerup", async () => {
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
    .spyOn(HTMLElement.prototype, "getBoundingClientRect")
    .mockImplementation(() => new DOMRect(0, 0, 200, 100));
  type CellPlot = {
    panel: number;
    pan: ReturnType<typeof vi.fn>;
    end_drag: ReturnType<typeof vi.fn>;
    solo: (panel: number) => void;
    resize: () => void;
    zoom: () => void;
    reset: () => void;
    dose_key: () => boolean;
  };
  const cellPlots: CellPlot[] = [];
  const host = document.createElement("div");
  document.body.append(host);
  try {
    await act(async () => {
      root = createRoot(host);
      root.render(
        <DoseBoard
          shown
          controls={[]}
          resolved={{}}
          plots={{ current: [null, null, null, null, null, null] }}
          acquire={async () => {
            const plot: CellPlot = {
              panel: -1,
              pan: vi.fn(),
              end_drag: vi.fn(),
              solo: (panel: number) => {
                plot.panel = panel;
              },
              resize: () => undefined,
              zoom: () => undefined,
              reset: () => undefined,
              dose_key: () => false,
            };
            cellPlots.push(plot);
            return plot as never;
          }}
          release={() => undefined}
          onChange={() => undefined}
          onAction={() => undefined}
          onReady={() => undefined}
          onInput={() => undefined}
          onError={() => undefined}
          renderChoice={() => null}
        />,
      );
    });
    await act(async () => {
      for (const callback of resized) {
        callback([], {} as ResizeObserver);
      }
    });
    const canvas = host.querySelector("canvas");
    expect(canvas).not.toBeNull();
    const plot = cellPlots.find((cell) => cell.panel === 0);
    expect(plot).toBeTruthy();
    await act(async () => {
      canvas?.dispatchEvent(
        new PointerEvent("pointerdown", { bubbles: true, pointerId: 1, button: 2, clientX: 20, clientY: 20 }),
      );
      canvas?.dispatchEvent(
        new PointerEvent("pointermove", {
          bubbles: true,
          pointerId: 1,
          buttons: 2,
          clientX: 30,
          clientY: 34,
          movementX: 10,
          movementY: 14,
        }),
      );
    });
    expect(plot?.pan).toHaveBeenCalledTimes(1);
    expect(plot?.pan.mock.calls[0][4]).toBe(2);
    await act(async () => {
      canvas?.dispatchEvent(new PointerEvent("pointerup", { bubbles: true, pointerId: 1 }));
    });
    expect(plot?.end_drag).toHaveBeenCalledTimes(1);
  } finally {
    globalThis.ResizeObserver = realObserver;
    rectSpy.mockRestore();
  }
});
