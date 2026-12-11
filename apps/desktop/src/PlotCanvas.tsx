import { useCallback, useEffect, useRef, useState } from "react";

import { isPlotFatal, PLOT_FATAL_NOTICE } from "@/plot-fatal";
import { backingSize, watchDpr } from "@/plot-header";
import { notifyError } from "@/notify";
import { plotDragButton, plotterFor, releasePlotter, type Plotter } from "@/plot-host";

function messageOf(reason: unknown): string {
  return reason instanceof Error ? reason.message : String(reason);
}

/** One static plot payload with the same canvas orbit, pan, zoom, reset, and keys as analysis plots. */
export function PlotCanvas({ bytes }: { bytes: Uint8Array }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const plotter = useRef<Plotter | null>(null);
  const creating = useRef<HTMLCanvasElement | null>(null);
  // Set only when WebPlot.create itself rejected — the one state where a
  // later fit may try again. A trap after a successful create retires the
  // plot on purpose and must not be rebuilt on a suspect wasm heap.
  const createFailed = useRef(false);
  // The mount effect's create closure, so fitCanvas can retry a rejected
  // create with the same `live` guard instead of duplicating the sequence.
  const acquire = useRef<(() => void) | null>(null);
  const frame = useRef(0);
  const [epoch, setEpoch] = useState(0);
  const [runtimeError, setRuntimeError] = useState<string | null>(null);

  const render = useCallback(() => {
    const plot = plotter.current;
    if (plot == null) {
      return;
    }
    try {
      plot.render();
      // A clean render proves the instance recovered — clear the overlay a
      // previous trap left up.
      setRuntimeError(null);
    } catch (reason) {
      if (isPlotFatal(reason)) {
        plotter.current = null;
        const node = canvas.current;
        if (node != null) {
          releasePlotter(node);
        }
        setRuntimeError(PLOT_FATAL_NOTICE);
      } else {
        setRuntimeError(messageOf(reason));
      }
    }
  }, []);

  const requestDraw = useCallback(() => {
    cancelAnimationFrame(frame.current);
    frame.current = requestAnimationFrame(() => {
      frame.current = 0;
      render();
    });
  }, [render]);

  const fitCanvas = useCallback(() => {
    const node = canvas.current;
    if (node == null) {
      return;
    }
    const rect = node.getBoundingClientRect();
    const next = backingSize(rect.width, rect.height, window.devicePixelRatio);
    // The plotter configures the drawing buffer. Assigning width here resets it.
    if (plotter.current == null && creating.current !== node && (node.width !== next.width || node.height !== next.height)) {
      node.width = next.width;
      node.height = next.height;
    }
    // A rejected WebPlot.create leaves the canvas blank: the cache evicts
    // the failure, so the next fit retries through the effect's closure.
    if (plotter.current == null && creating.current !== node && createFailed.current) {
      acquire.current?.();
    }
    if (plotter.current != null) {
      try {
        plotter.current.resize(next.width, next.height);
      } catch (reason) {
        if (isPlotFatal(reason)) {
          plotter.current = null;
          releasePlotter(node);
          notifyError(PLOT_FATAL_NOTICE, "plot-fatal");
        } else {
          notifyError(reason, "plan-preview-resize");
        }
        return;
      }
    }
    requestDraw();
  }, [requestDraw]);

  useEffect(() => {
    const node = canvas.current;
    if (node == null) {
      return;
    }
    let live = true;
    const observer = new ResizeObserver(fitCanvas);
    observer.observe(node);
    const unwatchDpr = watchDpr(fitCanvas);
    fitCanvas();
    const create = () => {
      creating.current = node;
      plotterFor(node)
        .then((plot) => {
          if (creating.current === node) {
            creating.current = null;
          }
          createFailed.current = false;
          if (!live) {
            return;
          }
          plotter.current = plot;
          setEpoch((value) => value + 1);
          fitCanvas();
        })
        .catch((reason: unknown) => {
          if (creating.current === node) {
            creating.current = null;
          }
          createFailed.current = true;
          if (live) {
            setRuntimeError(messageOf(reason));
          }
        });
    };
    acquire.current = create;
    createFailed.current = false;
    create();
    return () => {
      live = false;
      acquire.current = null;
      observer.disconnect();
      unwatchDpr();
      creating.current = null;
      plotter.current = null;
      releasePlotter(node);
      cancelAnimationFrame(frame.current);
      frame.current = 0;
    };
  }, [fitCanvas]);

  useEffect(() => {
    const plot = plotter.current;
    if (epoch === 0 || plot == null) {
      return;
    }
    try {
      plot.load(bytes);
      // fitCanvas schedules a render — and a clean render clears any stale
      // overlay itself, so a load that renders healthy cannot leave the old
      // error up.
      fitCanvas();
    } catch (reason) {
      if (isPlotFatal(reason)) {
        plotter.current = null;
        const node = canvas.current;
        if (node != null) {
          releasePlotter(node);
        }
        notifyError(PLOT_FATAL_NOTICE, "plot-fatal");
      } else {
        notifyError(reason, "plan-preview-load");
      }
    }
  }, [bytes, epoch, fitCanvas]);

  useEffect(() => {
    const node = canvas.current;
    if (node == null) {
      return;
    }
    let dragId: number | null = null;
    const locate = (event: { clientX: number; clientY: number }) => {
      const rect = node.getBoundingClientRect();
      const sx = rect.width > 0 ? node.width / rect.width : 1;
      const sy = rect.height > 0 ? node.height / rect.height : 1;
      return {
        x: (event.clientX - rect.left) * sx,
        y: (event.clientY - rect.top) * sy,
        sx,
        sy,
      };
    };
    const guardInput = (run: (plot: Plotter) => void): void => {
      const plot = plotter.current;
      if (plot == null) {
        return;
      }
      try {
        run(plot);
      } catch (reason) {
        if (isPlotFatal(reason)) {
          plotter.current = null;
          releasePlotter(node);
          setRuntimeError(PLOT_FATAL_NOTICE);
        } else {
          setRuntimeError(messageOf(reason));
        }
      }
    };
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const point = locate(event);
      guardInput((plot) => plot.zoom(point.x, point.y, event.deltaY));
      requestDraw();
    };
    const onDown = (event: PointerEvent) => {
      if (!plotDragButton(event.button) || dragId !== null) {
        return;
      }
      dragId = event.pointerId;
      node.setPointerCapture(event.pointerId);
      node.focus({ preventScroll: true });
    };
    const onUp = (event: PointerEvent) => {
      if (event.pointerId === dragId) {
        dragId = null;
        guardInput((plot) => plot.end_drag());
      }
    };
    const onMove = (event: PointerEvent) => {
      if (event.pointerId !== dragId) {
        return;
      }
      const point = locate(event);
      guardInput((plot) =>
        plot.pan(point.x, point.y, event.movementX * point.sx, event.movementY * point.sy, event.buttons, event.shiftKey),
      );
      requestDraw();
    };
    const onDouble = () => {
      guardInput((plot) => plot.reset());
      requestDraw();
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.ctrlKey && (event.key === "1" || event.key === "6")) {
        return;
      }
      let used = false;
      guardInput((plot) => {
        used = plot.dose_key(event.key, event.ctrlKey);
      });
      if (!used) {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      requestDraw();
    };
    const onMenu = (event: Event) => {
      event.preventDefault();
    };
    node.addEventListener("wheel", onWheel, { passive: false });
    node.addEventListener("pointerdown", onDown);
    node.addEventListener("pointerup", onUp);
    node.addEventListener("pointercancel", onUp);
    node.addEventListener("pointermove", onMove);
    node.addEventListener("dblclick", onDouble);
    node.addEventListener("keydown", onKey);
    node.addEventListener("contextmenu", onMenu);
    return () => {
      node.removeEventListener("wheel", onWheel);
      node.removeEventListener("pointerdown", onDown);
      node.removeEventListener("pointerup", onUp);
      node.removeEventListener("pointercancel", onUp);
      node.removeEventListener("pointermove", onMove);
      node.removeEventListener("dblclick", onDouble);
      node.removeEventListener("keydown", onKey);
      node.removeEventListener("contextmenu", onMenu);
    };
  }, [requestDraw]);

  return (
    <div className="relative min-h-0 min-w-0 flex-1">
      <canvas ref={canvas} tabIndex={0} aria-label="Plan preview plot" className="h-full w-full touch-none" />
      {runtimeError == null ? null : (
        <div className="bg-background/90 text-muted-foreground absolute inset-0 flex items-center justify-center p-4 text-center text-sm">
          {runtimeError}
        </div>
      )}
    </div>
  );
}
