import { useEffect, useRef, useState, type ReactNode } from "react";

import { Splitter } from "@/splitter";

const SIDE_MIN = 220;
const SIDE_DEFAULT = 420;
const CONTENT_MIN = 240;

function clampSide(parentWidth: number, next: number): number {
  const max = Math.max(SIDE_MIN, parentWidth - CONTENT_MIN);
  return Math.round(Math.min(max, Math.max(SIDE_MIN, next)));
}

export function SidePane({ main, side }: { main: ReactNode; side: ReactNode }) {
  const shell = useRef<HTMLDivElement>(null);
  const drag = useRef(SIDE_DEFAULT);
  const [sideWidth, setSideWidth] = useState(SIDE_DEFAULT);
  // A widened pane must shrink with its container — otherwise the main pane
  // squeezes below CONTENT_MIN (or negative) whenever the window narrows.
  const [shellWidth, setShellWidth] = useState<number | null>(null);
  useEffect(() => {
    const node = shell.current;
    if (node == null || typeof ResizeObserver === "undefined") {
      return;
    }
    const measure = () => {
      const w = node.getBoundingClientRect().width;
      if (w > 0) {
        setShellWidth(w);
      }
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  const shownWidth = shellWidth == null ? sideWidth : clampSide(shellWidth, sideWidth);

  return (
    <div ref={shell} className="flex min-h-0 flex-1 overflow-hidden">
      <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">{main}</div>
      <Splitter
        orientation="vertical"
        label="Resize configuration"
        now={shownWidth}
        min={SIDE_MIN}
        onStart={() => {
          drag.current = shownWidth;
        }}
        onMove={(delta) => {
          const parent = shell.current?.getBoundingClientRect().width ?? window.innerWidth;
          setSideWidth(clampSide(parent, drag.current - delta));
        }}
      />
      <aside style={{ width: shownWidth }} className="flex min-h-0 shrink-0 flex-col">
        {side}
      </aside>
    </div>
  );
}
