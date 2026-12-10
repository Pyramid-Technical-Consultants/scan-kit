import { useEffect, useRef, useState } from "react";
import { Pause, Play, SkipBack, SkipForward } from "lucide-react";

import { ButtonSegmentGroup } from "@/components/button-segment-group";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Slider } from "@/components/ui/slider";

export type Scrub = {
  on: boolean;
  at: number;
  end: number;
  speed: 0.1 | 1 | 10;
  window: "second" | "before";
  layers: number[];
};

const SPEEDS = [
  { value: "0.1", label: "1/10" },
  { value: "1", label: "1×" },
  { value: "10", label: "10×" },
];

const WINDOWS = [
  { value: "second", label: "1 s" },
  { value: "before", label: "Before" },
];

function speedOf(value: unknown): Scrub["speed"] {
  if (typeof value !== "number") {
    return 1;
  }
  if (Math.abs(value - 0.1) < 1e-3) {
    return 0.1;
  }
  if (Math.abs(value - 10) < 1e-3) {
    return 10;
  }
  return 1;
}

function parseScrub(raw: string | undefined): Scrub {
  let value: Record<string, unknown> = {};
  if (raw != null && raw.length > 0) {
    try {
      const parsed: unknown = JSON.parse(raw);
      if (parsed != null && typeof parsed === "object") {
        value = parsed as Record<string, unknown>;
      }
    } catch {
      value = {};
    }
  }
  const end = typeof value.end === "number" && Number.isFinite(value.end) ? Math.max(0, value.end) : 0;
  const at = typeof value.at === "number" && Number.isFinite(value.at) ? value.at : 0;
  return {
    on: value.on === true,
    at: Math.min(Math.max(0, at), end),
    end,
    speed: speedOf(value.speed),
    window: value.window === "before" ? "before" : "second",
    layers: Array.isArray(value.layers)
      ? value.layers.filter((item): item is number => typeof item === "number" && Number.isFinite(item))
      : [],
  };
}

function scrubText(scrub: Scrub): string {
  return JSON.stringify({
    on: scrub.on,
    at: scrub.at,
    end: scrub.end,
    speed: scrub.speed,
    window: scrub.window,
  });
}

/**
 * Timeline and distribution follow the playhead in the plot. Scatter slices its
 * point buffer. Contour and density count that same slice. Commit when the window
 * shape changes. Commit a settled playhead when `replay` is set, so the spectrum,
 * confidence, coverage, and histograms can catch up. Other views still send every
 * playhead step, one task at a time.
 */
export function useScrub(
  controlValue: string | undefined,
  settled: number,
  commit: (text: string) => void,
  cameraFollow: boolean,
  onMove: (scrub: Scrub) => void,
  replay: boolean,
): {
  scrub: Scrub;
  playing: boolean;
  shown: boolean;
  update: (patch: Partial<Scrub>) => void;
  togglePlay: () => void;
} {
  const reported = parseScrub(controlValue);
  const commitRef = useRef(commit);
  const onMoveRef = useRef(onMove);
  const [play, setPlay] = useState(() => reported);
  const [playing, setPlaying] = useState(false);
  const scrub: Scrub = {
    on: play.on,
    speed: play.speed,
    window: play.window,
    end: reported.end,
    at: Math.min(play.at, reported.end),
    layers: reported.layers,
  };
  const scrubRef = useRef(scrub);
  const lastSent = useRef(scrub);
  const pending = useRef(false);

  useEffect(() => {
    // A control value this hook didn't commit (option restore, foreign
    // writer) must re-seed local state — on/speed/window would otherwise
    // stay at the mount-time values forever.
    const last = lastSent.current;
    if (
      last.on !== reported.on ||
      last.speed !== reported.speed ||
      last.window !== reported.window
    ) {
      const at = Math.min(Math.max(0, reported.at), reported.end);
      lastSent.current = {
        ...last,
        on: reported.on,
        speed: reported.speed,
        window: reported.window,
        at,
      };
      setPlay((current) => ({
        ...current,
        on: reported.on,
        speed: reported.speed,
        window: reported.window,
        at,
      }));
      // The re-seeded state must reach onMove too — the consumer serializes
      // its own playhead into the next task, and a stale mirror would send
      // the pre-reseed value back and clobber the restore. Disarming also
      // stops the rAF loop, which update() alone can't reach.
      const next = { ...scrubRef.current, on: reported.on, speed: reported.speed, window: reported.window, at };
      scrubRef.current = next;
      onMoveRef.current(next);
    }
  }, [reported.on, reported.speed, reported.window, reported.at, reported.end]);

  useEffect(() => {
    commitRef.current = commit;
  }, [commit]);

  useEffect(() => {
    onMoveRef.current = onMove;
  }, [onMove]);

  useEffect(() => {
    scrubRef.current = {
      on: scrub.on,
      at: scrub.at,
      end: scrub.end,
      speed: scrub.speed,
      window: scrub.window,
      layers: scrub.layers,
    };
  }, [scrub.on, scrub.at, scrub.end, scrub.speed, scrub.window, scrub.layers]);

  useEffect(() => {
    pending.current = false;
  }, [settled]);

  useEffect(() => {
    const current: Scrub = {
      on: scrub.on,
      at: scrub.at,
      end: scrub.end,
      speed: scrub.speed,
      window: scrub.window,
      layers: lastSent.current.layers,
    };
    if (controlValue == null) {
      // The control vanished mid-commit — release the latch or every later
      // commit is dropped until the next settled bump.
      pending.current = false;
      return;
    }
    if (!cameraFollow) {
      // The backend echoes speed but never consumes it — a pace-only
      // change must not burn a recompute. Adopt it silently like the
      // cameraFollow branch does.
      const sameCommit =
        lastSent.current.on === current.on &&
        lastSent.current.window === current.window &&
        Math.abs(lastSent.current.at - current.at) < 1e-4;
      if (sameCommit) {
        lastSent.current = { ...lastSent.current, end: current.end, speed: current.speed };
        return;
      }
      if (pending.current) {
        return;
      }
      pending.current = true;
      lastSent.current = current;
      commitRef.current(scrubText(current));
      return;
    }
    const shapeChanged =
      lastSent.current.on !== current.on || lastSent.current.window !== current.window;
    const moved = Math.abs(lastSent.current.at - current.at) >= 1e-4;
    if (playing && !shapeChanged) {
      return;
    }
    if (!shapeChanged && !moved) {
      lastSent.current = { ...lastSent.current, end: current.end, speed: current.speed };
      return;
    }
    if (shapeChanged) {
      if (pending.current) {
        return;
      }
      pending.current = true;
      lastSent.current = current;
      commitRef.current(scrubText(current));
      return;
    }
    if (!replay) {
      lastSent.current = current;
      return;
    }
    const handle = window.setTimeout(() => {
      if (pending.current) {
        return;
      }
      const latest = scrubRef.current;
      pending.current = true;
      lastSent.current = latest;
      commitRef.current(scrubText(latest));
    }, 200);
    return () => window.clearTimeout(handle);
  }, [
    cameraFollow,
    replay,
    playing,
    scrub.on,
    scrub.at,
    scrub.end,
    scrub.speed,
    scrub.window,
    settled,
    controlValue,
  ]);

  useEffect(() => {
    if (!playing) {
      return;
    }
    let last = performance.now();
    let frame = 0;
    const step = (now: number) => {
      const current = scrubRef.current;
      // A re-seed can disarm mid-play — stop at the next frame rather than
      // driving the playhead to end under a scrub state that no longer is.
      if (!current.on) {
        setPlaying(false);
        return;
      }
      // rAF pauses on hidden tabs — without a cap, the resume frame's dt
      // is the whole hidden span and the playhead snaps to the end.
      const dt = Math.min(0.25, Math.max(0, (now - last) / 1000));
      last = now;
      const at = Math.min(current.end, current.at + current.speed * dt);
      if (at !== current.at) {
        const next = { ...current, at };
        scrubRef.current = next;
        onMoveRef.current(next);
        setPlay(next);
      }
      if (at >= current.end) {
        setPlaying(false);
        return;
      }
      frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [playing]);

  const update = (patch: Partial<Scrub>) => {
    const next = { ...scrubRef.current, ...patch };
    // Keep the stored value inside the rendered clamp — an at > end would
    // otherwise ride into follow()/commits forever past the tail.
    next.at = Math.min(next.end, Math.max(0, next.at));
    if (!next.on || next.at !== scrubRef.current.at) {
      setPlaying(false);
    }
    scrubRef.current = next;
    onMoveRef.current(next);
    setPlay(next);
  };

  return {
    scrub,
    playing,
    shown: controlValue != null,
    update,
    togglePlay: () => {
      if (!scrubRef.current.on) {
        return;
      }
      // Paused at the tail: restart from zero instead of resuming into the
      // end wall. update() would clear playing, so commit the rewind directly.
      if (!playing && scrubRef.current.end > 0 && scrubRef.current.at >= scrubRef.current.end) {
        const next = { ...scrubRef.current, at: 0 };
        scrubRef.current = next;
        onMoveRef.current(next);
        setPlay(next);
        setPlaying(true);
        return;
      }
      setPlaying((on) => !on);
    },
  };
}

export function ScrubBar({
  scrub,
  playing,
  onChange,
  onTogglePlay,
}: {
  scrub: Scrub;
  playing: boolean;
  onChange: (patch: Partial<Scrub>) => void;
  onTogglePlay: () => void;
}) {
  const armed = scrub.on;
  const speed = scrub.speed === 0.1 ? "0.1" : scrub.speed === 10 ? "10" : "1";
  return (
    <div
      data-slot="scrub-bar"
      className="border-border flex shrink-0 flex-row items-center gap-2 border-t px-3 py-2"
    >
      <Checkbox
        checked={scrub.on}
        aria-label="Timeline"
        onCheckedChange={(checked) => onChange({ on: checked === true })}
      />
      <Button
        type="button"
        variant="outline"
        size="icon"
        disabled={!armed}
        aria-label="Skip to start"
        onClick={() => onChange({ at: 0 })}
      >
        <SkipBack />
      </Button>
      <Button
        type="button"
        variant="outline"
        size="icon"
        disabled={!armed}
        aria-label={playing ? "Pause" : "Play"}
        onClick={onTogglePlay}
      >
        {playing ? <Pause /> : <Play />}
      </Button>
      <Button
        type="button"
        variant="outline"
        size="icon"
        disabled={!armed}
        aria-label="Skip to end"
        onClick={() => onChange({ at: scrub.end })}
      >
        <SkipForward />
      </Button>
      <Slider
        className="min-w-0 flex-1"
        min={0}
        max={scrub.end}
        value={[scrub.at]}
        marks={scrub.layers}
        disabled={!armed}
        onValueChange={(next) => {
          const at = Array.isArray(next) ? next[0] : next;
          if (typeof at === "number") {
            onChange({ at });
          }
        }}
      />
      <ButtonSegmentGroup
        label="Speed"
        className="w-fit shrink-0"
        options={SPEEDS.map((item) => item.label)}
        value={SPEEDS.find((item) => item.value === speed)?.label ?? "1×"}
        disabled={!armed}
        onChange={(picked) => {
          const next = SPEEDS.find((item) => item.label === picked);
          if (next != null) {
            onChange({ speed: speedOf(Number(next.value)) });
          }
        }}
      />
      <ButtonSegmentGroup
        label="Window"
        className="w-fit shrink-0"
        options={WINDOWS.map((item) =>
          item.value === "before" ? { label: item.label, iconOnly: true } : item.label,
        )}
        value={WINDOWS.find((item) => item.value === scrub.window)?.label ?? "1 s"}
        disabled={!armed}
        onChange={(picked) => {
          const next = WINDOWS.find((item) => item.label === picked)?.value;
          if (next === "second" || next === "before") {
            onChange({ window: next });
          }
        }}
      />
    </div>
  );
}
