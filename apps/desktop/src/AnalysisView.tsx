import { createElement, useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open, save } from "@tauri-apps/plugin-dialog";
import { ArrowLeft } from "lucide-react";
import {
  DataEditor,
  GridCellKind,
  type GridCell,
  type GridColumn,
  type Item,
} from "@glideapps/glide-data-grid";
import { gridTheme, tokenColor, useResizableColumns } from "@/grid-theme";

import {
  applyOption,
  controlDisabled,
  controlSections,
  localLinePlot,
  paintSpec,
  parseSegments,
  playheadReplay,
  sceneOptions,
  segmentChoices,
  type ControlSlot,
  type GrainMemory,
} from "@/analysis-controls";
import { SegmentList } from "@/segment-list";
import { AnalysisMenu, analysisId, analysisName } from "@/analysis-menu";
import { ButtonSegmentGroup } from "@/components/button-segment-group";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { Slider } from "@/components/ui/slider";
import { Textarea } from "@/components/ui/textarea";
import { Field, FieldLabel, FieldLegend, FieldSet } from "@/components/ui/field";
import { SessionList } from "@/session-list";
import { optionIcon } from "@/option-icons";
import { freePlotter, loadedPlotModule, parseColor, plotDragButton, plotterFor, releasePlotter, type Plotter } from "@/plot-host";
import {
  applyLevelPaint,
  backingSize,
  watchDpr,
  plotHeader,
  shownHeader,
  type PlotHeader,
  type ViewControl,
} from "@/plot-header";
import { usePageLoad } from "@/page-load";
import { sessionColor, shownSessionIds } from "@/session-colors";
import { acceptReport, bytesOf, driveTask, parsePoll, type Report } from "@/task-client";
import { dismissNotice, logError, notify, notifyError, notifySaved } from "@/notify";
import { isPlotFatal, PLOT_FATAL_NOTICE } from "@/plot-fatal";
import { ScrubBar, useScrub, type Scrub } from "@/scrub-bar";
import { DoseBoard } from "@/DoseBoard";
import { SidePane } from "@/SidePane";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";

function paintPlot(plot: Plotter, spec: string): string {
  const raw = plot.paint(spec);
  return typeof raw === "string" ? raw : "";
}

function rangeBound(
  options: readonly { id: string; label: string }[],
  id: string,
  fallback: number,
): number {
  const found = options.find((option) => option.id === id);
  const value = Number(found?.label);
  return Number.isFinite(value) ? value : fallback;
}

function formatMm(value: number): string {
  return value
    .toFixed(4)
    .replace(/0+$/, "")
    .replace(/\.$/, "");
}

function resolveOptions(
  controls: ViewControl[],
  options: Record<string, string>,
): Record<string, string> {
  const resolved: Record<string, string> = {};
  for (const control of controls) {
    const stored = options[control.id];
    if (control.kind === "segments") {
      resolved[control.id] = stored != null && parseSegments(stored) != null ? stored : control.value;
      continue;
    }
    if (control.kind === "range") {
      const numeric = Number(stored);
      resolved[control.id] = stored != null && Number.isFinite(numeric) ? stored : control.value;
      continue;
    }
    if (control.kind === "number") {
      const numeric = Number(String(stored ?? "").replace(/mm/gi, "").trim());
      resolved[control.id] =
        stored != null && Number.isFinite(numeric) ? formatMm(numeric) : control.value;
      continue;
    }
    if (control.kind === "text") {
      // An empty string is a deliberate clear, not a missing value — falling
      // back to control.value here snaps the default back mid-keystroke.
      resolved[control.id] = stored != null ? stored : control.value;
      continue;
    }
    const match =
      stored == null
        ? undefined
        : control.options.find((option) => option.label === stored || option.id === stored);
    resolved[control.id] = match != null ? match.label : control.value;
  }
  return resolved;
}

function NumberField({
  label,
  value,
  min,
  max,
  step,
  quick,
  disabled,
  onApply,
}: {
  label: string;
  value: string;
  min: number;
  max: number;
  step: number;
  quick: readonly string[];
  disabled: boolean;
  onApply: (value: string) => void;
}) {
  const [draft, setDraft] = useState(value);
  const [from, setFrom] = useState(value);
  if (from !== value) {
    setFrom(value);
    setDraft(value);
  }
  const commit = (raw: string) => {
    const parsed = Number(raw);
    // Number("") is 0 — a blank field must restore, not apply the clamp.
    if (raw.trim() === "" || !Number.isFinite(parsed)) {
      setDraft(value);
      return;
    }
    const text = formatMm(Math.min(max, Math.max(min, parsed)));
    setDraft(text);
    if (text !== value) {
      onApply(text);
    }
  };
  return (
    <Field orientation="horizontal" className={disabled ? "opacity-50" : undefined}>
      <FieldLabel className="flex-none! shrink-0 whitespace-nowrap">{label}</FieldLabel>
      <Input
        type="text"
        inputMode="decimal"
        className="w-24 flex-none"
        min={min}
        max={max}
        step={step}
        value={draft}
        disabled={disabled}
        aria-label={label}
        onChange={(event) => {
          const next = event.target.value;
          const parsed = Number(next);
          const previous = Number(draft);
          setDraft(next);
          // The step-delta shortcut exists for spinner-arrow clicks. Typed
          // edits carry an inputType; a spinner step does not — without that
          // guard, typing a digit that lands `step` from the draft commits a
          // mid-typing value and recomputes the whole task.
          const typed = event.nativeEvent instanceof InputEvent && event.nativeEvent.inputType != null;
          if (
            !typed &&
            Number.isFinite(parsed) &&
            Number.isFinite(previous) &&
            Math.abs(Math.abs(parsed - previous) - step) < 1e-4
          ) {
            commit(next);
          }
        }}
        onBlur={(event) => commit(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.nativeEvent.isComposing) {
            commit(event.currentTarget.value);
          }
        }}
      />
      {quick.map((preset) => (
        <Button
          key={preset}
          type="button"
          variant="outline"
          size="sm"
          disabled={disabled}
          onClick={() => {
            setDraft(preset);
            if (preset !== value) {
              onApply(preset);
            }
          }}
        >
          {preset} mm
        </Button>
      ))}
    </Field>
  );
}

function palette(order: readonly string[], shown: readonly string[]): number[][] {
  return shown.map((id) => parseColor(sessionColor(Math.max(0, order.indexOf(id)))));
}

function messageOf(reason: unknown): string {
  return reason instanceof Error ? reason.message : String(reason);
}

/** A trapped plot instance is dead forever: pull it from every slot so no
 * render loop or input handler calls it again, log once, and say how to
 * recover. Reopening the view builds a fresh instance through the normal
 * acquire path — deliberately not recreating in place, because the wasm heap
 * is shared module-wide and a trap means it can no longer be trusted.
 */
function retirePlot(
  plot: Plotter,
  reason: unknown,
  slots: { single: { current: Plotter | null }; cells: { current: (Plotter | null)[] } },
): void {
  let retired = false;
  if (slots.single.current === plot) {
    slots.single.current = null;
    retired = true;
  }
  for (let index = 0; index < slots.cells.current.length; index += 1) {
    if (slots.cells.current[index] === plot) {
      slots.cells.current[index] = null;
      retired = true;
    }
  }
  if (!retired) {
    return;
  }
  logError(reason);
  freePlotter(plot);
  notifyError(PLOT_FATAL_NOTICE, "plot-fatal");
}

function ChoiceIcon({ name, icon }: { name: string; icon?: string }) {
  const found =
    (icon != null && icon.length > 0 ? optionIcon(icon) : undefined) ?? optionIcon(name);
  return found == null ? null : createElement(found);
}

function ChoiceFace({
  label,
  detail,
  icon,
}: {
  label: string;
  detail: string;
  icon: string;
}) {
  return (
    <span className="flex min-w-0 items-center gap-1.5" title={detail.length > 0 ? detail : undefined}>
      <ChoiceIcon name={label} icon={icon} />
      <span className="truncate">{label}</span>
    </span>
  );
}

function ChoiceSelect({
  control,
  value,
  disabled,
  fit = false,
  onChange,
}: {
  control: ViewControl;
  value: string;
  disabled?: boolean;
  fit?: boolean;
  onChange: (value: string) => void;
}) {
  const items = control.options.map((option) => ({ ...option, value: option.label }));
  // An unmatched value renders the placeholder, never option 0 in disguise.
  const selected = items.find((item) => item.value === value);
  return (
    <Select
      items={items}
      value={value}
      disabled={disabled}
      onValueChange={(next) => {
        if (next != null) {
          onChange(next);
        }
      }}
    >
      <SelectTrigger size="sm" className={fit ? "w-fit max-w-44 cursor-pointer" : "w-full cursor-pointer"}>
        <SelectValue>
          {selected == null ? null : (
            <ChoiceFace label={selected.label} detail={selected.detail} icon={selected.icon} />
          )}
        </SelectValue>
      </SelectTrigger>
      <SelectContent>
        <SelectGroup>
          {items.map((item) => (
            <SelectItem key={item.value} value={item.value}>
              <ChoiceFace label={item.label} detail={item.detail} icon={item.icon} />
            </SelectItem>
          ))}
        </SelectGroup>
      </SelectContent>
    </Select>
  );
}

function slotRows(slots: readonly ControlSlot[]): { inline: boolean; slots: ControlSlot[] }[] {
  const rows: { inline: boolean; slots: ControlSlot[] }[] = [];
  for (const slot of slots) {
    const last = rows[rows.length - 1];
    if (slot.kind === "check" && last != null && last.slots.every((item) => item.kind === "check")) {
      last.slots.push(slot);
      last.inline = true;
      continue;
    }
    rows.push({ inline: false, slots: [slot] });
  }
  return rows;
}

// Plot starts are backend-slot ordered, not component-instance state. A keyed
// remount must not give a replacement view a fresh queue behind an old start.
let plotStartChain: Promise<unknown> = Promise.resolve();

// Exports deliberately outlive their view instance (the write finishes after
// unmount), so the busy mutex must too: a remounted view holding only a fresh
// instance ref would start a second export, and the shared backend slot
// cancels the first silently — liveRef being false on the dead instance
// suppresses even the cancellation toast. Armed synchronously on click, before
// the non-modal save dialog, so overlapping dialogs cannot race either.
let exportHeld = false;

export function AnalysisView({
  viewId,
  folder,
  sessions,
  onBack,
  onOpenView,
  libraryCandidates,
  onAddSession,
}: {
  viewId: string;
  folder: string;
  sessions: readonly { id: string; note: string }[];
  onBack: () => void;
  onOpenView: (viewId: string) => void;
  libraryCandidates?: readonly string[];
  onAddSession?: (id: string) => void;
}) {
  const host = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const plotter = useRef<Plotter | null>(null);
  // The canvas whose WebPlot.create is in flight — a width write while the
  // surface is being configured resets the only context it will ever get.
  const creating = useRef<HTMLCanvasElement | null>(null);
  // Set only when WebPlot.create itself rejected — the one state where a
  // later fit may try again. A fatal trap retires the plot on purpose (the
  // shared wasm heap is untrusted) and never sets this flag.
  const createFailed = useRef(false);
  // The mount effect's create closure, so fitCanvas can retry a rejected
  // create with the same `live` guard instead of duplicating the sequence.
  const acquire = useRef<(() => void) | null>(null);
  const payload = useRef<Uint8Array | null>(null);
  const hold = useRef(0);
  const taskId = useRef(0);
  const taskGen = useRef(0);
  const [taskReport, setTaskReport] = useState<Report | null>(null);
  const [exportBusy, setExportBusy] = useState(false);
  const [exportReport, setExportReport] = useState<Report | null>(null);
  const [arrivedKey, setArrivedKey] = useState<string | null>(null);
  const [opening, setOpening] = useState(false);
  const frame = useRef(0);
  const openSeq = useRef(0);
  const issuedSeq = useRef(0);
  const [options, setOptions] = useState<Record<string, string>>({});
  const optionsRef = useRef(options);
  const paintRef = useRef("");
  const [plotEpoch, setPlotEpoch] = useState(0);
  const lineToken = useRef("");
  const nextToken = useRef("");
  // One missing-line retry per picture. A later failure must not start another calculation.
  const lineGaveUp = useRef(false);
  const askedLines = useRef(false);
  const [lineEpoch, setLineEpoch] = useState(0);
  const [plotHost, setPlotHost] = useState(0);
  const grains = useRef<GrainMemory>({});
  const [hidden, setHidden] = useState<string[]>([]);
  const [meta, setMeta] = useState<PlotHeader | null>(null);
  const metaRef = useRef<PlotHeader | null>(null);
  const liveRef = useRef(true);
  const openingRef = useRef(false);
  const scannerPickRef = useRef(false);
  const scannerSeq = useRef(0);
  const bdlPickRef = useRef(false);
  const bdlSeq = useRef(0);
  useEffect(() => {
    liveRef.current = true;
    return () => {
      liveRef.current = false;
    };
  }, []);
  const [settled, setSettled] = useState(0);
  const scrubControl = meta?.controls.find((control) => control.kind === "scrub");
  const wasOn = useRef(false);
  const playhead = useRef<Scrub>({ on: false, at: 0, end: 0, speed: 1, window: "second", layers: [] });
  const slideRef = useRef<(scrub: Scrub, force: boolean) => void>(() => undefined);
  const controls = meta?.controls ?? [];
  const resolved = resolveOptions(controls, options);
  const [plotError, setPlotError] = useState<string | null>(null);
  const [quiet, setQuiet] = useState<string | null>(null);
  const [studyPath, setStudyPath] = useState<string | null>(null);
  const [study, setStudy] = useState<string | null>(null);
  const [scanners, setScanners] = useState<{ label: string; folder: string }[]>([]);
  const [bdls, setBdls] = useState<{ label: string; file: string }[]>([]);
  // gridTheme() runs DOM probes — memoize it instead of re-probing on
  // every poll-driven render.
  const editorTheme = useMemo(() => gridTheme(), []);
  const exportArgsRef = useRef({ studyPath, scanners, bdls, sessions, hidden, folder });
  useEffect(() => {
    exportArgsRef.current = { studyPath, scanners, bdls, sessions, hidden, folder };
  });
  const [size, setSize] = useState({ width: 960, height: 640 });
  const shown = (meta?.panels.length ?? 0) > 0;
  const viewRef = useRef(viewId);
  const dosePlots = useRef<(Plotter | null)[]>([null, null, null, null, null, null]);
  const picture = useRef<Uint8Array | null>(null);
  const decoded = useRef<{ bytes: Uint8Array; payload: import("@/wasm/scan_kit_plot.js").PlotPayload } | null>(
    null,
  );
  useEffect(
    () => () => {
      decoded.current?.payload.free();
      decoded.current = null;
    },
    [viewId],
  );

  useEffect(() => {
    if (viewId !== "volumetric") {
      return;
    }
    let live = true;
    const listed_at = scannerSeq.current;
    void invoke<{ scanners: { label: string; folder: string }[] }>("scan_kit_scanners", {
      action: "list",
    })
      .then((listed) => {
        // A register-add that resolved first owns the registry — this
        // list was issued before it and would restore the stale set.
        if (live && scannerSeq.current === listed_at) {
          // A fresh array per resolve would restart the task effect below -
          // only adopt it when the content actually changed.
          setScanners((prev) =>
            JSON.stringify(prev) === JSON.stringify(listed.scanners) ? prev : listed.scanners,
          );
        }
      })
      .catch((reason: unknown) => {
        if (live) {
          // A store failure is not an empty registry - keep the loaded list
          // and log the error instead of silently dropping custom scanners.
          logError(reason);
        }
      });
    return () => {
      live = false;
    };
  }, [viewId]);

  // Keyed by study — a closed or swapped study never shows the previous
  // scan's rows, and the effect never needs a synchronous reset.
  const [suggestions, setSuggestions] = useState<{
    study: string;
    rows: { session_id: string; beam: number; explained: number; spots: number }[];
  } | null>(null);
  useEffect(() => {
    if (viewId !== "volumetric" || studyPath == null || libraryCandidates == null) {
      return;
    }
    let live = true;
    void invoke<{
      suggestions: { session_id: string; beam: number; explained: number; spots: number }[];
    }>("scan_kit_associate", {
      path: folder,
      study: studyPath,
      sessionIds: [...libraryCandidates],
    })
      .then((ranked) => {
        if (live) {
          setSuggestions({
            study: studyPath,
            rows: ranked.suggestions.filter((row) => row.explained > 0).slice(0, 8),
          });
        }
      })
      .catch((reason: unknown) => {
        if (live) {
          logError(reason);
        }
      });
    return () => {
      live = false;
    };
  }, [viewId, studyPath, folder, libraryCandidates]);
  const shownSuggestions =
    suggestions != null && studyPath != null && suggestions.study === studyPath
      ? suggestions.rows
      : [];

  useEffect(() => {
    if (viewId !== "volumetric") {
      return;
    }
    let live = true;
    const listed_at = bdlSeq.current;
    void invoke<{ bdls: { label: string; file: string }[] }>("scan_kit_bdls", {
      action: "list",
    })
      .then((listed) => {
        if (live && bdlSeq.current === listed_at) {
          setBdls((prev) =>
            JSON.stringify(prev) === JSON.stringify(listed.bdls) ? prev : listed.bdls,
          );
        }
      })
      .catch((reason: unknown) => {
        if (live) {
          logError(reason);
        }
      });
    return () => {
      live = false;
    };
  }, [viewId]);

  const requestDraw = () => {
    if (frame.current !== 0) {
      return;
    }
    frame.current = requestAnimationFrame(() => {
      frame.current = 0;
      const plots =
        viewRef.current === "volumetric"
          ? dosePlots.current.filter((plot): plot is Plotter => plot != null)
          : plotter.current == null
            ? []
            : [plotter.current];
      for (const plot of plots) {
        try {
          plot.render();
        } catch (reason) {
          if (isPlotFatal(reason)) {
            retirePlot(plot, reason, { single: plotter, cells: dosePlots });
          } else {
            notifyError(messageOf(reason), "analysis");
          }
        }
      }
    });
  };

  // A trapped wasm instance throws synchronously out of resize, dose_cursor,
  // set_dose_cursor, and dose_action. Retire a fatal plot and report the rest
  // instead of throwing uncaught out of the handler.
  const handleDoseError = (plot: Plotter, reason: unknown) => {
    if (isPlotFatal(reason)) {
      retirePlot(plot, reason, { single: plotter, cells: dosePlots });
    } else {
      notifyError(messageOf(reason), "analysis");
    }
  };

  const fitCanvas = () => {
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
    const plot = plotter.current;
    if (plot != null) {
      try {
        plot.resize(next.width, next.height);
      } catch (reason) {
        handleDoseError(plot, reason);
        return;
      }
    }
    requestDraw();
  };

  const afterDoseInput = (index: number) => {
    const source = dosePlots.current[index];
    if (source == null) {
      return;
    }
    let cursor: number[];
    try {
      cursor = Array.from(source.dose_cursor());
    } catch (reason) {
      handleDoseError(source, reason);
      return;
    }
    let shared = false;
    if (cursor.length === 3) {
      for (let otherIndex = 0; otherIndex < dosePlots.current.length; otherIndex += 1) {
        if (otherIndex === index) {
          continue;
        }
        const other = dosePlots.current[otherIndex];
        if (other == null) {
          continue;
        }
        let had: number[];
        try {
          had = Array.from(other.dose_cursor());
        } catch (reason) {
          // A trapped sibling retires itself — the healthy panels still sync.
          handleDoseError(other, reason);
          continue;
        }
        if (
          had.length === 3 &&
          had[0] === cursor[0] &&
          had[1] === cursor[1] &&
          had[2] === cursor[2]
        ) {
          continue;
        }
        try {
          other.set_dose_cursor(cursor[0] ?? 0, cursor[1] ?? 0, cursor[2] ?? 0);
        } catch (reason) {
          handleDoseError(other, reason);
          continue;
        }
        shared = true;
      }
    }
    if (shared) {
      requestDraw();
      return;
    }
    try {
      source.render();
    } catch (reason) {
      handleDoseError(source, reason);
    }
  };

  useEffect(() => {
    slideRef.current = (scrub, force) => {
      if (viewId !== "timeline" && viewId !== "distribution") {
        return;
      }
      const plot = plotter.current as
        | (Plotter & { follow?: (on: boolean, lo: number, hi: number, force: boolean) => void })
        | null;
      if (plot?.follow == null) {
        return;
      }
      if (!scrub.on) {
        if (wasOn.current) {
          try {
            plot.follow(false, 0, 0, true);
          } catch (reason) {
            handleDoseError(plot, reason);
            return;
          }
          requestDraw();
        }
        wasOn.current = false;
        return;
      }
      wasOn.current = true;
      const lo = scrub.window === "before" ? 0 : Math.max(0, scrub.at - 1);
      try {
        plot.follow(true, lo, scrub.at, force);
      } catch (reason) {
        handleDoseError(plot, reason);
        return;
      }
      requestDraw();
    };
  }, [viewId]);

  const playback = useScrub(
    scrubControl?.value,
    settled,
    (text) => {
      if (optionsRef.current.scrub === text) {
        // Same text means no task runs to bump settled — release
        // useScrub's pending here or every later commit is dropped. The
        // check lives outside the updater so a re-run cannot double-bump.
        setSettled((count) => count + 1);
        return;
      }
      setOptions((current) => ({ ...current, scrub: text }));
    },
    viewId === "timeline" || viewId === "distribution",
    (next) => {
      playhead.current = next;
      // force=false: follow_time leaves a zoomed/panned panel alone — only
      // cameras still at home recenter on the playhead window. Forcing here
      // snapped the user's zoom back every rAF tick.
      slideRef.current(next, false);
    },
    (viewId === "timeline" && playheadReplay(resolved)) || viewId === "distribution",
  );

  const loadPlot = (plot: Plotter, index: number | null): { painted: string; stop: boolean } => {
    const bytes = payload.current ?? picture.current;
    if (bytes == null) {
      return { painted: "", stop: true };
    }
    try {
      const wasm = loadedPlotModule();
      if (index == null || wasm == null) {
        plot.load(bytes);
      } else {
        // The dose cells read one decode, so the cubes sit in wasm once.
        if (decoded.current?.bytes !== bytes) {
          decoded.current?.payload.free();
          decoded.current = null;
          decoded.current = { bytes, payload: new wasm.PlotPayload(bytes) };
        }
        plot.load_shared(decoded.current.payload);
      }
      const chosen = optionsRef.current;
      if ((index == null || index === 4) && localLinePlot(chosen.plot0 ?? "")) {
        plot.set_line(4, chosen.plot0);
      }
      if ((index == null || index === 5) && localLinePlot(chosen.plot1 ?? "")) {
        plot.set_line(5, chosen.plot1);
      }
      const painted = paintRef.current.length > 0 ? paintPlot(plot, paintRef.current) : "";
      if (nextToken.current !== "") {
        lineToken.current = nextToken.current;
      }
      if (index == null && playhead.current.on) {
        slideRef.current(playhead.current, false);
      }
      if (index == null) {
        fitCanvas();
      }
      plot.render();
      // Only a successful paint may become the fallback picture — stashing
      // bad bytes here re-threw them on every cell's retry.
      picture.current = bytes;
      payload.current = null;
      return { painted, stop: false };
    } catch (reason) {
      // The picture kept its lines, but this payload left them out. Ask once
      // for the full traces. Asking again queues another calculation forever.
      const missing = messageOf(reason).includes("plot lines are not in the previous picture");
      if (missing && lineToken.current !== "" && !lineGaveUp.current) {
        lineGaveUp.current = true;
        askedLines.current = true;
        lineToken.current = "";
        nextToken.current = "";
        setLineEpoch((epoch) => epoch + 1);
        return { painted: "", stop: true };
      }
      // A full-lines recalculation is already in flight — another cell
      // hitting the same missing-lines payload is the expected retry path,
      // not a new failure.
      if (missing && askedLines.current) {
        return { painted: "", stop: true };
      }
      if (isPlotFatal(reason)) {
        retirePlot(plot, reason, { single: plotter, cells: dosePlots });
        return { painted: "", stop: true };
      }
      // Drop the bad bytes — each DoseCell's onReady retries this paint, and
      // keeping the payload would re-throw (and re-toast) per cell. The
      // shared wasm decode goes with them: nothing will retry these bytes,
      // and installed cells keep their own clones of the dose cubes, so the
      // handle only pins memory it can never serve again.
      payload.current = null;
      if (decoded.current?.bytes === bytes) {
        decoded.current.payload.free();
        decoded.current = null;
      }
      notifyError(messageOf(reason), "analysis");
      return { painted: "", stop: true };
    }
  };

  const loadPayload = (): string => {
    // No promotion: loadPlot reads payload.current first and only the
    // success path may write picture.current — promoting here would stash
    // bad bytes where the catch's payload.current = null can't reach them.
    if (picture.current == null && payload.current == null) {
      return "";
    }
    const jobs: [Plotter, number | null][] =
      viewRef.current === "volumetric"
        ? dosePlots.current.flatMap((plot, index) => (plot == null ? [] : [[plot, index] as [Plotter, number]]))
        : plotter.current == null
          ? []
          : [[plotter.current, null]];
    if (jobs.length === 0) {
      return "";
    }
    let painted = "";
    for (const [plot, index] of jobs) {
      const loaded = loadPlot(plot, index);
      if (loaded.painted.length > 0) {
        painted = loaded.painted;
      }
      if (loaded.stop) {
        return painted;
      }
    }
    return painted;
  };

  useEffect(() => {
    const node = host.current;
    if (node == null) {
      return;
    }
    const measure = () => {
      const rect = node.getBoundingClientRect();
      setSize({
        width: Math.max(16, Math.round(rect.width)),
        height: Math.max(16, Math.round(rect.height)),
      });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (viewId === "volumetric") {
      // The dose path also schedules requestDraw — never leave a queued
      // frame to fire on an unmounted view.
      return () => {
        cancelAnimationFrame(frame.current);
        frame.current = 0;
      };
    }
    const node = canvas.current;
    // The canvas stays in the tree while hidden. A surface created at that
    // 0×0 box, then resized, drops the only frame and the view stays black.
    if (node == null || !shown) {
      return;
    }
    let live = true;
    const observer = new ResizeObserver(fitCanvas);
    observer.observe(node);
    const unwatchDpr = watchDpr(fitCanvas);
    fitCanvas();
    const settle = () => {
      if (creating.current === node) {
        creating.current = null;
      }
    };
    const create = () => {
      creating.current = node;
      plotterFor(node)
        .then((plot) => {
          settle();
          createFailed.current = false;
          if (!live) {
            return;
          }
          plotter.current = plot;
          setPlotEpoch((epoch) => epoch + 1);
          fitCanvas();
          loadPayload();
        })
        .catch((reason: unknown) => {
          settle();
          createFailed.current = true;
          notifyError(messageOf(reason), "analysis");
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
      // Free the device now — WebPlot::drop runs device.destroy but only on
      // GC, and a switched-back view must not reuse a stale cache entry.
      releasePlotter(node);
      cancelAnimationFrame(frame.current);
      frame.current = 0;
    };
  }, [shown, viewId]);

  useEffect(() => {
    viewRef.current = viewId;
    if (shown) {
      fitCanvas();
    }
  }, [shown, viewId]);

  const orderKey = sessions.map((session) => session.id).join("\0");
  const hiddenKey = [...hidden].sort().join("\0");
  const sceneKey = viewId === "volumetric" ? JSON.stringify(sceneOptions(options, studyPath != null)) : options;
  // The scanner list is only sent with a study — outside the volumetric
  // view a registry load must not restart the task or shift the request key.
  const scannerKey = studyPath != null ? JSON.stringify(scanners) : "";
  const bdlKey = studyPath != null ? JSON.stringify(bdls) : "";
  const pictureKey = JSON.stringify([
    viewId,
    folder,
    orderKey,
    hiddenKey,
    sceneKey,
    studyPath ?? "",
    scannerKey,
    bdlKey,
    plotHost,
  ]);
  const requestKey = JSON.stringify([pictureKey, lineEpoch]);
  const loading = arrivedKey !== requestKey || opening;
  usePageLoad(loading, taskReport?.done ?? 0, taskReport?.total ?? 0);
  // Export progress is its own hairline entry — sharing taskReport would let an
  // export overwrite (or erase) the plot task's reported progress.
  usePageLoad(exportBusy, exportReport?.done ?? 0, exportReport?.total ?? 0);
  const exportBusyRef = useRef(false);
  const runExport = (
    view: "write_dose" | "write_report",
    dest: string,
    extra?: Record<string, string>,
  ) => {
    // Both exports share one backend slot — a second start cancels the first
    // silently. exportBusy gates the buttons but updates a render late, so a
    // non-modal dialog can still double-fire; the ref is synchronous.
    if (exportBusyRef.current) {
      // Unreachable through the click handlers — the module mutex rejects
      // a second export before the dialog — kept as a synchronous guard
      // against any future caller.
      return;
    }
    exportBusyRef.current = true;
    setExportBusy(true);
    void driveTask(
      {
        view,
        path: exportArgsRef.current.folder,
        sessionIds: shownSessionIds(
          exportArgsRef.current.sessions.map((session) => session.id),
          exportArgsRef.current.hidden,
        ),
        options: {
          ...optionsRef.current,
          study: exportArgsRef.current.studyPath,
          scanners: JSON.stringify(exportArgsRef.current.scanners),
          bdls: JSON.stringify(exportArgsRef.current.bdls),
          dest,
          ...extra,
        },
        background: [],
        foreground: [],
        palette: [],
      },
      (report) => setExportReport(report.finished ? null : report),
      // stop: () => false is deliberate — an export is a write task, so it
      // finishes even if the view unmounts; liveRef suppresses the toasts.
      () => false,
    )
      .then((ran) => {
        setExportReport(null);
        if (liveRef.current && ran) {
          notifySaved(dest, { title: view === "write_dose" ? "Dose exported" : "Report exported" });
        }
      })
      .catch((reason: unknown) => {
        setExportReport(null);
        // A dead instance's export-cancelled toast is routine supersession,
        // not an error the user needs.
        if (liveRef.current) {
          notifyError(reason);
        }
      })
      .finally(() => {
        exportHeld = false;
        exportBusyRef.current = false;
        setExportBusy(false);
      });
  };
  useEffect(() => {
    optionsRef.current = options;
  }, [options]);
  useEffect(() => {
    lineGaveUp.current = false;
  }, [pictureKey]);
  useEffect(() => {
    const mine = hold.current + 1;
    hold.current = mine;
    const ticket = openSeq.current + 1;
    openSeq.current = ticket;
    const order = orderKey === "" ? [] : orderKey.split("\0");
    const shown = shownSessionIds(order, hiddenKey === "" ? [] : hiddenKey.split("\0"));
    let stop = false;
    const timer = window.setTimeout(() => {
      if (stop) {
        return;
      }
      const plotOptions: Record<string, string> = { ...optionsRef.current };
      if (viewId === "timeline" || viewId === "distribution") {
        const head = playhead.current;
        plotOptions.scrub = JSON.stringify({
          on: head.on,
          at: head.at,
          end: head.end,
          speed: head.speed,
          window: head.window,
        });
      }
      if (viewId === "volumetric" && studyPath != null) {
        plotOptions.study = studyPath;
        plotOptions.scanners = scannerKey;
        plotOptions.bdls = bdlKey;
      }
      if (lineToken.current !== "") {
        plotOptions._lines = lineToken.current;
      }
      if ((metaRef.current?.panels.length ?? 0) === 0) {
        setQuiet(null);
      }
      setPlotError(null);
      let polledTask: number | undefined;
      let polledGeneration: number | undefined;
      void (async () => {
        issuedSeq.current = ticket;
        const run = () =>
          invoke<{ task: number; generation: number }>("scan_kit_start", {
            view: viewId,
            path: folder,
            sessionIds: shown,
            options: plotOptions,
            background: parseColor(tokenColor("--background")),
            foreground: parseColor(tokenColor("--foreground")),
            palette: palette(order, shown),
          });
        plotStartChain = plotStartChain.then(run, run);
        const started = (await plotStartChain) as {
          task: number;
          generation: number;
          superseded?: boolean;
        };
        // A superseded ticket belongs to another view's task — polling it
        // would settle this view on unrelated work. It is not ours to
        // cancel either; the owner is still using it.
        if (started.superseded) {
          // The start lost the slot race and has no ticket to poll - settle
          // or the view sweeps "Loading plot" forever. Releasing useScrub's
          // pending latch too, or every later commit is silently dropped.
          // But a stale run must not settle the live ticket's latch or stamp
          // its requestKey as arrived.
          if (!stop && openSeq.current === ticket) {
            setArrivedKey(requestKey);
            setSettled((count) => count + 1);
          }
          return;
        }
        if (stop || openSeq.current !== ticket) {
          const id = started.task;
          // The replacement start may already have retargeted this same task —
          // and when a newer start was issued, its own backend start will
          // replace the slot, so a client cancel here can only kill work it
          // would have kept. Cancelling now would drop that calculation and
          // leave the bar idle.
          queueMicrotask(() => {
            if (issuedSeq.current > ticket) {
              return;
            }
            void invoke("scan_kit_cancel", {
              task: id,
              generation: started.generation,
            }).catch(() => {});
          });
          return;
        }
        taskId.current = started.task;
        taskGen.current = started.generation;
        polledTask = started.task;
        polledGeneration = started.generation;
        let misses = 0;
        for (;;) {
          if (stop || openSeq.current !== ticket) {
            return;
          }
          const raw = await invoke<ArrayBuffer | Uint8Array>("scan_kit_poll", {
            task: started.task,
            generation: started.generation,
          });
          if (stop || openSeq.current !== ticket) {
            return;
          }
          const parsed = parsePoll(bytesOf(raw));
          if (parsed.report == null || typeof parsed.report !== "object") {
            throw new Error("bad poll frame");
          }
          if (!acceptReport(parsed.report, started.task, started.generation)) {
            // A removed task comes back under another generation. Polling it
            // again fills memory and the bar never settles.
            misses += 1;
            if (!parsed.report.finished && misses < 8) {
              await new Promise((resolve) => window.setTimeout(resolve, 40));
              continue;
            }
            if (openSeq.current === ticket) {
              setTaskReport(null);
              setArrivedKey(requestKey);
              setSettled((count) => count + 1);
            }
            return;
          }
          misses = 0;
          let showed = false;
          if (parsed.payload != null) {
            setPlotError(null);
            const parsedHeader = plotHeader(parsed.payload);
            nextToken.current = parsedHeader.lineToken;
            if (parsedHeader.panels.length > 0 || parsedHeader.table != null) {
              payload.current = parsed.payload;
              askedLines.current = false;
              const header = applyLevelPaint(parsedHeader, loadPayload()) ?? parsedHeader;
              showed = !askedLines.current;
              const chosen = shownHeader(metaRef.current, header);
              if (chosen !== metaRef.current) {
                metaRef.current = chosen;
                setMeta(chosen);
              }
              setQuiet(null);
              dismissNotice("analysis");
            } else if (parsed.report.finished && parsed.report.phase === "done") {
              const current = metaRef.current;
              const sameView =
                current != null &&
                (current.panels.length > 0 || current.table != null) &&
                current.title === parsedHeader.title;
              if (!sameView) {
                if (current != null) {
                  metaRef.current = null;
                  setMeta(null);
                }
                setQuiet("No samples in this window.");
              }
            }
          }
          // A dose preview is the picture for this request. Later sharpening
          // must not keep the bar up as if another calculation were queued.
          const pictured = viewId === "volumetric" && showed;
          if ((parsed.report.finished || pictured) && openSeq.current === ticket) {
            setTaskReport(null);
            setArrivedKey(requestKey);
            if (parsed.report.finished) {
              setSettled((count) => count + 1);
            }
          } else if (!parsed.report.finished) {
            setTaskReport((current) =>
              current != null &&
              current.done === parsed.report.done &&
              current.total === parsed.report.total &&
              current.phase === parsed.report.phase &&
              current.note === parsed.report.note
                ? current
                : parsed.report,
            );
          }
          if (parsed.report.finished) {
            if (parsed.report.phase === "failed") {
              const message = parsed.report.note.length > 0 ? parsed.report.note : "The plot failed.";
              setPlotError(message);
              notifyError(message, "analysis");
            }
            return;
          }
          await new Promise((resolve) => window.setTimeout(resolve, parsed.payload == null ? 40 : 0));
        }
      })().catch((reason: unknown) => {
        // Unmounted/superseded — the cleanup already cancelled; a late
        // rejection is not an error worth toasting.
        if (stop) {
          return;
        }
        // A poll rejection leaves the task registered — cancel the task this
        // chain was polling, but only while it still owns the slot: the plot
        // slot reuses task ids on retarget, so a superseded ticket's cancel
        // would kill its successor's live task.
        if (polledTask != null && polledGeneration != null && openSeq.current === ticket) {
          void invoke("scan_kit_cancel", {
            task: polledTask,
            generation: polledGeneration,
          }).catch(() => {});
        }
        if (openSeq.current === ticket) {
          const message = messageOf(reason);
          setArrivedKey(requestKey);
          setSettled((count) => count + 1);
          setPlotError(message);
          notifyError(message, "analysis");
        }
      });
    }, 150);
    return () => {
      stop = true;
      window.clearTimeout(timer);
      const id = taskId.current;
      queueMicrotask(() => {
        if (hold.current === mine && id !== 0) {
          taskId.current = 0;
          // Pass the generation — the id can already be a retargeted
          // successor's, and a ticket-less cancel would kill it.
          void invoke("scan_kit_cancel", { task: id, generation: taskGen.current }).catch(() => {});
          taskGen.current = 0;
        }
      });
    };
  }, [viewId, folder, orderKey, hiddenKey, sceneKey, studyPath, scannerKey, bdlKey, lineEpoch, plotHost, requestKey]);

  useEffect(() => {
    if (viewId === "volumetric") {
      return;
    }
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
    // A trapped instance throws synchronously here — guard every wasm input
    // call so the first trap retires the plot instead of erroring uncaught
    // per event. After retirement the slot is null and these become no-ops.
    const guardInput = <T,>(run: (plot: Plotter) => T): T | undefined => {
      const plot = plotter.current;
      if (plot == null) {
        return undefined;
      }
      try {
        return run(plot);
      } catch (reason) {
        if (isPlotFatal(reason)) {
          retirePlot(plot, reason, { single: plotter, cells: dosePlots });
        } else {
          notifyError(messageOf(reason), "analysis");
        }
        return undefined;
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
        plot.pan(
          point.x,
          point.y,
          event.movementX * point.sx,
          event.movementY * point.sy,
          event.buttons,
          event.shiftKey,
        ),
      );
      requestDraw();
    };
    const onDouble = () => {
      guardInput((plot) => plot.reset());
      requestDraw();
    };
    const onKey = (event: KeyboardEvent) => {
      // Ctrl+1/6 are the app's tab chords — the camera must not claim them.
      if (event.ctrlKey && (event.key === "1" || event.key === "6")) {
        return;
      }
      const used = guardInput((plot) => plot.dose_key(event.key, event.ctrlKey)) ?? false;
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
    // `shown` is not read here — depending on it rebuilds the listeners
    // (and resets the local drag flag) mid-gesture on every poll flip.
  }, [viewId]);

  const dosePaint = viewId === "volumetric" ? paintSpec(resolved, options) : "";
  useEffect(() => {
    paintRef.current = dosePaint;
  }, [dosePaint]);
  useEffect(() => {
    if (dosePaint.length === 0) {
      return;
    }
    const plots =
      viewRef.current === "volumetric"
        ? dosePlots.current.filter((plot): plot is Plotter => plot != null)
        : plotter.current == null
          ? []
          : [plotter.current];
    if (plots.length === 0) {
      return;
    }
    let raw = "";
    for (const plot of plots) {
      let next = "";
      try {
        next = paintPlot(plot, dosePaint);
      } catch (reason) {
        handleDoseError(plot, reason);
        continue;
      }
      if (next.length > 0) {
        raw = next;
      }
    }
    requestDraw();
    setMeta((current) => {
      const next = applyLevelPaint(current, raw);
      if (next !== current) {
        metaRef.current = next;
      }
      return next;
    });
  }, [dosePaint, plotEpoch]);
  const byId = new Map(controls.map((control) => [control.id, control]));
  const sections = controlSections(controls).filter(
    (section) => viewId !== "volumetric" || (section.title !== "Cell" && section.title !== "Plot"),
  );
  // Options that name a structure or fraction by position belong to the
  // study that was open when they were picked - a new study must not
  // inherit them.
  const clearStudyOptions = () => {
    setOptions((current) => {
      const next = { ...current };
      for (const key of Object.keys(next)) {
        if (
          key.startsWith("roi") ||
          ["goals", "fraction", "beams", "segment", "scanner"].includes(key)
        ) {
          delete next[key];
        }
      }
      optionsRef.current = next;
      return next;
    });
  };
  const apply = (id: string, value: string) => {
    const held = optionsRef.current[id];
    // The control echoes the value already on screen when its header arrives.
    // Writing that back starts the calculation again.
    if (held === value || (held == null && resolved[id] === value)) {
      return;
    }
    setOptions((current) => {
      // Two applies batched into one commit: the render-time `resolved`
      // describes the first apply's options, not `current` — recompute it.
      const latest = resolveOptions(metaRef.current?.controls ?? [], current);
      const next = applyOption(current, latest, grains.current, id, value);
      // The backend swaps cells positionally: the first stored "3D" keeps
      // the slot and the loser's option still says "3D" while drawing the
      // displaced view. Write the swap through so the select stays true.
      if (id.startsWith("cell") && value === "3D") {
        const holder = ["cell0", "cell1", "cell2", "cell3"].find(
          (cell) => cell !== id && next[cell] === "3D",
        );
        if (holder != null) {
          next[holder] = latest[id] ?? "Axial";
        }
      }
      optionsRef.current = next;
      return next;
    });
    const panel = id === "plot0" ? 4 : id === "plot1" ? 5 : -1;
    if (panel >= 0 && localLinePlot(value)) {
      const plot = viewId === "volumetric" ? dosePlots.current[panel] : plotter.current;
      let swapped = false;
      try {
        swapped = plot?.set_line(panel, value) ?? false;
        if (swapped) {
          plot?.render();
        }
      } catch (reason) {
        if (plot != null) {
          handleDoseError(plot, reason);
        }
        return;
      }
      if (!swapped) {
        setPlotHost((epoch) => epoch + 1);
      }
    } else if (panel >= 0) {
      setPlotHost((epoch) => epoch + 1);
    }
  };

  // View-level automation for scripts/capture-doc-screenshots.mjs.
  const automation = useRef({ controls, apply, shown, quiet, plotError });
  useEffect(() => {
    automation.current = { controls, apply, shown, quiet, plotError };
  });
  useEffect(() => {
    const win = window as unknown as { __scanKitShots?: Record<string, unknown> };
    const shots = (win.__scanKitShots ??= {});
    shots.view = {
      controls: () =>
        automation.current.controls.map((control) => ({
          id: control.id,
          label: control.label,
          options: control.options.map((option) => option.id),
        })),
      apply: (id: string, value: string) => automation.current.apply(id, value),
      ready: () => {
        const { shown, quiet, plotError } = automation.current;
        return (
          shown || quiet != null || plotError != null || (metaRef.current?.table?.rows?.length ?? 0) > 0
        );
      },
    };
    return () => {
      delete shots.view;
    };
  }, []);

  const table = meta?.table;
  const gridRows = (table?.rows ?? []).filter((row) => row[0] !== "DVH" && row[0] !== "curve");
  const baseColumns: GridColumn[] =
    table?.columns.map((title) => ({ title, width: 180 })) ?? [];
  const { columns, onColumnResize } = useResizableColumns(baseColumns);
  const getCellContent = ([col, row]: Item): GridCell => ({
    kind: GridCellKind.Text,
    data: gridRows[row]?.[col] ?? "",
    displayData: gridRows[row]?.[col] ?? "",
    allowOverlay: false,
  });

  const renderSlot = (slot: ControlSlot, inline = false) => {
    const control = byId.get(slot.id);
    if (control == null) {
      return null;
    }
    const value = resolved[slot.id] ?? control.value;
    const label = control.label;
    const disabled = controlDisabled(slot.id, resolved);
    if (slot.kind === "segments") {
      return (
        <SegmentList
          key={slot.id}
          value={value}
          kinds={control.options.map((option) => ({
            id: option.id.length > 0 ? option.id : option.label,
            label: option.label,
          }))}
          onChange={(next) => apply(slot.id, next)}
        />
      );
    }
    if (slot.kind === "range") {
      const min = rangeBound(control.options, "min", 0);
      const max = rangeBound(control.options, "max", 1);
      const step = rangeBound(control.options, "step", 0.01);
      const numeric = Number(value);
      const current = Number.isFinite(numeric) ? numeric : min;
      return (
        <Field key={slot.id} orientation="horizontal">
          <FieldLabel className="flex-none! shrink-0 whitespace-nowrap">{label}</FieldLabel>
          <Slider
            className="min-w-0 flex-1"
            min={min}
            max={max}
            step={step}
            value={[current]}
            disabled={disabled}
            aria-label={label}
            onValueChange={(next) => {
              const level = Array.isArray(next) ? next[0] : next;
              if (typeof level !== "number" || Math.abs(level - current) <= 1e-4) {
                return;
              }
              apply(slot.id, String(level));
            }}
          />
        </Field>
      );
    }
    if (slot.kind === "number") {
      const quick = control.options
        .filter((option) => option.id === "quick")
        .map((option) => option.label);
      return (
        <NumberField
          key={slot.id}
          label={label}
          value={value}
          min={rangeBound(control.options, "min", 0.25)}
          max={rangeBound(control.options, "max", 10)}
          step={rangeBound(control.options, "step", 0.1)}
          quick={quick}
          disabled={disabled}
          onApply={(next) => apply(slot.id, next)}
        />
      );
    }
    if (slot.kind === "text") {
      return (
        <Field key={slot.id} orientation="vertical">
          <FieldLabel>{label}</FieldLabel>
          <Textarea
            value={value}
            disabled={disabled}
            aria-label={label}
            onChange={(event) => apply(slot.id, event.target.value)}
          />
        </Field>
      );
    }
    if (slot.kind === "radio") {
      return (
        <Field
          key={slot.id}
          orientation="horizontal"
          className={disabled ? "opacity-50" : undefined}
        >
          <FieldLabel className="flex-none! shrink-0 whitespace-nowrap">{label}</FieldLabel>
          <div className="min-w-0 flex-1">
            <ButtonSegmentGroup
              options={control.options}
              value={value}
              disabled={disabled}
              label={label}
              onChange={(next) => {
                if (next === value) {
                  return;
                }
                const choice = control.options.find(
                  (option) => option.label === next || option.id === next,
                );
                apply(slot.id, choice != null && choice.id.length > 0 ? choice.id : next);
              }}
            />
          </div>
        </Field>
      );
    }
    if (slot.kind === "check") {
      return (
        <Field
          key={slot.id}
          orientation="horizontal"
          className={
            [inline ? "min-w-0 flex-1" : null, disabled ? "opacity-50" : null]
              .filter((item) => item != null)
              .join(" ") || undefined
          }
        >
          <Checkbox
            id={`analysis-${slot.id}`}
            className="cursor-pointer"
            checked={value === "On"}
            disabled={disabled}
            onCheckedChange={(checked) => apply(slot.id, checked ? "On" : "Off")}
          />
          <FieldLabel
            className="cursor-pointer [&_svg:not([class*='size-'])]:size-4"
            htmlFor={`analysis-${slot.id}`}
          >
            {inline ? <ChoiceIcon name={label} /> : null}
            {label}
          </FieldLabel>
        </Field>
      );
    }
    const widget = segmentChoices(control.options) ? (
      <ButtonSegmentGroup
        options={control.options}
        value={value}
        disabled={disabled}
        onChange={(next) => apply(slot.id, next)}
      />
    ) : (
      <ChoiceSelect
        control={control}
        value={value}
        disabled={disabled}
        onChange={(next) => apply(slot.id, next)}
      />
    );
    return (
      <Field
        key={slot.id}
        orientation="horizontal"
        className={disabled ? "opacity-50" : undefined}
      >
        <FieldLabel className="flex-none! shrink-0 whitespace-nowrap">{label}</FieldLabel>
        <div className="min-w-0 flex-1">{widget}</div>
      </Field>
    );
  };

  return (
    <SidePane
      main={
      <div ref={host} className="bg-background relative flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">
        {table != null && gridRows.length > 0 ? (
          <DataEditor
            width={size.width}
            height={shown ? Math.min(240, size.height) : size.height}
            columns={columns}
            rows={gridRows.length}
            getCellContent={getCellContent}
            theme={editorTheme}
            rowMarkers="none"
            onColumnResize={onColumnResize}
          />
        ) : null}
        {shown || gridRows.length > 0 ? null : (
          <div className="text-muted-foreground flex flex-1 items-center justify-center px-6 text-center text-sm">
            {plotError ?? quiet ?? "Loading plot…"}
          </div>
        )}
        {viewId === "volumetric" ? (
          <DoseBoard
            shown={shown}
            controls={controls}
            resolved={resolved}
            plots={dosePlots}
            acquire={plotterFor}
            release={releasePlotter}
            onChange={apply}
            onAction={(panel, action) => {
              const plot = dosePlots.current[panel];
              if (plot == null) {
                return;
              }
              try {
                plot.dose_action(panel, action);
              } catch (reason) {
                handleDoseError(plot, reason);
                return;
              }
              afterDoseInput(panel);
            }}
            onReady={(index) => {
              const plot = dosePlots.current[index];
              if (plot == null) {
                return;
              }
              const loaded = loadPlot(plot, index);
              if (loaded.painted.length === 0) {
                return;
              }
              setMeta((current) => {
                const next = applyLevelPaint(current, loaded.painted);
                if (next !== current) {
                  metaRef.current = next;
                }
                return next;
              });
            }}
            onInput={afterDoseInput}
            onError={(reason) => {
              if (isPlotFatal(reason)) {
                logError(reason);
                notifyError(PLOT_FATAL_NOTICE, "plot-fatal");
              } else {
                notifyError(messageOf(reason), "analysis");
              }
            }}
            renderChoice={(control, value, change) => (
              <ChoiceSelect control={control} value={value} disabled={false} fit onChange={change} />
            )}
          />
        ) : (
          <div className={shown ? "relative min-h-0 flex-1" : "hidden"}>
            <canvas ref={canvas} tabIndex={0} className="absolute inset-0 h-full w-full touch-none" />
          </div>
        )}
        {playback.shown ? (
          <ScrubBar
            scrub={playback.scrub}
            playing={playback.playing}
            onChange={playback.update}
            onTogglePlay={playback.togglePlay}
          />
        ) : null}
      </div>
      }
      side={
        <>
        <div className="flex shrink-0 items-center gap-2 p-3 pb-0">
          <Button type="button" variant="outline" className="min-w-0 flex-1" onClick={onBack}>
            <ArrowLeft />
            Sessions
          </Button>
          <AnalysisMenu
            omit={analysisName(viewId)}
            onOpen={(name) => {
              const id = analysisId(name);
              if (id != null) {
                onOpenView(id);
              }
            }}
          />
        </div>
        <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-3">
        <SessionList
          sessions={sessions}
          isChecked={(id) => !hidden.includes(id)}
          onCheckedChange={(id, next) => {
            setHidden((current) => (next ? current.filter((item) => item !== id) : [...current, id]));
          }}
        />
        {sections.map((section, index) => (
          <FieldSet key={`${section.title}-${index}`} className="gap-2 rounded-lg border border-border p-3">
            <FieldLegend variant="label">{section.title}</FieldLegend>
            {slotRows(section.slots).map((row) => {
              const lead = row.slots[0];
              if (lead == null) {
                return null;
              }
              return row.inline ? (
                <div key={lead.id} className="flex flex-row gap-3">
                  {row.slots.map((slot) => renderSlot(slot, true))}
                </div>
              ) : (
                renderSlot(lead)
              );
            })}
          </FieldSet>
        ))}
        {viewId === "volumetric" ? (
          <Button
            variant="outline"
            disabled={opening}
            onClick={() => {
              // The dialog is non-modal — arm synchronously on click like
              // scannerPickRef, or a second click spawns a chain whose
              // resolution order, not the user's latest choice, wins.
              if (openingRef.current) {
                return;
              }
              openingRef.current = true;
              const release = () => {
                openingRef.current = false;
              };
              void invoke<{ save_dir: string | null }>("scan_kit_phantom_catalog")
                .catch(() => ({ save_dir: null }))
                .then((catalog) =>
                  open({
                    directory: true,
                    title: "DICOM study",
                    defaultPath: catalog.save_dir ?? undefined,
                  }),
                )
                .then((selected) => {
                if (typeof selected !== "string") {
                  release();
                  return;
                }
                setOpening(true);
                void invoke<{ report: string }>("scan_kit_open_study", { path: selected })
                  .then((opened) => {
                    release();
                    if (!liveRef.current) {
                      return;
                    }
                    setStudyPath(selected);
                    setStudy(opened.report);
                    clearStudyOptions();
                    setOpening(false);
                  })
                  .catch((reason: unknown) => {
                    release();
                    if (!liveRef.current) {
                      return;
                    }
                    setOpening(false);
                    notifyError(reason);
                  });
              })
                .catch((reason: unknown) => {
                  release();
                  notifyError(reason);
                });
            }}
          >
            Open Study
          </Button>
        ) : null}
        {viewId === "volumetric" && studyPath != null ? (
          <Button
            variant="outline"
            disabled={opening}
            onClick={() => {
              setStudyPath(null);
              setStudy(null);
              clearStudyOptions();
            }}
          >
            Close Study
          </Button>
        ) : null}
        {viewId === "volumetric" && studyPath != null && shownSuggestions.length > 0 ? (
          <FieldSet className="gap-2 rounded-lg border border-border p-3">
            <FieldLegend variant="label">Suggested deliveries</FieldLegend>
            {shownSuggestions.map((row) => {
              const added = sessions.some((session) => session.id === row.session_id);
              return (
                <div key={row.session_id} className="flex items-center justify-between gap-2 text-sm">
                  <span className="min-w-0 flex-1 truncate" title={row.session_id}>
                    {row.session_id}
                  </span>
                  <span className="text-muted-foreground whitespace-nowrap">
                    beam {row.beam}, {row.explained}/{row.spots}
                  </span>
                  {added ? (
                    <span className="text-muted-foreground">added</span>
                  ) : (
                    <Button
                      variant="outline"
                      size="sm"
                      disabled={onAddSession == null}
                      onClick={() => onAddSession?.(row.session_id)}
                    >
                      Add
                    </Button>
                  )}
                </div>
              );
            })}
          </FieldSet>
        ) : null}
        {viewId === "volumetric" ? (
          <Button
            variant="outline"
            onClick={() => {
              if (scannerPickRef.current) {
                return;
              }
              scannerPickRef.current = true;
              void open({ directory: true, title: "MCsquare scanner folder" })
                .then((selected) => {
                  if (typeof selected !== "string") {
                    return;
                  }
                  return invoke<{ scanners: { label: string; folder: string }[] }>(
                    "scan_kit_scanners",
                    { action: "add", folder: selected },
                  )
                    .then((listed) => {
                      if (liveRef.current) {
                        scannerSeq.current += 1;
                        setScanners(listed.scanners);
                      }
                    })
                    .catch((reason: unknown) => notifyError(reason));
                })
                .catch((reason: unknown) => notifyError(reason))
                .finally(() => {
                  scannerPickRef.current = false;
                });
            }}
          >
            Register scanner
          </Button>
        ) : null}
        {viewId === "volumetric" && studyPath != null ? (
          <Button
            variant="outline"
            onClick={() => {
              if (bdlPickRef.current) {
                return;
              }
              bdlPickRef.current = true;
              void open({
                title: "Beam model (BDL) file",
                filters: [{ name: "Beam model", extensions: ["txt"] }],
              })
                .then((selected) => {
                  if (typeof selected !== "string") {
                    return;
                  }
                  return invoke<{ bdls: { label: string; file: string }[] }>(
                    "scan_kit_bdls",
                    { action: "add", file: selected },
                  )
                    .then((listed) => {
                      if (liveRef.current) {
                        bdlSeq.current += 1;
                        setBdls(listed.bdls);
                      }
                    })
                    .catch((reason: unknown) => notifyError(reason));
                })
                .catch((reason: unknown) => notifyError(reason))
                .finally(() => {
                  bdlPickRef.current = false;
                });
            }}
          >
            Register beam model
          </Button>
        ) : null}
        {viewId === "volumetric" && studyPath != null ? (
          <Button
            variant="outline"
            disabled={exportBusy}
            onClick={() => {
              if (exportHeld) {
                notify("An export is already running — wait for it to finish.", "export");
                return;
              }
              exportHeld = true;
              void save({
                defaultPath: "qa.pdf",
                filters: [{ name: "PDF report", extensions: ["pdf"] }],
              }).then((selected) => {
                if (typeof selected !== "string") {
                  exportHeld = false;
                  return;
                }
                runExport("write_report", selected);
              })
                .catch((reason: unknown) => {
                  exportHeld = false;
                  notifyError(reason);
                });
            }}
          >
            Export report
          </Button>
        ) : null}
        {viewId === "volumetric" && studyPath != null ? (
          <Button
            variant="outline"
            disabled={exportBusy}
            onClick={() => {
              if (exportHeld) {
                notify("An export is already running — wait for it to finish.", "export");
                return;
              }
              exportHeld = true;
              void save({
                defaultPath: "dose.dcm",
                filters: [{ name: "DICOM dose", extensions: ["dcm"] }],
              }).then((selected) => {
                if (typeof selected !== "string") {
                  exportHeld = false;
                  return;
                }
                runExport("write_dose", selected, {
                  description: "scan-kit MC",
                });
              })
                .catch((reason: unknown) => {
                  exportHeld = false;
                  notifyError(reason);
                });
            }}
          >
            Export dose
          </Button>
        ) : null}
        {study != null ? <pre className="text-muted-foreground text-xs whitespace-pre-wrap">{study}</pre> : null}
        </div>
        </>
      }
    />
  );
}
