import { useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import {
  Check,
  CircleCheck,
  Eye,
  EyeOff,
  FileQuestion,
  FolderOpen,
  Save,
  TriangleAlert,
} from "lucide-react";
import {
  DataEditor,
  GridCellKind,
  type GridCell,
  type GridColumn,
  type Item,
} from "@glideapps/glide-data-grid";
import { gridTheme, toneColors, useResizableColumns, type CellTone } from "@/grid-theme";
import "@glideapps/glide-data-grid/dist/index.css";

import { ButtonSegmentGroup } from "@/components/button-segment-group";
import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import { Toggle } from "@/components/ui/toggle";
import { FieldError, FieldLegend, FieldSet } from "@/components/ui/field";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { CatalogField, catalogNumericParams, catalogShown } from "@/CatalogField";
import {
  editCell,
  editField,
  FormTree,
  forwardWheel,
  type FormDoc,
} from "@/ConfigForm";
import { DiffView, type DiffSession } from "@/diff-view";
import { notify, notifyError, notifySaved } from "@/notify";
import { optionIcon } from "@/option-icons";
import { usePageLoad } from "@/page-load";
import { SessionList, type SessionListItem } from "@/session-list";
import { SidePane } from "@/SidePane";
import { Splitter } from "@/splitter";

type Choice = { value: string; label: string; tooltip?: string };
type Param = {
  key: string;
  label: string;
  kind: string;
  default?: unknown;
  minimum?: number;
  step?: number;
  suffix?: string;
  tooltip?: string;
  choices?: Choice[];
  visible_when?: Record<string, string[]>;
};
type Workflow = {
  id: string;
  name: string;
  description: string;
  sessions?: boolean;
  diff?: boolean;
  params: Param[];
};
type Catalog = {
  workflows: Workflow[];
  config_dir: string | null;
  hide_unused: boolean;
};
type Integrity = { status: string; label: string };
type Opened = { path: string | null; files: string[]; hide_unused: boolean };
type Loaded = { path: string; xml: string; form: FormDoc; integrity: Integrity };
type PreviewCell = { text: string; tone?: CellTone };
type TuneResult = {
  xml: string;
  form: FormDoc;
  summary: string;
  warnings: string[];
  columns: string[];
  rows: PreviewCell[][];
  changed: boolean;
  mu_totals?: number[];
  base?: string;
  edited?: string;
  sessions?: DiffSession[];
};
type HeldPreview = { stamp: string; result: TuneResult };

const PREVIEW_MS = 200;
const PREVIEW_MIN = 96;
const PREVIEW_RATIO = 0.3;
const EDITOR_MIN = 200;

const TONE_LABEL: Record<CellTone, string> = {
  good: "improvement",
  warn: "review",
  bad: "downgrade",
  change: "will change",
};
const TONE_ORDER: readonly CellTone[] = ["good", "warn", "bad", "change"];

function applyPrompt(workflow: Workflow, params: Record<string, unknown>, ids: string[]): string {
  const source =
    ids.length === 1 ? `session ${ids[0]}` : ids.length > 1 ? `${ids.length} sessions` : "the selected sessions";
  const tail = "The configuration stays unsaved until you save.";
  if (workflow.id === "sigma_tuning") {
    const tolerance = params.sigma_tolerance_percent ?? 20;
    const headroom = params.sigma_lower_headroom_percent ?? 1;
    return `Rewrite beam sigma K0 values in devices.xml using data from ${source}?\n\nEach band is tuned to the ±${tolerance}% tolerance window with ${headroom}% lower headroom above the smallest observed sigma.\n\n${tail}`;
  }
  if (workflow.id === "position_offset_tuning") {
    const dataSource = params.data_source ?? "spot";
    return `Rewrite zero offset at iso values in devices.xml using ${dataSource} data from ${source}?\n\n${tail}`;
  }
  if (workflow.id === "config_diff") {
    return "The configuration diff is read-only.";
  }
  if (workflow.id === "ic_distance_tuning") {
    return `Rewrite source to device distance and zero offset in devices.xml using spot data from ${source}?\n\nThis assumes delivery at isocenter is correct and the chambers are mis-scaled. Review the proposed distance, then re-run Sigma Tuning.\n\n${tail}`;
  }
  const primary = String(params.primary_ic ?? "ic1").toUpperCase();
  if (params.primary_mode === "unchanged" || params.primary_mode == null) {
    return `Rewrite secondary IC K_MU values in devices.xml so they agree with ${primary} using data from ${source}?\n\nPrimary ${primary} K_MU is left unchanged.\n\n${tail}`;
  }
  return `Rewrite K_MU values in devices.xml using data from ${source}?\n\nThis changes the primary (${primary}) K_MU, which changes future delivered charge for the same CHARGE_REQ.\n\n${tail}`;
}

function defaultsOf(workflow: Workflow): Record<string, unknown> {
  const values: Record<string, unknown> = {};
  for (const param of workflow.params) {
    values[param.key] = param.default;
  }
  return values;
}

export { fieldBoxClass, sourceColumn } from "@/ConfigForm";

export function ConfigTuning({
  folder,
  sessions,
  selectedIds,
  active,
}: {
  folder: string;
  sessions: readonly SessionListItem[];
  active: boolean;
  selectedIds: string[];
}) {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [workflowId, setWorkflowId] = useState("");
  const [params, setParams] = useState<Record<string, unknown>>({});
  const [configDir, setConfigDir] = useState("");
  const [files, setFiles] = useState<string[]>([]);
  const [file, setFile] = useState("");
  const [xml, setXml] = useState("");
  const [form, setForm] = useState<FormDoc | null>(null);
  const [integrity, setIntegrity] = useState<Integrity | null>(null);
  const [hideUnused, setHideUnusedState] = useState(false);
  const hideUnusedRef = useRef(false);
  const setHideUnused = (next: boolean | ((prev: boolean) => boolean)) => {
    const value = typeof next === "function" ? next(hideUnusedRef.current) : next;
    hideUnusedRef.current = value;
    setHideUnusedState(value);
  };
  const [dirty, setDirty] = useState(false);
  const [preview, setPreview] = useState<HeldPreview | null>(null);
  const [previewing, setPreviewing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [waiting, setWaiting] = useState(true);
  const [opening, setOpening] = useState(false);
  usePageLoad(waiting || busy || previewing || opening);
  const openSeq = useRef(0);
  // The (folder, anchor) pair of the last completed open — activation re-fires
  // must not reload an unchanged context (the reload would prompt to discard
  // unsaved edits when nothing actually changed).
  const lastOpenKey = useRef<string | null>(null);
  const previewGen = useRef(0);
  // Superseded previews are uninterruptible spawn_blocking work — starting
  // one per debounce piles them up. At most one runs; a newer request sets
  // the dirty flag and re-enters through the effect when the current
  // backend job settles.
  const previewInFlight = useRef(false);
  const previewDirty = useRef(false);
  const [previewRedo, setPreviewRedo] = useState(0);
  const autoMu = useRef<number | null>(null);
  const dirtyRef = useRef(false);
  const editSeq = useRef(0);
  const hideSeq = useRef(0);
  // Two rapid clicks must write in click order — spawn_blocking completion
  // order is not guaranteed and last-write-wins would leave the persisted
  // flag disagreeing with the checkbox.
  const hideChain = useRef<Promise<unknown>>(Promise.resolve());
  // The last value the backend accepted. A superseded click still wrote —
  // when the newest invoke fails, the UI must fall back to this, not the
  // stale pre-click state.
  const appliedHide = useRef(false);
  const busyRef = useRef(false);
  const leftPane = useRef<HTMLDivElement>(null);
  const previewDrag = useRef(PREVIEW_RATIO);
  const [previewFrac, setPreviewFrac] = useState(PREVIEW_RATIO);
  const [excluded, setExcluded] = useState<string[]>([]);
  // Exclusions key on stable identity: display ids reshuffle when duplicate
  // sessions are discovered, and a key change must not silently re-include
  // a session the user excluded.
  // The composite matters: folder_id is unique only within one library, so
  // two libraries holding a same-named session must not collapse into one
  // exclusion key.
  const stableKeys = useMemo(
    () =>
      new Map(
        sessions.map((item) => [
          item.id,
          item.folderId == null ? item.id : `${item.library ?? ""}\u0000${item.folderId}`,
        ]),
      ),
    [sessions],
  );
  const tones = useMemo(() => toneColors(), []);
  useEffect(() => {
    dirtyRef.current = dirty;
    // `opening` counts too — an in-flight loadFile clobbers the form when it
    // resolves, so edits made during the load would be silently discarded.
    busyRef.current = busy || opening;
  });
  const workflow = catalog?.workflows.find((item) => item.id === workflowId) ?? catalog?.workflows[0];
  const picksSessions = workflow?.sessions === true;
  const sessionIds = useMemo(
    // Exclusions only apply when the workflow picks sessions — a leftover
    // exclusion from a sessions workflow would otherwise drop ids here and
    // change which config opens via anchorId.
    () =>
      picksSessions
        ? selectedIds.filter((id) => !excluded.includes(stableKeys.get(id) ?? id))
        : selectedIds,
    [excluded, picksSessions, selectedIds, stableKeys],
  );
  // An exclusion of a no-longer-selected session must not linger — the view
  // is kept mounted, so a re-selected id would arrive still excluded.
  const [prevSelectedIds, setPrevSelectedIds] = useState(selectedIds);
  if (prevSelectedIds !== selectedIds) {
    setPrevSelectedIds(selectedIds);
    setExcluded((current) =>
      current.filter((key) => selectedIds.some((id) => (stableKeys.get(id) ?? id) === key)),
    );
  }
  // Only the anchor decides which config opens — the array identity
  // changes on every exclusion click and would re-fire the open.
  const anchorId = sessionIds[0] ?? "";
  const needsSessions = picksSessions && sessionIds.length === 0;
  // G2 configurations have no IC_3 ion chamber, so IC3 cannot be the primary.
  const hasIc3 = useMemo(() => /name\s*=\s*"IC_3/i.test(xml), [xml]);
  const viewParams = useMemo(
    () =>
      !hasIc3 && params.primary_ic === "ic3"
        ? { ...params, primary_ic: "ic1" }
        : params,
    [hasIc3, params],
  );
  const previewRequest = useMemo(() => {
    const isDiff = workflow?.diff === true;
    const ready =
      workflow != null &&
      folder.length > 0 &&
      (!picksSessions || sessionIds.length > 0) &&
      (isDiff ? configDir.length > 0 : xml.length > 0);
    if (!ready || workflow == null) {
      return null;
    }
    const formValue = dirty ? form : null;
    const numericKeys = workflow.params
      .filter((param) => param.kind === "float" || param.kind === "int")
      .map((param) => param.key);
    const params = catalogNumericParams(viewParams, numericKeys);
    return {
      stamp: JSON.stringify({
        workflow: workflow.id,
        params,
        sessions: sessionIds.join("|"),
        folder,
        xml,
        form: formValue,
        configDir,
        file,
      }),
      workflowId: workflow.id,
      diff: isDiff,
      xml,
      form: formValue,
      folder,
      sessionIds,
      params,
      configDir,
      file,
    };
  }, [configDir, dirty, file, folder, form, viewParams, picksSessions, sessionIds, workflow, xml]);
  const matched = preview != null && preview.stamp === previewRequest?.stamp ? preview.result : null;

  useEffect(() => {
    let cancel = false;
    void invoke<Catalog>("scan_kit_config_catalog")
      .then((loaded) => {
        if (cancel) {
          return;
        }
        setCatalog(loaded);
        const first = loaded.workflows[0];
        if (first != null) {
          setWorkflowId(first.id);
          setParams(defaultsOf(first));
        }
        setHideUnused(loaded.hide_unused);
        appliedHide.current = loaded.hide_unused;
        setWaiting(false);
      })
      .catch((caught: unknown) => {
        if (!cancel) {
          setWaiting(false);
          notifyError(caught);
        }
      });
    return () => {
      cancel = true;
    };
  }, []);

  useEffect(() => {
    // The tab is permanently mounted — reacting to library selection while
    // hidden meant context-less discard confirms, error toasts for sessions
    // without configs, and the remembered folder silently replaced. Only a
    // visible tab responds; activation itself re-runs the effect with the
    // then-current anchor.
    if (!active) {
      return;
    }
    const openKey = `${folder} ${anchorId}`;
    if (openKey === lastOpenKey.current) {
      return;
    }
    const seq = ++openSeq.current;
    let cancel = false;
    // Open the config for a session actually in the run — an excluded
    // first pick would edit a file the tune ignores.
    const sessionId = anchorId;
    void (async () => {
      if (dirtyRef.current && !window.confirm("Discard unsaved edits in this file?")) {
        // The seq bump already superseded any in-flight loadFile, whose
        // cancelled finally skips clearing — this effect owns the flag now.
        setOpening(false);
        return;
      }
      setOpening(true);
      try {
        // Half-specifying the pair is a backend error — with no anchor
        // session the remembered-config fallback is the honest open.
        const opened = await invoke<Opened>(
          "scan_kit_config_open",
          sessionId ? { dataDir: folder, sessionId } : {},
        );
        if (cancel || seq !== openSeq.current || opened.path == null) {
          return;
        }
        setConfigDir(opened.path);
        setFiles(opened.files);
        lastOpenKey.current = openKey;
        clearEditor();
        const preferred = opened.files.find((name) => name.endsWith("devices.xml")) ?? opened.files[0];
        if (preferred != null) {
          if (await loadFile(joinPath(opened.path, preferred), () => cancel || seq !== openSeq.current)) {
            setFile(preferred);
          }
        }
      } finally {
        if (!cancel && seq === openSeq.current) {
          setOpening(false);
        }
      }
    })().catch((caught: unknown) => {
      if (!cancel && seq === openSeq.current) {
        notifyError(caught);
      }
    });
    return () => {
      cancel = true;
    };
  }, [active, folder, anchorId]);

  useEffect(() => {
    // Same visibility rule as the open effect: a hidden tab must not spend
    // backend compute or raise context-less error toasts. Activation re-runs
    // the preview with the then-current inputs.
    if (!active) {
      return;
    }
    const mine = previewGen.current + 1;
    previewGen.current = mine;
    if (previewRequest == null) {
      const arm = window.setTimeout(() => {
        if (previewGen.current === mine) {
          setPreviewing(false);
        }
      }, 0);
      return () => window.clearTimeout(arm);
    }
    let cancel = false;
    const request = previewRequest;
    const timer = window.setTimeout(() => {
      if (cancel || previewGen.current !== mine) {
        return;
      }
      if (previewInFlight.current) {
        // The generation machinery cannot help here: the superseded backend
        // job runs to completion either way. Queue the re-entry instead of
        // piling another blocking job onto the pool.
        previewDirty.current = true;
        return;
      }
      previewInFlight.current = true;
      setError(null);
      setPreviewing(true);
      void invoke<TuneResult>(request.diff ? "scan_kit_config_diff" : "scan_kit_config_tune", {
        workflow: request.workflowId,
        configDir: request.configDir,
        file: request.file,
        xml: request.xml,
        form: request.form,
        dataDir: request.folder,
        sessionIds: request.sessionIds,
        params: request.params,
      })
        .then((result) => {
          if (!cancel) {
            setPreview({ stamp: request.stamp, result });
            setError(null);
            const totals = result.mu_totals;
            const index = ["ic1", "ic2", "ic3"].indexOf(String(request.params.primary_ic ?? "ic1"));
            const total = index >= 0 ? totals?.[index] : undefined;
            if (request.workflowId === "kmu_tuning" && total != null && Number.isFinite(total)) {
              setParams((current) => {
                const held = Number(current.known_mu);
                if ((!(held > 0) || held === autoMu.current) && held !== total) {
                  autoMu.current = total;
                  return { ...current, known_mu: total };
                }
                return current;
              });
            }
          }
        })
        .catch((caught: unknown) => {
          if (!cancel) {
            const message = caught instanceof Error ? caught.message : String(caught);
            setError(message);
            notifyError(caught, "config-tune-preview");
          }
        })
        .finally(() => {
          previewInFlight.current = false;
          if (previewDirty.current) {
            previewDirty.current = false;
            // Re-running the effect picks up the LATEST previewRequest, not
            // this generation's — exactly what coalescing means.
            setPreviewRedo((redo) => redo + 1);
          } else if (previewGen.current === mine) {
            setPreviewing(false);
          }
        });
    }, PREVIEW_MS);
    return () => {
      cancel = true;
      window.clearTimeout(timer);
    };
  }, [active, previewRequest, previewRedo]);

  function clearEditor() {
    setXml("");
    setForm(null);
    setIntegrity(null);
    setFile("");
    setDirty(false);
    setPreview(null);
  }

  async function loadFile(path: string, cancelled: () => boolean = () => false): Promise<boolean> {
    setOpening(true);
    try {
      const loaded = await invoke<Loaded>("scan_kit_config_form", { path });
      if (cancelled()) {
        return false;
      }
      setXml(loaded.xml);
      setForm(loaded.form);
      setIntegrity(loaded.integrity);
      setDirty(false);
      autoMu.current = null;
      setPreview(null);
      return true;
    } finally {
      if (!cancelled()) {
        setOpening(false);
      }
    }
  }

  const dialogRef = useRef(false);

  async function browse() {
    // busy arms only after the dialog closes — a second click would open a
    // racing dialog whose later resolution wins.
    if (dialogRef.current || savingRef.current) {
      return;
    }
    dialogRef.current = true;
    // busy arms with the dialog, not after it — while it is open the Save
    // button and the file select must not stack a second dialog or bump
    // openSeq out from under the browsed folder.
    setBusy(true);
    let selected: unknown;
    try {
      selected = await open({ directory: true, multiple: false, title: "Configuration folder" }).catch((reason: unknown) => {
        notifyError(reason);
        return null;
      });
    } finally {
      dialogRef.current = false;
    }
    if (typeof selected !== "string") {
      setBusy(false);
      return;
    }
    if (dirtyRef.current && !window.confirm("Discard unsaved edits in this file?")) {
      setBusy(false);
      return;
    }
    const seq = ++openSeq.current;
    // Superseding an in-flight auto-open transfers the opening flag here —
    // its finally defers to the seq owner, so clear it or it never falls.
    setOpening(false);
    setBusy(true);
    try {
      const opened = await invoke<Opened>("scan_kit_config_open", { path: selected });
      if (seq !== openSeq.current) {
        return;
      }
      setConfigDir(opened.path ?? "");
      setFiles(opened.files);
      clearEditor();
      const preferred = opened.files.find((name) => name.endsWith("devices.xml")) ?? opened.files[0] ?? "";
      if (preferred.length > 0 && opened.path != null) {
        if (await loadFile(joinPath(opened.path, preferred), () => seq !== openSeq.current)) {
          setFile(preferred);
        }
      } else {
        setXml("");
        setForm(null);
        setIntegrity(null);
        setDirty(false);
        setPreview(null);
      }
    } catch (caught) {
      notifyError(caught);
    } finally {
      setBusy(false);
    }
  }

  async function chooseFile(rel: string) {
    if (dirty && !window.confirm("Discard unsaved edits in this file?")) {
      return;
    }
    const seq = ++openSeq.current;
    try {
      if (await loadFile(joinPath(configDir, rel), () => seq !== openSeq.current)) {
        setFile(rel);
      }
    } catch (caught) {
      notifyError(caught);
    }
  }

  function changeField(id: string, value: string) {
    // A save is in flight — edits landing now would be overwritten by the
    // saved form and the dirty flag cleared, losing them silently.
    if (busyRef.current) {
      return;
    }
    editSeq.current += 1;
    setForm((current) => (current == null ? current : { ...current, nodes: editField(current.nodes, id, value) }));
    setDirty(true);
  }

  function changeCell(id: string, cell: Item, value: string) {
    if (busyRef.current) {
      return;
    }
    editSeq.current += 1;
    setForm((current) =>
      current == null
        ? current
        : { ...current, nodes: editCell(current.nodes, id, cell[1], cell[0], value) },
    );
    setDirty(true);
  }

  async function toggleHide(next: boolean) {
    const seq = ++hideSeq.current;
    // save() reads this ref for what the user last set — record the click
    // now, not when the invoke lands.
    hideUnusedRef.current = next;
    const run = hideChain.current.then(() =>
      invoke("scan_kit_config_hide", { hideUnused: next }),
    );
    hideChain.current = run.catch(() => undefined);
    try {
      await run;
      // Every landed write is the backend's truth — a newer click may still
      // fail, and then this is the value the UI must show.
      appliedHide.current = next;
      // A slower earlier call must not overwrite the newest click.
      if (seq === hideSeq.current) {
        setHideUnused(next);
        editSeq.current += 1;
      }
    } catch (caught) {
      // The Toggle snaps back to the last backend-accepted value — the ref
      // must too, or save() persists a flag the UI shows as off.
      if (seq === hideSeq.current) {
        setHideUnused(appliedHide.current);
      }
      notifyError(caught);
    }
  }

  function applyPreview() {
    // busyRef covers an in-flight loadFile — the applied edits would be
    // overwritten when it resolves, exactly like a dropped changeField.
    if (busyRef.current) {
      return;
    }
    if (workflow == null || matched == null || !matched.changed) {
      return;
    }
    if (!window.confirm(applyPrompt(workflow, viewParams, sessionIds))) {
      return;
    }
    setXml(matched.xml);
    setForm(matched.form);
    setDirty(true);
    // This is an edit save() must notice - without the bump an Apply during
    // the folder dialog is overwritten by the stale pre-Apply snapshot.
    editSeq.current += 1;
    notify(matched.summary);
  }

  const savingRef = useRef(false);

  async function save() {
    // busy only arms after the folder dialog — a second click during it
    // would open another dialog and its save would orphan the first's
    // post-state (configDir/dirty) via the seq bump.
    if (savingRef.current || dialogRef.current || configDir.length === 0 || file.length === 0) {
      return;
    }
    savingRef.current = true;
    // Arm the visual busy with the ref, not after the dialog: the file
    // select and Browse already key on it, and a save IS in progress.
    setBusy(true);
    const edits = editSeq.current;
    const opensAtDialog = openSeq.current;
    const selected = await open({
      directory: true,
      multiple: false,
      title: "Save configuration folder",
      defaultPath: configDir,
    }).catch((reason: unknown) => {
      notifyError(reason);
      return null;
    });
    if (typeof selected !== "string") {
      savingRef.current = false;
      setBusy(false);
      return;
    }
    // The captured configDir/file/xml/form are the write input — a browse or
    // file change landing while the dialog was open means this save would
    // write the OLD context and the post-write seq check would then suppress
    // every notification, leaving a destructive tree copy silent. Abort
    // before writing, loudly — never after.
    if (openSeq.current !== opensAtDialog || editSeq.current !== edits) {
      notify("The file changed while the save dialog was open — review and save again.");
      savingRef.current = false;
      setBusy(false);
      return;
    }
    // A loadFile already in flight would resolve under the new configDir and
    // restore the previous folder's XML — it must not outlive this save. A
    // later browse bumps the seq again, so this save's late setters must also
    // defer to it or configDir/file/xml can land from mismatched folders.
    const seq = ++openSeq.current;
    setOpening(false);
    setBusy(true);
    try {
      // An edit landing while the native folder dialog was open is not in
      // the captured form — saving would write stale xml and clear its
      // dirty flag.
      if (editSeq.current !== edits) {
        notify("The file changed while the save dialog was open — review and save again.");
        return;
      }
      let nextXml = xml;
      let nextForm = form;
      if (dirty && form != null) {
        const applied = await invoke<{ xml: string; form: FormDoc }>("scan_kit_config_apply", {
          xml,
          form,
        });
        nextXml = applied.xml;
        nextForm = applied.form;
      }
      // hide_unused has its own writer — scan_kit_config_hide lands the
      // toggle directly. Sending the snapshot captured when save started
      // would overwrite a newer toggle that landed during the copy.
      await invoke("scan_kit_config_save", {
        source: configDir,
        dest: selected,
        files: [{ rel: file, xml: nextXml }],
      });
      // Same guard after the awaits — an edit landing during apply/save must
      // not have its dirty flag cleared by the older snapshot. The copy has
      // already committed at this point, so say so: silence would read as
      // either success or nothing happening, and both are wrong.
      if (seq !== openSeq.current || editSeq.current !== edits) {
        notify(
          "Configuration copied, but a change made during the save is not in it — review the saved folder and save again.",
        );
        return;
      }
      setConfigDir(selected);
      setXml(nextXml);
      setForm(nextForm);
      setDirty(false);
      const opened = await invoke<Opened>("scan_kit_config_open", { path: selected });
      if (seq !== openSeq.current) {
        return;
      }
      setFiles(opened.files);
      if (nextForm != null) {
        const loaded = await invoke<Loaded>("scan_kit_config_form", {
          path: joinPath(selected, file),
        });
        if (seq !== openSeq.current) {
          return;
        }
        setIntegrity(loaded.integrity);
      }
      notifySaved(selected, {
        title: "Configuration saved",
        description: "Refreshed .md5 sidecars.",
        folder: true,
      });
    } catch (caught) {
      notifyError(caught);
    } finally {
      savingRef.current = false;
      setBusy(false);
    }
  }

  const isDiff = workflow?.diff === true;
  const previewStatus =
    folder.length === 0
      ? "No session data folder."
      : needsSessions
        ? "Select a session to preview proposed values."
        : isDiff && configDir.length === 0
          ? "Open a configuration folder to diff."
          : !isDiff && xml.length === 0
            ? "Open devices.xml to preview proposed values."
            : matched != null
              ? matched.summary
              : isDiff
                ? "Diffing configurations."
                : "Previewing proposed values.";
  const shownError = previewRequest != null ? error : null;

  const fileItems = files.map((name) => ({ value: name, label: name }));
  return (
    <SidePane
      main={
        <div ref={leftPane} className="flex min-h-0 min-w-0 flex-1 flex-col">
          <div className="flex shrink-0 items-center gap-2 border-b px-3 py-2">
            <span
              className={`min-w-0 flex-1 truncate text-sm ${configDir.length > 0 ? "" : "text-muted-foreground"}`}
              title={configDir.length > 0 ? configDir : "No configuration folder open"}
            >
              {configDir.length > 0 ? configDir : "No configuration folder open"}
            </span>
            <Select
              items={fileItems}
              value={file}
              onValueChange={(value) => {
                if (value != null) {
                  void chooseFile(value);
                }
              }}
            >
              <SelectTrigger
                size="sm"
                className="w-56 shrink-0"
                aria-label="XML file"
                disabled={busy || opening}
              >
                <SelectValue placeholder="XML file" />
              </SelectTrigger>
              <SelectContent>
                <SelectGroup>
                  {files.map((name) => (
                    <SelectItem key={name} value={name}>
                      {name}
                    </SelectItem>
                  ))}
                </SelectGroup>
              </SelectContent>
            </Select>
            <div className="flex items-center gap-2">
              {integrity == null ? null : <IntegrityMark status={integrity.status} label={integrity.label} />}
              <Separator orientation="vertical" />
              <Toggle
                variant="outline"
                size="sm"
                pressed={hideUnused}
                disabled={busy}
                aria-label="Hide unused map2map XML"
                title="Hide unused map2map XML"
                onPressedChange={(next) => void toggleHide(next)}
              >
                {hideUnused ? <EyeOff /> : <Eye />}
                Hide Unused
              </Toggle>
              <Button
                type="button"
                variant="outline"
                size="sm"
                title={configDir.length > 0 ? configDir : "Open configuration folder"}
                disabled={busy}
                onClick={() => void browse()}
              >
                <FolderOpen />
                Browse
              </Button>
              <Button
                type="button"
                variant={dirty ? "default" : "outline"}
                size="sm"
                aria-label="Save folder"
                title="Save folder"
                disabled={busy || file.length === 0}
                onClick={() => void save()}
              >
                <Save />
                Save
              </Button>
            </div>
          </div>
          <div
            data-form-scroll
            className="flex min-h-0 min-w-0 flex-1 flex-col gap-4 overflow-x-hidden overflow-y-auto p-3"
            style={{ overflowAnchor: "none" }}
          >
            {form != null ? (
              <FormTree
                nodes={form.nodes}
                hideUnused={hideUnused}
                disabled={busy || opening}
                onField={changeField}
                onCell={changeCell}
              />
            ) : (
              <p className="text-muted-foreground text-sm">Open a configuration folder to edit devices.xml.</p>
            )}
          </div>
          <Splitter
            orientation="horizontal"
            label="Resize preview"
            now={previewFrac * 100}
            min={10}
            onStart={() => {
              previewDrag.current = previewFrac;
            }}
            onMove={(delta) => {
              const parent = leftPane.current?.getBoundingClientRect().height ?? window.innerHeight;
              setPreviewFrac(clampPreviewFrac(parent, previewDrag.current - delta / parent));
            }}
          />
          <div style={{ flexBasis: `${previewFrac * 100}%` }} className="flex min-h-0 shrink-0 grow-0 flex-col">
            <div className="flex shrink-0 items-center gap-2 border-b px-3 py-2">
              <p
                className={
                  shownError != null
                    ? "text-destructive min-w-0 flex-1 truncate text-sm"
                    : matched != null
                      ? "min-w-0 flex-1 truncate text-sm"
                      : "text-muted-foreground min-w-0 flex-1 truncate text-sm"
                }
                title={shownError ?? matched?.summary ?? previewStatus}
              >
                {shownError ?? matched?.summary ?? previewStatus}
              </p>
              {isDiff ? null : (
                <Button
                  type="button"
                  size="sm"
                  className="shrink-0"
                  onClick={applyPreview}
                  disabled={busy || opening || previewing || matched == null || !matched.changed}
                  title="Apply the preview to devices.xml. The file stays unsaved until you save."
                >
                  <Check />
                  Apply
                </Button>
              )}
            </div>
            {!isDiff && matched != null && matched.columns.length > 0 ? (
              <div className="text-muted-foreground flex shrink-0 items-center gap-3 border-b px-3 py-1 text-xs">
                {TONE_ORDER.map((tone) => (
                  <span key={tone} className="flex items-center gap-1">
                    <span
                      className="border-foreground/25 size-2.5 rounded-sm border"
                      style={{ backgroundColor: tones[tone].fg }}
                    />
                    {TONE_LABEL[tone]}
                  </span>
                ))}
              </div>
            ) : null}
            {matched != null && matched.warnings.length > 0 ? (
              <FieldError className="shrink-0 px-3 pt-1">{matched.warnings.join(" ")}</FieldError>
            ) : null}
            {isDiff && matched != null && matched.sessions != null ? (
              <DiffView
                result={{ base: matched.base ?? "", sessions: matched.sessions }}
              />
            ) : null}
            {!isDiff && matched != null && matched.columns.length > 0 ? (
              <div data-form-scroll className="min-h-0 flex-1 overflow-y-auto p-3">
                <PreviewGrid columns={matched.columns} rows={matched.rows} />
              </div>
            ) : null}
          </div>
        </div>
      }
      side={
        <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-3">
          <FieldSet className="min-w-0 gap-2 rounded-lg border border-border p-3">
            <FieldLegend variant="label">Workflow</FieldLegend>
            <ButtonSegmentGroup
              orientation="vertical"
              label="Workflow"
              emitId
              options={(catalog?.workflows ?? []).map((item) => ({
                id: item.id,
                label: item.name,
                detail: item.description,
              }))}
              value={workflow?.id ?? ""}
              onChange={(picked) => {
                const next = catalog?.workflows.find((item) => item.id === picked);
                if (next == null) {
                  return;
                }
                setWorkflowId(next.id);
                setParams(defaultsOf(next));
                autoMu.current = null;
                setPreview(null);
              }}
            />
            {workflow != null ? <p className="text-muted-foreground text-sm">{workflow.description}</p> : null}
            {(workflow?.params ?? [])
              .filter((param) => catalogShown(param, viewParams))
              .map((param) => {
                const shown =
                  param.key === "primary_ic" && !hasIc3
                    ? { ...param, choices: param.choices?.filter((choice) => choice.value !== "ic3") }
                    : param;
                return (
                  <CatalogField
                    key={param.key}
                    param={shown}
                    value={viewParams[param.key]}
                    beside
                    icon={(label) => {
                      const Icon = optionIcon(label);
                      return Icon == null ? null : <Icon />;
                    }}
                    onChange={(value) => setParams((current) => ({ ...current, [param.key]: value }))}
                  />
                );
              })}
          </FieldSet>
          {picksSessions ? (
            <SessionList
              sessions={sessions}
              isChecked={(id) => !excluded.includes(stableKeys.get(id) ?? id)}
              onCheckedChange={(id, checked) =>
                setExcluded((current) => {
                  const key = stableKeys.get(id) ?? id;
                  return checked ? current.filter((item) => item !== key) : [...current, key];
                })
              }
            />
          ) : null}
        </div>
      }
    />
  );
}

function IntegrityMark({ status, label }: { status: string; label: string }) {
  const Icon = status === "OK" ? CircleCheck : status === "HASH_ERR" ? TriangleAlert : FileQuestion;
  return (
    <span className="text-muted-foreground inline-flex" title={label} aria-label={label}>
      <Icon className="size-4" />
    </span>
  );
}

function PreviewGrid({ columns, rows }: { columns: string[]; rows: PreviewCell[][] }) {
  const host = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const theme = useMemo(() => gridTheme(), []);
  const tones = useMemo(() => toneColors(), []);
  const baseColumns = useMemo<GridColumn[]>(
    () => columns.map((title, index) => ({ title, id: `${title}#${index}`, width: 150 })),
    [columns],
  );
  const { columns: gridColumns, onColumnResize } = useResizableColumns(baseColumns);
  useEffect(() => {
    const node = host.current;
    if (node == null) {
      return;
    }
    const measure = () => setSize({ width: node.clientWidth, height: node.clientHeight });
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    node.addEventListener("wheel", forwardWheel, { passive: false });
    return () => {
      observer.disconnect();
      node.removeEventListener("wheel", forwardWheel);
    };
  }, []);
  function getCell([column, row]: Item): GridCell {
    const cell = rows[row]?.[column];
    const text = cell?.text ?? "";
    const tone = cell?.tone != null ? tones[cell.tone] : undefined;
    return {
      kind: GridCellKind.Text,
      data: text,
      displayData: text,
      allowOverlay: false,
      readonly: true,
      themeOverride:
        tone == null
          ? undefined
          : { bgCell: tone.bg, textDark: tone.fg, accentLight: tone.bg },
    };
  }
  const height = size.height;
  return (
    <div
      ref={host}
      className="h-full w-full min-w-0 overflow-hidden"
      style={{ overflowAnchor: "none" }}
    >
      {size.width > 0 && height > 0 ? (
        <DataEditor
          width={size.width}
          height={height}
          columns={gridColumns}
          rows={rows.length}
          getCellContent={getCell}
          theme={theme}
          rowMarkers="number"
          scrollToActiveCell={false}
          onColumnResize={onColumnResize}
        />
      ) : null}
    </div>
  );
}

function clampPreviewFrac(parentHeight: number, next: number): number {
  if (!(parentHeight > 0)) {
    return next;
  }
  const min = PREVIEW_MIN / parentHeight;
  const max = Math.max(min, 1 - EDITOR_MIN / parentHeight);
  return Math.min(max, Math.max(min, next));
}

function joinPath(dir: string, name: string): string {
  const sep = dir.includes("\\") ? "\\" : "/";
  return dir.endsWith(sep) ? `${dir}${name}` : `${dir}${sep}${name}`;
}
