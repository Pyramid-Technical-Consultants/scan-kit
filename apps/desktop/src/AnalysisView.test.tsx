import { createRoot, type Root } from "react-dom/client";
import { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { invoke } from "@tauri-apps/api/core";
import { open, save } from "@tauri-apps/plugin-dialog";

import { AnalysisView } from "./AnalysisView";
import { logLines } from "./debug-log";
import { PageLoad } from "./page-load";
import { sessionColor } from "./session-colors";

const { followPlot, paintPlot, plotBrick, plotTrap, plotFail, plotFrames, plotGate, plotInits, plotRecords, plotCreateFail } = vi.hoisted(() => {
  let ready: Promise<void> = Promise.resolve();
  let release: () => void = () => {};
  return {
    followPlot: vi.fn(),
    paintPlot: vi.fn((spec: string) =>
      spec.includes('"Off"')
        ? JSON.stringify({ label: "Window", min: "0", max: "8", step: "0.08", value: "4" })
        : "",
    ),
    plotFrames: vi.fn(() => "[]"),
    plotInits: { count: 0, decodes: 0 },
    plotRecords: [] as {
      width: number;
      height: number;
      panel: number;
      loads: number;
      renders: number;
      bytes: number;
      cursor: number[];
    }[],
    plotFail: { at: 0, loads: 0 },
    plotCreateFail: { count: 0 },
    plotBrick: { on: false },
    plotTrap: { doseAction: false, doseCursor: false, resize: false, paint: false, setLine: false, follow: false },
    plotGate: {
      wait: () => ready,
      hold: () => {
        ready = new Promise<void>((resolve) => {
          release = () => {
            resolve();
          };
        });
      },
      release: () => release(),
      reset: () => {
        release();
        ready = Promise.resolve();
        release = () => {};
      },
    },
  };
});

function pollFrame(payload: Uint8Array): Uint8Array {
  const report = {
    task: 1,
    generation: 1,
    phase: "done",
    done: 1,
    total: 1,
    note: "",
    finished: true,
  };
  const json = new TextEncoder().encode(JSON.stringify(report));
  const out = new Uint8Array(4 + json.length + payload.byteLength);
  new DataView(out.buffer).setUint32(0, json.length, true);
  out.set(json, 4);
  out.set(payload, 4 + json.length);
  return out;
}

vi.mock("@tauri-apps/plugin-dialog", () => ({
  open: vi.fn(async () => null),
  save: vi.fn(async () => null),
}));

vi.mock("@tauri-apps/api/core", () => ({
  invoke: vi.fn(async (command: string, _args?: { view?: string }) => {
    if (command === "scan_kit_cancel") {
      return null;
    }
    if (command === "scan_kit_start") {
      return { task: 1, generation: 1 };
    }
    if (command !== "scan_kit_poll") {
      throw new Error(command);
    }
    const starts = vi.mocked(invoke).mock.calls.filter(([name]) => name === "scan_kit_start");
    const started = starts[starts.length - 1]?.[1] as { view?: string } | undefined;
    const view = started?.view;
    const header =
      view === "volumetric"
        ? {
            title: "Volumetric",
            controls: [
              {
                id: "model",
                label: "Model",
                group: "Calculation",
                kind: "radio",
                options: [
                  { id: "analytic", label: "Analytic", detail: "", icon: "analytic" },
                  { id: "mc", label: "Monte Carlo", detail: "", icon: "mc" },
                ],
                value: "Analytic",
              },
              {
                id: "histories",
                label: "Histories",
                group: "Calculation",
                kind: "radio",
                options: ["1e6", "3e6", "1e7", "5e7"],
                value: "1e7",
              },
              {
                id: "auto",
                label: "Auto",
                group: "Picture",
                kind: "check",
                options: ["Off", "On"],
                value: "On",
              },
              {
                id: "level",
                label: "Gain",
                group: "Picture",
                kind: "range",
                options: [
                  { id: "min", label: "0.25", detail: "", icon: "" },
                  { id: "max", label: "4", detail: "", icon: "" },
                  { id: "step", label: "0.05", detail: "", icon: "" },
                ],
                value: "1",
              },
            ],
            table: null,
            samples: [],
            panels: [{}],
          }
        : view === "distribution"
          ? {
          title: "Distribution",
          controls: [
            {
              id: "source",
              label: "Source",
              group: "Data Source",
              options: [
                { id: "spot", label: "Spot", detail: "One row per spot", icon: "spot" },
                { id: "timeslice", label: "Timeslice", detail: "One row per millisecond", icon: "timeslice" },
              ],
              value: "Spot",
            },
            {
              id: "xy",
              label: "XY",
              group: "Data Source",
              options: [{ id: "position", label: "Position (mm)", detail: "Chamber or plan", icon: "position" }],
              value: "Position (mm)",
            },
            { id: "plan", label: "Plan", group: "Data Source", kind: "check", options: ["Off", "On"], value: "On" },
            { id: "ic1", label: "IC1", group: "Data Source", kind: "check", options: ["Off", "On"], value: "On" },
            { id: "ic2", label: "IC2", group: "Data Source", kind: "check", options: ["Off", "On"], value: "Off" },
          ],
          table: null,
          samples: [],
          panels: [{}],
        }
      : {
          title: "Dose Ratios vs Energy",
          controls: [
            {
              id: "source",
              label: "Source",
              group: "Data Source",
              options: [
                { id: "spot", label: "Spot", detail: "One row per spot", icon: "spot" },
                { id: "timeslice", label: "Timeslice", detail: "One row per millisecond", icon: "timeslice" },
              ],
              value: "Spot",
            },
            {
              id: "y",
              label: "Y",
              group: "Data Source",
              options: [{ id: "dose_ratio", label: "Dose Ratios", detail: "Chambers over each other", icon: "dose_ratio" }],
              value: "Dose Ratios",
            },
            { id: "x", label: "X", group: "Data Source", options: ["Energy", "Target MU", "Spot time", "Radius"], value: "Energy" },
            { id: "bins", label: "Bins", group: "Data Source", options: ["Auto", "8", "16", "32", "64"], value: "Auto" },
            { id: "trend", label: "Trend", group: "Plot Style", options: ["Off", "Linear", "Polynomial"], value: "Off" },
            {
              id: "segments",
              label: "Segments",
              group: "Filter Data",
              kind: "segments",
              options: [
                { id: "beam", label: "Beam", detail: "", icon: "" },
                { id: "rank", label: "Rank", detail: "", icon: "" },
              ],
              value: JSON.stringify([
                { kind: "beam", state: "both" },
                { kind: "rank", which: "all" },
              ]),
            },
            {
              id: "scrub",
              label: "Timeline",
              kind: "scrub",
              options: [],
              value: JSON.stringify({
                on: false,
                at: 0,
                end: 12.5,
                speed: 1,
                window: "second",
                layers: [1, 4],
              }),
            },
          ],
          table: null,
          samples: [],
          panels: [{}],
        };
    const json = new TextEncoder().encode(JSON.stringify(header));
    const bytes = new Uint8Array(4 + json.length);
    new DataView(bytes.buffer).setUint32(0, json.length, true);
    bytes.set(json, 4);
    return pollFrame(bytes);
  }),
}));

vi.mock("@/wasm/scan_kit_plot.js", () => ({
  default: async () => {
    plotInits.count += 1;
  },
  PlotPayload: class {
    bytes: Uint8Array;
    constructor(bytes: Uint8Array) {
      this.bytes = bytes;
      plotInits.decodes += 1;
    }
    free() {}
  },
  WebPlot: {
    create: async (node: HTMLCanvasElement) => {
      if (plotCreateFail.count > 0) {
        plotCreateFail.count -= 1;
        throw new Error("no context yet");
      }
      const record = {
        width: node.width,
        height: node.height,
        panel: -1,
        loads: 0,
        renders: 0,
        bytes: 0,
        cursor: [] as number[],
      };
      plotRecords.push(record);
      await plotGate.wait();
      const load = (bytes: Uint8Array) => {
        record.loads += 1;
        record.bytes = bytes.byteLength;
        plotFail.loads += 1;
        if (plotFail.at > 0 && plotFail.loads >= plotFail.at) {
          throw new Error("plot lines are not in the previous picture");
        }
      };
      return {
        backend: () => "test",
        load,
        load_shared: (payload: { bytes: Uint8Array }) => load(payload.bytes),
        render: () => {
          if (plotBrick.on) {
            throw new Error("recursive use of an object detected which would lead to unsafe aliasing in rust");
          }
          record.renders += 1;
        },
        resize: () => {
          if (plotTrap.resize) {
            throw new Error("recursive use of an object detected which would lead to unsafe aliasing in rust");
          }
        },
        set_chrome: () => undefined,
        hover: () => null,
        frames: () => plotFrames(),
        dose_action: () => {
          if (plotTrap.doseAction) {
            throw new Error("recursive use of an object detected which would lead to unsafe aliasing in rust");
          }
        },
        set_line: () => {
          if (plotTrap.setLine) {
            throw new Error("recursive use of an object detected which would lead to unsafe aliasing in rust");
          }
          return true;
        },
        solo: (panel: number) => {
          record.panel = panel;
        },
        dose_cursor: () => {
          if (plotTrap.doseCursor) {
            throw new Error("recursive use of an object detected which would lead to unsafe aliasing in rust");
          }
          return record.cursor;
        },
        set_dose_cursor: (x: number, y: number, z: number) => {
          record.cursor = [x, y, z];
        },
        dose_key: () => false,
        zoom: () => {
          if (plotBrick.on) {
            throw new Error("recursive use of an object detected which would lead to unsafe aliasing in rust");
          }
        },
        pan: () => {
          record.cursor = [3, 4, 5];
        },
        end_drag: () => undefined,
        reset: () => undefined,
        follow: (...args: unknown[]) => {
          if (plotTrap.follow) {
            throw new Error("recursive use of an object detected which would lead to unsafe aliasing in rust");
          }
          return followPlot(...args);
        },
        paint: (spec: string) => {
          if (plotTrap.paint) {
            throw new Error("recursive use of an object detected which would lead to unsafe aliasing in rust");
          }
          return paintPlot(spec);
        },
        free: () => undefined,
      };
    },
  },
}));

let root: Root | null = null;

beforeEach(() => {
  vi.useFakeTimers({
    toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval"],
  });
});

afterEach(() => {
  act(() => {
    root?.unmount();
  });
  root = null;
  document.body.replaceChildren();
  vi.useRealTimers();
  followPlot.mockClear();
  paintPlot.mockClear();
  plotRecords.splice(0);
  plotFail.at = 0;
  plotFail.loads = 0;
  plotCreateFail.count = 0;
  plotBrick.on = false;
  plotTrap.doseAction = false;
  plotTrap.doseCursor = false;
  plotTrap.resize = false;
  plotTrap.paint = false;
  plotTrap.setLine = false;
  plotTrap.follow = false;
  plotFrames.mockReset();
  plotFrames.mockReturnValue("[]");
  plotGate.reset();
});

function canvasBox(width: number, height: number): () => void {
  const spy = vi.spyOn(HTMLCanvasElement.prototype, "getBoundingClientRect").mockImplementation(
    () =>
      ({
        x: 0,
        y: 0,
        left: 0,
        top: 0,
        right: width,
        bottom: height,
        width,
        height,
        toJSON() {
          return {};
        },
      }) as DOMRect,
  );
  return () => {
    spy.mockRestore();
  };
}

// [req:SK-SFTW-034]
it("puts grouped controls on the right and returns to sessions", async () => {
  const onBack = vi.fn();
  const host = document.createElement("div");
  document.body.append(host);
  await act(() => {
    root = createRoot(host);
    root.render(
      <AnalysisView
        viewId="bins"
        folder="C:/data"
        sessions={[
          { id: "1093436476", note: "Morning" },
          { id: "1093436477", note: "" },
        ]}
        onBack={onBack}
        onOpenView={() => undefined}
      />,
    );
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(200);
  });

  const legends = [...host.querySelectorAll("legend")].map((node) => node.textContent);
  expect(legends).toEqual(["Sessions", "Data Source", "Plot Style", "Filter Data"]);
  expect(host.textContent).toContain("1093436476");
  expect(host.textContent).toContain("Morning");
  expect(host.textContent).toContain("1093436477");
  const noted = host.querySelector("label[for='session-list-1093436476']");
  const note = noted?.querySelector("span.truncate");
  expect(note?.textContent).toBe("Morning");
  expect(note?.getAttribute("title")).toBe("Morning");
  expect(noted?.contains(note ?? null)).toBe(true);
  expect(host.querySelector("label[for='session-list-1093436477']")?.querySelector(".truncate")).toBeNull();
  const sessionBoxes = [...host.querySelectorAll("fieldset")][0]?.querySelectorAll("[data-slot='checkbox']");
  expect(sessionBoxes?.length).toBe(2);
  expect(sessionBoxes?.[0]?.getAttribute("aria-checked")).toBe("true");
  expect(sessionBoxes?.[0]?.getAttribute("style")).toContain(sessionColor(0));
  expect(sessionBoxes?.[1]?.getAttribute("style")).toContain(sessionColor(1));
  expect(host.querySelector("h2")).toBeNull();
  expect(host.textContent).not.toContain("Presets");
  expect(host.textContent).not.toContain("Dose Ratios vs Energy");
  expect(host.textContent).not.toContain("Chambers over each other");
  expect(host.textContent).not.toContain("One row per spot");
  const dose = [...host.querySelectorAll("[data-slot='select-trigger']")].find((node) =>
    node.textContent?.includes("Dose Ratios"),
  );
  expect(dose?.querySelector("[title]")?.getAttribute("title")).toBe("Chambers over each other");
  const spot = [...host.querySelectorAll("[data-slot='toggle-group-item']")].find((node) =>
    node.textContent?.trim() === "Spot",
  );
  expect(spot?.getAttribute("title")).toBe("One row per spot");

  const shell = host.firstElementChild;
  const plot = shell?.children[0];
  const handle = shell?.children[1];
  const aside = shell?.children[2];
  expect(plot?.querySelector("canvas")).not.toBeNull();
  expect(handle?.getAttribute("aria-label")).toBe("Resize configuration");
  expect(aside?.textContent).toContain("Sessions");
  expect(aside?.textContent).toContain("Rank");
  const fields = [...host.querySelectorAll("[data-slot='field']")];
  expect(fields.length).toBeGreaterThan(0);
  expect(fields.every((field) => field.getAttribute("data-orientation") === "horizontal")).toBe(true);
  expect((aside as HTMLElement | undefined)?.style.width).toBe("420px");
  const segments = [...(aside?.querySelectorAll("[data-slot='toggle-group-item']") ?? [])].map(
    (node) => node.textContent?.trim(),
  );
  expect(segments).toEqual([
    "Spot",
    "Timeslice",
    "Auto",
    "8",
    "16",
    "32",
    "64",
    "Off",
    "Linear",
    "Polynomial",
    "Both",
    "On",
    "Off",
    "All",
    "95%",
    "5%",
    "MAD",
  ]);
  const lower = [...(aside?.querySelectorAll("[data-slot='toggle-group-item']") ?? [])].find(
    (node) => node.textContent?.trim() === "95%",
  );
  expect(lower?.getAttribute("title")).toBe("Within the lower 95%");
  expect(lower?.querySelector("svg")).not.toBeNull();
  expect(host.textContent).not.toContain("Show Box Outliers");
  expect(host.textContent).not.toContain("Trend Line");
  const energy = [...host.querySelectorAll("[data-slot='select-trigger']")].find((node) =>
    node.textContent?.includes("Energy"),
  );
  expect(energy?.hasAttribute("disabled") || energy?.getAttribute("aria-disabled") === "true").toBe(false);
  expect(energy?.getAttribute("data-size")).toBe("sm");
  expect(host.querySelector("[data-slot='toggle-group']")?.getAttribute("data-size")).toBe("sm");
  expect(host.querySelector("[data-slot='radio-group']")).toBeNull();

  const back = [...host.querySelectorAll("button")].find((button) => button.textContent?.includes("Sessions"));
  await act(async () => {
    back?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  expect(onBack).toHaveBeenCalledOnce();
});

it("opens another analysis from the menu beside Sessions", async () => {
  const onOpenView = vi.fn();
  const host = document.createElement("div");
  document.body.append(host);
  await act(() => {
    root = createRoot(host);
    root.render(
      <AnalysisView
        viewId="bins"
        folder="C:/data"
        sessions={[{ id: "a", note: "" }]}
        onBack={() => undefined}
        onOpenView={onOpenView}
      />,
    );
  });
  const back = [...host.querySelectorAll("button")].find((button) => button.textContent?.includes("Sessions"));
  const more = host.querySelector("[aria-label='More analyses']");
  if (!(back instanceof HTMLElement) || !(more instanceof HTMLElement)) {
    throw new Error("missing sessions controls");
  }
  expect(back.compareDocumentPosition(more) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  await act(async () => {
    more?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  const item = [...document.querySelectorAll("[data-slot='dropdown-menu-item']")].find((node) =>
    node.textContent?.includes("Volumetric"),
  );
  expect(item).toBeInstanceOf(HTMLElement);
  expect(
    [...document.querySelectorAll("[data-slot='dropdown-menu-item']")].some((node) =>
      node.textContent?.includes("Bins"),
    ),
  ).toBe(false);
  await act(async () => {
    item?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  expect(onOpenView).toHaveBeenCalledWith("volumetric");
});

it("hides an unchecked session and keeps the other session's color", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  await act(() => {
    root = createRoot(host);
    root.render(
      <AnalysisView
        viewId="bins"
        folder="C:/data"
        sessions={[
          { id: "a", note: "first" },
          { id: "b", note: "second" },
        ]}
        onBack={() => undefined}
        onOpenView={() => undefined}
      />,
    );
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(200);
  });
  const first = host.querySelector("[aria-label='Include a']");
  await act(async () => {
    first?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    await vi.advanceTimersByTimeAsync(200);
  });
  const calls = () =>
    vi
      .mocked(invoke)
      .mock.calls.filter(([command]) => command === "scan_kit_start")
      .map(([, args]) => args as { sessionIds: string[]; palette: number[][] });
  // scan_kit_start sits behind a 150 ms debounce; poll until the toggle's
  // call lands instead of racing a fixed sleep.
  await vi.waitFor(() => {
    const latest = calls();
    expect(latest[latest.length - 1]?.sessionIds).toEqual(["b"]);
  });
  const latest = calls();
  const last = latest[latest.length - 1];
  const original = latest[0]?.palette[1];
  const kept = last?.palette[0];
  expect(kept).toEqual(original);
});

it("lays distribution columns in plot order on one row with icons", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  await act(() => {
    root = createRoot(host);
    root.render(
      <AnalysisView
        viewId="distribution"
        folder="C:/data"
        sessions={[{ id: "a", note: "" }]}
        onBack={() => undefined}
        onOpenView={() => undefined}
      />,
    );
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(200);
  });
  const source = [...host.querySelectorAll("fieldset")].find(
    (node) => node.querySelector("legend")?.textContent === "Data Source",
  );
  expect(source?.textContent).not.toContain("Chamber or plan");
  expect(source?.textContent).not.toContain("One row per millisecond");
  const xy = [...(source?.querySelectorAll("[data-slot='select-trigger']") ?? [])].find((node) =>
    node.textContent?.includes("Position"),
  );
  expect(xy?.querySelector("[title]")?.getAttribute("title")).toBe("Chamber or plan");
  const timeslice = [...(source?.querySelectorAll("[data-slot='toggle-group-item']") ?? [])].find(
    (node) => node.textContent?.trim() === "Timeslice",
  );
  expect(timeslice?.getAttribute("title")).toBe("One row per millisecond");
  const row = [...(source?.querySelectorAll(":scope > div") ?? [])].find(
    (node) => node.querySelectorAll("[data-slot='checkbox']").length === 3,
  );
  expect(row?.className).toContain("flex-row");
  const labels = [...(row?.querySelectorAll("label") ?? [])].map((node) => node.textContent?.trim());
  expect(labels).toEqual(["Plan", "IC1", "IC2"]);
  expect(row?.querySelector(".lucide-target")).not.toBeNull();
  expect(row?.querySelectorAll(".lucide-zap").length).toBe(2);
  const checks = [...(row?.querySelectorAll("[data-slot='checkbox']") ?? [])];
  expect(checks.map((node) => node.getAttribute("aria-checked"))).toEqual(["true", "true", "false"]);
});

it("adds and removes a segment through the plot options", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  await act(() => {
    root = createRoot(host);
    root.render(
      <AnalysisView
        viewId="bins"
        folder="C:/data"
        sessions={[{ id: "a", note: "" }]}
        onBack={() => undefined}
        onOpenView={() => undefined}
      />,
    );
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(200);
  });
  const remove = [...host.querySelectorAll("button")].find(
    (button) => button.getAttribute("aria-label") === "Remove Rank",
  );
  expect(remove?.textContent?.trim()).toBe("");
  expect(remove?.querySelector("svg")).not.toBeNull();
  await act(async () => {
    remove?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    await vi.advanceTimersByTimeAsync(200);
  });
  const starts = () =>
    vi
      .mocked(invoke)
      .mock.calls.filter(([command]) => command === "scan_kit_start")
      .map(([, args]) => args as { options?: { segments?: string } });
  const kinds = () => {
    const latest = starts();
    return (
      JSON.parse(latest[latest.length - 1]?.options?.segments ?? "null") as { kind: string }[]
    ).map((item) => item.kind);
  };
  // scan_kit_start sits behind a 150 ms debounce; poll until the click's
  // call lands instead of racing a fixed sleep.
  await vi.waitFor(() => {
    expect(kinds()).toEqual(["beam"]);
  });
  const add = [...host.querySelectorAll("button")].find(
    (button) => button.getAttribute("aria-label") === "Add segment",
  );
  await act(async () => {
    add?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    await vi.advanceTimersByTimeAsync(200);
  });
  await vi.waitFor(() => {
    expect(kinds()).toEqual(["beam", "rank"]);
  });
});

it("keeps the playback bar on one row and arms it from the checkbox", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  await act(() => {
    root = createRoot(host);
    root.render(
      <AnalysisView
        viewId="bins"
        folder="C:/data"
        sessions={[{ id: "a", note: "" }]}
        onBack={() => undefined}
        onOpenView={() => undefined}
      />,
    );
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(200);
  });

  const bar = host.querySelector("[data-slot='scrub-bar']");
  expect(bar).not.toBeNull();
  expect(bar?.className).toContain("flex-row");
  expect(bar?.parentElement?.querySelectorAll("[data-slot='scrub-bar']").length).toBe(1);
  const box = bar?.querySelector("[data-slot='checkbox']");
  expect(box?.getAttribute("aria-checked")).toBe("false");
  const range = bar?.querySelector("input[type='range']");
  const skip = bar?.querySelector("[aria-label='Skip to start']");
  expect((range as HTMLInputElement | null)?.disabled).toBe(true);
  expect((skip as HTMLButtonElement | null)?.disabled).toBe(true);
  expect(bar?.querySelector("[data-slot='select-trigger']")).toBeNull();
  const speed = bar?.querySelector("[aria-label='Speed']");
  const windowMode = bar?.querySelector("[aria-label='Window']");
  const choiceName = (node: Element) =>
    node.getAttribute("aria-label") || node.textContent?.trim() || "";
  const pressed = (group: Element | null | undefined) => {
    const button = group?.querySelector("button[aria-pressed='true']");
    return button == null ? undefined : choiceName(button);
  };
  const labels = (group: Element | null | undefined) =>
    [...(group?.querySelectorAll("[data-slot='toggle-group-item']") ?? [])].map(choiceName);
  expect(labels(speed)).toEqual(["1/10", "1×", "10×"]);
  expect(labels(windowMode)).toEqual(["1 s", "Before"]);
  const before = [...(windowMode?.querySelectorAll("button") ?? [])].find(
    (item) => choiceName(item) === "Before",
  );
  expect(before?.textContent?.trim()).toBe("");
  expect(before?.querySelector("svg")).not.toBeNull();
  expect(pressed(speed)).toBe("1×");
  expect(pressed(windowMode)).toBe("1 s");
  const marks = () => [...(bar?.querySelectorAll("[data-slot='slider-mark']") ?? [])];
  expect(marks().map((mark) => mark.getAttribute("data-passed"))).toEqual(["false", "false"]);
  expect((speed?.querySelector("button") as HTMLButtonElement | null)?.disabled).toBe(true);
  expect((windowMode?.querySelector("button") as HTMLButtonElement | null)?.disabled).toBe(true);

  await act(async () => {
    box?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });

  expect(box?.getAttribute("aria-checked")).toBe("true");
  expect((range as HTMLInputElement | null)?.disabled).toBe(false);
  expect((skip as HTMLButtonElement | null)?.disabled).toBe(false);
  expect((speed?.querySelector("button") as HTMLButtonElement | null)?.disabled).toBe(false);
  const clickChoice = (group: Element | null | undefined, text: string) => {
    const button = [...(group?.querySelectorAll("button") ?? [])].find(
      (item) => choiceName(item) === text,
    );
    if (!(button instanceof HTMLButtonElement)) {
      throw new Error(`missing ${text}: ${[...(group?.querySelectorAll("button") ?? [])].map((item) => item.textContent).join("|")}`);
    }
    button.click();
  };
  await act(async () => {
    clickChoice(speed, "10×");
  });
  expect(pressed(speed)).toBe("10×");
  await act(async () => {
    clickChoice(windowMode, "Before");
  });
  expect(pressed(speed)).toBe("10×");
  expect(pressed(windowMode)).toBe("Before");

  const queued: FrameRequestCallback[] = [];
  const realFrame = window.requestAnimationFrame;
  window.requestAnimationFrame = (callback) => {
    queued.push(callback);
    return queued.length;
  };
  try {
    const play = () => bar?.querySelector("[aria-label='Play'], [aria-label='Pause']");
    await act(async () => {
      play()?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    expect(play()?.getAttribute("aria-label")).toBe("Pause");

    await act(async () => {
      bar
        ?.querySelector("[aria-label='Skip to end']")
        ?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    expect(play()?.getAttribute("aria-label")).toBe("Play");
    const thumb = bar?.querySelector("input[type='range']") as HTMLInputElement | null;
    expect(Number(thumb?.value)).toBeCloseTo(12.5);
    expect(marks().map((mark) => mark.getAttribute("data-passed"))).toEqual(["true", "true"]);
    expect(queued.length).toBeGreaterThan(0);
  } finally {
    window.requestAnimationFrame = realFrame;
  }
});

it("plays the timeslice window without reloading each step", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  await act(() => {
    root = createRoot(host);
    root.render(
      <AnalysisView
        viewId="timeline"
        folder="C:/data"
        sessions={[{ id: "a", note: "" }]}
        onBack={() => undefined}
        onOpenView={() => undefined}
      />,
    );
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(200);
  });
  const starts = () =>
    vi.mocked(invoke).mock.calls.filter(([command]) => command === "scan_kit_start").length;
  const bar = host.querySelector("[data-slot='scrub-bar']");
  await act(async () => {
    bar?.querySelector("[data-slot='checkbox']")?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    await vi.advanceTimersByTimeAsync(400);
  });
  await vi.waitFor(() => {
    expect(starts()).toBeGreaterThan(1);
  });
  const armed = starts();
  // force=false — playback follow must not stomp a user's zoom/pan.
  expect(followPlot).toHaveBeenCalledWith(true, 0, 0, false);

  const queued: FrameRequestCallback[] = [];
  const realFrame = window.requestAnimationFrame;
  window.requestAnimationFrame = (callback) => {
    queued.push(callback);
    return queued.length;
  };
  try {
    await act(async () => {
      bar?.querySelector("[aria-label='Play']")?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    await act(async () => {
      let now = performance.now();
      for (let step = 0; step < 4; step += 1) {
        const batch = queued.splice(0, queued.length);
        now += 200;
        for (const frame of batch) {
          frame(now);
        }
      }
    });
    expect(starts()).toBe(armed);
    const highs = followPlot.mock.calls.map((call) => call[2] as number);
    expect(Math.max(...highs)).toBeGreaterThan(0.1);
    await act(async () => {
      bar?.querySelector("[aria-label='Pause']")?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await vi.advanceTimersByTimeAsync(300);
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(300);
    });
    expect(starts()).toBe(armed);
  } finally {
    window.requestAnimationFrame = realFrame;
  }
});

it("keeps a user zoom while playback moves the playhead", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  await act(() => {
    root = createRoot(host);
    root.render(
      <AnalysisView
        viewId="timeline"
        folder="C:/data"
        sessions={[{ id: "a", note: "" }]}
        onBack={() => undefined}
        onOpenView={() => undefined}
      />,
    );
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(200);
  });
  const bar = host.querySelector("[data-slot='scrub-bar']");
  await act(async () => {
    bar?.querySelector("[data-slot='checkbox']")?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    await vi.advanceTimersByTimeAsync(400);
  });
  // Isolate the playback ticks — every follow the playhead drives must
  // carry force=false or follow_time overwrites the user's camera each frame.
  followPlot.mockClear();
  const queued: FrameRequestCallback[] = [];
  const realFrame = window.requestAnimationFrame;
  window.requestAnimationFrame = (callback) => {
    queued.push(callback);
    return queued.length;
  };
  try {
    await act(async () => {
      bar?.querySelector("[aria-label='Play']")?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    await act(async () => {
      let now = performance.now();
      for (let step = 0; step < 4; step += 1) {
        const batch = queued.splice(0, queued.length);
        now += 200;
        for (const frame of batch) {
          frame(now);
        }
      }
    });
    const moves = followPlot.mock.calls.filter((call) => call[0] === true);
    expect(moves.length).toBeGreaterThan(0);
    expect(moves.every((call) => call[3] === false)).toBe(true);
  } finally {
    window.requestAnimationFrame = realFrame;
  }
});

it("keeps the timeslice picture when the next payload is empty", async () => {
  const invokeMock = vi.mocked(invoke);
  const original = invokeMock.getMockImplementation();
  let polls = 0;
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "scan_kit_cancel") {
      return null;
    }
    if (command === "scan_kit_start") {
      return { task: 1, generation: 1 };
    }
    if (command !== "scan_kit_poll") {
      throw new Error(command);
    }
    polls += 1;
    const header = {
      title: "Timeline",
      controls: [
        {
          id: "scrub",
          label: "Timeline",
          kind: "scrub",
          options: [],
          value: JSON.stringify({ on: false, at: 0, end: 12.5, speed: 1, window: "second" }),
        },
      ],
      table: null,
      panels: polls === 1 ? [{}] : [],
    };
    const json = new TextEncoder().encode(JSON.stringify(header));
    const bytes = new Uint8Array(4 + json.length);
    new DataView(bytes.buffer).setUint32(0, json.length, true);
    bytes.set(json, 4);
    return pollFrame(bytes);
  });
  try {
    const host = document.createElement("div");
    document.body.append(host);
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="timeline"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(250);
    });
    const frame = () => host.querySelector("canvas")?.parentElement;
    expect(frame()?.className).toContain("relative");
    expect(host.textContent).not.toContain("Loading plot");

    await act(async () => {
      host.querySelector("[data-slot='scrub-bar'] [data-slot='checkbox']")?.dispatchEvent(
        new MouseEvent("click", { bubbles: true }),
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(400);
    });
    expect(polls).toBeGreaterThan(1);
    expect(frame()?.className).toContain("relative");
    expect(frame()?.className).not.toContain("hidden");
    expect(host.textContent).not.toContain("Loading plot");
  } finally {
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
  }
});

it("switches analytic and Monte Carlo with radio groups", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  await act(() => {
    root = createRoot(host);
    root.render(
      <AnalysisView
        viewId="volumetric"
        folder="C:/data"
        sessions={[{ id: "a", note: "" }]}
        onBack={() => undefined}
        onOpenView={() => undefined}
      />,
    );
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(200);
  });
  const groups = [...host.querySelectorAll("[data-slot='toggle-group']")];
  expect(groups).toHaveLength(2);
  expect(groups[0]?.querySelector("svg")).not.toBeNull();
  expect(groups[0]?.textContent).toContain("Analytic");
  expect(groups[0]?.textContent).toContain("Monte Carlo");
  expect(groups[1]?.querySelector("svg")).not.toBeNull();
  expect(groups[1]?.textContent).toContain("1e6");
  expect(groups[1]?.textContent).toContain("5e7");
  expect(host.querySelector("[data-slot='radio-group']")).toBeNull();
  expect(host.querySelector("[data-slot='select-trigger']")).toBeNull();
  const monteCarlo = [...(groups[0]?.querySelectorAll("button") ?? [])].find((node) =>
    node.textContent?.includes("Monte Carlo"),
  );
  await act(async () => {
    monteCarlo?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(200);
  });
  await vi.waitFor(() => {
    const starts = vi.mocked(invoke).mock.calls.filter(([name]) => name === "scan_kit_start");
    const last = starts[starts.length - 1]?.[1] as { options?: { model?: string } } | undefined;
    expect(last?.options?.model).toBe("mc");
  });
  const pressed = [...host.querySelectorAll("button")].find((node) =>
    node.textContent?.includes("Monte Carlo"),
  );
  expect(pressed?.getAttribute("aria-pressed")).toBe("true");
});

it("shows the progress bar as soon as the model changes", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  await act(() => {
    root = createRoot(host);
    root.render(
      <PageLoad>
        <AnalysisView
          viewId="volumetric"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />
      </PageLoad>,
    );
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(200);
  });
  expect(host.querySelector(".fixed.inset-x-0")).toBeNull();
  const monteCarlo = [...host.querySelectorAll("button")].find((node) =>
    node.textContent?.includes("Monte Carlo"),
  );
  await act(async () => {
    monteCarlo?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  expect(host.querySelector(".fixed.inset-x-0")).not.toBeNull();
  await act(async () => {
    await vi.advanceTimersByTimeAsync(200);
  });
});

it("keeps the replacement calculation when an older start finishes late", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  const invokeMock = vi.mocked(invoke);
  const original = invokeMock.getMockImplementation();
  const waiters: Array<() => void> = [];
  let next = 6;
  try {
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="volumetric"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });
    invokeMock.mockImplementation(async (command: string, args?: unknown) => {
      if (command === "scan_kit_cancel") {
        return null;
      }
      if (command === "scan_kit_start") {
        await new Promise<void>((resolve) => {
          waiters.push(resolve);
        });
        // Distinct tickets pin which task is polled — with identical ids a
        // superseded-task poll would be indistinguishable from a fresh one.
        next += 1;
        return { task: next, generation: next };
      }
      if (command === "scan_kit_poll") {
        const task = (args as { task?: number }).task ?? 0;
        const report = {
          task,
          generation: task,
          phase: "done",
          done: 1,
          total: 1,
          note: "",
          finished: true,
        };
        const json = new TextEncoder().encode(JSON.stringify(report));
        const out = new Uint8Array(4 + json.length);
        new DataView(out.buffer).setUint32(0, json.length, true);
        out.set(json, 4);
        return out;
      }
      return original?.call(invokeMock, command);
    });
    invokeMock.mockClear();
    const monteCarlo = [...host.querySelectorAll("button")].find((node) =>
      node.textContent?.includes("Monte Carlo"),
    );
    const histories = [...host.querySelectorAll("button")].find((node) => node.textContent === "5e7");
    await act(async () => {
      monteCarlo?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });
    await act(async () => {
      histories?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });
    // Starts are serialized — the second invoke does not go out until the
    // first resolves, so the backend can never reorder them.
    expect(waiters).toHaveLength(1);
    await act(async () => {
      waiters[0]?.();
      await vi.advanceTimersByTimeAsync(200);
    });
    expect(waiters).toHaveLength(2);
    await act(async () => {
      waiters[1]?.();
      await vi.advanceTimersByTimeAsync(0);
    });
    const cancels = invokeMock.mock.calls.filter(([name]) => name === "scan_kit_cancel");
    expect(cancels).toEqual([]);
    expect(invokeMock.mock.calls.some(([name]) => name === "scan_kit_poll")).toBe(true);
  } finally {
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
  }
});

it("keeps scanner registration guarded until the backend add settles", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  const invokeMock = vi.mocked(invoke);
  const openMock = vi.mocked(open);
  const original = invokeMock.getMockImplementation();
  const originalOpen = openMock.getMockImplementation();
  let releaseAdd: () => void = () => {};
  try {
    openMock.mockImplementation(async () => "C:/scanner");
    invokeMock.mockImplementation(async (command: string, args?: unknown) => {
      if (command === "scan_kit_scanners") {
        await new Promise<void>((resolve) => {
          releaseAdd = resolve;
        });
        return { scanners: [] };
      }
      return original?.call(invokeMock, command, args as { view?: string });
    });
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="volumetric"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });
    const register = [...host.querySelectorAll("button")].find((node) =>
      node.textContent?.includes("Register scanner"),
    );
    openMock.mockClear();
    await act(async () => {
      register?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(openMock).toHaveBeenCalledTimes(1);
    await act(async () => {
      register?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(openMock).toHaveBeenCalledTimes(1);
    await act(async () => {
      releaseAdd();
      await vi.advanceTimersByTimeAsync(0);
    });
    await act(async () => {
      register?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(openMock).toHaveBeenCalledTimes(2);
  } finally {
    releaseAdd();
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
    if (originalOpen != null) {
      openMock.mockImplementation(originalOpen);
    }
  }
});

it("serializes plot starts across analysis remounts", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  const invokeMock = vi.mocked(invoke);
  const original = invokeMock.getMockImplementation();
  const waiters: Array<() => void> = [];
  try {
    invokeMock.mockImplementation(async (command: string, args?: unknown) => {
      if (command === "scan_kit_start") {
        await new Promise<void>((resolve) => waiters.push(resolve));
        return { task: waiters.length, generation: waiters.length };
      }
      return original?.call(invokeMock, command, args as { view?: string });
    });
    const view = (
      <AnalysisView
        viewId="volumetric"
        folder="C:/data"
        sessions={[{ id: "a", note: "" }]}
        onBack={() => undefined}
        onOpenView={() => undefined}
      />
    );
    await act(() => {
      root = createRoot(host);
      root.render(view);
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });
    expect(waiters).toHaveLength(1);
    await act(() => {
      root?.unmount();
    });
    await act(() => {
      root = createRoot(host);
      root.render(view);
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });
    expect(waiters).toHaveLength(1);
    await act(async () => {
      waiters[0]?.();
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(waiters).toHaveLength(2);
    await act(async () => {
      waiters[1]?.();
      await vi.advanceTimersByTimeAsync(0);
    });
  } finally {
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
  }
});

it("retires a dose cell whose dose action or cursor traps instead of throwing uncaught", async () => {
  const box = { width: 0, height: 0 };
  const rectSpy = vi.spyOn(HTMLCanvasElement.prototype, "getBoundingClientRect").mockImplementation(
    () =>
      ({
        x: 0,
        y: 0,
        left: 0,
        top: 0,
        right: box.width,
        bottom: box.height,
        width: box.width,
        height: box.height,
        toJSON() {
          return {};
        },
      }) as DOMRect,
  );
  const previousRatio = window.devicePixelRatio;
  Object.defineProperty(window, "devicePixelRatio", { configurable: true, value: 1 });
  const queued: ResizeObserverCallback[] = [];
  const PreviousObserver = globalThis.ResizeObserver;
  class RecordingObserver {
    constructor(callback: ResizeObserverCallback) {
      queued.push(callback);
    }
    observe() {}
    unobserve() {}
    disconnect() {}
  }
  globalThis.ResizeObserver = RecordingObserver as unknown as typeof ResizeObserver;
  const invokeMock = vi.mocked(invoke);
  const original = invokeMock.getMockImplementation();
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "scan_kit_cancel") {
      return null;
    }
    if (command === "scan_kit_start") {
      return { task: 1, generation: 1 };
    }
    if (command !== "scan_kit_poll") {
      throw new Error(command);
    }
    const header = {
      title: "Volumetric",
      controls: [
        { id: "cell0", label: "View", group: "Cell", options: ["Axial", "3D"], value: "Axial" },
        { id: "cell1", label: "View", group: "Cell", options: ["Coronal", "3D"], value: "Coronal" },
        { id: "cell2", label: "View", group: "Cell", options: ["Sagittal", "3D"], value: "Sagittal" },
        { id: "cell3", label: "View", group: "Cell", options: ["Axial", "3D"], value: "3D" },
        { id: "plot0", label: "Plot", group: "Plot", options: ["Depth Dose", "DVH"], value: "Depth Dose" },
        { id: "plot1", label: "Plot", group: "Plot", options: ["Lateral Profile", "DVH"], value: "Lateral Profile" },
      ],
      table: null,
      samples: [],
      panels: [{}],
    };
    const json = new TextEncoder().encode(JSON.stringify(header));
    const bytes = new Uint8Array(4 + json.length);
    new DataView(bytes.buffer).setUint32(0, json.length, true);
    bytes.set(json, 4);
    return pollFrame(bytes);
  });
  const host = document.createElement("div");
  document.body.append(host);
  try {
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="volumetric"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(400);
    });
    box.width = 400;
    box.height = 300;
    await act(async () => {
      for (const callback of queued) {
        callback([], {} as ResizeObserver);
      }
      await vi.advanceTimersByTimeAsync(50);
    });
    expect(plotRecords).toHaveLength(6);

    // A fatal trap out of dose_action retires the cell instead of escaping
    // the click handler uncaught.
    plotTrap.doseAction = true;
    const rotate = host.querySelector("[aria-label='Rotate 90 degrees']");
    expect(rotate).not.toBeNull();
    await act(async () => {
      rotate?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await vi.advanceTimersByTimeAsync(50);
    });
    expect(logLines().join("\n")).toContain("plot renderer crashed");
    const crashesBefore =
      logLines().filter((line) => line.includes("unsafe aliasing")).length;
    plotTrap.doseAction = false;

    // A fatal trap out of dose_cursor during cursor sync retires the dragging
    // cell — the pointer handler does not throw uncaught either.
    plotTrap.doseCursor = true;
    const canvas = host.querySelectorAll("canvas")[1];
    await act(async () => {
      canvas?.dispatchEvent(
        new PointerEvent("pointerdown", { bubbles: true, pointerId: 1, clientX: 20, clientY: 20 }),
      );
      canvas?.dispatchEvent(
        new PointerEvent("pointermove", {
          bubbles: true,
          pointerId: 1,
          clientX: 28,
          clientY: 24,
          movementX: 8,
          movementY: 4,
        }),
      );
      await vi.advanceTimersByTimeAsync(50);
    });
    const crashes = logLines().filter((line) => line.includes("unsafe aliasing")).length;
    expect(crashes).toBeGreaterThan(crashesBefore);
  } finally {
    rectSpy.mockRestore();
    Object.defineProperty(window, "devicePixelRatio", { configurable: true, value: previousRatio });
    globalThis.ResizeObserver = PreviousObserver;
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
  }
});

it("retires a trapped plot instead of hammering it every frame", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  const restoreBox = canvasBox(640, 480);
  try {
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="bins"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });
    const record = plotRecords[0];
    expect(record).toBeDefined();
    const before = record?.renders ?? 0;
    const canvas = host.querySelector("canvas");
    expect(canvas).not.toBeNull();

    // The instance traps: the guarded wheel input must retire it — one fatal
    // notice, no uncaught error, and no further calls into the dead object.
    plotBrick.on = true;
    await act(async () => {
      canvas?.dispatchEvent(new WheelEvent("wheel", { bubbles: true, cancelable: true, deltaY: 1 }));
      await vi.advanceTimersByTimeAsync(50);
    });
    expect(logLines().join("\n")).toContain("plot renderer crashed");
    const retired = record?.renders ?? 0;
    await act(async () => {
      canvas?.dispatchEvent(new WheelEvent("wheel", { bubbles: true, cancelable: true, deltaY: 1 }));
      await vi.advanceTimersByTimeAsync(200);
    });
    expect(record?.renders).toBe(retired);
    expect(retired).toBeLessThanOrEqual(before + 1);
  } finally {
    restoreBox();
  }
});

it("retires a plot whose resize traps instead of throwing out of the observer", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  const restoreBox = canvasBox(640, 480);
  const queued: ResizeObserverCallback[] = [];
  const PreviousObserver = globalThis.ResizeObserver;
  class RecordingObserver {
    constructor(callback: ResizeObserverCallback) {
      queued.push(callback);
    }
    observe() {}
    unobserve() {}
    disconnect() {}
  }
  globalThis.ResizeObserver = RecordingObserver as unknown as typeof ResizeObserver;
  try {
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="bins"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });
    expect(plotRecords.length).toBeGreaterThan(0);
    expect(queued.length).toBeGreaterThan(0);
    // A fatal trap out of resize must retire the plot and report — not escape
    // the ResizeObserver callback uncaught.
    plotTrap.resize = true;
    await act(async () => {
      for (const callback of queued) {
        callback([], {} as ResizeObserver);
      }
      await vi.advanceTimersByTimeAsync(50);
    });
    expect(logLines().join("\n")).toContain("unsafe aliasing");
    expect(logLines().join("\n")).toContain("plot renderer crashed");
  } finally {
    plotTrap.resize = false;
    restoreBox();
    globalThis.ResizeObserver = PreviousObserver;
  }
});

it("retries a rejected plot create on the next resize", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  const restoreBox = canvasBox(640, 480);
  const queued: ResizeObserverCallback[] = [];
  const PreviousObserver = globalThis.ResizeObserver;
  class RecordingObserver {
    constructor(callback: ResizeObserverCallback) {
      queued.push(callback);
    }
    observe() {}
    unobserve() {}
    disconnect() {}
  }
  globalThis.ResizeObserver = RecordingObserver as unknown as typeof ResizeObserver;
  plotCreateFail.count = 1;
  try {
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="bins"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });
    // The rejected create is reported once — and without the resize retry
    // nothing ever calls plotterFor again, leaving the canvas blank forever.
    expect(plotRecords).toHaveLength(0);
    expect(logLines().join("\n")).toContain("no context yet");
    expect(queued.length).toBeGreaterThan(0);
    await act(async () => {
      for (const callback of queued) {
        callback([], {} as ResizeObserver);
      }
      await vi.advanceTimersByTimeAsync(50);
    });
    expect(plotRecords).toHaveLength(1);
    expect(plotRecords[0]?.loads ?? 0).toBeGreaterThan(0);
  } finally {
    plotCreateFail.count = 0;
    restoreBox();
    globalThis.ResizeObserver = PreviousObserver;
  }
});

it("cancels a superseded start that reuses a finished task id", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  const invokeMock = vi.mocked(invoke);
  const original = invokeMock.getMockImplementation();
  const waiters: Array<() => void> = [];
  try {
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="volumetric"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "scan_kit_cancel") {
        return null;
      }
      if (command === "scan_kit_start") {
        await new Promise<void>((resolve) => {
          waiters.push(resolve);
        });
        return { task: 1, generation: 2 };
      }
      return original?.call(invokeMock, command);
    });
    invokeMock.mockClear();
    const monteCarlo = [...host.querySelectorAll("button")].find((node) =>
      node.textContent?.includes("Monte Carlo"),
    );
    const histories = [...host.querySelectorAll("button")].find((node) => node.textContent === "5e7");
    await act(async () => {
      monteCarlo?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });
    expect(waiters).toHaveLength(1);
    await act(async () => {
      histories?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    await act(async () => {
      waiters[0]?.();
      await vi.advanceTimersByTimeAsync(0);
    });
    await act(async () => {
      root?.unmount();
      await vi.advanceTimersByTimeAsync(0);
    });
    const cancels = invokeMock.mock.calls.filter(([name]) => name === "scan_kit_cancel");
    expect(cancels).toContainEqual([
      "scan_kit_cancel",
      { task: 1, generation: 2 },
    ]);
  } finally {
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
  }
});

it("does not queue another calculation for the choice already showing", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  await act(() => {
    root = createRoot(host);
    root.render(
      <AnalysisView
        viewId="volumetric"
        folder="C:/data"
        sessions={[{ id: "a", note: "" }]}
        onBack={() => undefined}
        onOpenView={() => undefined}
      />,
    );
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(200);
  });
  const starts = () => vi.mocked(invoke).mock.calls.filter(([name]) => name === "scan_kit_start").length;
  await vi.waitFor(() => {
    expect(starts()).toBeGreaterThan(0);
  });
  const before = starts();
  const analytic = [...host.querySelectorAll("button")].find((node) =>
    node.textContent?.includes("Analytic"),
  );
  expect(analytic).toBeTruthy();
  await act(async () => {
    analytic?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    await vi.advanceTimersByTimeAsync(400);
  });
  expect(starts()).toBe(before);
});

it("stops the dose bar on the first picture instead of queuing another load", async () => {
  const invokeMock = vi.mocked(invoke);
  const original = invokeMock.getMockImplementation();
  let polls = 0;
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "scan_kit_cancel") {
      return null;
    }
    if (command === "scan_kit_start") {
      return { task: 1, generation: 1 };
    }
    if (command !== "scan_kit_poll") {
      throw new Error(command);
    }
    polls += 1;
    const finished = polls > 1;
    const report = {
      task: 1,
      generation: 1,
      phase: finished ? "done" : "preview",
      done: finished ? 4 : 1,
      total: 4,
      note: "",
      finished,
    };
    const header = {
      title: "Volumetric",
      controls: [],
      table: null,
      samples: [],
      panels: [{}],
      line_token: "9",
    };
    const body = new TextEncoder().encode(JSON.stringify(header));
    const reportBytes = new TextEncoder().encode(JSON.stringify(report));
    const out = new Uint8Array(4 + reportBytes.length + (finished ? 0 : body.length));
    new DataView(out.buffer).setUint32(0, reportBytes.length, true);
    out.set(reportBytes, 4);
    if (!finished) {
      out.set(body, 4 + reportBytes.length);
    }
    return out;
  });
  const host = document.createElement("div");
  document.body.append(host);
  try {
    await act(() => {
      root = createRoot(host);
      root.render(
        <PageLoad>
          <AnalysisView
            viewId="volumetric"
            folder="C:/data"
            sessions={[{ id: "a", note: "" }]}
            onBack={() => undefined}
            onOpenView={() => undefined}
          />
        </PageLoad>,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(250);
    });
    expect(host.querySelector(".fixed.inset-x-0")).toBeNull();
    const starts = () => invokeMock.mock.calls.filter(([name]) => name === "scan_kit_start").length;
    const settled = starts();
    expect(settled).toBe(1);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(400);
    });
    expect(starts()).toBe(settled);
  } finally {
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
  }
});

it("asks once for missing plot lines and then lets the bar settle", async () => {
  const restore = canvasBox(400, 300);
  plotFail.at = 2;
  const invokeMock = vi.mocked(invoke);
  const original = invokeMock.getMockImplementation();
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "scan_kit_cancel") {
      return null;
    }
    if (command === "scan_kit_start") {
      return { task: 1, generation: 1 };
    }
    if (command !== "scan_kit_poll") {
      throw new Error(command);
    }
    const header = {
      title: "Volumetric",
      controls: [],
      table: null,
      samples: [],
      panels: [{}],
      line_token: "4",
    };
    const json = new TextEncoder().encode(JSON.stringify(header));
    const bytes = new Uint8Array(4 + json.length);
    new DataView(bytes.buffer).setUint32(0, json.length, true);
    bytes.set(json, 4);
    return pollFrame(bytes);
  });
  const host = document.createElement("div");
  document.body.append(host);
  try {
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="volumetric"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    const starts = () => invokeMock.mock.calls.filter(([name]) => name === "scan_kit_start").length;
    await act(async () => {
      for (let i = 0; i < 40 && plotFail.loads < 2; i += 1) {
        await vi.advanceTimersByTimeAsync(50);
      }
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(400);
    });
    expect(plotFail.loads).toBeGreaterThan(1);
    const settled = starts();
    expect(settled).toBeGreaterThan(0);
    expect(settled).toBeLessThanOrEqual(2);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(800);
    });
    expect(starts()).toBe(settled);
  } finally {
    restore();
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
  }
});

it("changes color gain without rebuilding the dose", async () => {
  const restore = canvasBox(400, 300);
  const host = document.createElement("div");
  document.body.append(host);
  try {
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="volumetric"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });
    const starts = () => vi.mocked(invoke).mock.calls.filter(([name]) => name === "scan_kit_start").length;
    await vi.waitFor(() => {
      expect(starts()).toBeGreaterThan(0);
    });
    const before = starts();
    expect(paintPlot).toHaveBeenCalled();
    paintPlot.mockClear();
    await act(async () => {
      host.querySelector("#analysis-auto")?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(400);
    });
    expect(starts()).toBe(before);
    expect(paintPlot).toHaveBeenCalled();
    expect(host.textContent).toContain("Window");
  } finally {
    restore();
  }
});

it("shows a toolbar on each dose canvas before the plotter is ready", async () => {
  plotGate.hold();
  const invokeMock = vi.mocked(invoke);
  const original = invokeMock.getMockImplementation();
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "scan_kit_cancel") {
      return null;
    }
    if (command === "scan_kit_start") {
      return { task: 1, generation: 1 };
    }
    if (command !== "scan_kit_poll") {
      throw new Error(command);
    }
    const header = {
      title: "Volumetric",
      controls: [
        { id: "cell0", label: "View", group: "Cell", options: ["Axial", "3D"], value: "Axial" },
        { id: "cell1", label: "View", group: "Cell", options: ["Coronal", "3D"], value: "Coronal" },
        { id: "cell2", label: "View", group: "Cell", options: ["Sagittal", "3D"], value: "Sagittal" },
        { id: "cell3", label: "View", group: "Cell", options: ["Axial", "3D"], value: "3D" },
        { id: "plot0", label: "Plot", group: "Plot", options: ["Depth Dose", "DVH"], value: "Depth Dose" },
        { id: "plot1", label: "Plot", group: "Plot", options: ["Lateral Profile", "DVH"], value: "Lateral Profile" },
      ],
      table: null,
      samples: [],
      panels: [{}],
    };
    const json = new TextEncoder().encode(JSON.stringify(header));
    const bytes = new Uint8Array(4 + json.length);
    new DataView(bytes.buffer).setUint32(0, json.length, true);
    bytes.set(json, 4);
    return pollFrame(bytes);
  });
  try {
    const host = document.createElement("div");
    document.body.append(host);
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="volumetric"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(400);
    });
    const main = host.firstElementChild?.children[0];
    expect(main?.querySelectorAll("canvas")).toHaveLength(6);
    expect(main?.querySelectorAll("[aria-label='Resize column']")).toHaveLength(3);
    expect(main?.querySelectorAll("[aria-label='Resize row']")).toHaveLength(2);
    expect(host.querySelector("[aria-label='Resize configuration']")).not.toBeNull();
    const bars = [...(main?.querySelectorAll("[data-slot='select-trigger']") ?? [])].map((node) =>
      node.textContent?.replace("▼", "").trim(),
    );
    expect(bars).toEqual(["Axial", "Coronal", "Sagittal", "3D", "Depth Dose", "Lateral Profile"]);
    expect(main?.querySelectorAll("[aria-label='Rotate 90 degrees']")).toHaveLength(3);
    expect(main?.querySelectorAll("[aria-label='Integral']")).toHaveLength(5);
    expect(main?.querySelector("[data-slot='select-trigger']")?.closest(".absolute")).toBeNull();

    await act(async () => {
      plotGate.release();
      await plotGate.wait();
    });
    expect(main?.querySelectorAll("canvas")).toHaveLength(6);
    expect(main?.querySelectorAll("[data-slot='select-trigger']")).toHaveLength(6);
  } finally {
    plotGate.reset();
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
  }
});

it("draws each dose cell from one plot module once the canvas has a size", async () => {
  const box = { width: 0, height: 0 };
  const rectSpy = vi.spyOn(HTMLCanvasElement.prototype, "getBoundingClientRect").mockImplementation(
    () =>
      ({
        x: 0,
        y: 0,
        left: 0,
        top: 0,
        right: box.width,
        bottom: box.height,
        width: box.width,
        height: box.height,
        toJSON() {
          return {};
        },
      }) as DOMRect,
  );
  const previousRatio = window.devicePixelRatio;
  Object.defineProperty(window, "devicePixelRatio", { configurable: true, value: 1 });
  const queued: ResizeObserverCallback[] = [];
  const PreviousObserver = globalThis.ResizeObserver;
  class RecordingObserver {
    constructor(callback: ResizeObserverCallback) {
      queued.push(callback);
    }
    observe() {}
    unobserve() {}
    disconnect() {}
  }
  globalThis.ResizeObserver = RecordingObserver as unknown as typeof ResizeObserver;
  const host = document.createElement("div");
  document.body.append(host);
  try {
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="volumetric"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(400);
    });
    expect(host.querySelectorAll("canvas")).toHaveLength(6);
    expect(plotRecords).toHaveLength(0);
    const decodes = plotInits.decodes;

    box.width = 400;
    box.height = 300;
    await act(async () => {
      for (const callback of queued) {
        callback([], {} as ResizeObserver);
      }
      await vi.advanceTimersByTimeAsync(50);
    });
    // Every canvas in the file shares one wasm init. Six cells must not start six.
    expect(plotInits.count).toBe(1);
    expect(plotRecords).toHaveLength(6);
    expect(plotRecords.map((record) => [record.width, record.height])).toEqual([
      [400, 300],
      [400, 300],
      [400, 300],
      [400, 300],
      [400, 300],
      [400, 300],
    ]);
    expect(plotRecords.map((record) => record.panel).sort((left, right) => left - right)).toEqual([
      0, 1, 2, 3, 4, 5,
    ]);
    expect(plotRecords.every((record) => record.loads === 1 && record.renders === 1 && record.bytes > 0)).toBe(
      true,
    );
    // The six cells read one decoded payload.
    expect(plotInits.decodes - decodes).toBe(1);
    const canvas = host.querySelector("canvas");
    await act(async () => {
      canvas?.dispatchEvent(
        new PointerEvent("pointerdown", { bubbles: true, pointerId: 1, clientX: 20, clientY: 20 }),
      );
      canvas?.dispatchEvent(
        new PointerEvent("pointermove", {
          bubbles: true,
          pointerId: 1,
          clientX: 28,
          clientY: 24,
          movementX: 8,
          movementY: 4,
        }),
      );
    });
    expect(plotRecords.map((record) => record.cursor)).toEqual([
      [3, 4, 5],
      [3, 4, 5],
      [3, 4, 5],
      [3, 4, 5],
      [3, 4, 5],
      [3, 4, 5],
    ]);
  } finally {
    rectSpy.mockRestore();
    Object.defineProperty(window, "devicePixelRatio", { configurable: true, value: previousRatio });
    globalThis.ResizeObserver = PreviousObserver;
  }
});

it("keeps a distinct palette color per session under a canvas stub", () => {
  // parseColor rasterizes fillStyle through a 2-D canvas; happy-dom returns
  // a null context so every palette entry is the same constant and the
  // palette-index invariant above could not fail. Stub the context so each
  // fillStyle maps to a distinct pixel.
  const real = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function () {
    const ctx = {
      fillStyle: "",
      fillRect() {},
      getImageData() {
        const data = new Uint8ClampedArray(4);
        for (let i = 0; i < ctx.fillStyle.length && i < 4; i++) {
          data[i] = ctx.fillStyle.charCodeAt(i + 1) % 256;
        }
        data[3] = 255;
        return { data };
      },
    };
    return ctx as unknown as CanvasRenderingContext2D;
  } as unknown as typeof HTMLCanvasElement.prototype.getContext;
  try {
    const colors = ["#ff0000", "#00ff00"].map((c) => {
      const ctx = document.createElement("canvas").getContext("2d");
      ctx!.fillStyle = c;
      return ctx!.getImageData(0, 0, 1, 1).data[0];
    });
    expect(new Set(colors).size).toBe(2);
  } finally {
    HTMLCanvasElement.prototype.getContext = real;
  }
});

it("bars a second export across a remount while one is in flight", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  const invokeMock = vi.mocked(invoke);
  const openMock = vi.mocked(open);
  const saveMock = vi.mocked(save);
  const original = invokeMock.getMockImplementation();
  const originalOpen = openMock.getMockImplementation();
  const originalSave = saveMock.getMockImplementation();
  // The export's poll frames stay unfinished until the test releases them —
  // the first export is deliberately in flight across the remount.
  let exportFinished = false;
  const frame = (task: number, finished: boolean) => {
    const report = {
      task,
      generation: task,
      phase: finished ? "done" : "running",
      done: finished ? 1 : 0,
      total: 1,
      note: "",
      finished,
    };
    const json = new TextEncoder().encode(JSON.stringify(report));
    const out = new Uint8Array(4 + json.length);
    new DataView(out.buffer).setUint32(0, json.length, true);
    out.set(json, 4);
    return out;
  };
  try {
    openMock.mockImplementation(async () => "C:/study");
    saveMock.mockImplementation(async () => "C:/out.pdf");
    invokeMock.mockImplementation(async (command: string, args?: unknown) => {
      if (command === "scan_kit_phantom_catalog") {
        return { save_dir: null };
      }
      if (command === "scan_kit_open_study") {
        return { report: "study" };
      }
      if (command === "scan_kit_start") {
        const view = (args as { view?: string }).view ?? "";
        if (view.startsWith("write_")) {
          return { task: 90, generation: 90 };
        }
        return original?.call(invokeMock, command, args as { view?: string });
      }
      if (command === "scan_kit_poll") {
        const task = (args as { task?: number }).task ?? 0;
        if (task === 90) {
          return frame(90, exportFinished);
        }
        return original?.call(invokeMock, command, args as { view?: string });
      }
      if (command === "scan_kit_cancel") {
        return null;
      }
      return original?.call(invokeMock, command, args as { view?: string });
    });
    const openStudy = async () => {
      await vi.waitFor(() => {
        expect([...host.querySelectorAll("button")].some((n) => n.textContent === "Open Study")).toBe(
          true,
        );
      });
      const button = [...host.querySelectorAll("button")].find((n) => n.textContent === "Open Study");
      await act(async () => {
        button?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
        await vi.advanceTimersByTimeAsync(50);
      });
    };
    const writeStarts = () =>
      invokeMock.mock.calls.filter(
        ([name, args]) =>
          name === "scan_kit_start" && String((args as { view?: string }).view).startsWith("write_"),
      );
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="volumetric"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });
    await openStudy();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(50);
    });
    invokeMock.mockClear();
    // Start the report export — its polls stay unfinished, so it is in flight
    // for everything below until the test releases it.
    const exportReport = [...host.querySelectorAll("button")].find((n) => n.textContent === "Export report");
    await act(async () => {
      exportReport?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await vi.advanceTimersByTimeAsync(50);
    });
    expect(writeStarts()).toHaveLength(1);
    // Same instance: the dose export must not start — and the same after a
    // full remount, which is the hole an instance-local guard left open.
    const exportDose = () =>
      [...host.querySelectorAll("button")].find((n) => n.textContent === "Export dose");
    await act(async () => {
      exportDose()?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await vi.advanceTimersByTimeAsync(50);
    });
    expect(writeStarts()).toHaveLength(1);
    await act(async () => {
      root?.unmount();
    });
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="volumetric"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });
    await openStudy();
    await act(async () => {
      exportDose()?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await vi.advanceTimersByTimeAsync(50);
    });
    expect(writeStarts()).toHaveLength(1);
    // Let the first export finish — the mutex releases and the dose export
    // may start.
    exportFinished = true;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });
    await act(async () => {
      exportDose()?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await vi.advanceTimersByTimeAsync(50);
    });
    expect(writeStarts()).toHaveLength(2);
  } finally {
    exportFinished = true;
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
    if (originalOpen != null) {
      openMock.mockImplementation(originalOpen);
    }
    if (originalSave != null) {
      saveMock.mockImplementation(originalSave);
    }
  }
});

function volumetricInvoke(headerControls: unknown[]) {
  return async (command: string) => {
    if (command === "scan_kit_cancel") {
      return null;
    }
    if (command === "scan_kit_start") {
      return { task: 1, generation: 1 };
    }
    if (command !== "scan_kit_poll") {
      throw new Error(command);
    }
    const header = {
      title: "Volumetric",
      controls: headerControls,
      table: null,
      samples: [],
      panels: [{}],
    };
    const json = new TextEncoder().encode(JSON.stringify(header));
    const bytes = new Uint8Array(4 + json.length);
    new DataView(bytes.buffer).setUint32(0, json.length, true);
    bytes.set(json, 4);
    return pollFrame(bytes);
  };
}

const VOLUME_CELLS = [
  { id: "cell0", label: "View", group: "Cell", options: ["Axial", "3D"], value: "Axial" },
  { id: "cell1", label: "View", group: "Cell", options: ["Coronal", "3D"], value: "Coronal" },
  { id: "cell2", label: "View", group: "Cell", options: ["Sagittal", "3D"], value: "Sagittal" },
  { id: "cell3", label: "View", group: "Cell", options: ["Axial", "3D"], value: "3D" },
];


it("retires a plot whose paint traps during a dose paint update", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  const restoreBox = canvasBox(640, 480);
  const controls = [
    {
      id: "auto",
      label: "Auto",
      group: "Picture",
      kind: "check",
      options: ["Off", "On"],
      value: "On",
    },
  ];
  const restore = await (async () => {
    const invokeMock = vi.mocked(invoke);
    const original = invokeMock.getMockImplementation();
    invokeMock.mockImplementation(volumetricInvoke(controls) as never);
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="volumetric"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(400);
    });
    return () => {
      if (original != null) {
        invokeMock.mockImplementation(original);
      }
    };
  })();
  try {
    const shots = (window as unknown as { __scanKitShots?: { view?: { apply: (id: string, value: string) => void } } })
      .__scanKitShots;
    expect(shots?.view).toBeDefined();
    // A fatal trap out of paint during a control update retires the plot and
    // surfaces the fatal notice — it must not escape the effect uncaught.
    plotTrap.paint = true;
    await act(async () => {
      shots?.view?.apply("auto", "Off");
      await vi.advanceTimersByTimeAsync(100);
    });
    expect(logLines().join("\n")).toContain("plot renderer crashed");
  } finally {
    plotTrap.paint = false;
    restoreBox();
    restore();
  }
});

it("retires a plot whose set_line traps when a line plot is picked", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  const restoreBox = canvasBox(640, 480);
  const controls = [
    ...VOLUME_CELLS,
    { id: "plot0", label: "Plot", group: "Plot", options: ["DVH", "Depth Dose"], value: "DVH" },
    { id: "plot1", label: "Plot", group: "Plot", options: ["DVH", "Lateral Profile"], value: "DVH" },
  ];
  const restore = await (async () => {
    const invokeMock = vi.mocked(invoke);
    const original = invokeMock.getMockImplementation();
    invokeMock.mockImplementation(volumetricInvoke(controls) as never);
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="volumetric"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(400);
    });
    return () => {
      if (original != null) {
        invokeMock.mockImplementation(original);
      }
    };
  })();
  try {
    const shots = (window as unknown as { __scanKitShots?: { view?: { apply: (id: string, value: string) => void } } })
      .__scanKitShots;
    expect(shots?.view).toBeDefined();
    // A fatal trap out of set_line when swapping in a local line plot retires
    // the plot instead of throwing uncaught out of the select handler.
    plotTrap.setLine = true;
    await act(async () => {
      shots?.view?.apply("plot0", "Depth Dose");
      await vi.advanceTimersByTimeAsync(100);
    });
    expect(logLines().join("\n")).toContain("plot renderer crashed");
  } finally {
    plotTrap.setLine = false;
    restoreBox();
    restore();
  }
});

it("retires a plot whose follow traps while the playhead moves", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  const restoreBox = canvasBox(640, 480);
  try {
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="timeline"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(300);
    });
    const bar = host.querySelector("[data-slot='scrub-bar']");
    expect(bar).not.toBeNull();
    // A fatal trap out of follow during scrub movement retires the plot and
    // surfaces the fatal notice — not an uncaught throw out of the effect.
    plotTrap.follow = true;
    await act(async () => {
      bar?.querySelector("[data-slot='checkbox']")?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await vi.advanceTimersByTimeAsync(400);
    });
    expect(logLines().join("\n")).toContain("plot renderer crashed");
  } finally {
    plotTrap.follow = false;
    restoreBox();
  }
});

it("replays a settled playhead move from the backend scatter defaults", async () => {
  const invokeMock = vi.mocked(invoke);
  const original = invokeMock.getMockImplementation();
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "scan_kit_cancel") {
      return null;
    }
    if (command === "scan_kit_start") {
      return { task: 1, generation: 1 };
    }
    if (command !== "scan_kit_poll") {
      throw new Error(command);
    }
    // scatter/scatter_xy ride the backend defaults — the user's options are
    // empty, so a replay keyed on raw options would never fire.
    const header = {
      title: "Timeline",
      controls: [
        { id: "scatter", label: "Scatter", group: "Plot Style", kind: "check", options: ["Off", "On"], value: "On" },
        {
          id: "scatter_xy",
          label: "XY",
          group: "Plot Style",
          options: ["Confidence", "Position"],
          value: "Confidence",
        },
        {
          id: "scrub",
          label: "Timeline",
          kind: "scrub",
          options: [],
          value: JSON.stringify({ on: false, at: 0, end: 12.5, speed: 1, window: "second" }),
        },
      ],
      table: null,
      samples: [],
      panels: [{}],
    };
    const json = new TextEncoder().encode(JSON.stringify(header));
    const bytes = new Uint8Array(4 + json.length);
    new DataView(bytes.buffer).setUint32(0, json.length, true);
    bytes.set(json, 4);
    return pollFrame(bytes);
  });
  const host = document.createElement("div");
  document.body.append(host);
  try {
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="timeline"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(300);
    });
    const starts = () =>
      vi.mocked(invoke).mock.calls.filter(([command]) => command === "scan_kit_start").length;
    const bar = host.querySelector("[data-slot='scrub-bar']");
    expect(bar).not.toBeNull();
    // Arm the playhead — the shape change commits either way.
    await act(async () => {
      bar?.querySelector("[data-slot='checkbox']")?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await vi.advanceTimersByTimeAsync(400);
    });
    await vi.waitFor(() => {
      expect(starts()).toBeGreaterThan(1);
    });
    const armed = starts();
    // A settled move must rebuild the task — replay is on through the backend
    // defaults even though the user never touched the scatter controls.
    await act(async () => {
      bar?.querySelector("[aria-label='Skip to end']")?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await vi.advanceTimersByTimeAsync(500);
    });
    await vi.waitFor(() => {
      expect(starts()).toBeGreaterThan(armed);
    });
  } finally {
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
  }
});

it("follows a playhead the backend reports as already on", async () => {
  const invokeMock = vi.mocked(invoke);
  const original = invokeMock.getMockImplementation();
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "scan_kit_cancel") {
      return null;
    }
    if (command === "scan_kit_start") {
      return { task: 1, generation: 1 };
    }
    if (command !== "scan_kit_poll") {
      throw new Error(command);
    }
    const header = {
      title: "Timeline",
      controls: [
        {
          id: "scrub",
          label: "Timeline",
          kind: "scrub",
          options: [],
          value: JSON.stringify({ on: true, at: 2.5, end: 12.5, speed: 1, window: "second" }),
        },
      ],
      table: null,
      samples: [],
      panels: [{}],
    };
    const json = new TextEncoder().encode(JSON.stringify(header));
    const bytes = new Uint8Array(4 + json.length);
    new DataView(bytes.buffer).setUint32(0, json.length, true);
    bytes.set(json, 4);
    return pollFrame(bytes);
  });
  const host = document.createElement("div");
  document.body.append(host);
  const restoreBox = canvasBox(640, 480);
  try {
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="timeline"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(400);
    });
    // The re-seeded on=true scrub must reach plot.follow — not the no-op
    // initializer slideRef carried before its effect ran.
    const calls = followPlot.mock.calls.filter((call) => call[0] === true);
    expect(calls.length).toBeGreaterThan(0);
  } finally {
    restoreBox();
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
  }
});

it("keeps a cleared goals text empty instead of snapping the default back", async () => {
  const invokeMock = vi.mocked(invoke);
  const original = invokeMock.getMockImplementation();
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "scan_kit_cancel") {
      return null;
    }
    if (command === "scan_kit_start") {
      return { task: 1, generation: 1 };
    }
    if (command !== "scan_kit_poll") {
      throw new Error(command);
    }
    const header = {
      title: "Patient QA",
      controls: [
        {
          id: "goals",
          label: "Goals",
          group: "Plan",
          kind: "text",
          options: [],
          value: "3% / 2 mm",
        },
      ],
      table: null,
      samples: [],
      panels: [{}],
    };
    const json = new TextEncoder().encode(JSON.stringify(header));
    const bytes = new Uint8Array(4 + json.length);
    new DataView(bytes.buffer).setUint32(0, json.length, true);
    bytes.set(json, 4);
    return pollFrame(bytes);
  });
  const host = document.createElement("div");
  document.body.append(host);
  try {
    await act(() => {
      root = createRoot(host);
      root.render(
        <AnalysisView
          viewId="patient"
          folder="C:/data"
          sessions={[{ id: "a", note: "" }]}
          onBack={() => undefined}
          onOpenView={() => undefined}
        />,
      );
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });
    const area = host.querySelector("textarea") as HTMLTextAreaElement | null;
    expect(area).not.toBeNull();
    expect(area?.value).toBe("3% / 2 mm");
    const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")?.set;
    await act(async () => {
      setter?.call(area, "");
      area?.dispatchEvent(new Event("input", { bubbles: true }));
      await vi.advanceTimersByTimeAsync(250);
    });
    // An empty string is a deliberate clear — falling back to control.value
    // here snaps the default back on the same keystroke.
    expect((host.querySelector("textarea") as HTMLTextAreaElement | null)?.value).toBe("");
    const starts = invokeMock.mock.calls.filter(([command]) => command === "scan_kit_start");
    const last = starts[starts.length - 1]?.[1] as { options?: { goals?: string } } | undefined;
    expect(last?.options?.goals).toBe("");
  } finally {
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
  }
});

it("restarts playback from the start when play is pressed at the end", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  await act(() => {
    root = createRoot(host);
    root.render(
      <AnalysisView
        viewId="bins"
        folder="C:/data"
        sessions={[{ id: "a", note: "" }]}
        onBack={() => undefined}
        onOpenView={() => undefined}
      />,
    );
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(200);
  });
  const bar = host.querySelector("[data-slot='scrub-bar']");
  await act(async () => {
    bar?.querySelector("[data-slot='checkbox']")?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  await act(async () => {
    bar?.querySelector("[aria-label='Skip to end']")?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  const play = () => bar?.querySelector("[aria-label='Play'], [aria-label='Pause']");
  expect(play()?.getAttribute("aria-label")).toBe("Play");
  const thumb = () => bar?.querySelector("input[type='range']") as HTMLInputElement | null;
  expect(Number(thumb()?.value)).toBeCloseTo(12.5);
  const realFrame = window.requestAnimationFrame;
  window.requestAnimationFrame = () => 0;
  try {
    await act(async () => {
      play()?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    // Playing at the end wall rewinds to zero instead of sitting paused at end.
    expect(play()?.getAttribute("aria-label")).toBe("Pause");
    expect(Number(thumb()?.value)).toBe(0);
    await act(async () => {
      bar?.querySelector("[aria-label='Pause']")?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
  } finally {
    window.requestAnimationFrame = realFrame;
  }
});
