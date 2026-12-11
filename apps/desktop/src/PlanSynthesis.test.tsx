import { createRoot, type Root } from "react-dom/client";
import { act } from "react";
import { afterEach, expect, it, vi } from "vitest";
import { invoke } from "@tauri-apps/api/core";

import { PlanSynthesis } from "./PlanSynthesis";

vi.mock("@tauri-apps/plugin-dialog", () => ({
  open: vi.fn(),
  save: vi.fn(),
}));

vi.mock("@/wasm/scan_kit_plot.js", () => ({
  default: async () => undefined,
  WebPlot: {
    create: async () => ({
      backend: () => "test",
      load: () => undefined,
      render: () => undefined,
      resize: () => undefined,
      pan: () => undefined,
      end_drag: () => undefined,
      zoom: () => undefined,
      reset: () => undefined,
      dose_key: () => false,
      free: () => undefined,
    }),
  },
}));

vi.mock("@tauri-apps/api/core", () => ({
  invoke: vi.fn(async (command: string) => {
    if (command === "scan_kit_plan_catalog") {
      return {
        save_dir: null,
        templates: [
          {
            id: "zero_field",
            name: "Zero Field",
            description: "Every spot at (0, 0) for each energy layer.",
            params: [
              {
                key: "selected_energies",
                label: "Energy Layers (MeV)",
                kind: "energy_multiselect",
                field_set: "energy",
                default: [70, 250],
                presets: [
                  { label: "Select All", energies: [70, 250] },
                  { label: "Whole MeV Steps", energies: [250] },
                  { label: "10 MeV Steps", energies: [70] },
                  { label: "Clear All", energies: [] },
                ],
              },
              {
                key: "spots_per_layer",
                label: "Spots per Layer (spots)",
                kind: "int",
                field_set: "geometry",
                default: 2,
              },
              {
                key: "center_x_mm",
                label: "Field Center (mm)",
                sub_label: "X",
                kind: "float",
                field_set: "geometry",
                default: 0,
              },
              {
                key: "center_y_mm",
                label: "Field Center Y (mm)",
                sub_label: "Y",
                row_partner: "center_x_mm",
                kind: "float",
                field_set: "geometry",
                default: 0,
              },
              {
                key: "fast_axis",
                label: "Fast Axis",
                kind: "button_group",
                field_set: "geometry",
                default: "x",
                choices: [
                  { value: "x", label: "X" },
                  { value: "y", label: "Y" },
                ],
              },
            ],
          },
        ],
      };
    }
    if (command === "scan_kit_plan_preview") {
      return new Uint8Array([1, 2, 3]);
    }
    if (command === "scan_kit_synthesize_plan") {
      return {
        summary: "1 layer · 2 spots · 0.04 MU total · est. 0.1 s delivery",
        filename: "ZeroField.csv",
        columns: ["#NO", "ENERGY(MeV)"],
        rows: [
          ["1", "250"],
          ["2", "250"],
        ],
        csv: "#NO,ENERGY(MeV),CURRENT(A),BEAM_SIZE(mm),X_POSITION(mm),Y_POSITION(mm),CHARGE_REQ(MU),VELOCITY(mm/s)\n1,250,1e-9,3.61,0,0,0.02,10\n2,250,1e-9,3.61,0,0,0.02,10\n",
        written: null,
      };
    }
    throw new Error(command);
  }),
}));

let root: Root | null = null;

afterEach(() => {
  act(() => {
    root?.unmount();
  });
  root = null;
  document.body.replaceChildren();
});

it("generates a plan from the catalog", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  await act(async () => {
    root = createRoot(host);
    root.render(<PlanSynthesis />);
  });
  const templateRow = [...document.body.querySelectorAll("button")].find((item) =>
    item.textContent?.includes("Zero Field"),
  );
  expect(templateRow?.textContent).toContain("Every spot at (0, 0)");
  expect(templateRow?.querySelector("svg")).toBeTruthy();
  expect(templateRow?.getAttribute("aria-pressed")).toBe("true");
  expect(document.body.textContent).toContain("Field Center");
  expect(document.body.textContent).not.toContain("Field Center Y");
  expect(document.body.textContent).not.toContain("Spots per Layer (spots)");
  const button = [...document.body.querySelectorAll("button")].find((item) => item.textContent?.includes("Generate"));
  expect(button?.querySelector("svg")).toBeTruthy();
  expect(document.body.textContent).toContain("Whole MeV");
  expect(document.body.textContent).toContain("10 MeV");
  expect(document.body.textContent).not.toContain("Whole MeV Steps");
  expect(document.body.textContent).not.toContain("Select All");
  const presetLabels = [...document.body.querySelectorAll("button")]
    .map((item) => item.textContent?.replace(/\s+/g, " ").trim() ?? "")
    .filter((label) => ["All", "None", "Whole MeV", "10 MeV"].includes(label));
  expect(presetLabels).toEqual(["All", "None", "Whole MeV", "10 MeV"]);
  const allLayers = [...document.body.querySelectorAll("button")].find((item) => item.textContent?.includes("All"));
  expect(allLayers?.querySelector("svg")).toBeTruthy();
  expect(allLayers?.getAttribute("aria-pressed")).toBe("true");
  await act(async () => {
    button?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  expect(invoke).toHaveBeenCalledWith(
    "scan_kit_synthesize_plan",
    expect.objectContaining({ template: "zero_field" }),
  );
  expect(document.body.textContent).toContain("2 spots");
  expect(invoke).toHaveBeenCalledWith(
    "scan_kit_plan_preview",
    expect.objectContaining({ csv: expect.stringContaining("CHARGE_REQ") }),
  );
  const handle = document.querySelector("[aria-label='Resize configuration']");
  const generate = [...document.body.querySelectorAll("button")].find((item) => item.textContent?.includes("Generate"));
  expect(handle?.nextElementSibling?.contains(generate ?? null)).toBe(true);
  expect(document.querySelector("[aria-label='Resize plan preview']")).toBeTruthy();
  expect(document.querySelector("canvas")).toBeTruthy();
});

it("does not stack a param browse dialog on an open save dialog", async () => {
  const dialog = await import("@tauri-apps/plugin-dialog");
  const openMock = vi.mocked(dialog.open);
  const saveMock = vi.mocked(dialog.save);
  openMock.mockReset();
  saveMock.mockReset();
  // A file-input template: the param Browse button must stay inert while
  // the save dialog is open.
  const original = vi.mocked(invoke).getMockImplementation();
  vi.mocked(invoke).mockImplementation(async (command: string, args?: Parameters<typeof invoke>[1]) => {
    if (command === "scan_kit_plan_catalog") {
      return {
        save_dir: null,
        templates: [
          {
            id: "dicom_rt_plan",
            name: "DICOM RT Plan",
            description: "Import spots from an RT ion plan.",
            params: [
              {
                key: "dicom_path",
                label: "RT Ion Plan",
                kind: "file_path",
                field_set: "source",
                default: "",
              },
            ],
          },
        ],
      };
    }
    return await original?.(command, args);
  });
  let release: (() => void) | null = null;
  saveMock.mockImplementation(
    () =>
      new Promise((resolve) => {
        release = () => resolve(null);
      }),
  );

  try {
    const host = document.createElement("div");
    document.body.append(host);
    await act(async () => {
      root = createRoot(host);
      root.render(<PlanSynthesis />);
    });
    const generate = [...document.body.querySelectorAll("button")].find((item) =>
      item.textContent?.includes("Generate"),
    );
    await act(async () => {
      generate?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    expect(document.body.textContent).toContain("2 spots");

    const browse = [...document.body.querySelectorAll("button")].find((item) => item.textContent === "Browse");
    expect(browse).toBeTruthy();
    const saveCsv = [...document.body.querySelectorAll("button")].find((item) =>
      item.textContent?.includes("Save CSV"),
    );
    await act(async () => {
      saveCsv?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    expect(saveMock).toHaveBeenCalledTimes(1);
    expect((browse as HTMLButtonElement).disabled).toBe(true);
    await act(async () => {
      browse?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    expect(openMock).not.toHaveBeenCalled();
  } finally {
    await act(async () => {
      release?.();
    });
    saveMock.mockReset();
    openMock.mockReset();
    if (original != null) {
      vi.mocked(invoke).mockImplementation(original);
    }
  }
});

it("clears a stale generate error when a parameter changes", async () => {
  const original = vi.mocked(invoke).getMockImplementation();
  vi.mocked(invoke).mockImplementation(async (command: string, args?: Parameters<typeof invoke>[1]) => {
    if (command === "scan_kit_synthesize_plan") {
      throw new Error("dose lattice is empty");
    }
    return await original?.(command, args);
  });
  const host = document.createElement("div");
  document.body.append(host);
  try {
    await act(async () => {
      root = createRoot(host);
      root.render(<PlanSynthesis />);
    });
    const generate = [...document.body.querySelectorAll("button")].find((item) =>
      item.textContent?.includes("Generate"),
    );
    await act(async () => {
      generate?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    expect(document.body.textContent).toContain("dose lattice is empty");
    const input = [...document.body.querySelectorAll("input")].find(
      (item) => item.type === "number" || item.inputMode === "decimal" || item.inputMode === "numeric",
    );
    expect(input).toBeTruthy();
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
    await act(async () => {
      setter?.call(input, "3");
      input?.dispatchEvent(new Event("input", { bubbles: true }));
    });
    expect(document.body.textContent).not.toContain("dose lattice is empty");
  } finally {
    if (original != null) {
      vi.mocked(invoke).mockImplementation(original);
    }
  }
});
