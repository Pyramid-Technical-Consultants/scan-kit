import { createRoot, type Root } from "react-dom/client";
import { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";

import { PhantomSynthesis } from "./PhantomSynthesis";

vi.mock("@tauri-apps/plugin-dialog", () => ({
  open: vi.fn(async () => "C:/out"),
}));

vi.mock("@tauri-apps/api/core", () => ({
  invoke: vi.fn(async (command: string) => {
    if (command === "scan_kit_phantom_catalog") {
      return {
        phantoms: [{ value: "slabs", label: "Water box, bone and lung slabs" }],
        positions: ["HFS"],
        energies: [120, 130, 140],
        defaults: {
          phantom: "slabs",
          position: "HFS",
          pixel: 2,
          slice: 2,
          energies: [140, 130, 120],
          gantry: 0,
          couch: 0,
          spot_pitch: 6,
          range_shifter_wet: 0,
          mu_per_spot: 0.02,
          fractions: 1,
        },
        save_dir: null,
      };
    }
    if (command === "scan_kit_phantom_preview") {
      return {
        summary: "CT 80×80×70 voxels at 2×2×2 mm; 3 layers, 75 spots, 1.5 MU per fraction.",
      };
    }
    if (command === "scan_kit_write_phantom") {
      return {
        status: "Wrote 70 CT slices, RTSTRUCT and RT Ion Plan to C:/out/synthetic_slabs.",
        folder: "C:/out/synthetic_slabs",
      };
    }
    throw new Error(command);
  }),
}));

let root: Root | null = null;

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  act(() => {
    root?.unmount();
  });
  root = null;
  document.body.replaceChildren();
  vi.useRealTimers();
});

it("writes a phantom study from the catalog defaults", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  await act(async () => {
    root = createRoot(host);
    root.render(<PhantomSynthesis />);
  });
  // The preview is debounced — let the timer fire before asserting.
  await act(async () => {
    await vi.advanceTimersByTimeAsync(300);
  });
  expect(document.body.textContent).toContain("CT 80×80×70");
  expect(document.body.textContent).toContain("Water box, bone and lung slabs");
  const button = [...document.body.querySelectorAll("button")].find((item) => item.textContent === "Write DICOM");
  expect(button).toBeTruthy();
  await act(async () => {
    button?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  const handle = document.querySelector("[aria-label='Resize configuration']");
  const write = [...document.body.querySelectorAll("button")].find((item) => item.textContent === "Write DICOM");
  expect(handle?.nextElementSibling?.contains(write ?? null)).toBe(true);
  expect(open).toHaveBeenCalled();
  expect(invoke).toHaveBeenCalledWith(
    "scan_kit_write_phantom",
    expect.objectContaining({
      parent: "C:/out",
      params: expect.objectContaining({ phantom: "slabs", energies: [140, 130, 120] }),
    }),
  );
  expect(document.body.textContent).toContain("Wrote 70 CT slices");
});

it("a cleared numeric field never ships 0 to the preview", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  await act(async () => {
    root = createRoot(host);
    root.render(<PhantomSynthesis />);
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(300);
  });
  const label = [...document.body.querySelectorAll("label")].find((item) =>
    item.textContent?.includes("Pixel Spacing"),
  );
  const field = label?.parentElement?.querySelector("input");
  expect(field).toBeTruthy();
  const before = vi
    .mocked(invoke)
    .mock.calls.filter(([command]) => command === "scan_kit_phantom_preview").length;
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
  await act(async () => {
    setter!.call(field, "");
    field!.dispatchEvent(new Event("input", { bubbles: true }));
    await vi.advanceTimersByTimeAsync(300);
  });
  // The mount-time preview alone would satisfy a bare not.toContain(0) —
  // prove a post-clear preview actually fired, then check its value.
  const previews = vi
    .mocked(invoke)
    .mock.calls.filter(([command]) => command === "scan_kit_phantom_preview")
    .map(([, args]) => (args as { params: { pixel?: unknown } }).params.pixel);
  expect(previews.length).toBeGreaterThan(before);
  expect(previews.slice(before)).not.toContain(0);
});
