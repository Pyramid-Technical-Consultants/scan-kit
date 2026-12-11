import { createRoot, type Root } from "react-dom/client";
import { act } from "react";
import { afterEach, expect, it, vi } from "vitest";

import { FormTree, type FormNode } from "./ConfigForm";

type EditorProps = {
  width: number;
  height: number;
  rowHeight?: number;
  headerHeight?: number;
  columns: Array<{ title: string; readonly?: boolean }>;
};

let editor: EditorProps | null = null;

vi.mock("@glideapps/glide-data-grid", () => ({
  DataEditor: (props: EditorProps) => {
    editor = props;
    return null;
  },
  GridCellKind: { Text: "text" },
  getDefaultTheme: () => ({}),
}));

let root: Root | null = null;

const table: FormNode = {
  kind: "table",
  id: "sigma",
  title: "Sigmas",
  columns: [{ name: "K0", label: "K0" }],
  rows: [
    ["3.0"],
    ["4.0"],
  ],
};

const fields: FormNode = {
  kind: "fields",
  fields: [
    { id: "0@type", label: "Type", kind: "string", value: "device" },
    { id: "0@version", label: "Version", kind: "int", value: "1" },
    { id: "0@flag", label: "Flag", kind: "bool", value: "true" },
  ],
};

afterEach(() => {
  act(() => {
    root?.unmount();
  });
  root = null;
  editor = null;
  document.body.replaceChildren();
  vi.restoreAllMocks();
});

function mount(nodes: FormNode[], disabled: boolean, host: HTMLElement) {
  root ??= createRoot(host);
  root.render(
    <FormTree nodes={nodes} hideUnused={false} disabled={disabled} onField={() => {}} onCell={() => {}} />,
  );
}

// gridHeight budgets 36px of header + 28px rows — without explicit dims the
// DataEditor falls back to its own defaults and clips differently.
it("passes the 28px row / 36px header dims gridHeight assumes", async () => {
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(640);
  const host = document.createElement("div");
  document.body.append(host);
  await act(async () => {
    mount([table], false, host);
  });
  expect(editor).not.toBeNull();
  expect(editor?.rowHeight).toBe(28);
  expect(editor?.headerHeight).toBe(36);
});

// changeField/changeCell drop edits while busy || opening — the controls
// must look disabled too, or the user types into a void.
it("disables inputs, checkboxes, and grid columns while disabled", async () => {
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(640);
  const host = document.createElement("div");
  document.body.append(host);
  await act(async () => {
    mount([fields, table], false, host);
  });
  const inputs = [...document.body.querySelectorAll("[data-slot='input']")];
  expect(inputs.length).toBeGreaterThan(0);
  expect(inputs.every((input) => !(input as HTMLInputElement).disabled)).toBe(true);
  expect(editor?.columns.every((column) => column.readonly !== true)).toBe(true);
  const boxDisabled = (el: Element | null) =>
    el?.hasAttribute("disabled") === true ||
    el?.getAttribute("aria-disabled") === "true" ||
    (el as HTMLElement | null)?.dataset.disabled !== undefined;
  const box = document.querySelector("[data-slot='checkbox']");
  expect(boxDisabled(box)).toBe(false);

  await act(async () => {
    mount([fields, table], true, host);
  });
  const locked = [...document.body.querySelectorAll("[data-slot='input']")];
  expect(locked.length).toBeGreaterThan(0);
  expect(locked.every((input) => (input as HTMLInputElement).disabled)).toBe(true);
  expect(boxDisabled(document.querySelector("[data-slot='checkbox']"))).toBe(true);
  expect(editor?.columns.every((column) => column.readonly === true)).toBe(true);
});
