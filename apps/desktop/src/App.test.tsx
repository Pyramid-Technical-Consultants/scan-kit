import { createRoot, type Root } from "react-dom/client";
import { act } from "react";
import { afterEach, expect, it, vi } from "vitest";
import { invoke } from "@tauri-apps/api/core";

const windowHooks = vi.hoisted(() => ({
  closeRequest: null as null | ((event: { preventDefault: () => void }) => Promise<void>),
  save: null as null | (() => void),
}));

vi.mock("@tauri-apps/api/core", () => ({
  invoke: vi.fn(async (command: string) => {
    if (command === "scan_kit_data_dirs") {
      return [];
    }
    if (command === "scan_kit_read_catalog") {
      return { locations: [], rows: [], exams: [], selected: [] };
    }
    if (command === "scan_kit_last_main_tab") {
      return null;
    }
    if (command === "scan_kit_window_geometry") {
      return { width: 1200, height: 800, x: 80, y: 80 };
    }
    if (command === "scan_kit_about") {
      return {
        title: "Scan Kit",
        product_line: "Scan Kit",
        description: "Dose review",
        source_lead: "",
        github_label: "Code",
        github_url: "https://example.com",
        maintainer: "",
        website_label: "Web",
        website_url: "https://example.com",
        support_lead: "",
        support_email: "a@example.com",
        copyright: "2026",
        license_lead: "",
        license_label: "MIT",
        license_url: "https://example.com",
        version: "2.0.0-dev",
        commit: "",
        third_party: [
          { name: "MCsquare — Monte Carlo material, beam, and scanner data", license: "Apache-2.0", attribution: "© UCLouvain" },
        ],
      };
    }
    return null;
  }),
}));

vi.mock("@tauri-apps/api/dpi", () => ({
  PhysicalSize: class PhysicalSize {
    constructor(public width: number, public height: number) {}
  },
  PhysicalPosition: class PhysicalPosition {
    constructor(public x: number, public y: number) {}
  },
}));

vi.mock("@tauri-apps/api/window", () => ({
  availableMonitors: async () => [{ position: { x: 0, y: 0 }, size: { width: 1920, height: 1080 } }],
  getCurrentWindow: () => ({
    isMinimized: async () => false,
    isMaximized: async () => false,
    isFullscreen: async () => false,
    outerSize: async () => ({ width: 1200, height: 800 }),
    innerSize: async () => ({ width: 1184, height: 761 }),
    outerPosition: async () => ({ x: 80, y: 80 }),
    setSize: async () => {},
    setPosition: async () => {},
    close: async () => {},
    destroy: async () => {},
    onResized: async (save: () => void) => {
      windowHooks.save = save;
      return () => {};
    },
    onMoved: async () => () => {},
    onCloseRequested: async (handler: (event: { preventDefault: () => void }) => Promise<void>) => {
      windowHooks.closeRequest = handler;
      return () => {};
    },
  }),
}));

vi.mock("@tauri-apps/plugin-dialog", () => ({
  open: vi.fn(async () => null),
}));

vi.mock("@/wasm/scan_kit_plot.js", () => ({
  default: async () => undefined,
  WebPlot: { create: async () => ({}) },
}));

const gridHooks = vi.hoisted(() => ({
  editor: null as null | {
    onCellActivated: (cell: readonly [number, number]) => void;
    onCellEdited: (cell: readonly [number, number], value: { kind: string; data: string }) => void;
    onCellContextMenu: (
      cell: readonly [number, number],
      event: {
        preventDefault: () => void;
        bounds: { x: number; y: number };
        localEventX: number;
        localEventY: number;
      },
    ) => void;
  },
}));

vi.mock("@glideapps/glide-data-grid", () => ({
  DataEditor: (props: object) => {
    gridHooks.editor = props as never;
    return null;
  },
  GridCellKind: { Text: "text", Boolean: "boolean" },
  emptyGridSelection: { current: null, columns: { items: [] }, rows: { items: [] } },
  getDefaultTheme: () => ({}),
  CompactSelection: { empty: () => ({ items: [] }) },
}));

import App from "./App";

let root: Root | null = null;

afterEach(() => {
  act(() => {
    root?.unmount();
  });
  root = null;
});

// [req:SK-SFTW-015]
it("mounts the shell, switches tabs, and opens About", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  await act(async () => {
    root?.render(<App />);
  });
  expect(host.textContent).toContain("Add a data location to list sessions.");
  const press = (key: string, init: KeyboardEventInit = {}) => {
    window.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true, ...init }));
  };
  await act(async () => {
    press("Escape");
    press("F5");
    press("o", { ctrlKey: true });
    press("q", { ctrlKey: true });
    press("1", { ctrlKey: true });
    press("6", { ctrlKey: true });
    press("z", { ctrlKey: true });
    press("y", { ctrlKey: true });
    press("Z", { ctrlKey: true, shiftKey: true });
    press("Escape", { repeat: true });
    const input = document.createElement("input");
    document.body.append(input);
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "o", ctrlKey: true, bubbles: true }));
    input.remove();
  });
  expect(host.textContent).toContain("Console, warnings, and uncaught errors");
  await act(async () => {
    press("1", { ctrlKey: true });
  });
  const exams = [...document.body.querySelectorAll("button")].find((item) => item.textContent === "Exams");
  await act(async () => {
    exams?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  expect(host.textContent).toContain("Add a data location to list exams.");
  const locations = [...document.body.querySelectorAll("button")].find((item) => item.textContent === "Locations");
  await act(async () => {
    locations?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  vi.useFakeTimers();
  try {
    windowHooks.save?.();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(450);
      await windowHooks.closeRequest?.({ preventDefault() {} });
    });
  } finally {
    vi.useRealTimers();
  }
  const help = [...document.body.querySelectorAll("button")].find((item) => item.textContent?.includes("Help"));
  await act(async () => {
    help?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  const about = [...document.body.querySelectorAll("[role='menuitem'], [role='menu'] *")].find((item) =>
    item.textContent?.includes("About"),
  );
  await act(async () => {
    about?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  expect(document.body.textContent).toContain("Third-party software and data");
  expect(document.body.textContent).toContain("MCsquare — Monte Carlo material, beam, and scanner data");
});

// A trashed session must not keep its undo entry — a later Ctrl+Z would
// rewrite a note onto a ghost row.
it("drops the undo entry of a trashed session", async () => {
  const invokeMock = vi.mocked(invoke);
  const original = invokeMock.getMockImplementation();
  const libraryRow = {
    session_id: "s1",
    folder_id: "f1",
    library: "C:/data",
    storage_path: "C:/data/s1",
    selected: false,
    note: "",
    date: "date",
    date_iso: "2020-01-02",
    mu: "1",
    mu_value: 1,
    extent: "2",
    extent_value: 2,
    layers: "3",
    layers_value: 3,
    time: "4",
    time_value: 4,
    room: "5",
    room_value: 5,
    config: "cfg",
  };
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "scan_kit_data_dirs") {
      return ["C:/data"];
    }
    if (command === "scan_kit_read_catalog") {
      return { locations: ["C:/data"], rows: [libraryRow], exams: [], selected: [] };
    }
    if (command === "scan_kit_last_main_tab") {
      return null;
    }
    if (command === "scan_kit_window_geometry") {
      return { width: 1200, height: 800, x: 80, y: 80 };
    }
    if (command === "scan_kit_about") {
      return null;
    }
    if (command === "scan_kit_start") {
      throw new Error("no indexing in this test");
    }
    if (command === "scan_kit_session_storage_paths") {
      return { paths: ["C:/data/s1/session.zip"] };
    }
    if (command === "scan_kit_trash_session") {
      return { removed: 1, errors: [] };
    }
    if (command === "scan_kit_set_note") {
      return null;
    }
    return null;
  });
  const host = document.createElement("div");
  document.body.append(host);
  const rectSpy = vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(
    () =>
      ({
        x: 0, y: 0, left: 0, top: 0, right: 800, bottom: 600,
        width: 800, height: 600,
        toJSON() { return {}; },
      }) as DOMRect,
  );
  try {
    root = createRoot(host);
    const shell = root;
    await act(async () => {
      shell.render(<App />);
    });
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50));
    });
    expect(gridHooks.editor).not.toBeNull();
    // Edit the note — this pushes the undo entry and writes once.
    await act(async () => {
      gridHooks.editor?.onCellActivated([9, 0]);
      gridHooks.editor?.onCellEdited([9, 0], { kind: "text", data: "hello" });
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    const writes = () => invokeMock.mock.calls.filter(([command]) => command === "scan_kit_set_note");
    expect(writes()).toHaveLength(1);
    // Trash the session through the context menu and the confirmation dialog.
    await act(async () => {
      gridHooks.editor?.onCellContextMenu([1, 0], {
        preventDefault() {},
        bounds: { x: 10, y: 10 },
        localEventX: 1,
        localEventY: 1,
      });
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    const item = [...document.body.querySelectorAll("[role='menuitem'], [data-slot='dropdown-menu-item']")].find(
      (node) => node.textContent?.includes("Recycle Bin"),
    );
    expect(item).toBeDefined();
    await act(async () => {
      item?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await new Promise((resolve) => setTimeout(resolve, 50));
    });
    const confirm = [...document.body.querySelectorAll("button")].find(
      (node) => node.textContent === "Move to Recycle Bin",
    );
    expect(confirm).toBeDefined();
    await act(async () => {
      confirm?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await new Promise((resolve) => setTimeout(resolve, 50));
    });
    expect(invokeMock.mock.calls.filter(([command]) => command === "scan_kit_trash_session")).toHaveLength(1);
    // Undo must not rewrite the note — the trashed session's entry is gone.
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "z", ctrlKey: true, bubbles: true, cancelable: true }));
      await new Promise((resolve) => setTimeout(resolve, 50));
    });
    expect(writes()).toHaveLength(1);
  } finally {
    rectSpy.mockRestore();
    gridHooks.editor = null;
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
  }
});

// Note undo rewrites session files — it must be gated to the Sessions
// catalog of Data Analysis, or Ctrl+Z on another tab silently writes
// off-screen.
it("does not undo a note edit from the Exams tab", async () => {
  const invokeMock = vi.mocked(invoke);
  const original = invokeMock.getMockImplementation();
  const libraryRow = {
    session_id: "s1",
    folder_id: "f1",
    library: "C:/data",
    storage_path: "C:/data/s1",
    selected: false,
    note: "",
    date: "date",
    date_iso: "2020-01-02",
    mu: "1",
    mu_value: 1,
    extent: "2",
    extent_value: 2,
    layers: "3",
    layers_value: 3,
    time: "4",
    time_value: 4,
    room: "5",
    room_value: 5,
    config: "cfg",
  };
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "scan_kit_data_dirs") {
      return ["C:/data"];
    }
    if (command === "scan_kit_read_catalog") {
      return { locations: ["C:/data"], rows: [libraryRow], exams: [], selected: [] };
    }
    if (command === "scan_kit_last_main_tab") {
      return null;
    }
    if (command === "scan_kit_window_geometry") {
      return { width: 1200, height: 800, x: 80, y: 80 };
    }
    if (command === "scan_kit_about") {
      return null;
    }
    if (command === "scan_kit_start") {
      throw new Error("no indexing in this test");
    }
    if (command === "scan_kit_set_note") {
      return null;
    }
    return null;
  });
  const host = document.createElement("div");
  document.body.append(host);
  const rectSpy = vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(
    () =>
      ({
        x: 0, y: 0, left: 0, top: 0, right: 800, bottom: 600,
        width: 800, height: 600,
        toJSON() { return {}; },
      }) as DOMRect,
  );
  try {
    root = createRoot(host);
    const shell = root;
    await act(async () => {
      shell.render(<App />);
    });
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50));
    });
    expect(gridHooks.editor).not.toBeNull();
    await act(async () => {
      gridHooks.editor?.onCellActivated([9, 0]);
      gridHooks.editor?.onCellEdited([9, 0], { kind: "text", data: "hello" });
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    const writes = () => invokeMock.mock.calls.filter(([command]) => command === "scan_kit_set_note");
    expect(writes()).toHaveLength(1);
    const exams = [...document.body.querySelectorAll("button")].find((item) => item.textContent === "Exams");
    await act(async () => {
      exams?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    expect(host.textContent).toContain("No DICOM exams in the saved locations.");
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "z", ctrlKey: true, bubbles: true, cancelable: true }));
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "y", ctrlKey: true, bubbles: true, cancelable: true }));
      await new Promise((resolve) => setTimeout(resolve, 50));
    });
    expect(writes()).toHaveLength(1);
  } finally {
    rectSpy.mockRestore();
    gridHooks.editor = null;
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
  }
});

// setSize takes inner dimensions - persisting outerSize would grow the
// window by the frame thickness on every restart.
it("persists the inner window size, not the outer frame", async () => {
  const invokeMock = vi.mocked(invoke);
  const original = invokeMock.getMockImplementation();
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "scan_kit_data_dirs") {
      return [];
    }
    if (command === "scan_kit_read_catalog") {
      return { locations: [], rows: [], exams: [], selected: [] };
    }
    if (command === "scan_kit_last_main_tab") {
      return null;
    }
    if (command === "scan_kit_window_geometry") {
      return { width: 1200, height: 800, x: 80, y: 80 };
    }
    if (command === "scan_kit_start") {
      throw new Error("no indexing in this test");
    }
    return null;
  });
  const host = document.createElement("div");
  document.body.append(host);
  try {
    root = createRoot(host);
    await act(async () => {
      root?.render(<App />);
    });
    vi.useFakeTimers();
    try {
      windowHooks.save?.();
      await act(async () => {
        await vi.advanceTimersByTimeAsync(450);
      });
    } finally {
      vi.useRealTimers();
    }
    const writes = invokeMock.mock.calls.filter(([command]) => command === "scan_kit_set_window_geometry");
    expect(writes.length).toBeGreaterThan(0);
    const geometry = writes[writes.length - 1][1] as { width: number; height: number };
    expect(geometry.width).toBe(1184);
    expect(geometry.height).toBe(761);
  } finally {
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
  }
});

// The Edit menu must not offer note rewrites the keyboard handler would
// refuse - same flag, same gate.
it("disables Edit menu undo on the Exams catalog even with an undo entry", async () => {
  const invokeMock = vi.mocked(invoke);
  const original = invokeMock.getMockImplementation();
  const libraryRow = {
    session_id: "s1",
    folder_id: "f1",
    library: "C:/data",
    storage_path: "C:/data/s1",
    selected: false,
    note: "",
    date: "date",
    date_iso: "2020-01-02",
    mu: "1",
    mu_value: 1,
    extent: "2",
    extent_value: 2,
    layers: "3",
    layers_value: 3,
    time: "4",
    time_value: 4,
    room: "5",
    room_value: 5,
    config: "cfg",
  };
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "scan_kit_data_dirs") {
      return ["C:/data"];
    }
    if (command === "scan_kit_read_catalog") {
      return { locations: ["C:/data"], rows: [libraryRow], exams: [], selected: [] };
    }
    if (command === "scan_kit_last_main_tab") {
      return null;
    }
    if (command === "scan_kit_window_geometry") {
      return { width: 1200, height: 800, x: 80, y: 80 };
    }
    if (command === "scan_kit_start") {
      throw new Error("no indexing in this test");
    }
    return null;
  });
  const host = document.createElement("div");
  document.body.append(host);
  const rectSpy = vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(
    () =>
      ({
        x: 0, y: 0, left: 0, top: 0, right: 800, bottom: 600,
        width: 800, height: 600,
        toJSON() { return {}; },
      }) as DOMRect,
  );
  try {
    root = createRoot(host);
    const shell = root;
    await act(async () => {
      shell.render(<App />);
    });
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50));
    });
    await act(async () => {
      gridHooks.editor?.onCellActivated([9, 0]);
      gridHooks.editor?.onCellEdited([9, 0], { kind: "text", data: "hello" });
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    const editItem = (label: string) =>
      [...document.body.querySelectorAll("[role='menuitem'], [data-slot='menubar-item']")].find(
        (node) => node.textContent?.includes(label),
      );
    const openEdit = async () => {
      const edit = [...document.body.querySelectorAll("button")].find((item) => item.textContent?.includes("Edit"));
      await act(async () => {
        edit?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
        await new Promise((resolve) => setTimeout(resolve, 20));
      });
    };
    await openEdit();
    const undoOnSessions = editItem("Undo");
    expect(undoOnSessions).toBeDefined();
    const enabledOnSessions =
      undoOnSessions?.getAttribute("aria-disabled") !== "true" &&
      (undoOnSessions as HTMLElement)?.dataset.disabled === undefined;
    expect(enabledOnSessions).toBe(true);
    await act(async () => {
      document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    });
    const exams = [...document.body.querySelectorAll("button")].find((item) => item.textContent === "Exams");
    await act(async () => {
      exams?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    await openEdit();
    const undoOnExams = editItem("Undo");
    expect(undoOnExams).toBeDefined();
    const disabled =
      undoOnExams?.getAttribute("aria-disabled") === "true" ||
      (undoOnExams as HTMLElement)?.dataset.disabled !== undefined;
    expect(disabled).toBe(true);
  } finally {
    rectSpy.mockRestore();
    gridHooks.editor = null;
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
  }
});

// File -> Refresh Sessions must match F5 - every saved location re-indexes,
// not only the first.
it("refreshes every saved location from the File menu", async () => {
  const invokeMock = vi.mocked(invoke);
  const original = invokeMock.getMockImplementation();
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "scan_kit_data_dirs") {
      return ["C:/d1", "C:/d2"];
    }
    if (command === "scan_kit_read_catalog") {
      return { locations: ["C:/d1", "C:/d2"], rows: [], exams: [], selected: [] };
    }
    if (command === "scan_kit_last_main_tab") {
      return null;
    }
    if (command === "scan_kit_window_geometry") {
      return { width: 1200, height: 800, x: 80, y: 80 };
    }
    if (command === "scan_kit_start") {
      return { task: 1, generation: 1 };
    }
    if (command === "scan_kit_poll") {
      throw new Error("stop the task");
    }
    if (command === "scan_kit_cancel") {
      return null;
    }
    return null;
  });
  const host = document.createElement("div");
  document.body.append(host);
  try {
    root = createRoot(host);
    await act(async () => {
      root?.render(<App />);
    });
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50));
    });
    const file = [...document.body.querySelectorAll("button")].find((item) => item.textContent?.includes("File"));
    await act(async () => {
      file?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    const refresh = [...document.body.querySelectorAll("[role='menuitem'], [data-slot='menubar-item']")].find(
      (node) => node.textContent?.includes("Refresh Sessions"),
    );
    expect(refresh).toBeDefined();
    const disabled =
      refresh?.getAttribute("aria-disabled") === "true" ||
      (refresh as HTMLElement)?.dataset.disabled !== undefined;
    expect(disabled).toBe(false);
    invokeMock.mock.calls.length = 0;
    await act(async () => {
      refresh?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await new Promise((resolve) => setTimeout(resolve, 100));
    });
    const paths = invokeMock.mock.calls
      .filter(([command]) => command === "scan_kit_start")
      .map(([, args]) => (args as { path?: string })?.path);
    expect(paths).toContain("C:/d1");
    expect(paths).toContain("C:/d2");
  } finally {
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
  }
});

// Expired remote credentials must open the password dialog like indexing
// does — a raw "authentication required" toast leaves the user stuck, and
// rolling back the optimistic checkmark loses the selection they just made.
it("opens the password dialog when session selection hits expired credentials", async () => {
  const invokeMock = vi.mocked(invoke);
  const original = invokeMock.getMockImplementation();
  const libraryRow = {
    session_id: "s1",
    folder_id: "f1",
    library: "C:/data",
    storage_path: "C:/data/s1",
    selected: false,
    note: "",
    date: "date",
    date_iso: "2020-01-02",
    mu: "1",
    mu_value: 1,
    extent: "2",
    extent_value: 2,
    layers: "3",
    layers_value: 3,
    time: "4",
    time_value: 4,
    room: "5",
    room_value: 5,
    config: "cfg",
  };
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "scan_kit_data_dirs") {
      return ["C:/data"];
    }
    if (command === "scan_kit_read_catalog") {
      return { locations: ["C:/data"], rows: [libraryRow], exams: [], selected: [] };
    }
    if (command === "scan_kit_last_main_tab") {
      return null;
    }
    if (command === "scan_kit_window_geometry") {
      return { width: 1200, height: 800, x: 80, y: 80 };
    }
    if (command === "scan_kit_about") {
      return null;
    }
    if (command === "scan_kit_start") {
      throw new Error("no indexing in this test");
    }
    if (command === "scan_kit_select_sessions") {
      throw new Error("authentication required: credentials expired");
    }
    return null;
  });
  const host = document.createElement("div");
  document.body.append(host);
  const rectSpy = vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(
    () =>
      ({
        x: 0, y: 0, left: 0, top: 0, right: 800, bottom: 600,
        width: 800, height: 600,
        toJSON() { return {}; },
      }) as DOMRect,
  );
  try {
    root = createRoot(host);
    const shell = root;
    await act(async () => {
      shell.render(<App />);
    });
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50));
    });
    const shots = (window as unknown as { __scanKitShots?: { selectSessions?: (ids: string[]) => void } })
      .__scanKitShots;
    expect(shots?.selectSessions).toBeDefined();
    await act(async () => {
      shots?.selectSessions?.(["s1"]);
      await new Promise((resolve) => setTimeout(resolve, 30));
    });
    const writes = invokeMock.mock.calls.filter(([command]) => command === "scan_kit_select_sessions");
    expect(writes).toHaveLength(1);
    expect(writes[0][1]).toMatchObject({ path: "C:/data", sessionIds: ["f1"] });
    // The password dialog opens for the failing root instead of a bare toast.
    expect(document.body.textContent).toContain("needs a password");
    expect(document.body.textContent).toContain("Password");
    // The optimistic local selection stays checked — no rollback.
    const cell = (
      gridHooks.editor as unknown as {
        getCellContent?: (cell: readonly [number, number]) => { data?: unknown };
      }
    )?.getCellContent?.([0, 0]);
    expect(cell?.data).toBe(true);
  } finally {
    rectSpy.mockRestore();
    gridHooks.editor = null;
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
  }
});
