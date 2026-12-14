import { createRoot, type Root } from "react-dom/client";
import { act } from "react";
import { afterEach, expect, it, vi } from "vitest";
import { invoke } from "@tauri-apps/api/core";

import { ConfigTuning, fieldBoxClass, sourceColumn } from "./ConfigTuning";

vi.mock("@tauri-apps/plugin-dialog", () => ({
  open: vi.fn(),
  save: vi.fn(),
}));

vi.mock("@tauri-apps/api/core", () => ({
  invoke: vi.fn(async (command: string) => {
    if (command === "scan_kit_config_catalog") {
      return {
        config_dir: "C:/config",
        hide_unused: false,
        workflows: [
          {
            id: "sigma_tuning",
            name: "Sigma Tuning",
            description: "Fit spot-size factors to session data",
            sessions: true,
            params: [
              {
                key: "sigma_tolerance_percent",
                label: "Sigma Tolerance (%)",
                kind: "float",
                default: 20,
              },
            ],
          },
          {
            id: "config_diff",
            name: "Config Diff",
            description: "Diff all config files against selected sessions",
            sessions: true,
            diff: true,
            params: [],
          },
        ],
      };
    }
    if (command === "scan_kit_config_open") {
      return { path: "C:/config", files: ["devices.xml"], hide_unused: false };
    }
    if (command === "scan_kit_config_form") {
      return {
        path: "C:/config/devices.xml",
        xml: "<devices/>",
        integrity: { status: "HASH_FILE_NOT_EXIST", label: "No .md5 sidecar" },
        form: {
          root: "devices",
          nodes: [
            {
              kind: "fields",
              fields: [
                {
                  id: "0@type",
                  label: "Type",
                  kind: "string",
                  value: "device",
                  dead: false,
                },
                {
                  id: "0@version",
                  label: "Version",
                  kind: "int",
                  value: "1",
                  dead: false,
                },
              ],
            },
            {
              kind: "section",
              title: "IC 1 X",
              collapsible: true,
              nodes: [
                {
                  kind: "table",
                  id: "sigma",
                  title: "Beam sigma conversions (72 rows)",
                  columns: [{ name: "K0", label: "K0" }],
                  rows: [["3.002"]],
                },
              ],
            },
          ],
        },
      };
    }
    if (command === "scan_kit_config_diff") {
      return {
        base: "C:/config",
        edited: "map2map/devices.xml",
        summary: "sess: 1 of 2 differ",
        warnings: [],
        sessions: [
          {
            id: "sess",
            root: "C:/data/sess/config",
            files: [
              {
                rel: "map2map/devices.xml",
                status: "changed",
                edited: true,
                adds: 1,
                dels: 1,
                lines: [
                  { kind: "del", old_no: 1, text: "<a/>" },
                  { kind: "add", new_no: 1, text: "<b/>" },
                ],
              },
              { rel: "nozzle/n.json", status: "same", adds: 0, dels: 0, lines: [] },
            ],
          },
          {
            id: "other",
            warning: "No config/ tree in session other.",
            files: [],
          },
        ],
        changed: false,
        columns: [],
        rows: [],
      };
    }
    if (command === "scan_kit_config_tune") {
      return {
        xml: "<devices/>",
        form: { root: "devices", nodes: [] },
        summary: "Updated 1 beam_sigma band(s) from sess. Save the configuration to write devices.xml.",
        warnings: [],
        columns: ["Device", "K0 After"],
        rows: [[{ text: "IC_1_X" }, { text: "5.05", tone: "change" }]],
        changed: true,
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
  vi.useRealTimers();
  vi.restoreAllMocks();
});

it("previews a tune, then applies it after confirmation", async () => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  const confirm = vi.fn(() => true);
  window.confirm = confirm;

  const host = document.createElement("div");
  document.body.append(host);
  await act(async () => {
    root = createRoot(host);
    root.render(
      <ConfigTuning active folder="C:/data" sessions={[{ id: "sess", note: "" }]} selectedIds={["sess"]} />,
    );
  });
  expect(document.body.textContent).toContain("Fit spot-size factors");
  expect(document.querySelector("[aria-label='No .md5 sidecar']")).toBeTruthy();
  const version = [...document.querySelectorAll("[data-slot=field]")].find((node) =>
    node.textContent?.includes("Version"),
  );
  expect(version?.className).toContain("w-28");
  expect(document.querySelector("summary")).toBeNull();
  expect(document.body.textContent).not.toContain("Beam sigma");
  const chamber = [...document.body.querySelectorAll("button")].find((item) => item.textContent?.includes("IC 1 X"));
  expect(chamber?.getAttribute("aria-expanded")).toBe("false");
  await act(async () => {
    chamber?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  expect(document.body.textContent).toContain("Beam sigma");
  await act(async () => {
    await vi.advanceTimersByTimeAsync(200);
  });
  expect(invoke).toHaveBeenCalledWith(
    "scan_kit_config_open",
    expect.objectContaining({ dataDir: "C:/data", sessionId: "sess" }),
  );
  expect(invoke).toHaveBeenCalledWith(
    "scan_kit_config_tune",
    expect.objectContaining({
      workflow: "sigma_tuning",
      dataDir: "C:/data",
      sessionIds: ["sess"],
    }),
  );
  expect(document.body.textContent).toContain("Updated 1 beam_sigma");
  const handle = document.querySelector("[aria-label='Resize configuration']");
  const previewHandle = document.querySelector("[aria-label='Resize preview']");
  const apply = [...document.body.querySelectorAll("button")].find((item) => item.textContent === "Apply");
  const save = document.querySelector("[aria-label='Save folder']");
  expect(apply).toBeTruthy();
  expect(handle?.previousElementSibling?.contains(save ?? null)).toBe(true);
  expect(handle?.nextElementSibling?.contains(save ?? null)).toBe(false);
  expect(handle?.nextElementSibling?.contains(apply ?? null)).toBe(false);
  expect(previewHandle?.nextElementSibling?.contains(apply ?? null)).toBe(true);
  expect(previewHandle?.previousElementSibling?.contains(apply ?? null)).toBe(false);
  const tuneCalls = vi.mocked(invoke).mock.calls.filter((call) => call[0] === "scan_kit_config_tune").length;
  await act(async () => {
    apply?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  expect(confirm).toHaveBeenCalledWith(expect.stringContaining("beam sigma K0"));
  expect(vi.mocked(invoke).mock.calls.filter((call) => call[0] === "scan_kit_config_tune").length).toBe(tuneCalls);
  expect(document.body.textContent).not.toContain("Version");
  vi.useRealTimers();
});

it("keeps decimal input text long enough to commit 1.05", async () => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  const host = document.createElement("div");
  document.body.append(host);
  await act(async () => {
    root = createRoot(host);
    root.render(
      <ConfigTuning active folder="C:/data" sessions={[{ id: "sess", note: "" }]} selectedIds={["sess"]} />,
    );
  });
  const input = document.querySelector<HTMLInputElement>("[data-slot=input][inputmode=decimal]");
  expect(input).toBeTruthy();
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
  const edit = async (value: string) => {
    await act(async () => {
      setter.call(input!, value);
      input!.dispatchEvent(new Event("input", { bubbles: true }));
    });
  };
  await edit("");
  for (const digit of "1.05") {
    await edit(`${input!.value}${digit}`);
  }
  expect(input!.value).toBe("1.05");
  await act(async () => {
    await vi.advanceTimersByTimeAsync(250);
  });
  const calls = vi.mocked(invoke).mock.calls.filter((call) => call[0] === "scan_kit_config_tune");
  expect(calls.length).toBeGreaterThan(0);
  expect(calls[calls.length - 1]?.[1]).toEqual(
    expect.objectContaining({
      params: expect.objectContaining({ sigma_tolerance_percent: 1.05 }),
    }),
  );
  vi.useRealTimers();
});

it("coalesces superseded previews instead of piling up backend jobs", async () => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  // The first tune invoke stays pending — while it does, a superseding
  // request must queue, not start a second uninterruptible backend job.
  const original = vi.mocked(invoke).getMockImplementation();
  let tuneCalls = 0;
  let releaseFirst: (() => void) | null = null;
  const tuneResult = {
    xml: "<devices/>",
    form: { root: "devices", nodes: [] },
    summary: "",
    warnings: [],
    columns: [],
    rows: [],
    changed: false,
  };
  vi.mocked(invoke).mockImplementation(async (command: string, args?: Parameters<typeof invoke>[1]) => {
    if (command === "scan_kit_config_tune") {
      tuneCalls += 1;
      if (tuneCalls === 1) {
        return await new Promise((resolve) => {
          releaseFirst = () => resolve(tuneResult);
        });
      }
      return tuneResult;
    }
    return await original?.(command, args);
  });

  const host = document.createElement("div");
  document.body.append(host);
  let local: Root | null = null;
  await act(async () => {
    local = createRoot(host);
    local.render(
      <ConfigTuning active folder="C:/data" sessions={[{ id: "sess", note: "" }]} selectedIds={["sess"]} />,
    );
  });
  const chamber = [...document.body.querySelectorAll("button")].find((item) => item.textContent?.includes("IC 1 X"));
  await act(async () => {
    chamber?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(250);
  });
  expect(tuneCalls).toBe(1);
  // Supersede: a different selection is a new preview request while the
  // first backend job is still running.
  await act(async () => {
    local?.render(
      <ConfigTuning
        active
        folder="C:/data"
        sessions={[
          { id: "sess", note: "" },
          { id: "other", note: "" },
        ]}
        selectedIds={["sess", "other"]}
      />,
    );
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(400);
  });
  // Still one: the superseding request queued instead of piling on.
  expect(tuneCalls).toBe(1);
  // Once the first job settles, the latest request runs — not the
  // superseded intermediate state, just one more job.
  await act(async () => {
    releaseFirst?.();
    await vi.advanceTimersByTimeAsync(50);
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(400);
  });
  expect(tuneCalls).toBe(2);
  await act(async () => {
    local?.unmount();
  });
});

it("diffs the loaded config against each selected session", async () => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  const host = document.createElement("div");
  document.body.append(host);
  await act(async () => {
    root = createRoot(host);
    root.render(
      <ConfigTuning
        active
        folder="C:/data"
        sessions={[{ id: "sess", note: "" }, { id: "other", note: "" }]}
        selectedIds={["sess", "other"]}
      />,
    );
  });
  const diff = [...document.body.querySelectorAll("button")].find((item) =>
    item.textContent?.includes("Config Diff"),
  );
  await act(async () => {
    diff?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    await vi.advanceTimersByTimeAsync(200);
  });
  expect(invoke).toHaveBeenCalledWith(
    "scan_kit_config_diff",
    expect.objectContaining({
      configDir: "C:/config",
      file: "devices.xml",
      dataDir: "C:/data",
      sessionIds: ["sess", "other"],
    }),
  );
  expect(document.body.textContent).toContain("sess: 1 of 2 differ");
  expect(document.body.textContent).toContain("map2map/devices.xml");
  expect(document.body.textContent).toContain("Modified");
  expect(document.body.textContent).toContain("unsaved");
  expect(document.body.textContent).toContain("<b/>");
  expect(document.body.textContent).toContain("1 identical file");
  expect(document.body.textContent).toContain("No config/ tree in session other.");
  expect([...document.body.querySelectorAll("button")].some((item) => item.textContent === "Apply")).toBe(false);
  vi.useRealTimers();
});

it("prunes exclusions when the selection set changes", async () => {
  const host = document.createElement("div");
  document.body.append(host);
  const sessions = [
    { id: "sess", note: "" },
    { id: "other", note: "" },
  ];
  await act(async () => {
    root = createRoot(host);
    root.render(<ConfigTuning active folder="C:/data" sessions={sessions} selectedIds={["sess", "other"]} />);
  });
  const otherBox = () => document.querySelector("[aria-label='Include other']");
  expect(otherBox()?.getAttribute("aria-checked")).toBe("true");
  // Exclude "other", then drop it from the selection set entirely.
  await act(async () => {
    otherBox()?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  expect(otherBox()?.getAttribute("aria-checked")).toBe("false");
  await act(async () => {
    root?.render(<ConfigTuning active folder="C:/data" sessions={sessions} selectedIds={["sess"]} />);
  });
  // Re-selecting it must not revive the stale exclusion.
  await act(async () => {
    root?.render(<ConfigTuning active folder="C:/data" sessions={sessions} selectedIds={["sess", "other"]} />);
  });
  expect(otherBox()?.getAttribute("aria-checked")).toBe("true");
});

it("does not collapse same-named sessions across libraries into one exclusion", async () => {
  // folder_id is unique only within one library: two libraries can both hold
  // a session folder named "run". Excluding one must leave the other in.
  const host = document.createElement("div");
  document.body.append(host);
  const sessions = [
    { id: "run", note: "", folderId: "run", library: "C:/libA" },
    { id: "run · b", note: "", folderId: "run", library: "C:/libB" },
  ];
  const ids = sessions.map((item) => item.id);
  await act(async () => {
    root = createRoot(host);
    root.render(<ConfigTuning active folder="C:/data" sessions={sessions} selectedIds={ids} />);
  });
  const firstBox = () => document.querySelector("[aria-label='Include run']");
  const secondBox = () => document.querySelector("[aria-label='Include run · b']");
  expect(firstBox()?.getAttribute("aria-checked")).toBe("true");
  expect(secondBox()?.getAttribute("aria-checked")).toBe("true");
  await act(async () => {
    firstBox()?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  expect(firstBox()?.getAttribute("aria-checked")).toBe("false");
  // The same-named session in the other library stays included.
  expect(secondBox()?.getAttribute("aria-checked")).toBe("true");
});

it("keeps short xml values in a short field", () => {
  expect(fieldBoxClass({ kind: "int", value: "1" })).toBe("w-28");
  expect(fieldBoxClass({ kind: "string", value: "device" })).toBe("w-36");
  expect(fieldBoxClass({ kind: "string", value: "x".repeat(48) })).toBe("w-full max-w-lg");
});

it("maps a hidden unused column back to the full row", () => {
  const columns = [{ dead: true }, { dead: false }, { dead: true }, { dead: false }];
  expect(sourceColumn(columns, 0, true)).toBe(1);
  expect(sourceColumn(columns, 1, true)).toBe(3);
  expect(sourceColumn(columns, 1, false)).toBe(1);
});

it("does not stack a save dialog on an open browse dialog", async () => {
  const dialog = await import("@tauri-apps/plugin-dialog");
  const openMock = vi.mocked(dialog.open);
  let release: (() => void) | null = null;
  openMock.mockImplementation(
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
      root.render(
        <ConfigTuning active folder="C:/data" sessions={[{ id: "sess", note: "" }]} selectedIds={["sess"]} />,
      );
    });
    // The folder auto-open loads devices.xml — wait until Save can arm.
    const save = () => document.querySelector<HTMLButtonElement>("[aria-label='Save folder']");
    for (let spin = 0; spin < 20 && (save()?.disabled ?? true); spin += 1) {
      await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 10));
      });
    }
    expect(save()?.disabled).toBe(false);

    const browse = [...document.body.querySelectorAll("button")].find((item) => item.textContent === "Browse");
    await act(async () => {
      browse?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    expect(openMock).toHaveBeenCalledTimes(1);
    // While the browse dialog is open the Save button must be inert — a
    // second stacked dialog would orphan whichever resolves later.
    expect(save()?.disabled).toBe(true);
    await act(async () => {
      save()?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    expect(openMock).toHaveBeenCalledTimes(1);
  } finally {
    await act(async () => {
      release?.();
    });
    openMock.mockReset();
  }
});

// changeField/changeCell drop edits while busy || opening — the inputs must
// look disabled too, or the user types into a void.
it("disables the config form while a browse dialog owns the file", async () => {
  const dialog = await import("@tauri-apps/plugin-dialog");
  const openMock = vi.mocked(dialog.open);
  let release: (() => void) | null = null;
  openMock.mockImplementation(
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
      root.render(
        <ConfigTuning active folder="C:/data" sessions={[{ id: "sess", note: "" }]} selectedIds={["sess"]} />,
      );
    });
    // Wait for the auto-open to load devices.xml — the form fields appear.
    const formInputs = () => [
      ...(document.querySelector("[data-form-scroll]")?.querySelectorAll("input") ?? []),
    ];
    for (let spin = 0; spin < 30 && formInputs().length === 0; spin += 1) {
      await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 10));
      });
    }
    expect(formInputs().length).toBeGreaterThan(0);
    expect(formInputs().every((input) => !(input as HTMLInputElement).disabled)).toBe(true);

    const browse = [...document.body.querySelectorAll("button")].find((item) => item.textContent === "Browse");
    await act(async () => {
      browse?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    // busy arms with the dialog — every form control must look disabled.
    expect(formInputs().every((input) => (input as HTMLInputElement).disabled)).toBe(true);
    await act(async () => {
      release?.();
      await new Promise((resolve) => setTimeout(resolve, 10));
    });
    expect(formInputs().every((input) => !(input as HTMLInputElement).disabled)).toBe(true);
  } finally {
    openMock.mockReset();
  }
});

// A leftover exclusion from a sessions workflow must not filter sessionIds
// (and so the config anchor) when the picked workflow does not use sessions.
it("ignores leftover session exclusions when the workflow does not pick sessions", async () => {
  const original = vi.mocked(invoke).getMockImplementation();
  vi.mocked(invoke).mockImplementation(async (command: string, args?: Parameters<typeof invoke>[1]) => {
    if (command === "scan_kit_config_catalog") {
      const catalog = (await original?.(command, args)) as { workflows: Array<Record<string, unknown>> };
      return {
        ...catalog,
        workflows: [
          ...catalog.workflows,
          {
            id: "plain_tune",
            name: "Plain Tune",
            description: "Tunes without picking sessions",
            sessions: false,
            params: [],
          },
        ],
      };
    }
    return await original?.(command, args);
  });

  try {
    const host = document.createElement("div");
    document.body.append(host);
    await act(async () => {
      root = createRoot(host);
      root.render(
        <ConfigTuning
          active
          folder="C:/data"
          sessions={[
            { id: "sess", note: "" },
            { id: "other", note: "" },
          ]}
          selectedIds={["sess", "other"]}
        />,
      );
    });
    const opens = () =>
      vi
        .mocked(invoke)
        .mock.calls.filter(([command]) => command === "scan_kit_config_open")
        .map(([, args]) => (args as { sessionId?: string } | undefined)?.sessionId);
    const settle = async () => {
      await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 20));
      });
    };
    // The anchor is the first selected session.
    await settle();
    expect(opens()[opens().length - 1]).toBe("sess");
    // Exclude the anchor — the sessions workflow re-anchors on "other".
    await act(async () => {
      document.querySelector("[aria-label='Include sess']")?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    await settle();
    expect(opens()[opens().length - 1]).toBe("other");
    // A workflow that does not pick sessions must ignore the exclusion —
    // the anchor returns to the first selected session.
    const plain = [...document.body.querySelectorAll("button")].find((item) =>
      item.textContent?.includes("Plain Tune"),
    );
    await act(async () => {
      plain?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    await settle();
    expect(opens()[opens().length - 1]).toBe("sess");
  } finally {
    if (original != null) {
      vi.mocked(invoke).mockImplementation(original);
    }
  }
});

// A hide write that lands behind a newer click still persisted — when the
// newest invoke fails, the toggle must keep that accepted value, not snap
// back to the stale pre-click state.
it("keeps the last accepted hide flag when a queued toggle write fails", async () => {
  const invokeMock = vi.mocked(invoke);
  const original = invokeMock.getMockImplementation();
  let hideCalls = 0;
  invokeMock.mockImplementation(async (command: string, args?: Parameters<typeof invoke>[1]) => {
    if (command === "scan_kit_config_hide") {
      hideCalls += 1;
      if (hideCalls === 2) {
        throw new Error("hide write failed");
      }
      return null;
    }
    return await original?.(command, args);
  });

  try {
    const host = document.createElement("div");
    document.body.append(host);
    await act(async () => {
      root = createRoot(host);
      root.render(
        <ConfigTuning active folder="C:/data" sessions={[{ id: "sess", note: "" }]} selectedIds={["sess"]} />,
      );
    });
    const toggle = () =>
      document.querySelector<HTMLButtonElement>("[aria-label='Hide unused map2map XML']");
    const settle = async () => {
      await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 20));
      });
    };
    // Wait for the auto-open so the catalog's hide_unused has landed.
    const save = () => document.querySelector<HTMLButtonElement>("[aria-label='Save folder']");
    for (let spin = 0; spin < 40 && (save()?.disabled ?? true); spin += 1) {
      await settle();
    }
    expect(save()?.disabled).toBe(false);
    expect(toggle()?.getAttribute("aria-pressed")).toBe("false");

    // Two clicks while the toggle still shows off both ask for on: the
    // first write lands backend-side, the second fails. The UI must show
    // the accepted value (on) — the stale off would disagree with the
    // persisted flag until the next catalog load.
    await act(async () => {
      toggle()?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      toggle()?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    await settle();
    await settle();
    expect(hideCalls).toBe(2);
    expect(toggle()?.getAttribute("aria-pressed")).toBe("true");
  } finally {
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
  }
});

// The catalog's hide_unused lands when scan_kit_config_catalog resolves — a
// toggle clicked while it is still in flight would be clobbered by that
// stale value. The toggle must stay disabled until the catalog settles.
it("keeps the hide toggle disabled until the catalog lands", async () => {
  const invokeMock = vi.mocked(invoke);
  const original = invokeMock.getMockImplementation();
  let releaseCatalog: (() => void) | null = null;
  invokeMock.mockImplementation(async (command: string, args?: Parameters<typeof invoke>[1]) => {
    if (command === "scan_kit_config_catalog") {
      const catalog = await original?.(command, args);
      return await new Promise((resolve) => {
        releaseCatalog = () => resolve(catalog);
      });
    }
    return await original?.(command, args);
  });

  try {
    const host = document.createElement("div");
    document.body.append(host);
    await act(async () => {
      root = createRoot(host);
      root.render(
        <ConfigTuning active folder="C:/data" sessions={[{ id: "sess", note: "" }]} selectedIds={["sess"]} />,
      );
    });
    const toggle = () =>
      document.querySelector<HTMLButtonElement>("[aria-label='Hide unused map2map XML']");
    // Catalog still in flight — the toggle must not be clickable.
    expect(toggle()?.disabled).toBe(true);
    await act(async () => {
      releaseCatalog?.();
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    expect(toggle()?.disabled).toBe(false);
  } finally {
    if (original != null) {
      invokeMock.mockImplementation(original);
    }
  }
});
