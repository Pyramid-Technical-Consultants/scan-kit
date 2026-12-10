import { createRoot, type Root } from "react-dom/client";
import { act } from "react";
import { afterEach, expect, it, vi } from "vitest";
import { invoke } from "@tauri-apps/api/core";

import { DevicePicker } from "./device-picker";

vi.mock("@tauri-apps/api/core", () => ({
  invoke: vi.fn(async () => ({ devices: [] })),
}));

let root: Root | null = null;

afterEach(() => {
  act(() => {
    root?.unmount();
  });
  root = null;
  document.body.replaceChildren();
  vi.clearAllMocks();
});

function render(onChange = vi.fn(), onConnect = vi.fn()) {
  const host = document.createElement("div");
  document.body.append(host);
  act(() => {
    root = createRoot(host);
    root.render(
      <DevicePicker
        value="192.168.100.184"
        onChange={onChange}
        onConnect={onConnect}
      />,
    );
  });
  return { host, onChange, onConnect };
}

function button(host: HTMLElement, label: string | RegExp) {
  return [...host.querySelectorAll("button")].find((el) =>
    typeof label === "string" ? el.textContent?.includes(label) : label.test(el.textContent ?? ""),
  );
}

it("types a host and connects", async () => {
  const { host, onChange, onConnect } = render();
  const input = host.querySelector("input");
  expect(input?.placeholder).toBe("192.168.100.184");
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
  await act(async () => {
    setter?.call(input, "192.168.100.9");
    input?.dispatchEvent(new Event("input", { bubbles: true }));
  });
  expect(onChange).toHaveBeenCalledWith("192.168.100.9");
  await act(async () => {
    button(host, "Connect")?.click();
  });
  expect(onConnect).toHaveBeenCalled();
});

it("opens the scan panel with a subnet derived from the host", async () => {
  const { host } = render();
  const scanToggle = host.querySelector("button[aria-expanded]");
  await act(async () => {
    scanToggle?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  const subnet = [...host.querySelectorAll("input")].find(
    (el) => el.value === "192.168.100.0/24",
  );
  expect(subnet).toBeTruthy();
});

// [req:SK-SFTW-038]
it("scans and picks a discovered device", async () => {
  vi.mocked(invoke).mockResolvedValueOnce({
    devices: [
      { host: "192.168.100.184", version: "3.2.1", device_type: "ix256" },
      { host: "192.168.100.10", version: "3.2.1" },
    ],
  });
  const { host, onChange } = render();
  await act(async () => {
    host
      .querySelector("button[aria-expanded]")
      ?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  await act(async () => {
    button(host, "Scan")?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    await Promise.resolve();
  });
  expect(invoke).toHaveBeenCalledWith("scan_kit_discover_subnet", {
    subnet: "192.168.100.0/24",
  });
  const pick = button(host, /192\.168\.100\.184/);
  expect(pick?.textContent).toContain("ix256");
  await act(async () => {
    pick?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  expect(onChange).toHaveBeenCalledWith("192.168.100.184");
});

it("ignores a scan that resolves after the subnet changed", async () => {
  let resolve: ((value: { devices: unknown[] }) => void) | null = null;
  vi.mocked(invoke).mockImplementationOnce(
    () =>
      new Promise((pending) => {
        resolve = pending;
      }),
  );
  const { host } = render();
  await act(async () => {
    host
      .querySelector("button[aria-expanded]")
      ?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  await act(async () => {
    button(host, "Scan")?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  // Edit the subnet while the first scan is still in flight.
  const subnet = [...host.querySelectorAll("input")].find(
    (el) => el.value === "192.168.100.0/24",
  );
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
  await act(async () => {
    setter?.call(subnet, "10.0.0.0/24");
    subnet?.dispatchEvent(new Event("input", { bubbles: true }));
  });
  // The old subnet's hits arrive — they must not be listed under the new range.
  await act(async () => {
    resolve?.({ devices: [{ host: "10.0.0.7", version: "3.2.1" }] });
  });
  expect(host.textContent).not.toContain("10.0.0.7");
});

it("disables the scan panel controls while the picker is disabled", async () => {
  vi.mocked(invoke).mockResolvedValueOnce({
    devices: [{ host: "192.168.100.10", version: "3.2.1" }],
  });
  const onChange = vi.fn();
  const onConnect = vi.fn();
  const host = document.createElement("div");
  document.body.append(host);
  act(() => {
    root = createRoot(host);
    root.render(
      <DevicePicker value="192.168.100.184" onChange={onChange} onConnect={onConnect} />,
    );
  });
  await act(async () => {
    host.querySelector("button[aria-expanded]")?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  await act(async () => {
    button(host, "Scan")?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    await Promise.resolve();
  });
  const hit = button(host, /192\.168\.100\.10/);
  expect(hit).toBeTruthy();
  act(() => {
    root?.render(
      <DevicePicker value="192.168.100.184" onChange={onChange} onConnect={onConnect} disabled />,
    );
  });
  const subnet = [...host.querySelectorAll("input")].find((el) => el.value === "192.168.100.0/24");
  expect(subnet?.disabled).toBe(true);
  const scan = button(host, "Scan");
  expect(scan?.disabled).toBe(true);
  const pick = button(host, /192\.168\.100\.10/);
  expect(pick?.disabled).toBe(true);
  await act(async () => {
    pick?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  expect(onChange).not.toHaveBeenCalled();
});
