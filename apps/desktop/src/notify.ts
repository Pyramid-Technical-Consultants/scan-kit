import { invoke } from "@tauri-apps/api/core";
import { FolderOpen } from "lucide-react";
import { createElement } from "react";

import { toast } from "@/components/ui/toast";
import { appendLog } from "@/debug-log";

const logged = new Map<string, object>();

function textOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function fileName(path: string): string {
  const parts = path.split(/[/\\]/).filter((part) => part.length > 0);
  return parts[parts.length - 1] ?? path;
}

/** Record a failure in the debug log without covering the window. */
export function logError(error: unknown): void {
  appendLog("ERROR", "app", textOf(error));
}

/** Status message. It floats above the window and does not move the layout. */
export function notify(message: string, id?: string): void {
  toast.add({ id, title: message });
}

/** Failure toast. A repeated notice with the same id is logged once. */
export function notifyError(error: unknown, id?: string, popup = true): void {
  const text = textOf(error);
  const key = id == null ? null : `${id}\0${text}`;
  let token = key == null ? null : (logged.get(key) ?? null);
  if (key == null || token == null) {
    if (key != null && id != null) {
      // A different message with the same toast id replaces that toast, so
      // its superseded dedup generation no longer has a visible owner.
      for (const old of logged.keys()) {
        if (old !== key && old.startsWith(`${id}\0`)) {
          logged.delete(old);
        }
      }
      token = {};
      logged.set(key, token);
    }
    appendLog("ERROR", "app", text);
  }
  const generation = token;
  const release =
    key == null || generation == null
      ? undefined
      : () => {
          if (logged.get(key) === generation) {
            logged.delete(key);
          }
        };
  if (!popup) {
    // No toast owns this generation, so keep the prior bounded dedup lifetime.
    if (release != null) {
      setTimeout(release, 8000);
    }
    return;
  }
  toast.add({
    id,
    type: "error",
    title: text,
    timeout: 8000,
    priority: "high",
    // Toast updates refresh their visible lifetime; the dedup entry dies with
    // that generation rather than on an independent blind timer.
    onClose: release,
  });
}

/** Success after a file or folder was written, with a way to open that place. */
export function notifySaved(
  path: string,
  options: { title: string; description?: string; folder?: boolean },
): void {
  toast.add({
    type: "success",
    title: options.title,
    description: createElement(
      "span",
      { className: "block truncate", title: path },
      options.description ?? fileName(path),
    ),
    timeout: 12000,
    actionProps: {
      children: [
        createElement(FolderOpen, { key: "icon", "aria-hidden": true }),
        options.folder ? "Open folder" : "Show in folder",
      ],
      onClick() {
        void invoke("scan_kit_reveal", { path }).catch((error: unknown) => notifyError(error));
      },
    },
  });
}

export function dismissNotice(id?: string): void {
  toast.close(id);
  if (id == null) {
    logged.clear();
    return;
  }
  for (const key of logged.keys()) {
    if (key.startsWith(`${id}\0`)) {
      logged.delete(key);
    }
  }
}
