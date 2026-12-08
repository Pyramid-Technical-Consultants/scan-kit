import type { GridSelection } from "@glideapps/glide-data-grid";

/** Rows the context menu should toggle. A click inside the highlight uses that span; otherwise just the clicked row. */
export function selectedSessionIds(
  displayIds: readonly string[],
  selection: GridSelection,
  clickedRow: number,
): string[] {
  const indexes = new Set<number>();
  const add = (range: { y: number; height: number }) => {
    for (let offset = 0; offset < range.height; offset += 1) {
      indexes.add(range.y + offset);
    }
  };
  const current = selection.current;
  if (current != null) {
    add(current.range);
    for (const range of current.rangeStack) {
      add(range);
    }
  }
  // The clicked row leads: row-specific menu actions (e.g. Open in Config
  // Tuning) anchor on the first id, and a plain ascending order would anchor
  // on the highlight's topmost row instead — or drop the clicked row entirely
  // when a cap applies.
  const rest = indexes.has(clickedRow)
    ? [...indexes].filter((index) => index !== clickedRow)
    : [];
  rest.sort((left, right) => left - right);
  const rows = [clickedRow, ...rest];
  return rows.flatMap((index) => {
    const id = displayIds[index];
    return id == null ? [] : [id];
  });
}

type Range = {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
};

function widen(range: Range, columnCount: number): Range {
  return { x: 0, y: range.y, width: columnCount, height: range.height };
}

function isFullWidth(range: Range, columnCount: number): boolean {
  return range.x === 0 && range.width === columnCount;
}

/** Glide `rowSelect` only affects the row-marker gutter. Widen a cell range so the row is the selection. */
export function selectWholeRows(selection: GridSelection, columnCount: number): GridSelection {
  const current = selection.current;
  if (current == null || columnCount <= 0) {
    return selection;
  }
  if (
    isFullWidth(current.range, columnCount) &&
    current.rangeStack.every((range) => isFullWidth(range, columnCount))
  ) {
    return selection;
  }
  return {
    ...selection,
    current: {
      cell: current.cell,
      range: widen(current.range, columnCount),
      rangeStack: current.rangeStack.map((range) => widen(range, columnCount)),
    },
  };
}

/**
 * Selection order for a row-specific action that anchors on the first id (e.g.
 * Open in Config Tuning): the action's own rows lead, prior selections follow,
 * and the total never exceeds `cap` — an unbounded highlight would otherwise
 * break the downstream MAX_SELECTED invariant.
 */
export function anchorOrdering(
  clickedIds: readonly string[],
  selectedIds: readonly string[],
  cap: number,
): { ids: string[]; capped: boolean } {
  const ids: string[] = [];
  for (const id of clickedIds) {
    if (id === "" || ids.includes(id)) {
      continue;
    }
    if (ids.length >= cap) {
      return { ids, capped: true };
    }
    ids.push(id);
  }
  let capped = false;
  for (const id of selectedIds) {
    if (ids.includes(id)) {
      continue;
    }
    if (ids.length >= cap) {
      capped = true;
      break;
    }
    ids.push(id);
  }
  return { ids, capped };
}
