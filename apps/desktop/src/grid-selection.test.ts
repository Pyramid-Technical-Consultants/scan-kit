import { CompactSelection, type GridSelection } from "@glideapps/glide-data-grid";
import { expect, it } from "vitest";

import { anchorOrdering, selectedSessionIds, selectWholeRows } from "./grid-selection";

function selection(
  cell: readonly [number, number],
  range: { x: number; y: number; width: number; height: number },
  rangeStack: { x: number; y: number; width: number; height: number }[] = [],
): GridSelection {
  return {
    columns: CompactSelection.empty(),
    rows: CompactSelection.empty(),
    current: { cell, range, rangeStack },
  };
}

it("widens a cell click to the whole row", () => {
  const next = selectWholeRows(selection([3, 2], { x: 3, y: 2, width: 1, height: 1 }), 10);
  expect(next.current?.cell).toEqual([3, 2]);
  expect(next.current?.range).toEqual({ x: 0, y: 2, width: 10, height: 1 });
});

it("keeps a dragged row span and widens each extra range", () => {
  const next = selectWholeRows(
    selection([1, 4], { x: 1, y: 2, width: 2, height: 3 }, [{ x: 4, y: 0, width: 1, height: 1 }]),
    10,
  );
  expect(next.current?.range).toEqual({ x: 0, y: 2, width: 10, height: 3 });
  expect(next.current?.rangeStack).toEqual([{ x: 0, y: 0, width: 10, height: 1 }]);
});

it("toggles the highlighted rows, or only the clicked row when it sits outside them", () => {
  const ids = ["a", "b", "c", "d", "e"];
  const span = selection([0, 1], { x: 0, y: 1, width: 10, height: 2 }, [{ x: 0, y: 4, width: 10, height: 1 }]);
  // The clicked row leads — row-specific menu actions anchor on the first id.
  expect(selectedSessionIds(ids, span, 2)).toEqual(["c", "b", "e"]);
  expect(selectedSessionIds(ids, span, 0)).toEqual(["a"]);
  expect(
    selectedSessionIds(ids, { columns: CompactSelection.empty(), rows: CompactSelection.empty() }, 3),
  ).toEqual(["d"]);
});

it("leaves a selection that is already full width alone", () => {
  const current = selection([3, 2], { x: 0, y: 2, width: 10, height: 1 });
  expect(selectWholeRows(current, 10)).toBe(current);
  expect(selectWholeRows({ columns: CompactSelection.empty(), rows: CompactSelection.empty() }, 10)).toEqual({
    columns: CompactSelection.empty(),
    rows: CompactSelection.empty(),
  });
});

it("caps an over-cap highlight at the limit and reports it", () => {
  const result = anchorOrdering(["a", "b", "c", "d", "e", "f", "g"], [], 5);
  expect(result.ids).toEqual(["a", "b", "c", "d", "e"]);
  expect(result.capped).toBe(true);
});

it("leads with clicked rows and follows with prior selections within the cap", () => {
  const result = anchorOrdering(["b"], ["a", "b", "c"], 5);
  expect(result.ids).toEqual(["b", "a", "c"]);
  expect(result.capped).toBe(false);
});

it("fills remaining room with prior selections and caps overflow", () => {
  const result = anchorOrdering(["x", "y"], ["x", "p", "q", "r", "s", "t"], 5);
  expect(result.ids).toEqual(["x", "y", "p", "q", "r"]);
  expect(result.capped).toBe(true);
});

it("drops duplicate and empty clicked ids before counting", () => {
  const result = anchorOrdering(["a", "", "a", "b"], [], 5);
  expect(result.ids).toEqual(["a", "b"]);
  expect(result.capped).toBe(false);
});
