import { expect, it } from "vitest";

import { catalogInputNumber, catalogNumericParams, catalogShown } from "./CatalogField";

// catalogInputNumber keeps non-canonical numeric text ("1.0", "1e2") as a
// string so a controlled input does not rewrite it mid-typing — visible_when
// must still treat "1.0" as equal to the numeric allowed value 1.
it("matches visible_when values numerically when both sides parse", () => {
  const param = { visible_when: { mode: [1, 2] } };
  expect(catalogShown(param, { mode: 1 })).toBe(true);
  expect(catalogShown(param, { mode: "1.0" })).toBe(true);
  expect(catalogShown(param, { mode: "2" })).toBe(true);
  expect(catalogShown(param, { mode: 2 })).toBe(true);
  expect(catalogShown(param, { mode: "3" })).toBe(false);
  expect(catalogShown(param, { mode: "abc" })).toBe(false);
  expect(catalogShown(param, { mode: "" })).toBe(false);
  expect(catalogShown(param, {})).toBe(false);
  // Every key must match — one failing key hides the param.
  expect(catalogShown({ visible_when: { a: [1], b: ["x"] } }, { a: "1.0", b: "x" })).toBe(true);
  expect(catalogShown({ visible_when: { a: [1], b: ["x"] } }, { a: "1.0", b: "y" })).toBe(false);
});

it("keeps non-numeric and boolean visible_when matching strict", () => {
  expect(catalogShown({ visible_when: { kind: ["grid", "list"] } }, { kind: "grid" })).toBe(true);
  expect(catalogShown({ visible_when: { kind: ["grid"] } }, { kind: "Grid" })).toBe(false);
  // Booleans never parse as numbers — true must not match 1 in either direction.
  expect(catalogShown({ visible_when: { flag: [true] } }, { flag: true })).toBe(true);
  expect(catalogShown({ visible_when: { flag: [true] } }, { flag: 1 })).toBe(false);
  expect(catalogShown({ visible_when: { flag: [1] } }, { flag: true })).toBe(false);
  expect(catalogShown({ visible_when: { flag: [false] } }, { flag: 0 })).toBe(false);
});

it("still passes canonical numeric strings through catalogInputNumber", () => {
  expect(catalogInputNumber("1")).toBe(1);
  expect(catalogInputNumber("1.0")).toBe("1.0");
  expect(catalogInputNumber("1e2")).toBe("1e2");
  expect(catalogInputNumber("-")).toBe("-");
  expect(catalogNumericParams({ a: "1.0", b: "2" }, ["a", "b"])).toEqual({ a: 1, b: 2 });
});
