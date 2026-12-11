import type { ReactNode } from "react";

import { Field, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";

type CatalogChoice = { value: string; label: string; tooltip?: string };

export type CatalogParam = {
  label: string;
  kind: string;
  minimum?: number;
  maximum?: number;
  step?: number;
  suffix?: string;
  tooltip?: string;
  choices?: CatalogChoice[];
  visible_when?: Record<string, Array<string | number | boolean>>;
};

const BESIDE_LABEL = "w-28 shrink-0 flex-none! leading-snug";

function catalogNumber(value: unknown): number | null {
  if (typeof value === "number") {
    return Number.isFinite(value) ? value : null;
  }
  // catalogInputNumber keeps non-canonical text ("1.0", "1e2") as a string —
  // an empty or non-numeric string must not parse to a match.
  if (typeof value === "string" && value.trim() !== "") {
    const number = Number(value);
    return Number.isFinite(number) ? number : null;
  }
  return null;
}

export function catalogShown(
  param: { visible_when?: CatalogParam["visible_when"] },
  values: Record<string, unknown>,
): boolean {
  if (param.visible_when == null) {
    return true;
  }
  return Object.entries(param.visible_when).every(([key, allowed]) =>
    allowed.some((item) => {
      if (item === values[key]) {
        return true;
      }
      // Strict equality hides a param whose controlling value is numerically
      // equal but typed differently ("1.0" vs 1) — compare as numbers when
      // both sides parse. Booleans never parse, so true stays distinct from 1.
      const a = catalogNumber(item);
      const b = catalogNumber(values[key]);
      return a != null && b != null && a === b;
    }),
  );
}

export function catalogInputNumber(text: string): string | number {
  const number = Number(text);
  // A controlled input must keep valid-but-noncanonical text ("1.", "1.0")
  // or React rewrites it mid-typing and the decimal point is lost.
  return Number.isFinite(number) && text.trim() !== "" && String(number) === text ? number : text;
}

export function catalogNumericParams(
  values: Record<string, unknown>,
  numericKeys: readonly string[],
): Record<string, unknown> {
  const copy = { ...values };
  for (const key of numericKeys) {
    const value = copy[key];
    if (typeof value !== "string" || value.trim() === "") {
      continue;
    }
    const number = Number(value);
    if (Number.isFinite(number)) {
      copy[key] = number;
    }
  }
  return copy;
}

const BIN_BUTTONS = ["Auto", "8", "16", "32", "64"];

/** Two or three short labels sit in a joined button row. Bin counts are the one five-item row. */
export function segmentChoices(
  options: readonly (string | { label: string; detail?: string })[],
): boolean {
  const labels = options.map((option) => (typeof option === "string" ? option : option.label));
  if (
    labels.length === BIN_BUTTONS.length &&
    labels.every((label, index) => label === BIN_BUTTONS[index])
  ) {
    return true;
  }
  return (
    labels.length >= 2 &&
    labels.length < 4 &&
    labels.every((option) => option.length > 0 && option.length <= 10)
  );
}

function shortChoices(choices: CatalogChoice[] | undefined): boolean {
  return segmentChoices(choices?.map((choice) => choice.label) ?? []);
}

function ChoiceControl({
  param,
  value,
  onChange,
  icon,
  beside,
  forceSegment,
}: {
  param: CatalogParam;
  value: unknown;
  onChange: (value: unknown) => void;
  icon?: (label: string) => ReactNode;
  beside: boolean;
  forceSegment: boolean;
}) {
  const choices = param.choices ?? [];
  const text = typeof value === "string" ? value : "";
  const segment = forceSegment || shortChoices(choices);
  if (segment && choices.length > 0) {
    // Beside mode must show the real value too — coercing an unmatched value
    // to the first choice highlights a selection the param does not have.
    const current = text;
    const grid = choices.length >= 4;
    const stacked = !beside || grid || choices.some((choice) => choice.label.length > 8);
    const group = (
      <ToggleGroup
        variant="outline"
        spacing={grid ? 2 : 0}
        size="sm"
        className={grid ? "grid w-full grid-cols-2" : "w-full"}
        value={current.length === 0 ? [] : [current]}
        onValueChange={(next) => {
          const picked = next.find((item) => item !== current) ?? next[0];
          if (picked != null) {
            onChange(picked);
          }
        }}
      >
        {choices.map((choice) => (
          <ToggleGroupItem
            key={choice.value}
            value={choice.value}
            title={choice.tooltip}
            className="min-w-0 flex-1 cursor-pointer"
          >
            {icon?.(choice.label)}
            {choice.label}
          </ToggleGroupItem>
        ))}
      </ToggleGroup>
    );
    if (!stacked) {
      return (
        <Field orientation="horizontal">
          <FieldLabel className={BESIDE_LABEL}>{param.label}</FieldLabel>
          <div className="min-w-0 flex-1">{group}</div>
        </Field>
      );
    }
    return (
      <Field>
        <FieldLabel title={param.tooltip}>{param.label}</FieldLabel>
        {group}
      </Field>
    );
  }
  const items = choices.map((choice) => ({ value: choice.value, label: choice.label }));
  const selected = icon?.(choices.find((choice) => choice.value === text)?.label ?? "");
  const select = (
    <Select
      items={items}
      value={text}
      onValueChange={(next) => {
        if (next != null) {
          onChange(next);
        }
      }}
    >
      <SelectTrigger className={beside ? "w-full min-w-0 cursor-pointer" : "w-full cursor-pointer"}>
        {selected}
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        <SelectGroup>
          {choices.map((choice) => (
            <SelectItem key={choice.value} value={choice.value} title={choice.tooltip}>
              {icon?.(choice.label)}
              {choice.label}
            </SelectItem>
          ))}
        </SelectGroup>
      </SelectContent>
    </Select>
  );
  if (beside) {
    return (
      <Field orientation="horizontal">
        <FieldLabel className={BESIDE_LABEL}>{param.label}</FieldLabel>
        {select}
      </Field>
    );
  }
  return (
    <Field>
      <FieldLabel title={param.tooltip}>{param.label}</FieldLabel>
      {select}
    </Field>
  );
}

export function CatalogField({
  param,
  value,
  onChange,
  icon,
  beside = false,
  forceSegment = false,
  finiteOnly = false,
}: {
  param: CatalogParam;
  value: unknown;
  onChange: (value: unknown) => void;
  icon?: (label: string) => ReactNode;
  beside?: boolean;
  forceSegment?: boolean;
  finiteOnly?: boolean;
}) {
  if (param.kind === "choice" || param.kind === "button_group") {
    return (
      <ChoiceControl
        param={param}
        value={value}
        onChange={onChange}
        icon={icon}
        beside={beside}
        forceSegment={forceSegment || param.kind === "button_group"}
      />
    );
  }
  const control = (
    <div className="flex min-w-0 flex-1 items-center gap-2">
      <Input
        type="number"
        inputMode={finiteOnly ? undefined : "decimal"}
        min={param.minimum}
        max={param.maximum}
        step={param.step ?? (finiteOnly ? undefined : "any")}
        title={param.tooltip}
        value={value == null || (typeof value === "number" && !Number.isFinite(value)) ? "" : String(value)}
        onChange={(event) => {
          // Pass partial text through for finiteOnly too — swallowing a
          // keystroke in a controlled input reverts it, so "-", "1e", and
          // clearing the field can never be typed.
          onChange(catalogInputNumber(event.target.value));
        }}
      />
      {param.suffix != null && param.suffix.length > 0 ? (
        <span className="text-muted-foreground text-sm">{param.suffix}</span>
      ) : null}
    </div>
  );
  if (beside) {
    return (
      <Field orientation="horizontal">
        <FieldLabel className={BESIDE_LABEL} title={param.tooltip}>
          {param.label}
        </FieldLabel>
        {control}
      </Field>
    );
  }
  return (
    <Field>
      <FieldLabel title={param.tooltip}>{param.label}</FieldLabel>
      {control}
    </Field>
  );
}
