import clsx from "clsx";
import type { CSSProperties } from "react";
import { useTranslation } from "react-i18next";
import type { PlateName, Plates } from "../lib/api";
import { capitalize, plateGrid, useStove } from "../lib/stove";
import { CERAN } from "./Stove";

/** Ring colour per state of a plate (same tones as the photo labels). */
export const STATE_RING: Record<string, string> = {
  ok: "ring-good",
  smoke: "ring-warm",
  burnt: "ring-heat",
  boiling_over: "ring-signal",
};

/** Glow of a switched-on plate: stronger with the level (1–9). */
function heat(level: string | null | undefined): CSSProperties | undefined {
  const n = Number(level);
  if (!n) return undefined;
  const a = 0.18 + (n / 9) * 0.5;
  return { background: `radial-gradient(circle, rgba(240,96,58,${a}) 0%, rgba(240,96,58,${a * 0.35}) 55%, transparent 72%)` };
}

/**
 * The hob seen from above: a glass panel with the plates of this stove where they sit, back row on top.
 * size "sm" is the small marker on thumbnails (no text), "lg" the editor in the photo viewer.
 */
export function HobMap({ levels, plates, selected, onSelect, size = "lg" }: {
  levels?: Partial<Record<PlateName, string | null>>;
  plates?: Plates;
  selected?: PlateName | null;
  onSelect?: (plate: PlateName) => void;
  size?: "sm" | "md" | "lg";
}) {
  const { t } = useTranslation();
  const grid = plateGrid(useStove().data);
  const columns = grid[0]?.length ?? 2;
  const sm = size === "sm";
  return (
    <div className={clsx("grid", sm ? "rounded-lg border border-line bg-[#0a0b0d]" : CERAN,
      sm ? "gap-0.5 p-0.5" : size === "md" ? "gap-2 p-2.5" : "mx-auto w-full max-w-[15rem] gap-3 p-3")}
      style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}>
      {grid.flat().map((plate, i) => {
        if (!plate) return <div key={`gap${i}`} />;
        const entry = plates?.[plate];
        const level = levels?.[plate];
        const on = Number(level) > 0;
        const vessel = entry?.vessel;
        const Tag = onSelect ? "button" : "div";
        return (
          <Tag key={plate} type={onSelect ? "button" : undefined} onClick={onSelect ? () => onSelect(plate) : undefined}
            aria-pressed={onSelect ? selected === plate : undefined}
            aria-label={onSelect ? capitalize(t(`plate.${plate}`)) : undefined}
            className={clsx("relative flex aspect-square flex-col items-center justify-center rounded-full",
              sm ? "size-3" : "ring-1",
              !sm && (entry?.state ? clsx("ring-2", STATE_RING[entry.state]) : "ring-line"),
              sm && entry?.state && clsx("ring-1", STATE_RING[entry.state]),
              sm && vessel && vessel !== "none" && "bg-muted/60",
              onSelect && "outline-offset-4 hover:ring-muted focus-visible:outline-2 focus-visible:outline-signal",
              selected === plate && "outline-2 outline-signal")}
            style={heat(level)}>
            {!sm && (
              <>
                <span className={clsx("font-medium leading-tight", size === "md" ? "text-[11px]" : "text-sm",
                  vessel ? (vessel === "none" ? "text-faint" : "text-ink") : "text-faint")}>
                  {vessel ? t(`vesselShort.${vessel}`) : size === "lg" ? "+" : ""}
                </span>
                {on && <span className={clsx("font-display font-semibold text-heat", size === "md" ? "text-base" : "text-xs")}>
                  {size === "md" ? level : t("cooking.level", { n: level })}
                </span>}
                {size === "lg" && <span className="absolute bottom-2.5 text-[10px] text-faint">{t(`plate.${plate}`)}</span>}
              </>
            )}
          </Tag>
        );
      })}
    </div>
  );
}
