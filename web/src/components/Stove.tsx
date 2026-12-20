import clsx from "clsx";
import { Fan, Thermometer } from "lucide-react";
import { type CSSProperties, type ReactNode, useId } from "react";
import { useTranslation } from "react-i18next";
import type { PlateName, Stove } from "../lib/api";
import { clock } from "../lib/format";
import { capitalize, plateGrid, useStove } from "../lib/stove";

/** Black glass of the hob, with a faint diagonal reflection. Shared with the plate editor (HobMap). */
export const CERAN =
  "relative overflow-hidden rounded-2xl border border-[#2a2e35] bg-[linear-gradient(155deg,#191b20_0%,#0b0c0e_55%,#131519_100%)] " +
  "before:pointer-events-none before:absolute before:inset-0 before:bg-[linear-gradient(120deg,transparent_35%,rgba(255,255,255,0.045)_45%,transparent_55%)]";

/** Red glow of a plate that is on: brighter with the level (1–9). */
export function plateGlow(level: string | null | undefined): CSSProperties | undefined {
  const n = Number(level);
  if (!n) return undefined;
  const a = 0.25 + (n / 9) * 0.55;
  return {
    background: `radial-gradient(circle, rgba(255,120,60,${a}) 0%, rgba(240,70,40,${a * 0.75}) 38%, rgba(200,40,30,${a * 0.3}) 62%, transparent 72%)`,
    boxShadow: `0 0 ${10 + n * 3}px rgba(240,90,50,${a * 0.5})`,
  };
}

/** The hob from above: the round plates of this stove where they sit, with the decor rings of a ceramic hob. */
export function Ceran({ levels, since }: {
  levels: Partial<Record<PlateName, string | null>>;
  since?: Partial<Record<PlateName, string | undefined>>; // switched to this level at (ISO), shown while on
}) {
  const { t } = useTranslation();
  const grid = plateGrid(useStove().data);
  return (
    <div className={clsx(CERAN, "grid gap-x-8 gap-y-5 px-8 py-6")}
      style={{ gridTemplateColumns: `repeat(${grid[0]?.length ?? 2}, minmax(0, 1fr))` }}>
      {grid.flat().map((plate, i) => {
        if (!plate) return <div key={`gap${i}`} />;
        const level = levels[plate];
        const n = Number(level);
        return (
          <div key={plate} title={capitalize(t(`plate.${plate}`))}
            className="relative mx-auto flex aspect-square w-full max-w-36 items-center justify-center rounded-full border border-white/12"
            style={plateGlow(level)}>
            <div className={clsx("absolute inset-[16%] rounded-full border", n ? "border-orange-200/25" : "border-white/7")} />
            <div className={clsx("absolute inset-[34%] rounded-full border", n ? "border-orange-200/15" : "border-white/4")} />
            <div className="relative text-center">
              <div className={clsx("font-display font-semibold leading-none", n ? "text-3xl text-orange-50" : "text-xl text-faint")}>
                {level ?? "?"}
              </div>
              {n > 0 && since?.[plate] && (
                <div className="mt-1.5 text-xs tabular-nums text-orange-100/80">{t("status.plateSince", { time: clock(since[plate]) })}</div>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}

const lampState = (on: boolean | null | undefined) => (on ? "on" : on === false ? "off" : "unknown");

/** Small oven window: warm light when the camera sees the oven lamp through the glass. */
export function OvenWindow({ lit, ratio }: { lit: boolean | null | undefined; ratio?: number }) {
  const { t } = useTranslation();
  const state = lampState(lit);
  return (
    <div className="flex w-28 shrink-0 flex-col items-center gap-1" title={`${t("status.ovenLight.title")}${ratio != null ? `: ${ratio}` : ""}`}>
      <div className="w-full rounded-lg border border-white/10 bg-[linear-gradient(180deg,#2f333a_0%,#24272d_100%)] p-1.5">
        <div className={clsx("relative h-12 overflow-hidden rounded-md border",
          lit ? "border-amber-200/30 bg-[radial-gradient(ellipse_at_50%_30%,#ffd98a_0%,#f0a040_45%,#7a3a10_100%)] shadow-[0_0_18px_rgba(255,180,80,0.45)]"
            : "border-black/50 bg-[linear-gradient(160deg,#15171a_0%,#0b0c0e_60%,#15171a_100%)]",
          lit == null && "opacity-50")}>
          <div className="absolute inset-0 bg-[linear-gradient(120deg,transparent_35%,rgba(255,255,255,0.07)_45%,transparent_55%)]" />
          <div className="absolute inset-x-2 top-1/2 h-px bg-black/25" />
        </div>
      </div>
      <span className={clsx("text-xs", lit ? "text-warm" : "text-muted")}>{t(`status.ovenLight.${state}`)}</span>
    </div>
  );
}

/** Small symbol like the one printed above each hob knob (2×2 on a four-plate hob): the plate it switches is filled. */
function PlateSymbol({ plate, grid }: { plate: PlateName; grid: (PlateName | null)[][] }) {
  return (
    <span className="grid gap-[2px]" style={{ gridTemplateColumns: `repeat(${grid[0]?.length ?? 2}, 5px)` }} aria-hidden>
      {grid.flat().map((p, i) => (
        <span key={p ?? `gap${i}`} className={clsx("size-[5px] rounded-full",
          !p ? "" : p === plate ? "bg-ink" : "border border-faint/70")} />
      ))}
    </span>
  );
}

/**
 * One knob as on the panel: white cap, the painted line pointing at the current position, a dot for every
 * position around it (the current one lit). value null = not read.
 */
function Knob({ dial, value, hot }: { dial: [number, string][]; value: string | null | undefined; hot: boolean }) {
  const id = useId();
  const angle = dial.find(([, l]) => l === value)?.[0];
  const at = (deg: number, r: number) => {
    const rad = (deg * Math.PI) / 180;
    return [32 + r * Math.sin(rad), 32 - r * Math.cos(rad)];
  };
  return (
    <svg viewBox="0 0 64 64" className="aspect-square w-full max-w-16" role="img" aria-label={value ?? "?"}>
      <defs>
        <radialGradient id={`${id}cap`} cx="40%" cy="35%" r="70%">
          <stop offset="0%" stopColor="#f4f5f6" />
          <stop offset="70%" stopColor="#cfd2d6" />
          <stop offset="100%" stopColor="#9da2a9" />
        </radialGradient>
      </defs>
      {dial.map(([deg, label]) => {
        const [x, y] = at(deg, 28.5);
        const active = label === value;
        return (
          <circle key={label} cx={x} cy={y} r={active ? 2.4 : 1.5}
            className={active ? (hot ? "fill-heat" : "fill-signal") : "fill-white/25"} />
        );
      })}
      <circle cx="32" cy="33.5" r="20.5" className="fill-black/45" />
      <circle cx="32" cy="32" r="20" fill={`url(#${id}cap)`} stroke="#7d828a" strokeWidth="0.8"
        opacity={angle == null ? 0.45 : 1} />
      {angle != null ? (
        (() => {
          const [x, y] = at(angle, 15);
          return <line x1="32" y1="32" x2={x} y2={y} stroke="#2a2d33" strokeWidth="3.2" strokeLinecap="round" />;
        })()
      ) : (
        <text x="32" y="37" textAnchor="middle" className="fill-[#2a2d33] text-[15px] font-semibold">?</text>
      )}
    </svg>
  );
}

function KnobSlot({ icon, dial, value, text, hot, tag }: {
  icon: ReactNode;
  dial: [number, string][] | undefined;
  value: string | null | undefined;
  text: string;
  hot: boolean;
  tag?: ReactNode; // e.g. where the reading of this check comes from
}) {
  return (
    <div className="flex min-w-0 flex-1 flex-col items-center gap-1">
      <div className="flex h-3 items-center text-muted">{icon}</div>
      {dial ? <Knob dial={dial} value={value} hot={hot} /> : <div className="aspect-square w-full max-w-16" />}
      <div className={clsx("w-full truncate text-center text-xs font-medium", hot ? "text-heat" : "text-muted")}>{text}</div>
      {tag}
    </div>
  );
}

/** One indicator lamp as the camera saw it (null = not detected). */
export type PanelLamp = { name: string; parts: ("hob" | "oven")[]; shows: "on" | "heating"; on: boolean | null | undefined };

/** Red indicator lamp of the panel as the camera saw it (null = not detected). */
function Lamp({ lamp }: { lamp: PanelLamp }) {
  const { t } = useTranslation();
  const on = lamp.on;
  const title = `${t(`status.lamp.${lamp.parts.length > 1 ? "hob_oven" : lamp.parts[0]}`)}${
    lamp.shows === "heating" ? ` (${t("status.lamp.heating")})` : ""}: ${t(`status.lamp.${lampState(on)}`)}`;
  return (
    <span title={title} aria-label={title} role="img"
      className={clsx("size-2.5 rounded-full",
        on ? "bg-[#ff3b2f] shadow-[0_0_10px_3px_rgba(255,59,47,0.65)] ring-1 ring-[#ffb4a8]/60"
          : on === false ? "bg-[#4a1d1b] ring-1 ring-black/40"
            : "bg-white/10 ring-1 ring-white/25")} />
  );
}

/** Lamps of one knob group, centred above it (on this stove: between the two oven knobs, between hob knobs 2 and 3). */
function LampRow({ lamps }: { lamps: PanelLamp[] }) {
  if (!lamps.length) return null;
  return (
    <span className="absolute left-1/2 top-0 flex -translate-x-1/2 gap-3">
      {lamps.map((l) => <Lamp key={l.name} lamp={l} />)}
    </span>
  );
}

/** The panel below the hob: oven function and temperature (if the stove has them), then the hob knobs. The lamps
 * the stove has sit above their knob group; a lamp for both parts sits above the hob knobs. */
export function KnobPanel({ stove, levels, ovenTemp, ovenMode, lamps, tags }: {
  stove: Stove | undefined;
  levels: Record<string, string | null | undefined>;
  ovenTemp: string | null | undefined;
  ovenMode: string | null | undefined;
  lamps?: PanelLamp[];
  tags?: Record<string, ReactNode>; // knob name -> small note under the knob
}) {
  const { t } = useTranslation();
  const dials = stove?.dials;
  const grid = plateGrid(stove);
  const ovenKnob = stove?.oven_knobs ?? {};
  const isOff = (knob: string, value: string) => value === (stove?.knobs?.[knob]?.off ?? "0");
  const ovenHot = !!ovenMode && !isOff(ovenKnob.oven_mode ?? "", ovenMode);
  const hobKnobs = Object.entries(stove?.plates ?? {});
  const ovenLamps = (lamps ?? []).filter((l) => !l.parts.includes("hob"));
  // still loading: keep the place of the oven knobs; afterwards only the knobs the stove has
  const ovenKnobs = stove ? [dials?.oven_mode && "mode", dials?.oven_temp && "temp"].filter(Boolean) : ["mode", "temp"];
  return (
    <div className="flex items-start gap-3 rounded-xl border-t border-white/15 bg-[linear-gradient(180deg,#3a3f47_0%,#2b2f36_55%,#24272d_100%)] px-3 py-3 shadow-inner">
      {(ovenKnobs.length > 0 || ovenLamps.length > 0) && (
        <div className="relative flex gap-1" style={{ flex: Math.max(ovenKnobs.length, 1) }}>
          <LampRow lamps={ovenLamps} />
          {ovenKnobs.includes("mode") && (
            <KnobSlot icon={<Fan className="size-3" />} dial={dials?.oven_mode} value={ovenMode}
              text={ovenMode ? t(`ovenMode.${ovenMode}`) : "?"} hot={ovenHot} tag={ovenKnob.oven_mode ? tags?.[ovenKnob.oven_mode] : undefined} />
          )}
          {ovenKnobs.includes("temp") && (
            <KnobSlot icon={<Thermometer className="size-3" />} dial={dials?.oven_temp} value={ovenTemp}
              text={ovenTemp == null ? "?" : ovenTemp === "max" ? "max" : `${ovenTemp}°`}
              hot={!!ovenTemp && !isOff(ovenKnob.oven_temp ?? "", ovenTemp)}
              tag={ovenKnob.oven_temp ? tags?.[ovenKnob.oven_temp] : undefined} />
          )}
        </div>
      )}
      <div className="relative flex gap-1" style={{ flex: Math.max(hobKnobs.length, 1) }}>
        <LampRow lamps={(lamps ?? []).filter((l) => l.parts.includes("hob"))} />
        {hobKnobs.map(([knob, plate]) => {
          const level = levels[knob];
          return (
            <KnobSlot key={knob} icon={<PlateSymbol plate={plate} grid={grid} />} dial={dials?.hob} value={level}
              text={level ?? "?"} hot={level != null && !isOff(knob, level)} tag={tags?.[knob]} />
          );
        })}
      </div>
    </div>
  );
}
