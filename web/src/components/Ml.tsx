import clsx from "clsx";
import { useTranslation } from "react-i18next";
import type { Stove } from "../lib/api";
import { OVEN_KNOBS, type Source } from "../lib/ml";

type KnobType = "plate" | "temperature" | "mode";

/** Type of a knob by its name (stove.give_names: hob_<n>, oven_temp, oven_function). */
export function knobType(name: string): KnobType {
  return name === OVEN_KNOBS.temp ? "temperature" : name === OVEN_KNOBS.mode ? "mode" : "plate";
}

/** Readable name of a model element: "Kochfeld vorne links", "Backofen Temperatur", "Kontrolllampe Kochfeld",
 * "Backofenlicht", "Kochfeld vorne links verdeckt". */
export function useElementName(stove: Stove | undefined) {
  const { t } = useTranslation();
  const knobName = (name: string) => {
    const type = knobType(name);
    const plate = stove?.plates[name];
    if (type === "plate") return plate ? `${t("learn.type.plate")} ${t(`plate.${plate}`)}` : name;
    return t(`learn.type.${type}`);
  };
  return (element: string) => {
    const [kind, name = ""] = element.split(":");
    if (kind === "knob") return knobName(name);
    if (kind === "covered") return t("ml.covered", { knob: knobName(name) });
    if (kind === "window") return t("ml.window");
    if (kind === "lamp") {
      const parts = stove?.lamps?.[name]?.parts;
      return parts?.length ? t(`status.lamp.${parts.length > 1 ? "hob_oven" : parts[0]}`) : name;
    }
    return element;
  };
}

/** A value as the user knows it: "3", "aus", "150 °C", "Umluft", "an". */
export function useValueText() {
  const { t } = useTranslation();
  return (element: string, label: string | null | undefined) => {
    if (label == null) return "–";
    const [kind, name = ""] = element.split(":");
    if (kind === "lamp" || kind === "window") return label === "on" ? t("common.on") : t("common.off");
    if (kind === "covered") return label === "yes" ? t("common.yes") : t("common.no");
    const type = knobType(name);
    if (type === "mode") return t(`ovenMode.${label}`, { defaultValue: label });
    if (type === "temperature") return label === "0" ? t("learn.off") : label === "max" ? "max" : `${label} °C`;
    return label;
  };
}

/** Small tag: where a knob reading comes from (model, painted line, none). */
export function SourceTag({ source, why, className }: { source: Source; why?: string; className?: string }) {
  const { t } = useTranslation();
  const title = t(`ml.sourceTitle.${source}`) + (why ? ` (${t(`ml.why.${why}`, { defaultValue: why })})` : "");
  return (
    <span title={title} aria-label={title}
      className={clsx("inline-flex h-4 items-center rounded px-1 text-[10px] font-medium leading-none tracking-wide",
        source === "ml" ? "bg-signal/20 text-signal" : source === "line" ? "bg-white/10 text-muted" : "bg-white/5 text-faint",
        className)}>
      {t(`ml.source.${source}`)}
    </span>
  );
}
