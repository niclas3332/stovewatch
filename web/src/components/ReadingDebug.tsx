import clsx from "clsx";
import { Check, ChevronDown, X } from "lucide-react";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { Status } from "../lib/api";
import { explainKnob, lightBucket } from "../lib/ml";
import { useStove } from "../lib/stove";
import { useElementName, useValueText } from "./Ml";

const OPEN_KEY = "stovewatch:readingDebug";

/** "How was it read?": per knob what the model and the line read in this check, whether each counts and why not. */
export function ReadingDebug({ s }: { s: Status }) {
  const { t } = useTranslation();
  const stove = useStove().data;
  const name = useElementName(stove);
  const value = useValueText();
  const [open, setOpen] = useState(() => localStorage.getItem(OPEN_KEY) === "1");
  const toggle = () => {
    localStorage.setItem(OPEN_KEY, open ? "0" : "1");
    setOpen(!open);
  };
  const knobs = Object.keys(s.knobs ?? {});
  if (!knobs.length) return null;
  const rules = s.rules;
  const bucket = lightBucket(s.light);
  // near 100 % whole numbers hide the difference that decides (99.94 % below a threshold of 99.95 %): rounded down,
  // with two decimals there
  const pct = (v: number) => (v >= 0.99 && v < 1 ? `${(Math.floor(v * 10000) / 100).toFixed(2)} %` : `${Math.round(v * 100)} %`);
  return (
    <section className="mt-4 rounded-xl border border-line bg-panel">
      <button onClick={toggle} aria-expanded={open}
        className="flex w-full items-center justify-between gap-2 px-4 py-3 text-left text-sm text-muted hover:text-ink">
        <span>{t("debug.title")}</span>
        <ChevronDown className={clsx("size-4 transition-transform", open && "rotate-180")} />
      </button>
      {open && (
        <div className="space-y-3 px-4 pb-4">
          <p className="text-xs leading-relaxed text-faint">
            {t("debug.light", { value: s.light != null ? Math.round(s.light) : "–", text: bucket ? t(`learn.lightText.${bucket}`) : "–" })}{" "}
            {rules && t("debug.rules", { light: rules.line_min_light, depth: rules.line_min_depth, tested: rules.ml_min_tested, target: pct(rules.ml_target) })}
          </p>
          <ul className="space-y-2">
            {knobs.map((n) => {
              const e = explainKnob(s.knobs?.[n], rules, s.light, s.mode);
              const el = `knob:${n}`;
              return (
                <li key={n} className="rounded-lg bg-raised px-3 py-2 text-xs">
                  <div className="mb-1 flex items-baseline justify-between gap-2 text-sm">
                    <span className="truncate">{name(el)}</span>
                    <span className="shrink-0 font-semibold tabular-nums">
                      {e.value != null ? value(el, e.value) : "–"}
                      <span className="ml-1.5 text-xs font-normal text-muted">{t(`debug.by.${e.by ?? "none"}`)}</span>
                    </span>
                  </div>
                  <Line ok={!!e.model?.counts} label={t("debug.model")}>
                    {e.model ? (
                      <>
                        {value(el, e.model.value)} · {t("debug.sure", { p: pct(e.model.confidence) })}
                        {e.model.threshold != null && ` · ${t("debug.from", { p: pct(e.model.threshold) })}`}
                        {` · ${t("debug.tested", { count: e.model.tested })}`}
                        {e.model.why && <span className="text-warm"> · {t(`debug.why.${e.model.why}`)}</span>}
                      </>
                    ) : t("debug.noModel")}
                  </Line>
                  <Line ok={e.line.counts} label={t("debug.line")}>
                    {e.line.value != null ? value(el, e.line.value) : "–"}
                    {e.line.depth != null && ` · ${t("debug.contrast", { v: e.line.depth.toFixed(2) })}`}
                    {e.line.why && (
                      <span className={e.line.why === "model_counts" ? "text-faint" : "text-warm"}> · {t(`debug.why.${e.line.why}`)}</span>
                    )}
                  </Line>
                </li>
              );
            })}
          </ul>
        </div>
      )}
    </section>
  );
}

function Line({ ok, label, children }: { ok: boolean; label: string; children: React.ReactNode }) {
  return (
    <div className="flex items-start gap-1.5 text-muted">
      {ok ? <Check className="mt-px size-3.5 shrink-0 text-good" /> : <X className="mt-px size-3.5 shrink-0 text-faint" />}
      <span><span className="text-ink">{label}:</span> {children}</span>
    </div>
  );
}
