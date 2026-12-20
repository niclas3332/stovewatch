import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { Check, Cpu, LoaderCircle, Minus, RefreshCw, X } from "lucide-react";
import { useTranslation } from "react-i18next";
import { api, type MlElement, type MlState, type MlTraining } from "../lib/api";
import { clock, dateLabel, duration } from "../lib/format";
import { bucketRows, elementUse, guardText, missingText, shownElements } from "../lib/ml";
import { useStove } from "../lib/stove";
import { useElementName, useValueText } from "./Ml";
import { ErrorText, Loading } from "./ui";

const pct = (v: number | null | undefined) => (v == null ? "–" : Math.round(v * 100));
const when = (iso: string | null | undefined) => (iso ? `${dateLabel(iso.slice(0, 10))} ${clock(iso)}` : "–");
const seconds = (s: number | undefined) => (s == null ? "–" : s < 60 ? `${s} s` : duration(Math.round(s / 60)));

export function useMl(fast = false) {
  return useQuery({
    queryKey: ["ml"],
    queryFn: () => api<MlState>("/api/ml"),
    // while a training is planned or running: often, to show when it is done
    refetchInterval: (q) => {
      const d = q.state.data;
      const busy = d?.enabled && (d.training.running || d.training.due_in_s != null);
      return busy || fast ? 3000 : 30_000;
    },
  });
}

/** Models of this installation: per knob / lamp / oven light the pictures, the test result per light and whether
 * the watch loop uses the model. */
export default function Models() {
  const { t } = useTranslation();
  const q = useMl();
  const qc = useQueryClient();
  const train = useMutation({
    mutationFn: () => api<MlTraining>("/api/ml/train", { method: "POST" }),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ["ml"] }),
  });
  if (q.isPending) return <Loading />;
  if (q.isError) return <ErrorText error={q.error} />;
  const d = q.data;
  if (!d.enabled) return <p className="rounded-xl border border-line bg-panel p-4 text-sm text-muted">{t("ml.off")}</p>;
  const list = shownElements(d.elements);
  const busy = !!d.training.running || d.training.due_in_s != null;
  const optimistic = list.some((e) => e.active?.metrics.optimistic);

  return (
    <div className="space-y-3">
      <p className="text-sm leading-relaxed text-muted">{t("ml.intro")}</p>
      {!d.backbone.ready && (
        <p className="rounded-xl bg-warm/15 px-4 py-3 text-sm text-warm">{t("ml.backboneMissing", { name: d.backbone.name })}</p>
      )}
      <section className="space-y-3 rounded-xl border border-line bg-panel p-4">
        <TrainingLine training={d.training} />
        {d.reader.last_ms != null && (
          <p className="flex items-center gap-1.5 text-xs text-faint"><Cpu className="size-3.5" />{t("ml.readerTime", { ms: d.reader.last_ms })}</p>
        )}
        {d.reader.error && <p className="text-xs text-heat">{d.reader.error}</p>}
        <button onClick={() => train.mutate()} disabled={train.isPending || busy || !d.backbone.ready}
          className="flex h-12 w-full items-center justify-center gap-2 rounded-xl bg-signal font-medium text-white disabled:opacity-40">
          <RefreshCw className={clsx("size-4", d.training.running && "animate-spin")} />{t("ml.train")}
        </button>
        <p className="text-xs leading-relaxed text-faint">{t("ml.trainHint")}</p>
        {train.isError && <ErrorText error={train.error} />}
      </section>
      {optimistic && <p className="rounded-xl bg-warm/10 px-4 py-3 text-xs leading-relaxed text-warm">{t("ml.optimistic")}</p>}
      <ul className="space-y-3">
        {list.map((e) => <ElementCard key={e.element} e={e} loaded={d.loaded} ready={d.backbone.ready} />)}
      </ul>
      <p className="text-xs leading-relaxed text-faint">
        {t("ml.bucketHint", { n: d.limits.min_bucket_pictures, pct: pct(d.limits.target_accuracy) })}
      </p>
      <p className="text-xs leading-relaxed text-faint">{t("ml.lampHint")}</p>
    </div>
  );
}

function TrainingLine({ training }: { training: MlTraining }) {
  const { t } = useTranslation();
  const reasons = (r: string[]) => r.map((x) => t(`ml.reason.${x}`, { defaultValue: x })).join(", ");
  const last = training.last;
  return (
    <div className="space-y-1 text-sm">
      {training.running ? (
        <p className="flex items-center gap-2 font-medium text-signal">
          <LoaderCircle className="size-4 animate-spin" />
          {t("ml.trainingState.running", { time: clock(training.running.started) })}
          <span className="font-normal text-muted">({reasons(training.running.reasons)})</span>
        </p>
      ) : training.due_in_s != null ? (
        <p className="text-ink">
          {t("ml.trainingState.due", { s: training.due_in_s })}{" "}
          <span className="text-muted">({reasons(training.reasons)})</span>
        </p>
      ) : (
        <p className="text-muted">{t("ml.trainingState.idle")}</p>
      )}
      {last ? (
        last.ok === false ? (
          <div className="space-y-1">
            <p className="text-heat">{t("ml.trainingState.failed", { time: when(last.started) })}</p>
            {last.error && <pre className="max-h-24 overflow-auto whitespace-pre-wrap rounded-lg bg-raised p-2 text-[11px] text-muted">{last.error}</pre>}
          </div>
        ) : (
          <p className="text-muted">{t("ml.trainingState.last", { time: when(last.started), duration: seconds(last.seconds) })}</p>
        )
      ) : (
        !training.running && <p className="text-faint">{t("ml.trainingState.never")}</p>
      )}
    </div>
  );
}

function ElementCard({ e, loaded, ready }: { e: MlElement; loaded: string[]; ready: boolean }) {
  const { t } = useTranslation();
  const stove = useStove().data;
  const name = useElementName(stove);
  const value = useValueText();
  const use = elementUse(e, loaded, ready);
  const m = e.active?.metrics;
  const total = Object.values(e.samples).reduce((a, b) => a + b, 0);
  const missing = use.use === "missing" ? missingText(use.missing) : null;
  const sources = Object.entries(e.sources);

  return (
    <li className="space-y-3 rounded-xl border border-line bg-panel p-4">
      <div className="flex items-start justify-between gap-3">
        <span className="font-semibold">{name(e.element)}</span>
        <span className={clsx("shrink-0 rounded-full px-2 py-0.5 text-xs",
          use.use === "used" ? "bg-good/15 text-good" : use.use === "waiting" ? "bg-signal/15 text-signal"
            : use.use === "untested" ? "bg-warm/15 text-warm" : "bg-raised text-muted")}>
          {t(`ml.use.${use.use}`)}
        </span>
      </div>
      {missing && <p className="text-sm text-warm">{t(`ml.missing.${missing.key}`, missing.values)}</p>}

      <div className="space-y-1.5">
        <div className="flex items-baseline justify-between gap-3 text-xs text-muted">
          <span>{t("ml.pictures")} · {total}</span>
          {sources.length > 0 && (
            <span className="text-right">{sources.map(([s, n]) => `${t(`ml.sourceKind.${s}`, { defaultValue: s })} ${n}`).join(" · ")}</span>
          )}
        </div>
        {e.labels.length > 0 ? (
          <div className="flex flex-wrap gap-1">
            {e.labels.map((l) => {
              const n = e.samples[l] ?? 0;
              return (
                <span key={l} className={clsx("flex h-7 items-center gap-1.5 rounded-lg px-2 text-xs tabular-nums",
                  n ? "bg-raised text-ink" : "bg-raised/50 text-faint")}>
                  <span className="font-medium">{value(e.element, l)}</span>
                  <span className={n ? "text-muted" : "text-faint"}>{n}</span>
                </span>
              );
            })}
          </div>
        ) : total === 0 && <p className="text-xs text-faint">{t("ml.noPictures")}</p>}
      </div>

      {m ? (
        <div className="space-y-2">
          <p className="text-sm">
            {t("ml.accuracy", { pct: pct(m.accuracy), n: m.n })}
            {m.pm1 != null && e.element.startsWith("knob:") && <span className="text-muted"> · {t("ml.pm1", { pct: pct(m.pm1) })}</span>}
          </p>
          <div>
            <div className="mb-1 text-xs text-muted">{t("ml.lights")}</div>
            <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4">
              {bucketRows(m.buckets).map(([light, b]) => (
                <div key={light} className={clsx("rounded-lg px-2.5 py-2 text-xs ring-1",
                  b?.reliable ? "bg-good/10 ring-good/30" : "bg-raised ring-line")}>
                  <div className="text-muted">{t(`learn.lightText.${light}`, { defaultValue: t(`learn.mode.${light}`, { defaultValue: light }) })}</div>
                  {b ? (
                    <>
                      <div className="text-sm font-semibold tabular-nums">{pct(b.accuracy)} % <span className="text-xs font-normal text-faint">({b.n})</span></div>
                      <div className={clsx("flex items-center gap-1", b.reliable ? "text-good" : "text-muted")}>
                        {b.reliable ? <Check className="size-3" /> : <X className="size-3" />}
                        {b.reliable ? t("ml.reliable") : b.kinds === 1 && b.n > 0 ? t("ml.onePosition") : t("ml.notReliable")}
                      </div>
                    </>
                  ) : (
                    <div className="flex items-center gap-1 pt-0.5 text-faint"><Minus className="size-3" />{t("ml.notLearned")}</div>
                  )}
                </div>
              ))}
            </div>
          </div>
          <p className="text-xs text-faint">{t("ml.model", { time: when(e.active?.created), samples: e.active?.samples })}</p>
        </div>
      ) : (
        <p className="text-xs text-faint">{t("ml.noModel")}</p>
      )}
      {e.last && !e.last.active && e.last.reason && (
        <p className="text-xs text-warm">
          {t("ml.lastNotUsed", { reason: t(`ml.guard.${guardText(e.last.reason).key}`, guardText(e.last.reason).values) })}
        </p>
      )}
    </li>
  );
}
