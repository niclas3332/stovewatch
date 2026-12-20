import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { Check, ChevronLeft, Database, ImageOff, SkipForward, Sun, X } from "lucide-react";
import { useEffect, useState } from "react";
import { useSearchParams } from "react-router";
import { useTranslation } from "react-i18next";
import Models from "../components/Models";
import { ErrorText, Loading } from "../components/ui";
import {
  api,
  type LearnKnob,
  type LearnLight,
  type LearnedData,
  type LearnedRun,
  type LearnRun,
  type LearnState,
  type RunLight,
} from "../lib/api";
import { clock, dateLabel } from "../lib/format";

const dateTime = (iso: string) => `${dateLabel(iso.slice(0, 10))} ${clock(iso)}`;

/** Readable name of a knob: its plate, or what it sets on the oven. */
function useKnobName(state: LearnState | undefined) {
  const { t } = useTranslation();
  return (knob: LearnKnob | undefined, name: string) => {
    const plate = state?.plates[name];
    if (knob?.type === "plate" && plate) return `${t("learn.type.plate")} ${t(`plate.${plate}`)}`;
    return knob ? t(`learn.type.${knob.type}`) : name;
  };
}

/** Light in words: "bright (80), IR off". */
function useLightText() {
  const { t } = useTranslation();
  return (light: LearnLight | RunLight | null | undefined) => {
    if (!light) return t("learn.light", { text: t("learn.lightUnknown") });
    const parts = [];
    if (light.text) parts.push(`${t(`learn.lightText.${light.text}`)} (${Math.round(light.panel ?? 0)})`);
    const modes = "modes" in light ? light.modes : [light.mode];
    for (const m of modes) if (m !== "color") parts.push(t(`learn.mode.${m}`, { defaultValue: m }));
    const irs = Array.isArray(light.ir) ? light.ir : light.ir ? [light.ir] : [];
    for (const ir of irs) parts.push(t(`learn.ir.${ir}`, { defaultValue: ir }));
    return t("learn.light", { text: parts.join(", ") || t("learn.lightUnknown") });
  };
}

/** A position as the user knows it from the knob: "level 3" / "off" / "150 °C" / "fan". off: it is the first
 * position (positions go from off to the last one). */
function usePositionText() {
  const { t } = useTranslation();
  return (type: LearnKnob["type"] | undefined, label: string, off: boolean) => {
    if (type === "mode") return t(`ovenMode.${label}`, { defaultValue: label });
    if (off) return t("learn.off");
    if (type === "temperature") return label === "max" ? "max" : `${label} °C`;
    return label;
  };
}

export default function Learn() {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const q = useQuery({
    queryKey: ["learn"],
    queryFn: () => api<LearnState>("/api/learn"),
    refetchInterval: (query) => (query.state.data?.run && !query.state.data.run.done ? 1000 : 5000),
  });
  const [applied, setApplied] = useState<string | null>(null);
  const act = useMutation({
    mutationFn: ({ action, knob, run }: { action: string; knob?: string; run?: string }) =>
      api<LearnState>(`/api/learn/${action}`, { method: "POST", body: JSON.stringify({ knob, run }) }),
    onSuccess: (data, { action, knob }) => {
      qc.setQueryData(["learn"], data);
      if (action === "apply") setApplied(knob ?? null);
      if (action === "start") setApplied(null);
    },
  });
  const knobName = useKnobName(q.data);
  const lightText = useLightText();
  const [params, setParams] = useSearchParams();
  const viewing = params.get("data");
  const tab = params.get("tab") === "models" ? "models" : "learn";

  if (q.isPending) return <Loading />;
  if (q.isError) return <ErrorText error={q.error} />;
  const { run, knobs } = q.data;
  const knob = run ? knobs.find((k) => k.name === run.knob) : undefined;
  const viewed = !run && viewing ? knobs.find((k) => k.name === viewing) : undefined;
  if (viewed) {
    return (
      <div className="mx-auto max-w-md">
        <LearnedView knob={viewed} name={knobName(viewed, viewed.name)} onBack={() => setParams({})} />
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-md space-y-4">
      {act.isError && <ErrorText error={act.error} />}
      {!run && (
        <div role="tablist" className="grid grid-cols-2 gap-1 rounded-xl bg-raised p-1">
          {(["learn", "models"] as const).map((k) => (
            <button key={k} role="tab" aria-selected={tab === k} onClick={() => setParams(k === "models" ? { tab: k } : {})}
              className={clsx("h-10 rounded-lg text-sm font-medium", tab === k ? "bg-panel text-ink shadow" : "text-muted hover:text-ink")}>
              {t(k === "models" ? "ml.tabModels" : "ml.tabLearn")}
            </button>
          ))}
        </div>
      )}
      {!run && tab === "models" && <Models />}
      {!run && tab === "learn" && (
        <>
          <div className="space-y-1.5">
            <h1 className="font-display text-2xl font-semibold">{t("learn.title")}</h1>
            <p className="text-sm leading-relaxed text-muted">{t("learn.intro")}</p>
          </div>
          {applied && (
            <p className="flex items-center gap-2 rounded-xl bg-good/15 px-4 py-3 text-sm text-good">
              <Check className="size-4 shrink-0" />{t("learn.applied", { knob: knobName(knobs.find((k) => k.name === applied), applied) })}
            </p>
          )}
          <ul className="space-y-3">
            {knobs.map((k) => (
              <li key={k.name} className="space-y-3 rounded-xl border border-line bg-panel p-4">
                <div className="flex items-baseline justify-between gap-3">
                  <span className="font-semibold">{knobName(k, k.name)}</span>
                  <span className="shrink-0 text-sm text-faint">{t("learn.positions", { count: k.positions.length })}</span>
                </div>
                <p className={clsx("text-sm", !k.readable ? "text-heat" : k.learned ? "text-good" : "text-muted")}>
                  {!k.readable ? t("learn.unreadable") : k.learned ? t("learn.learned", { time: dateTime(k.learned) }) : t("learn.fromLayout")}
                </p>
                {k.runs.length > 0 && (
                  <ul className="space-y-1.5">
                    {k.runs.map((r) => (
                      <li key={r.run} className="flex items-center gap-2 rounded-lg bg-raised py-1.5 pl-3 pr-1 text-sm">
                        <Sun className="size-3.5 shrink-0 text-faint" />
                        <span className="min-w-0 flex-1">
                          <span className="block">{t("learn.run", { time: dateTime(r.time) })}</span>
                          <span className="block text-xs text-muted">{lightText(r.light)}</span>
                        </span>
                        <button onClick={() => act.mutate({ action: "drop", knob: k.name, run: r.run })} disabled={act.isPending}
                          aria-label={t("learn.dropRun")} title={t("learn.dropRun")}
                          className="flex size-9 shrink-0 items-center justify-center rounded-lg text-muted hover:bg-panel hover:text-heat">
                          <X className="size-4" />
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
                <button disabled={!k.readable || act.isPending} onClick={() => act.mutate({ action: "start", knob: k.name })}
                  className={clsx("h-12 w-full rounded-xl font-medium disabled:opacity-40",
                    k.runs.length ? "border border-signal/50 text-ink" : "bg-signal text-white")}>
                  {k.runs.length ? t("learn.learnMore") : t("learn.start")}
                </button>
                {k.runs.length > 0 && <p className="text-xs leading-relaxed text-faint">{t("learn.moreHint")}</p>}
                {k.saved_runs > 0 && (
                  <button onClick={() => setParams({ data: k.name })}
                    className="flex h-11 w-full items-center justify-center gap-2 rounded-xl border border-line text-sm text-ink hover:bg-raised">
                    <Database className="size-4 text-muted" />{t("learn.showData")}
                  </button>
                )}
                {k.learned && (
                  <button onClick={() => act.mutate({ action: "reset", knob: k.name })} disabled={act.isPending}
                    className="w-full py-1 text-sm text-muted hover:text-ink">
                    {t("learn.reset")}
                  </button>
                )}
              </li>
            ))}
          </ul>
        </>
      )}
      {run && !run.done && (
        <Running run={run} knob={knob} state={q.data} name={knobName(knob, run.knob)}
          busy={act.isPending} onAction={(action) => act.mutate({ action })} />
      )}
      {run?.done && (
        <Finished run={run} knob={knob} name={knobName(knob, run.knob)} busy={act.isPending}
          onAction={(action) => act.mutate({ action, knob: run.knob })} />
      )}
    </div>
  );
}

/** Dots for every position: taken (tick), skipped (dash), the current one ringed. */
function Steps({ run, type }: { run: LearnRun; type: LearnKnob["type"] | undefined }) {
  const text = usePositionText();
  return (
    <ol className="flex flex-wrap gap-1">
      {run.positions.map((p, i) => {
        const taken = run.angles[i] != null;
        const current = i === run.index && !run.done;
        return (
          <li key={p} className={clsx("flex h-7 min-w-7 items-center justify-center rounded-full px-1.5 text-xs font-medium",
            taken ? "bg-good/20 text-good" : run.skipped[i] ? "bg-raised text-faint line-through"
              : current ? "bg-signal/20 text-ink ring-2 ring-signal" : "bg-raised text-muted")}>
            {taken ? <Check className="size-3.5" /> : type === "plate" ? p : text(type, p, i === 0)}
          </li>
        );
      })}
    </ol>
  );
}

function Running({ run, knob, state, name, busy, onAction }: {
  run: LearnRun;
  knob: LearnKnob | undefined;
  state: LearnState;
  name: string;
  busy: boolean;
  onAction: (action: string) => void;
}) {
  const { t } = useTranslation();
  const text = usePositionText();
  const lightText = useLightText();
  const [tick, setTick] = useState(0);
  const [broken, setBroken] = useState(false);
  useEffect(() => {
    const id = window.setInterval(() => setTick((n) => n + 1), 1000);
    return () => window.clearInterval(id);
  }, []);
  const target = run.positions[run.index];
  const reason = state.live.time ? (state.live.reason ?? "ok") : "waiting";
  const good = reason === "ok";
  const old = run.old[run.index];
  const big = text(knob?.type, target, run.index === 0);

  return (
    <section className="space-y-4">
      <div className="flex items-baseline justify-between gap-3">
        <h1 className="font-display text-lg font-semibold">{name}</h1>
        <span className="shrink-0 text-sm text-muted">{t("learn.step", { n: run.index + 1, count: run.positions.length })}</span>
      </div>
      <Steps run={run} type={knob?.type} />

      <div className="rounded-2xl border border-line bg-panel p-5 text-center">
        <div className="text-sm text-muted">{run.index === 0 ? t("learn.startAt") : t("learn.turnTo")}</div>
        <div className="font-display text-6xl font-semibold leading-tight text-ink">
          {knob?.type === "plate" && run.index !== 0 ? target : big}
        </div>
        {knob?.type === "plate" && run.index !== 0 && <div className="text-sm text-muted">{t("learn.level", { n: target })}</div>}
        <p className="mt-3 text-sm leading-relaxed text-muted">{t("learn.how")}</p>
      </div>

      <div className="overflow-hidden rounded-2xl border border-line bg-raised">
        {broken ? (
          <div className="flex aspect-square items-center justify-center gap-2 text-sm text-faint">
            <ImageOff className="size-5" />{t("learn.noPicture")}
          </div>
        ) : (
          <img src={`/api/learn/picture?t=${tick}`} alt={name} onError={() => setBroken(true)} onLoad={() => setBroken(false)}
            className="block aspect-square w-full object-contain" />
        )}
        <div className={clsx("space-y-2 px-4 py-3", good ? "bg-good/10" : "bg-warm/10")}>
          <div className={clsx("text-base font-medium", good ? "text-good" : "text-warm")}>{t(`learn.reason.${reason}`)}</div>
          <div className="flex items-center gap-3">
            <div className="h-2 flex-1 overflow-hidden rounded-full bg-page">
              <div className="h-full rounded-full bg-good transition-[width]"
                style={{ width: `${(state.hold.reads / state.hold.needed) * 100}%` }} />
            </div>
            <span className="shrink-0 text-xs tabular-nums text-muted">{t("learn.hold", { n: state.hold.reads, needed: state.hold.needed })}</span>
          </div>
          <div className="flex flex-wrap gap-x-4 gap-y-1 text-sm text-muted">
            {state.live.angle != null && <span className="tabular-nums">{t("learn.angle", { angle: state.live.angle })}</span>}
            {state.live.level != null && <span>{t("learn.reads", { label: text(knob?.type, state.live.level, state.live.level === knob?.positions[0]) })}</span>}
            {old != null && <span className="tabular-nums text-faint">{t("learn.oldAngle", { angle: Math.round(old) })}</span>}
          </div>
          {state.live.light && <div className="flex items-center gap-1.5 text-sm text-muted"><Sun className="size-3.5" />{lightText(state.live.light)}</div>}
        </div>
      </div>

      {/* the picture refreshes once a second; a broken one retries with the next tick */}
      {broken && <img src={`/api/learn/picture?t=${tick}`} alt="" className="hidden" onLoad={() => setBroken(false)} />}

      <div className="grid grid-cols-3 gap-2">
        <button onClick={() => onAction("back")} disabled={busy || run.index === 0}
          className="flex h-12 items-center justify-center gap-1 rounded-xl border border-line text-sm disabled:opacity-40">
          <ChevronLeft className="size-4" />{t("learn.back")}
        </button>
        <button onClick={() => onAction("skip")} disabled={busy}
          className="flex h-12 items-center justify-center gap-1 rounded-xl border border-line text-sm disabled:opacity-40">
          <SkipForward className="size-4" />{t("learn.skip")}
        </button>
        <button onClick={() => onAction("cancel")} disabled={busy}
          className="flex h-12 items-center justify-center gap-1 rounded-xl border border-heat/40 text-sm text-heat disabled:opacity-40">
          <X className="size-4" />{t("learn.cancel")}
        </button>
      </div>
    </section>
  );
}

function Finished({ run, knob, name, busy, onAction }: {
  run: LearnRun;
  knob: LearnKnob | undefined;
  name: string;
  busy: boolean;
  onAction: (action: string) => void;
}) {
  const { t } = useTranslation();
  const text = usePositionText();
  const lightText = useLightText();
  const res = run.result;
  const problems = res?.problems ?? [];
  const blocked = problems.includes("missing") || problems.includes("order");
  const deg = (v: number | null | undefined) => (v != null ? `${Math.round(v)}°` : "–");
  const maxSpread = Math.max(0, ...(res?.spread ?? []).map((v) => v ?? 0));
  return (
    <section className="space-y-4">
      <div className="space-y-1">
        <h1 className="font-display text-lg font-semibold">{name}</h1>
        <p className="flex items-center gap-1.5 text-sm text-good"><Check className="size-4" />{t("learn.done")}</p>
        <p className="flex items-center gap-1.5 text-sm text-muted"><Sun className="size-3.5" />{lightText(res?.light)}</p>
        {res && res.runs > 1 && <p className="text-sm text-muted">{t("learn.mean", { count: res.runs })}</p>}
      </div>
      <table className="w-full overflow-hidden rounded-xl border border-line bg-panel text-sm">
        <thead className="text-left text-xs text-muted">
          <tr className="border-b border-line">
            <th className="px-2 py-2 font-normal">{t("learn.position")}</th>
            <th className="px-2 py-2 text-right font-normal">{t("learn.old")}</th>
            <th className="px-2 py-2 text-right font-normal">{t("learn.this")}</th>
            <th className="px-2 py-2 text-right font-normal">{t("learn.new")}</th>
            <th className="px-2 py-2 text-right font-normal">{t("learn.diff")}</th>
          </tr>
        </thead>
        <tbody className="tabular-nums">
          {run.positions.map((p, i) => {
            const old = run.old[i];
            const now = res?.angles[i] ?? null;
            const spread = res?.spread[i] ?? null;
            const diff = old != null && now != null ? ((now - old + 540) % 360) - 180 : null;
            return (
              <tr key={p} className="border-b border-line last:border-0">
                <td className="px-2 py-2">{text(knob?.type, p, i === 0)}</td>
                <td className="px-2 py-2 text-right text-muted">{deg(old)}</td>
                <td className="px-2 py-2 text-right text-muted">
                  {run.skipped[i] ? <span className="text-faint" title={t("learn.skipped")}>–*</span> : deg(res?.this[i])}
                </td>
                <td className="px-2 py-2 text-right">
                  {deg(now)}
                  {spread != null && spread >= 3 && <span className="block text-[11px] text-warm">±{Math.round(spread)}°</span>}
                </td>
                <td className={clsx("px-2 py-2 text-right", diff != null && Math.abs(diff) >= 8 ? "font-semibold text-warm" : "text-faint")}>
                  {diff != null ? `${diff > 0 ? "+" : ""}${Math.round(diff)}°` : ""}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {run.skipped.some(Boolean) && <p className="text-xs text-faint">* {t("learn.skipped")}</p>}
      {maxSpread >= 5 && <p className="rounded-xl bg-warm/15 px-4 py-3 text-sm text-warm">{t("learn.spread", { deg: Math.round(maxSpread) })}</p>}
      {problems.map((p) => (
        <p key={p} className={clsx("rounded-xl px-4 py-3 text-sm", p === "close" ? "bg-warm/15 text-warm" : "bg-heat/15 text-heat")}>
          {t(`learn.problem.${p}`)}
        </p>
      ))}
      <div className="grid gap-2">
        <button onClick={() => onAction("apply")} disabled={busy || blocked}
          className="h-12 rounded-xl bg-signal font-medium text-white disabled:opacity-40">{t("learn.apply")}</button>
        <div className="grid grid-cols-2 gap-2">
          <button onClick={() => onAction("back")} disabled={busy}
            className="h-12 rounded-xl border border-line text-sm">{t("learn.redo")}</button>
          <button onClick={() => onAction("cancel")} disabled={busy}
            className="h-12 rounded-xl border border-heat/40 text-sm text-heat">{t("learn.discard")}</button>
        </div>
        <p className="text-xs leading-relaxed text-faint">{t("learn.discardHint")}</p>
      </div>
    </section>
  );
}

/** Everything learned for one knob: per run the saved angle of every position, its light and the knob pictures. */
function LearnedView({ knob, name, onBack }: { knob: LearnKnob; name: string; onBack: () => void }) {
  const { t } = useTranslation();
  const q = useQuery({
    queryKey: ["learn-data", knob.name],
    queryFn: () => api<LearnedData>(`/api/learn/data?knob=${encodeURIComponent(knob.name)}`),
  });
  const [big, setBig] = useState<string | null>(null);
  useEffect(() => {
    if (!big) return;
    const close = (e: KeyboardEvent) => e.key === "Escape" && setBig(null);
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [big]);

  return (
    <section className="space-y-4">
      <button onClick={onBack} className="-ml-2 flex h-10 items-center gap-1 rounded-lg px-2 text-sm text-muted hover:text-ink">
        <ChevronLeft className="size-4" />{t("learn.back")}
      </button>
      <div className="space-y-1.5">
        <h1 className="font-display text-xl font-semibold">{name}</h1>
        <p className="text-sm leading-relaxed text-muted">{t("learn.dataIntro")}</p>
      </div>
      {q.isPending && <Loading />}
      {q.isError && <ErrorText error={q.error} />}
      {q.data && q.data.runs.length === 0 && <p className="text-sm text-muted">{t("learn.noData")}</p>}
      {q.data?.runs.map((r) => (
        <LearnedRunCard key={r.run} run={r} data={q.data} type={knob.type} onPicture={setBig} />
      ))}
      {big && (
        <div role="dialog" aria-modal="true" onClick={() => setBig(null)}
          className="fixed inset-0 z-50 flex flex-col items-center justify-center gap-3 bg-black/85 p-4">
          <img src={big} alt="" className="w-full max-w-sm rounded-xl object-contain [image-rendering:pixelated]" />
          <button onClick={() => setBig(null)} className="flex h-11 items-center gap-1.5 rounded-xl border border-white/30 px-4 text-sm text-white">
            <X className="size-4" />{t("learn.close")}
          </button>
        </div>
      )}
    </section>
  );
}

function LearnedRunCard({ run, data, type, onPicture }: {
  run: LearnedRun;
  data: LearnedData;
  type: LearnKnob["type"];
  onPicture: (url: string) => void;
}) {
  const { t } = useTranslation();
  const text = usePositionText();
  const lightText = useLightText();
  const deg = (v: number | null | undefined) => (v != null ? `${Math.round(v)}°` : "–");
  const status = run.in_table ? "inTable" : run.applied === false ? "discarded" : run.applied ? "appliedNotInTable" : "oldRun";
  return (
    <article className="overflow-hidden rounded-xl border border-line bg-panel">
      <header className="space-y-1 border-b border-line px-4 py-3">
        <div className="flex items-baseline justify-between gap-3">
          <span className="font-medium">{run.time ? dateTime(run.time) : run.run}</span>
          <span className={clsx("shrink-0 rounded-full px-2 py-0.5 text-xs",
            status === "inTable" ? "bg-good/15 text-good" : status === "discarded" ? "bg-heat/15 text-heat" : "bg-raised text-muted")}>
            {t(`learn.${status}`)}
          </span>
        </div>
        <p className="flex items-center gap-1.5 text-xs text-muted"><Sun className="size-3.5 shrink-0" />{lightText(run.light)}</p>
        {!run.fits && <p className="text-xs text-warm">{t("learn.notFits")}</p>}
      </header>
      <ul>
        {run.steps.map((s) => {
          const inUse = run.fits ? data.table[s.index] : null;
          return (
            <li key={s.index} className="flex items-center gap-3 border-b border-line px-4 py-2.5 last:border-0">
              <div className="w-20 shrink-0">
                <div className={clsx("text-base font-semibold", s.skipped && "text-faint line-through")}>{text(type, s.label, s.index === 0)}</div>
                <div className="text-xs tabular-nums text-muted">
                  {s.skipped ? t("learn.skippedShort") : `${t("learn.saved")} ${deg(s.angle)}`}
                </div>
                {run.fits && <div className="text-xs tabular-nums text-faint">{t("learn.inUse")} {deg(inUse)}</div>}
              </div>
              <div className="min-w-0 flex-1">
                {s.images.length > 0 && s.step ? (
                  <div className="flex gap-1.5">
                    {s.images.slice(0, 3).map((f) => {
                      const url = `/api/learn/image/${run.run}/${s.step}/${f}`;
                      return (
                        <button key={f} onClick={() => onPicture(url)} className="overflow-hidden rounded-lg bg-raised">
                          <img src={url} alt={text(type, s.label, s.index === 0)} loading="lazy" className="block size-16 object-cover" />
                        </button>
                      );
                    })}
                  </div>
                ) : (
                  <span className="text-xs text-faint">{t("learn.noPictures")}</span>
                )}
                {s.light && <div className="mt-1 truncate text-[11px] text-faint">{lightText(s.light)}</div>}
              </div>
            </li>
          );
        })}
      </ul>
    </article>
  );
}
