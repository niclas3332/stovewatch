import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { Check, ChevronLeft, ImageOff, SkipForward, X } from "lucide-react";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { ErrorText, Loading } from "../components/ui";
import { api, type LearnKnob, type LearnRun, type LearnState } from "../lib/api";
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

/** A position as the user knows it from the knob: "level 3" / "off" / "150 °C" / "fan". */
function usePositionText() {
  const { t } = useTranslation();
  return (type: LearnKnob["type"] | undefined, label: string) => {
    if (type === "mode") return t(`ovenMode.${label}`, { defaultValue: label });
    if (label === "0" || label === "off") return t("learn.off");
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
    mutationFn: ({ action, knob }: { action: string; knob?: string }) =>
      api<LearnState>(`/api/learn/${action}`, { method: "POST", body: JSON.stringify(knob ? { knob } : {}) }),
    onSuccess: (data, { action, knob }) => {
      qc.setQueryData(["learn"], data);
      if (action === "apply") setApplied(knob ?? null);
      if (action === "start") setApplied(null);
    },
  });
  const knobName = useKnobName(q.data);

  if (q.isPending) return <Loading />;
  if (q.isError) return <ErrorText error={q.error} />;
  const { run, knobs } = q.data;
  const knob = run ? knobs.find((k) => k.name === run.knob) : undefined;

  return (
    <div className="mx-auto max-w-md space-y-4">
      {act.isError && <ErrorText error={act.error} />}
      {!run && (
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
                <button disabled={!k.readable || act.isPending} onClick={() => act.mutate({ action: "start", knob: k.name })}
                  className="h-12 w-full rounded-xl bg-signal font-medium text-white disabled:opacity-40">
                  {t("learn.start")}
                </button>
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
            {taken ? <Check className="size-3.5" /> : type === "plate" ? p : text(type, p)}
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
  const big = text(knob?.type, target);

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
          {knob?.type === "plate" && target !== "0" ? target : big}
        </div>
        {knob?.type === "plate" && target !== "0" && <div className="text-sm text-muted">{t("learn.level", { n: target })}</div>}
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
            {state.live.level != null && <span>{t("learn.reads", { label: text(knob?.type, state.live.level) })}</span>}
            {old != null && <span className="tabular-nums text-faint">{t("learn.oldAngle", { angle: Math.round(old) })}</span>}
          </div>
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
  const problems = run.result?.problems ?? [];
  const blocked = problems.includes("missing") || problems.includes("order");
  return (
    <section className="space-y-4">
      <div>
        <h1 className="font-display text-lg font-semibold">{name}</h1>
        <p className="flex items-center gap-1.5 text-sm text-good"><Check className="size-4" />{t("learn.done")}</p>
      </div>
      <table className="w-full overflow-hidden rounded-xl border border-line bg-panel text-sm">
        <thead className="text-left text-xs text-muted">
          <tr className="border-b border-line">
            <th className="px-3 py-2 font-normal">{t("learn.position")}</th>
            <th className="px-3 py-2 text-right font-normal">{t("learn.old")}</th>
            <th className="px-3 py-2 text-right font-normal">{t("learn.new")}</th>
            <th className="px-3 py-2 text-right font-normal">{t("learn.diff")}</th>
          </tr>
        </thead>
        <tbody className="tabular-nums">
          {run.positions.map((p, i) => {
            const old = run.old[i];
            const now = run.result?.angles[i] ?? null;
            const diff = old != null && now != null ? ((now - old + 540) % 360) - 180 : null;
            return (
              <tr key={p} className="border-b border-line last:border-0">
                <td className="px-3 py-2">{text(knob?.type, p)}</td>
                <td className="px-3 py-2 text-right text-muted">{old != null ? `${Math.round(old)}°` : "–"}</td>
                <td className="px-3 py-2 text-right">
                  {run.skipped[i] ? <span className="text-faint" title={t("learn.skipped")}>{now != null ? `${Math.round(now)}°` : "–"}*</span>
                    : now != null ? `${Math.round(now)}°` : "–"}
                </td>
                <td className={clsx("px-3 py-2 text-right", diff != null && Math.abs(diff) >= 8 ? "font-semibold text-warm" : "text-faint")}>
                  {diff != null ? `${diff > 0 ? "+" : ""}${Math.round(diff)}°` : ""}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {run.skipped.some(Boolean) && <p className="text-xs text-faint">* {t("learn.skipped")}</p>}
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
      </div>
    </section>
  );
}
