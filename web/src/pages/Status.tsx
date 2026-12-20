import { useQuery } from "@tanstack/react-query";
import { Navigate } from "react-router";
import clsx from "clsx";
import { Camera, Check, Clock, Eye, EyeOff, LoaderCircle, MessageSquareWarning, Moon, Sun, User, Volume2, VolumeX, Zap } from "lucide-react";
import { type ReactNode, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Badge, ErrorText, Loading } from "../components/ui";
import { ConfirmSheet } from "../components/Confirm";
import { CorrectSheet } from "../components/Correct";
import { ReadingDebug } from "../components/ReadingDebug";
import { SourceTag } from "../components/Ml";
import { Ceran, KnobPanel, OvenWindow } from "../components/Stove";
import { api, type HistoryEvent, type PlateName, type Status } from "../lib/api";
import { clock, clockSeconds, duration } from "../lib/format";
import { lightBucket, readingSource } from "../lib/ml";
import { capitalize, plateOf, useStove } from "../lib/stove";

/** Latest run of the stove (GET /api/run): from the first "on" until everything is off again. */
type Run = { active: boolean; start: string; end: string | null; minutes: number; events: HistoryEvent[] } | null;

function useTick(ms: number) {
  const [n, setN] = useState(0);
  useEffect(() => {
    const id = window.setInterval(() => setN((x) => x + 1), ms);
    return () => window.clearInterval(id);
  }, [ms]);
  return n;
}

export default function StatusPage() {
  const q = useQuery({ queryKey: ["status"], queryFn: () => api<Status>("/api/status"), refetchInterval: 3000 });
  const tick = useTick(5000); // new photo every 5 s

  if (q.data?.setup_needed) return <Navigate to="/settings/setup" replace />;
  return (
    <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
      <section className="rounded-xl border border-line bg-panel p-2">
        <img src={`/api/photo?t=${tick}`} alt="" className="w-full rounded-lg bg-raised" />
        {q.data && <CameraFacts s={q.data} />}
        <KitchenSound />
      </section>
      <div>
        {q.isPending && <Loading />}
        {q.isError && <ErrorText error={q.error} />}
        {q.data && <StoveCard s={q.data} />}
        {q.data && <ReadingDebug s={q.data} />}
      </div>
    </div>
  );
}

/** Live sound of the camera microphone (GET /api/audio, MP3). Only connected while switched on. */
function KitchenSound() {
  const { t } = useTranslation();
  const [on, setOn] = useState(false);
  const [state, setState] = useState<"connecting" | "live" | "error">("connecting");
  const [session, setSession] = useState(0); // new URL per start: no cached, stale stream
  const start = () => { setState("connecting"); setSession((n) => n + 1); setOn(true); };
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 px-2 pb-1 pt-2">
      <button onClick={() => (on ? setOn(false) : start())}
        className={clsx("flex h-9 items-center gap-2 rounded-lg px-3 text-sm ring-1",
          on ? "bg-signal/15 text-ink ring-signal/40" : "text-muted ring-line hover:text-ink")}>
        {on ? <VolumeX className="size-4" /> : <Volume2 className="size-4" />}
        {on ? t("status.sound.stop") : t("status.sound.listen")}
      </button>
      {on && (
        <span className={clsx("flex items-center gap-1.5 text-sm", state === "error" ? "text-warm" : "text-muted")}>
          {state === "connecting" && <LoaderCircle className="size-3.5 animate-spin" />}
          {state === "live" && <span className="size-2 animate-pulse rounded-full bg-heat" />}
          {state === "error" ? (
            <button onClick={start} className="underline-offset-2 hover:underline">{t("status.sound.error")}</button>
          ) : t(`status.sound.${state}`)}
        </span>
      )}
      {on && state === "live" && <span className="text-xs text-faint">{t("status.sound.hint")}</span>}
      {on && state !== "error" && (
        <audio key={session} src={`/api/audio?s=${session}`} autoPlay
          onPlaying={() => setState("live")} onWaiting={() => setState("connecting")} onError={() => setState("error")} onEnded={() => setState("error")} />
      )}
    </div>
  );
}

function Fact({ icon, title, children, warn }: { icon: ReactNode; title: string; children: ReactNode; warn?: boolean }) {
  return (
    <span title={title} className={clsx("flex items-center gap-1.5", warn ? "text-heat" : "text-muted")}>
      <span className="[&>svg]:size-3.5">{icon}</span>
      {children}
    </span>
  );
}

/** Camera state in one line under the photo; the icons carry the meaning, the tooltip names it. */
function CameraFacts({ s }: { s: Status }) {
  const { t } = useTranslation();
  // issues the camera fact already shows are not repeated as a badge
  const shown = new Set(["person_in_front"]);
  if (s.camera_offline) shown.add("camera_offline");
  if (s.camera === "no_picture") shown.add("no_picture");
  if (s.camera === "moved") shown.add("camera_moved");
  const issues = (s.issues ?? []).filter((i) => !shown.has(i));
  return (
    <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 px-2 pb-1 pt-2.5 text-sm">
      <Fact icon={<Clock />} title={t("status.lastCheck")}>{clockSeconds(s.time)}</Fact>
      <Fact icon={<Camera />} title={t("status.cameraState")} warn={s.camera_offline || s.camera !== "in_place"}>
        {s.camera_offline ? t("status.offline") : t(`camera.${s.camera ?? "unknown"}`)}
      </Fact>
      <Fact icon={s.mode === "color" ? <Eye /> : <EyeOff />} title={t("status.pictureMode")}>
        {s.mode ? t(`picture.${s.mode}`) : t("common.none")}
      </Fact>
      {s.ir_mode && (
        <Fact icon={<Moon />} title={t("status.irTitle")} warn={s.ir_mode !== "OFF"}>
          {t(`learn.ir.${s.ir_mode}`, { defaultValue: s.ir_mode })}
        </Fact>
      )}
      <Fact icon={<User />} title={t("status.person")}>
        {s.person == null ? t("common.unknown") : s.person ? t("status.personYes") : t("status.personNo")}
      </Fact>
      {s.mode === "color" && lightBucket(s.light) && (
        <Fact icon={<Sun />} title={t("ml.lightTitle")}>
          {t("ml.light", { text: t(`learn.lightText.${lightBucket(s.light)}`) })}
          <span className="tabular-nums text-faint">{Math.round(s.light ?? 0)}</span>
        </Fact>
      )}
      {s.fast && <Fact icon={<Zap />} title={t("status.fast")}>{t("status.fastShort")}</Fact>}
      {issues.map((i) => (
        // light seen while every knob is at 0: a detection error, shown like one
        <Badge key={i} tone={i.endsWith("_light_knobs_off") ? "heat" : "warm"}>{t(`issue.${i}`, { defaultValue: i })}</Badge>
      ))}
    </div>
  );
}

function StoveCard({ s }: { s: Status }) {
  const { t } = useTranslation();
  const stove = useStove().data;
  const run = useQuery({ queryKey: ["run"], queryFn: () => api<Run>("/api/run"), refetchInterval: 5000 }).data;
  const hob = s.hob;
  const oven = s.oven;
  const levels: Partial<Record<PlateName, string | null>> = {};
  const since: Partial<Record<PlateName, string | undefined>> = {};
  for (const [knob, plate] of Object.entries(stove?.plates ?? {})) {
    levels[plate] = hob?.levels?.[knob] ?? null;
    since[plate] = hob?.level_since?.[knob];
  }
  const held = [hob, oven].find((p) => p?.held && p.last_seen);
  const [correcting, setCorrecting] = useState(false);
  const [confirming, setConfirming] = useState(false);
  // where the reading of this check comes from, per knob (model, painted line, none)
  const tags = Object.fromEntries(Object.keys(s.knobs ?? {}).map((name) => {
    const src = readingSource(s.knobs?.[name], s.mode);
    return [name, <SourceTag key={name} source={src.source} why={src.why} />];
  }));
  return (
    <section className="space-y-3 rounded-xl border border-line bg-panel p-3">
      <Ceran levels={levels} since={since} />
      <KnobPanel stove={stove} levels={hob?.levels ?? {}} ovenTemp={oven?.temp} ovenMode={oven?.mode} tags={tags}
        lamps={Object.entries(stove?.lamps ?? {}).map(([name, l]) => ({ name, ...l, on: s.lamps?.[name]?.on }))} />
      <div className="grid grid-cols-2 gap-2">
        <button onClick={() => setConfirming(true)}
          className="flex h-11 items-center justify-center gap-2 rounded-xl border border-good/40 text-sm text-good hover:bg-good/10">
          <Check className="size-4" />{t("ml.confirm.open")}
        </button>
        <button onClick={() => setCorrecting(true)}
          className="flex h-11 items-center justify-center gap-2 rounded-xl border border-line text-sm text-muted hover:text-ink">
          <MessageSquareWarning className="size-4" />{t("ml.correct.open")}
        </button>
      </div>
      {correcting && <CorrectSheet s={s} onClose={() => setCorrecting(false)} />}
      {confirming && <ConfirmSheet onClose={() => setConfirming(false)} />}
      <div className="flex items-start gap-3">
        <div className="min-w-0 flex-1 space-y-3">
          {held && <p className="text-sm text-warm">{t("status.held", { time: clock(held.last_seen) })}</p>}
          <RunLog run={run} />
        </div>
        {stove?.oven_window && <OvenWindow lit={s.oven_window?.lit} ratio={s.oven_window?.ratio} />}
      </div>
    </section>
  );
}

const EVENT_TONE: Record<string, string> = {
  hob_on: "bg-heat",
  oven_on: "bg-heat",
  hob_off: "bg-signal",
  oven_off: "bg-signal",
};

/** Every change of the current run, newest first, with the exact time. */
function RunLog({ run }: { run: Run | undefined }) {
  const { t } = useTranslation();
  const stove = useStove().data;
  const value = (e: HistoryEvent, v?: string) =>
    e.event === "oven_mode" ? t(`ovenMode.${v}`, { defaultValue: v ?? "–" })
      : e.event === "oven_temp" && v && v !== "0" && v !== "max" ? `${v} °C` : (v ?? "–");
  const text = (e: HistoryEvent) => {
    const plate = plateOf(stove, e.knob);
    return t(`status.log.${e.event}`, {
      defaultValue: e.event,
      plate: plate ? capitalize(t(`plate.${plate}`)) : e.knob,
      from: value(e, e.from),
      to: value(e, e.to),
    });
  };
  if (run === undefined) return null;
  if (run === null || !run.active) {
    return (
      <p className="px-1 text-sm text-muted">
        {run ? t("status.lastRun", { from: clock(run.start), to: clock(run.end), duration: duration(run.minutes) }) : t("status.allOff")}
      </p>
    );
  }
  return (
    <div className="rounded-lg bg-raised">
      <div className="flex items-baseline justify-between gap-3 px-3 pt-2.5">
        <span className="font-display text-lg font-semibold text-warm">{duration(run.minutes)}</span>
        <span className="text-sm text-muted">{t("status.runSince", { time: clock(run.start) })}</span>
      </div>
      <ol className="max-h-56 overflow-y-auto px-3 pb-2.5 pt-1.5 text-sm">
        {[...run.events].reverse().map((e, i) => (
          <li key={`${e.time}-${i}`} className="flex items-baseline gap-3 py-0.5">
            <span className="tabular-nums text-faint">{clockSeconds(e.time)}</span>
            <span className={clsx("size-1.5 shrink-0 self-center rounded-full", EVENT_TONE[e.event] ?? "bg-warm")} />
            <span>{text(e)}</span>
          </li>
        ))}
      </ol>
    </div>
  );
}
