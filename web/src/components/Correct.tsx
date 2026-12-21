import { useMutation, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { Check, ChevronDown, LoaderCircle, X } from "lucide-react";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { api, type MlElement, type MlTraining, type Status } from "../lib/api";
import { correctable, readable, readingSource } from "../lib/ml";
import { useStove } from "../lib/stove";
import { SourceTag, useElementName, useValueText } from "./Ml";
import { useMl } from "./Models";
import { ErrorText, Loading } from "./ui";

type Saved = { element: string; label: string; sample: number | null; training: MlTraining };

/**
 * "Something wrong?": the user names the real value of a knob, lamp or the oven light right now. The current
 * camera picture of that part becomes a training picture (POST /api/ml/correct), training follows.
 * Bottom sheet on the phone, dialog on the desktop. Every value saved while the sheet is open stays shown on its row;
 * picking another value for the same part replaces that picture (the earlier one is taken out of the training).
 */
export function CorrectSheet({ s, onClose }: { s: Status; onClose: () => void }) {
  const { t } = useTranslation();
  const ml = useMl(true);
  const qc = useQueryClient();
  const [open, setOpen] = useState<string | null>(null);
  const [saved, setSaved] = useState<Record<string, Saved>>({}); // element -> what was saved in this sheet
  const send = useMutation({
    mutationFn: async ({ element, label }: { element: string; label: string }) => {
      const data = await api<Saved>("/api/ml/correct", { method: "POST", body: JSON.stringify({ element, label, source: "now" }) });
      const before = saved[element]?.sample;
      if (before != null && before !== data.sample) {
        // picked again: the new picture replaces the one saved before in this sheet
        await api(`/api/ml/samples/${before}`, { method: "PATCH", body: JSON.stringify({ excluded: true }) });
      }
      return data;
    },
    onSuccess: (data) => {
      setSaved((all) => ({ ...all, [data.element]: data }));
      setOpen(null);
      void qc.invalidateQueries({ queryKey: ["ml"] });
      void qc.invalidateQueries({ queryKey: ["ml-samples"] });
    },
  });
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const d = ml.data;
  const elements = d?.enabled ? d.elements.filter((e) => e.in_setup) : [];
  const knobs = elements.filter((e) => e.element.startsWith("knob:"));
  const lights = elements.filter((e) => e.element.startsWith("lamp:") || e.element === "window");
  const color = readable(s.mode);

  return (
    <div className="fixed inset-0 z-50 flex items-end justify-center bg-page/80 sm:items-center sm:p-4" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-label={t("ml.correct.title")} onClick={(e) => e.stopPropagation()}
        className="max-h-[88vh] w-full overflow-y-auto rounded-t-2xl border border-line bg-panel p-4 pb-6 sm:max-w-lg sm:rounded-2xl">
        <div className="mb-2 flex items-center justify-between gap-3">
          <h2 className="font-display text-lg font-semibold">{t("ml.correct.title")}</h2>
          <button onClick={onClose} aria-label={t("ml.correct.close")}
            className="flex size-10 items-center justify-center rounded-lg text-muted hover:text-ink"><X className="size-5" /></button>
        </div>
        <p className="mb-3 text-sm leading-relaxed text-muted">{t("ml.correct.intro")}</p>

        {Object.keys(saved).length > 0 && (
          <SavedNote count={Object.keys(saved).length} training={d?.enabled ? d.training : Object.values(saved).at(-1)!.training} />
        )}
        {send.isError && <div className="mb-3"><ErrorText error={send.error} /></div>}
        {!color && <p className="mb-3 rounded-xl bg-warm/15 px-4 py-3 text-sm text-warm">{t("ml.correct.notColor")}</p>}
        {ml.isPending && <Loading />}
        {ml.isError && <ErrorText error={ml.error} />}
        {d && !d.enabled && <p className="rounded-xl bg-raised px-4 py-3 text-sm text-muted">{t("ml.correct.off")}</p>}

        {knobs.length > 0 && (
          <>
            <h3 className="mb-1.5 mt-1 text-xs font-medium text-muted">{t("ml.correct.knobs")}</h3>
            <ul className="space-y-1.5">
              {knobs.map((e) => (
                <KnobRow key={e.element} e={e} s={s} open={open === e.element} busy={send.isPending}
                  justSaved={saved[e.element]?.label ?? null}
                  onToggle={() => setOpen(open === e.element ? null : e.element)}
                  onPick={(label) => send.mutate({ element: e.element, label })} />
              ))}
            </ul>
          </>
        )}
        {lights.length > 0 && (
          <>
            <h3 className="mb-1.5 mt-4 text-xs font-medium text-muted">{t("ml.correct.lamps")}</h3>
            <ul className="space-y-1.5">
              {lights.map((e) => (
                <LightRow key={e.element} e={e} s={s} busy={send.isPending || !color}
                  justSaved={saved[e.element]?.label ?? null}
                  onPick={(label) => send.mutate({ element: e.element, label })} />
              ))}
            </ul>
          </>
        )}
      </div>
    </div>
  );
}

/** On top: how many values were saved in this sheet and when the training starts (live from GET /api/ml). */
function SavedNote({ count, training: tr }: { count: number; training: MlTraining }) {
  const { t } = useTranslation();
  const when = tr.running ? t("ml.correct.summaryRunning") : tr.due_in_s != null ? t("ml.correct.summaryIn", { s: tr.due_in_s })
    : t("ml.correct.summarySoon");
  return (
    <p role="status" className="mb-3 flex items-center gap-2 rounded-xl bg-good/15 px-4 py-3 text-sm text-good">
      <Check className="size-4 shrink-0" />{t("ml.correct.summary", { count, when })}
    </p>
  );
}

function KnobRow({ e, s, open, busy, justSaved, onToggle, onPick }: {
  e: MlElement;
  s: Status;
  open: boolean;
  busy: boolean;
  justSaved: string | null;
  onToggle: () => void;
  onPick: (label: string) => void;
}) {
  const { t } = useTranslation();
  const name = useElementName(useStove().data)(e.element);
  const value = useValueText();
  const knob = s.knobs?.[e.element.slice(5)];
  const src = readingSource(knob, s.mode);
  const can = correctable(knob, s.mode);
  const guess = knob?.ml && !knob.ml.reliable ? knob.ml : null;
  return (
    <li className={clsx("rounded-xl bg-raised", open ? "ring-1 ring-signal/40" : justSaved != null && "ring-1 ring-good/50")}>
      <div className="flex items-center gap-3 py-2 pl-3 pr-2">
        <div className="min-w-0 flex-1">
          <div className="truncate text-sm font-medium">{name}</div>
          <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-muted">
            <span>{knob?.level != null ? t("ml.correct.reads", { value: value(e.element, knob.level) }) : t("ml.correct.nothing")}</span>
            <SourceTag source={src.source} why={src.why} />
            {guess && <span className="text-faint">{t("ml.correct.guess", { value: value(e.element, guess.label), pct: Math.round(guess.confidence * 100) })}</span>}
          </div>
          {justSaved != null && (
            <div className="flex items-center gap-1 text-xs font-medium text-good">
              <Check className="size-3" />{t("ml.correct.savedValue", { value: value(e.element, justSaved) })}
            </div>
          )}
          {!can.ok && <div className="text-xs text-warm">{t("ml.correct.blocked", { why: t(`ml.why.${can.why}`) })}</div>}
        </div>
        <button onClick={onToggle} disabled={!can.ok || busy} aria-expanded={open}
          className={clsx("flex h-10 shrink-0 items-center gap-1 rounded-lg border px-3 text-sm disabled:opacity-40",
            justSaved != null ? "border-good/50 text-good" : "border-line text-ink")}>
          {justSaved != null ? <><Check className="size-4" />{value(e.element, justSaved)}</> : t("ml.correct.wrong")}<ChevronDown className={clsx("size-4 transition-transform", open && "rotate-180")} />
        </button>
      </div>
      {open && (
        <div className="border-t border-line px-3 pb-3 pt-2">
          <div className="mb-1.5 text-xs text-muted">{t("ml.correct.pick")}</div>
          <div className="grid grid-cols-5 gap-1.5">
            {e.labels.map((l) => (
              <button key={l} onClick={() => onPick(l)} disabled={busy}
                aria-pressed={l === justSaved}
                className={clsx("flex h-11 items-center justify-center rounded-lg text-sm font-medium ring-1 disabled:opacity-50",
                  l === justSaved ? "bg-good/15 text-good ring-good" : l === knob?.level ? "bg-panel text-faint ring-line"
                    : "bg-panel text-ink ring-line hover:ring-signal")}>
                {busy ? <LoaderCircle className="size-4 animate-spin text-faint" /> : value(e.element, l)}
              </button>
            ))}
          </div>
        </div>
      )}
    </li>
  );
}

function LightRow({ e, s, busy, justSaved, onPick }: {
  e: MlElement;
  s: Status;
  busy: boolean;
  justSaved: string | null;
  onPick: (label: string) => void;
}) {
  const { t } = useTranslation();
  const name = useElementName(useStove().data)(e.element);
  const value = useValueText();
  const seen = e.element === "window" ? s.oven_window?.lit : s.lamps?.[e.element.slice(5)]?.on;
  const now = seen == null ? null : seen ? "on" : "off";
  return (
    <li className={clsx("flex items-center gap-3 rounded-xl bg-raised py-2 pl-3 pr-2", justSaved != null && "ring-1 ring-good/50")}>
      <div className="min-w-0 flex-1">
        <div className="truncate text-sm font-medium">{name}</div>
        <div className="flex items-center gap-2 text-xs text-muted">
          <span>{now ? t("ml.correct.reads", { value: value(e.element, now) }) : t("ml.correct.nothing")}</span>
        </div>
        {justSaved != null && (
          <div className="flex items-center gap-1 text-xs font-medium text-good">
            <Check className="size-3" />{t("ml.correct.savedValue", { value: value(e.element, justSaved) })}
          </div>
        )}
      </div>
      <div className="flex shrink-0 gap-1.5">
        {(["off", "on"] as const).map((l) => (
          <button key={l} onClick={() => onPick(l)} disabled={busy} aria-pressed={l === justSaved}
            className={clsx("h-10 min-w-14 rounded-lg px-3 text-sm ring-1 disabled:opacity-40",
              l === justSaved ? "bg-good/15 text-good ring-good" : l === now ? "bg-panel text-faint ring-line"
                : "bg-panel text-ink ring-line hover:ring-signal")}>
            {value(e.element, l)}
          </button>
        ))}
      </div>
    </li>
  );
}
