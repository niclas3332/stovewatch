import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, CircleSlash, LoaderCircle, X } from "lucide-react";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { api, type ConfirmItem, type ConfirmResult } from "../lib/api";
import { useStove } from "../lib/stove";
import { expectOf } from "../lib/trainingData";
import { useElementName, useValueText } from "./Ml";
import { ErrorText } from "./ui";

/**
 * "✓ Correct": everything the status page reads right now is right. The sheet lists exactly what would be saved
 * (dry run of POST /api/ml/confirm, refreshed with every check) and what is left out and why; one tap saves it as
 * training pictures. Bottom sheet on the phone, dialog on the desktop (same look as "Something wrong?").
 */
export function ConfirmSheet({ onClose }: { onClose: () => void }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const [result, setResult] = useState<ConfirmResult | null>(null);
  const preview = useQuery({
    queryKey: ["ml-confirm-preview"],
    queryFn: () => api<ConfirmResult>("/api/ml/confirm", { method: "POST", body: JSON.stringify({ source: "now", dry_run: true }) }),
    refetchInterval: result ? false : 3000,
    gcTime: 0,
  });
  const send = useMutation({
    mutationFn: (expect: Record<string, string>) =>
      api<ConfirmResult>("/api/ml/confirm", { method: "POST", body: JSON.stringify({ source: "now", expect }) }),
    onSuccess: (data) => {
      setResult(data);
      void qc.invalidateQueries({ queryKey: ["ml"] });
      void qc.invalidateQueries({ queryKey: ["ml-samples"] });
    },
  });
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const p = preview.data;
  const light = p?.light ? t(`learn.lightText.${p.light}`, { defaultValue: p.light }) : null;
  return (
    <div className="fixed inset-0 z-50 flex items-end justify-center bg-page/80 sm:items-center sm:p-4" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-label={t("ml.confirm.title")} onClick={(e) => e.stopPropagation()}
        className="max-h-[88vh] w-full overflow-y-auto rounded-t-2xl border border-line bg-panel p-4 pb-6 sm:max-w-lg sm:rounded-2xl">
        <div className="mb-2 flex items-center justify-between gap-3">
          <h2 className="font-display text-lg font-semibold">{t("ml.confirm.title")}</h2>
          <button onClick={onClose} aria-label={t("ml.confirm.close")}
            className="flex size-10 items-center justify-center rounded-lg text-muted hover:text-ink"><X className="size-5" /></button>
        </div>

        {result ? (
          <>
            <ConfirmNote result={result} />
            <button onClick={onClose} className="mt-4 flex h-12 w-full items-center justify-center rounded-xl border border-line font-medium text-ink">
              {t("ml.confirm.done")}
            </button>
          </>
        ) : (
          <>
            <p className="mb-3 text-sm leading-relaxed text-muted">
              {t("ml.confirm.intro")}
              {light && <span className="text-faint"> {t("ml.confirm.light", { text: light })}</span>}
            </p>
            {preview.isPending && (
              <p className="flex items-center gap-2 text-sm text-muted"><LoaderCircle className="size-4 animate-spin" />{t("ml.confirm.checking")}</p>
            )}
            {preview.isError && <ErrorText error={preview.error} />}
            {p && (
              <>
                {p.saved.length > 0 ? (
                  <ItemList title={t("ml.confirm.willSave")} items={p.saved} good />
                ) : (
                  <p className="rounded-xl bg-warm/15 px-4 py-3 text-sm text-warm">{t("ml.confirm.nothing")}</p>
                )}
                {p.skipped.length > 0 && <ItemList title={t("ml.confirm.notIncluded")} items={p.skipped} />}
                {send.isError && <div className="mt-3"><ErrorText error={send.error} /></div>}
                <button onClick={() => send.mutate(expectOf(p.saved))} disabled={!p.saved.length || send.isPending}
                  className="mt-4 flex h-12 w-full items-center justify-center gap-2 rounded-xl bg-good font-medium text-page disabled:opacity-40">
                  {send.isPending ? <LoaderCircle className="size-4 animate-spin" /> : <Check className="size-4" />}
                  {t("ml.confirm.confirm")}
                </button>
              </>
            )}
          </>
        )}
      </div>
    </div>
  );
}

function ItemList({ title, items, good }: { title: string; items: ConfirmItem[]; good?: boolean }) {
  const { t } = useTranslation();
  const name = useElementName(useStove().data);
  const value = useValueText();
  return (
    <>
      <h3 className="mb-1.5 mt-3 text-xs font-medium text-muted">{title}</h3>
      <ul className="space-y-1.5">
        {items.map((i) => (
          <li key={i.element} className="flex items-center gap-3 rounded-xl bg-raised px-3 py-2">
            {good ? <Check className="size-4 shrink-0 text-good" /> : <CircleSlash className="size-4 shrink-0 text-faint" />}
            <span className="min-w-0 flex-1 truncate text-sm">
              {name(i.element)}
              {good && i.by_model && <span className="block text-xs text-warm">{t("ml.confirm.byModel")}</span>}
            </span>
            {good ? (
              <span className="shrink-0 text-sm font-semibold tabular-nums">{value(i.element, i.label)}</span>
            ) : (
              <span className="shrink-0 text-right text-xs text-muted">{t(`ml.confirm.why.${i.why}`, { defaultValue: i.why })}</span>
            )}
          </li>
        ))}
      </ul>
    </>
  );
}

/** After a confirmation: how many pictures were saved, and what was left out and why. */
export function ConfirmNote({ result, compact }: { result: ConfirmResult; compact?: boolean }) {
  const { t } = useTranslation();
  const name = useElementName(useStove().data);
  const n = result.saved.length;
  return (
    <div role="status" className={compact ? "space-y-1 rounded-lg bg-raised px-3 py-2 text-xs" : "space-y-2 text-sm"}>
      <p className={n ? "flex items-center gap-1.5 text-good" : "text-muted"}>
        {n > 0 && <Check className="size-4 shrink-0" />}
        {n ? t("ml.confirm.saved", { count: n }) : t("ml.confirm.savedNone")}
      </p>
      {result.skipped.map((i) => (
        <p key={i.element} className="text-muted">
          {t("ml.fix.skipped", { knob: name(i.element), why: t(`ml.confirm.why.${i.why}`, { defaultValue: i.why }) })}
        </p>
      ))}
    </div>
  );
}

/** "✓ Correct" of one history moment (POST /api/history/confirm) with the result under it. */
export function MomentConfirm({ start, className }: { start: string; className?: string }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const send = useMutation({
    mutationFn: () => api<ConfirmResult>("/api/history/confirm", { method: "POST", body: JSON.stringify({ start }) }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["ml"] });
      void qc.invalidateQueries({ queryKey: ["ml-samples"] });
    },
  });
  return (
    <div className={className}>
      <button onClick={() => send.mutate()} disabled={send.isPending} title={t("ml.confirm.moment")}
        className="flex h-9 items-center gap-1.5 rounded-lg border border-good/40 px-3 text-sm text-good hover:bg-good/10 disabled:opacity-50">
        {send.isPending ? <LoaderCircle className="size-4 animate-spin" /> : <Check className="size-4" />}
        {t("ml.confirm.open")}
      </button>
      {send.isError && <div className="mt-2"><ErrorText error={send.error} /></div>}
      {send.data && <div className="mt-2"><ConfirmNote result={send.data} compact /></div>}
    </div>
  );
}
