import clsx from "clsx";
import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";

export function Card({ title, right, children, className }: {
  title?: ReactNode;
  right?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={clsx("rounded-xl border border-line bg-panel", className)}>
      {(title || right) && (
        <header className="flex items-center justify-between gap-3 border-b border-line px-4 py-3">
          <h2 className="font-display text-base font-semibold">{title}</h2>
          {right}
        </header>
      )}
      <div className="p-4">{children}</div>
    </section>
  );
}

type Tone = "heat" | "good" | "warm" | "muted" | "signal";

const TONES: Record<Tone, string> = {
  heat: "bg-heat/15 text-heat ring-heat/30",
  good: "bg-good/15 text-good ring-good/30",
  warm: "bg-warm/15 text-warm ring-warm/30",
  muted: "bg-raised text-muted ring-line",
  signal: "bg-signal/15 text-signal ring-signal/30",
};

export function Badge({ tone = "muted", children }: { tone?: Tone; children: ReactNode }) {
  return (
    <span className={clsx("inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-medium ring-1", TONES[tone])}>
      {children}
    </span>
  );
}

/** on / off / unknown as a badge. */
export function OnOff({ value }: { value: boolean | null | undefined }) {
  const { t } = useTranslation();
  if (value == null) return <Badge>{t("common.unknown")}</Badge>;
  return value ? <Badge tone="heat">{t("common.on")}</Badge> : <Badge tone="good">{t("common.off")}</Badge>;
}

export function Row({ label, children }: { label: ReactNode; children: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-4 py-1.5 text-sm">
      <span className="text-muted">{label}</span>
      <span className="text-right">{children}</span>
    </div>
  );
}

export function Loading() {
  const { t } = useTranslation();
  return <p className="text-sm text-muted">{t("common.loading")}</p>;
}

export function ErrorText({ error }: { error: unknown }) {
  const { t } = useTranslation();
  const message = error instanceof Error ? error.message : String(error);
  return <p className="text-sm text-heat">{t("common.error", { message })}</p>;
}
