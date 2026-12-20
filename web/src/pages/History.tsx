import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Badge, Card, ErrorText, Loading } from "../components/ui";
import { api, type History as HistoryData, type HistoryEvent } from "../lib/api";
import { clock, dateLabel, duration } from "../lib/format";

export function useEventText() {
  const { t } = useTranslation();
  const mode = (v?: string) => (v ? t(`ovenMode.${v}`, { defaultValue: v }) : "–");
  return (e: HistoryEvent) => {
    switch (e.event) {
      case "hob_off":
      case "oven_off":
        return t(`history.event.${e.event}`, { duration: duration(e.minutes) });
      case "level":
        return t("history.event.level", { n: e.knob?.slice(-1), from: e.from, to: e.to });
      case "oven_temp":
        return t("history.event.oven_temp", { from: e.from, to: e.to });
      case "oven_mode":
        return t("history.event.oven_mode", { from: mode(e.from), to: mode(e.to) });
      default:
        return t(`history.event.${e.event}`, { defaultValue: e.event });
    }
  };
}

export default function History() {
  const { t } = useTranslation();
  const days = useQuery({ queryKey: ["history-days"], queryFn: () => api<HistoryData>("/api/history") });
  const [picked, setPicked] = useState<string | null>(null);
  const day = picked ?? days.data?.days[0] ?? null;
  const detail = useQuery({
    queryKey: ["history", day],
    queryFn: () => api<HistoryData>(`/api/history?day=${day}`),
    enabled: !!day,
    refetchInterval: 30_000,
  });
  const text = useEventText();

  if (days.isPending) return <Loading />;
  if (days.isError) return <ErrorText error={days.error} />;
  if (!days.data.days.length) return <p className="text-sm text-muted">{t("history.noData")}</p>;

  return (
    <div className="space-y-4">
      <label className="flex items-center gap-2 text-sm">
        <span className="text-muted">{t("history.day")}</span>
        <select value={day ?? ""} onChange={(e) => setPicked(e.target.value)}
          className="rounded-lg border border-line bg-panel px-2 py-1">
          {days.data.days.map((d) => <option key={d} value={d}>{dateLabel(d)}</option>)}
        </select>
      </label>
      {detail.isPending && <Loading />}
      {detail.isError && <ErrorText error={detail.error} />}
      {detail.data && (
        <div className="grid gap-4 lg:grid-cols-2">
          <Card title={t("history.sessions")}>
            {!detail.data.sessions?.length && <p className="text-sm text-muted">{t("history.noSessions")}</p>}
            <ol className="space-y-3">
              {detail.data.sessions?.map((s, i) => (
                <li key={i} className="rounded-lg bg-raised p-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold">{s.part === "hob" ? t("status.hob") : t("status.oven")}</span>
                    {s.end ? <Badge>{duration(s.minutes)}</Badge> : <Badge tone="heat">{t("history.stillOn")} · {duration(s.minutes)}</Badge>}
                  </div>
                  <div className="text-sm text-muted">{clock(s.start)} – {s.end ? clock(s.end) : "…"}</div>
                  {s.changes.length > 0 && (
                    <ul className="mt-2 space-y-0.5 text-sm">
                      {s.changes.map((c, j) => (
                        <li key={j}><span className="text-faint">{clock(c.time)}</span> {text(c)}</li>
                      ))}
                    </ul>
                  )}
                </li>
              ))}
            </ol>
          </Card>
          <Card title={t("history.events")}>
            <ul className="space-y-1 text-sm">
              {[...(detail.data.events ?? [])].reverse().map((e, i) => (
                <li key={i} className="flex gap-3">
                  <span className="w-12 shrink-0 text-faint">{clock(e.time)}</span>
                  <span>{text(e)}</span>
                </li>
              ))}
            </ul>
          </Card>
        </div>
      )}
    </div>
  );
}
