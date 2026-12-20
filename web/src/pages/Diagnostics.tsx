import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { useTranslation } from "react-i18next";
import { Badge, Card, ErrorText, Loading, OnOff, Row } from "../components/ui";
import { api, type Diagnostics as Diag, type PluginInfo } from "../lib/api";
import { bytes, clock, clockSeconds, duration } from "../lib/format";

export default function Diagnostics() {
  const { t } = useTranslation();
  const q = useQuery({ queryKey: ["diagnostics"], queryFn: () => api<Diag>("/api/diagnostics"), refetchInterval: 10_000 });
  const plugins = useQuery({
    queryKey: ["plugins"],
    queryFn: () => api<{ plugins: PluginInfo[] }>("/api/plugins"),
    refetchInterval: 10_000,
  }).data?.plugins;
  if (q.isPending) return <Loading />;
  if (q.isError) return <ErrorText error={q.error} />;
  const d = q.data;
  const c = d.check;
  const s = d.storage;
  const marks = Object.fromEntries(d.calibration.knobs.map((k) => [k.name, k.mark_deg]));

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card title={t("diag.overlay")} className="lg:col-span-2">
        <img src={`/api/diagnostics/overlay?t=${q.dataUpdatedAt}`} alt={t("diag.overlay")} className="w-full rounded-lg bg-raised" />
        <p className="mt-2 text-xs text-muted">{t("diag.overlayHint")}</p>
      </Card>
      <Card title={t("diag.check")}>
        <Row label={t("status.lastCheck")}>{clockSeconds(c.time)}</Row>
        <Row label={t("status.cameraState")}>{t(`camera.${c.camera ?? "unknown"}`)}</Row>
        <Row label={t("status.pictureMode")}>{c.mode ? t(`picture.${c.mode}`) : "–"}</Row>
        <Row label={t("diag.panelScore")}>{c.panel_score?.toFixed(2) ?? "–"}</Row>
        <Row label={t("diag.shift")}>{c.shift ? `${c.shift[0]}, ${c.shift[1]} px` : "–"}</Row>
        <Row label={t("diag.layoutShift")}>{`${d.calibration.layout_shift[0]}, ${d.calibration.layout_shift[1]} px`}</Row>
        <Row label={t("status.fast")}>{c.fast ? t("common.on") : t("common.off")}</Row>
        <Row label={t("diag.failures")}>{c.failures ?? 0}</Row>
        <Row label={t("diag.uptime")}>{duration(Math.floor(d.uptime_s / 60))}</Row>
        {c.issues && c.issues.length > 0 && (
          <div className="mt-2 flex flex-wrap gap-1">
            {c.issues.map((i) => <Badge key={i} tone="warm">{t(`issue.${i}`, { defaultValue: i })}</Badge>)}
          </div>
        )}
        {c.error && <p className="mt-2 text-xs text-heat">{c.error}</p>}
      </Card>
      <Card title={t("diag.lamps")}>
        {Object.entries(c.lamps ?? {}).map(([name, l]) => (
          <Row key={name} label={t("diag.lamp", {
            name: name === "hob" ? t("status.hob") : name === "oven" ? t("status.oven") : name,
          })}>
            <span className="flex items-center gap-2">
              <span className="text-xs text-faint">{t("diag.peak")} {l.peak ?? "–"} · {t("diag.contrast")} {l.contrast ?? "–"}</span>
              <OnOff value={l.on} />
            </span>
          </Row>
        ))}
        {c.oven_window && (
          <Row label={t("diag.ovenWindow")}>
            <span className="flex items-center gap-2">
              <span className="text-xs text-faint">{c.oven_window.brightness} · {c.oven_window.ratio}</span>
              <OnOff value={c.oven_window.lit} />
            </span>
          </Row>
        )}
      </Card>
      <Card title={t("diag.knobs")}>
        <table className="w-full text-sm">
          <thead className="text-left text-muted">
            <tr>
              <th className="py-1 font-normal">{t("diag.name")}</th>
              <th className="font-normal">{t("diag.state")}</th>
              <th className="font-normal">{t("diag.angle")}</th>
              <th className="font-normal">{t("diag.depth")}</th>
              <th className="font-normal">{t("diag.level")}</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(c.knobs ?? {}).map(([name, k]) => (
              <tr key={name} className="border-t border-line">
                <td className="py-1">{name}{marks[name] == null && <span className="text-faint"> *</span>}</td>
                <td>{k.state ?? "–"}</td>
                <td>{k.angle != null ? `${Math.round(k.angle)}°` : "–"}</td>
                <td>{k.mark_depth != null ? k.mark_depth.toFixed(2) : "–"}</td>
                <td className="font-semibold">{k.level ?? "–"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
      <Card title={t("diag.plugins")}>
        {(plugins ?? []).map((p) => (
          <Row key={p.name} label={p.name}>
            <span className="flex items-center gap-2">
              <span className={clsx("text-xs", p.ok ? "text-faint" : "text-heat")}>{p.text}</span>
              {p.enabled ? <Badge tone={p.ok ? "good" : "heat"}>{p.ok ? t("common.on") : t("diag.pluginError")}</Badge>
                : <Badge>{t("diag.pluginOff")}</Badge>}
            </span>
          </Row>
        ))}
        <p className="mt-2 text-xs text-faint">{t("diag.pluginsHint")}</p>
      </Card>
      <Card title={t("diag.storage")}>
        <Row label={t("diag.captures")}>{bytes(s.captures_bytes)} · {t("diag.files", { count: s.captures_files })}</Row>
        {Object.entries(s.by_kind).map(([kind, n]) => (
          <Row key={kind} label={t(`diag.kind.${kind}`, { defaultValue: kind })}>{bytes(n)}</Row>
        ))}
        <Row label={t("diag.diskFree")}>{bytes(s.disk_free_bytes)} / {bytes(s.disk_total_bytes)}</Row>
        <p className="mt-2 text-xs text-faint">{t("diag.measured", { time: clock(s.measured) })}</p>
      </Card>
    </div>
  );
}
