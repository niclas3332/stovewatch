import { useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { Activity, Camera, Flame, History as HistoryIcon, Images, LogOut, RotateCw, SlidersHorizontal, Stethoscope } from "lucide-react";
import { useEffect } from "react";
import { useTranslation } from "react-i18next";
import { NavLink, Navigate, Route, Routes } from "react-router";
import { setLanguage, type Language } from "./i18n";
import { api, UNAUTHORIZED_EVENT } from "./lib/api";
import Cooking from "./pages/Cooking";
import Diagnostics from "./pages/Diagnostics";
import Frames from "./pages/Frames";
import History from "./pages/History";
import Learn from "./pages/Learn";
import Login from "./pages/Login";
import Setup from "./pages/Setup";
import StatusPage from "./pages/Status";

export default function App() {
  const { t, i18n } = useTranslation();
  const qc = useQueryClient();
  const session = useQuery({
    queryKey: ["session"],
    queryFn: () => api<{ user: string | null }>("/api/session"),
    retry: false,
    staleTime: Infinity,
  });

  useEffect(() => {
    const onUnauthorized = () => qc.setQueryData(["session"], { user: null });
    window.addEventListener(UNAUTHORIZED_EVENT, onUnauthorized);
    return () => window.removeEventListener(UNAUTHORIZED_EVENT, onUnauthorized);
  }, [qc]);

  if (session.isPending) return null;
  if (!session.data?.user) {
    return <Login onLogin={() => qc.invalidateQueries()} />;
  }

  async function logout() {
    await api("/api/logout", { method: "POST" }).catch(() => undefined);
    qc.clear();
    qc.setQueryData(["session"], { user: null });
  }

  const links = [
    { to: "/", label: t("nav.status"), icon: Activity },
    { to: "/history", label: t("nav.history"), icon: HistoryIcon },
    { to: "/frames", label: t("nav.frames"), icon: Images },
    { to: "/cooking", label: t("nav.cooking"), icon: Camera },
    { to: "/learn", label: t("nav.learn"), icon: RotateCw },
    { to: "/diagnostics", label: t("nav.diagnostics"), icon: Stethoscope },
    { to: "/setup", label: t("nav.setup"), icon: SlidersHorizontal },
  ];

  return (
    <div className="mx-auto max-w-6xl px-4 pb-12">
      <header className="flex flex-wrap items-center gap-x-6 gap-y-3 py-4">
        <div className="flex items-center gap-2">
          <Flame className="size-6 text-heat" />
          <span className="font-display text-lg font-semibold">{t("app.title")}</span>
        </div>
        <nav className="flex flex-wrap gap-1">
          {links.map(({ to, label, icon: Icon }) => (
            <NavLink key={to} to={to} end={to === "/"}
              className={({ isActive }) => clsx(
                "flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm",
                isActive ? "bg-raised text-ink" : "text-muted hover:text-ink",
              )}>
              <Icon className="size-4" />
              {label}
            </NavLink>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-2 text-sm">
          <select aria-label={t("app.language")} value={i18n.language}
            onChange={(e) => setLanguage(e.target.value as Language)}
            className="rounded-lg border border-line bg-panel px-2 py-1 text-muted">
            <option value="de">DE</option>
            <option value="en">EN</option>
          </select>
          <button onClick={logout} className="flex items-center gap-1 rounded-lg px-2 py-1 text-muted hover:text-ink">
            <LogOut className="size-4" />
            {t("app.logout")}
          </button>
        </div>
      </header>
      <Routes>
        <Route path="/" element={<StatusPage />} />
        <Route path="/history" element={<History />} />
        <Route path="/frames" element={<Frames />} />
        <Route path="/cooking" element={<Cooking />} />
        <Route path="/cooking/:day" element={<Cooking />} />
        <Route path="/learn" element={<Learn />} />
        <Route path="/diagnostics" element={<Diagnostics />} />
        <Route path="/setup" element={<Setup />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </div>
  );
}
