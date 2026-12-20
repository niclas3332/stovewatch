import { useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import {
  Activity, Camera, Flame, History as HistoryIcon, Menu, RotateCw, Settings as SettingsIcon, SlidersHorizontal,
  Stethoscope, X,
} from "lucide-react";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { NavLink, Navigate, Route, Routes, useLocation } from "react-router";
import { api, type Status, UNAUTHORIZED_EVENT } from "./lib/api";
import Cooking from "./pages/Cooking";
import Diagnostics from "./pages/Diagnostics";
import Frames from "./pages/Frames";
import History from "./pages/History";
import Learn from "./pages/Learn";
import Login from "./pages/Login";
import Settings, { SETTINGS_PAGES, SettingsLayout } from "./pages/Settings";
import Setup from "./pages/Setup";
import StatusPage from "./pages/Status";
import TrainingData from "./pages/TrainingData";

export default function App() {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const session = useQuery({
    queryKey: ["session"],
    queryFn: () => api<{ user: string | null }>("/api/session"),
    retry: false,
    staleTime: Infinity,
  });
  const loggedIn = !!session.data?.user;
  // no setup yet: "Einrichten" is a main menu item; afterwards it lives under the settings
  const status = useQuery({
    queryKey: ["status"],
    queryFn: () => api<Status>("/api/status"),
    enabled: loggedIn,
    staleTime: 10_000,
  });
  const setupNeeded = !!status.data?.setup_needed;
  // phone and small screens: the links are in a side panel behind the menu button (header stays one line)
  const [menuOpen, setMenuOpen] = useState(false);
  const location = useLocation();
  useEffect(() => setMenuOpen(false), [location.pathname]);
  useEffect(() => {
    if (!menuOpen) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setMenuOpen(false);
    window.addEventListener("keydown", onKey);
    document.body.style.overflow = "hidden";
    return () => {
      window.removeEventListener("keydown", onKey);
      document.body.style.overflow = "";
    };
  }, [menuOpen]);

  useEffect(() => {
    const onUnauthorized = () => qc.setQueryData(["session"], { user: null });
    window.addEventListener(UNAUTHORIZED_EVENT, onUnauthorized);
    return () => window.removeEventListener(UNAUTHORIZED_EVENT, onUnauthorized);
  }, [qc]);

  if (session.isPending) return null;
  if (!loggedIn) {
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
    { to: "/cooking", label: t("nav.cooking"), icon: Camera },
    { to: "/learn", label: t("nav.learn"), icon: RotateCw },
    { to: "/diagnostics", label: t("nav.diagnostics"), icon: Stethoscope },
    ...(setupNeeded ? [{ to: "/settings/setup", label: t("nav.setup"), icon: SlidersHorizontal }] : []),
    { to: "/settings", label: t("nav.settings"), icon: SettingsIcon },
  ];

  return (
    <div className="mx-auto max-w-6xl px-4 pb-12">
      <header className="flex items-center gap-x-2 py-4 xl:gap-x-6">
        <button onClick={() => setMenuOpen(true)} aria-label={t("app.menu")} aria-expanded={menuOpen}
          className="-ml-2 rounded-lg p-2 text-muted hover:text-ink xl:hidden">
          <Menu className="size-6" />
        </button>
        <div className="flex items-center gap-2">
          <Flame className="size-6 text-heat" />
          <span className="font-display text-lg font-semibold">{t("app.title")}</span>
        </div>
        <nav className="hidden gap-1 xl:flex">
          {links.map((l) => <NavItem key={l.to} {...l} />)}
        </nav>
      </header>
      <div className={clsx("fixed inset-0 z-50 xl:hidden", !menuOpen && "pointer-events-none")} aria-hidden={!menuOpen}>
        <div onClick={() => setMenuOpen(false)}
          className={clsx("absolute inset-0 bg-black/60 transition-opacity", menuOpen ? "opacity-100" : "opacity-0")} />
        <aside className={clsx(
          "absolute inset-y-0 left-0 flex w-72 max-w-[85vw] flex-col gap-1 border-r border-line bg-panel p-3 shadow-xl",
          "transition-transform duration-200 motion-reduce:transition-none",
          menuOpen ? "translate-x-0" : "-translate-x-full",
        )}>
          <div className="mb-2 flex items-center gap-2 px-2 py-2">
            <Flame className="size-6 text-heat" />
            <span className="font-display text-lg font-semibold">{t("app.title")}</span>
            <button onClick={() => setMenuOpen(false)} aria-label={t("app.close")}
              className="ml-auto rounded-lg p-2 text-muted hover:text-ink">
              <X className="size-5" />
            </button>
          </div>
          <nav className="flex flex-col gap-1">
            {links.map((l) => <NavItem key={l.to} {...l} large />)}
            <div className="ml-8 flex flex-col gap-0.5 border-l border-line pl-2">
              {SETTINGS_PAGES.filter((p) => p.key !== "general").map((p) => (
                <NavLink key={p.to} to={p.to}
                  className={({ isActive }) => clsx("rounded-lg px-3 py-2 text-sm",
                    isActive ? "bg-raised text-ink" : "text-muted hover:text-ink")}>
                  {t(`settings.page.${p.key}`)}
                </NavLink>
              ))}
            </div>
          </nav>
        </aside>
      </div>
      <Routes>
        <Route path="/" element={<StatusPage />} />
        <Route path="/history" element={<History />} />
        <Route path="/frames" element={<Moved to="/settings/frames" />} />
        <Route path="/cooking" element={<Cooking />} />
        <Route path="/cooking/:day" element={<Cooking />} />
        <Route path="/learn" element={<Learn />} />
        <Route path="/diagnostics" element={<Diagnostics />} />
        <Route path="/setup" element={<Moved to="/settings/setup" />} />
        <Route path="/settings" element={<SettingsLayout />}>
          <Route index element={<Settings onLogout={logout} />} />
          <Route path="setup" element={<Setup />} />
          <Route path="training" element={<TrainingData />} />
          <Route path="frames" element={<Frames />} />
        </Route>
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </div>
  );
}

/** Old address of a page that moved under the settings (bookmarks, links with filters keep working). */
function Moved({ to }: { to: string }) {
  const { search, hash } = useLocation();
  return <Navigate to={`${to}${search}${hash}`} replace />;
}

function NavItem({ to, label, icon: Icon, large }: { to: string; label: string; icon: typeof Activity; large?: boolean }) {
  return (
    <NavLink to={to} end={to === "/"}
      className={({ isActive }) => clsx(
        "flex items-center rounded-lg",
        large ? "gap-3 px-3 py-3 text-base" : "gap-1.5 px-3 py-1.5 text-sm",
        isActive ? "bg-raised text-ink" : "text-muted hover:text-ink",
      )}>
      <Icon className={large ? "size-5" : "size-4"} />
      {label}
    </NavLink>
  );
}
