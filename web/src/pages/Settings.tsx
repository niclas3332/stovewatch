import clsx from "clsx";
import { LogOut } from "lucide-react";
import { useTranslation } from "react-i18next";
import { NavLink, Outlet } from "react-router";
import { Card } from "../components/ui";
import { LANGUAGES, setLanguage } from "../i18n";

/** Sub pages of the settings, in this order. "end": only the exact path marks the tab as active. */
export const SETTINGS_PAGES = [
  { to: "/settings", key: "general", end: true },
  { to: "/settings/setup", key: "setup" },
  { to: "/settings/training", key: "training" },
  { to: "/settings/frames", key: "frames" },
] as const;

/** Settings with their sub pages (setup, training data, recordings) as tabs; the sub page renders below. */
export function SettingsLayout() {
  const { t } = useTranslation();
  return (
    <div className="grid gap-4">
      <nav className="-mx-1 flex gap-1 overflow-x-auto border-b border-line px-1 pb-2">
        {SETTINGS_PAGES.map((p) => (
          <NavLink key={p.to} to={p.to} end={"end" in p}
            className={({ isActive }) => clsx("whitespace-nowrap rounded-lg px-3 py-1.5 text-sm",
              isActive ? "bg-raised text-ink" : "text-muted hover:text-ink")}>
            {t(`settings.page.${p.key}`)}
          </NavLink>
        ))}
      </nav>
      <Outlet />
    </div>
  );
}

/** Language and logout (kept out of the header, so it stays one line). */
export default function Settings({ onLogout }: { onLogout: () => void }) {
  const { t, i18n } = useTranslation();
  return (
    <div className="grid max-w-md gap-4">
      <Card title={t("app.language")}>
        <div className="grid grid-cols-2 gap-1 rounded-lg bg-raised p-1">
          {LANGUAGES.map((lang) => (
            <button key={lang} onClick={() => setLanguage(lang)}
              className={clsx("rounded-md px-3 py-2 text-sm",
                i18n.language === lang ? "bg-panel text-ink shadow-sm" : "text-muted hover:text-ink")}>
              {t(`settings.lang.${lang}`)}
            </button>
          ))}
        </div>
      </Card>
      <Card title={t("settings.account")}>
        <button onClick={onLogout}
          className="flex w-full items-center justify-center gap-2 rounded-lg border border-line px-3 py-2 text-sm text-muted hover:text-ink">
          <LogOut className="size-4" />
          {t("app.logout")}
        </button>
      </Card>
    </div>
  );
}
