import clsx from "clsx";
import { LogOut } from "lucide-react";
import { useTranslation } from "react-i18next";
import { Card } from "../components/ui";
import { LANGUAGES, setLanguage } from "../i18n";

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
