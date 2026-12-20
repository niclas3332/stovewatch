import { Flame } from "lucide-react";
import { useState, type FormEvent } from "react";
import { useTranslation } from "react-i18next";
import { api, ApiError } from "../lib/api";

export default function Login({ onLogin }: { onLogin: () => void }) {
  const { t } = useTranslation();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await api("/api/login", { method: "POST", body: JSON.stringify({ username, password }) });
      onLogin();
    } catch (err) {
      setError(err instanceof ApiError && err.status === 429 ? t("login.locked") : t("login.wrong"));
    } finally {
      setBusy(false);
    }
  }

  const input =
    "w-full rounded-lg border border-line bg-raised px-3 py-2 text-sm outline-none focus:border-signal";
  return (
    <div className="flex min-h-screen items-center justify-center p-4">
      <form onSubmit={submit} className="w-full max-w-sm space-y-4 rounded-xl border border-line bg-panel p-6">
        <div className="flex items-center gap-2">
          <Flame className="size-6 text-heat" />
          <h1 className="font-display text-xl font-semibold">{t("app.title")}</h1>
        </div>
        <p className="text-sm text-muted">{t("login.hint")}</p>
        <label className="block space-y-1 text-sm">
          <span className="text-muted">{t("login.username")}</span>
          <input className={input} value={username} onChange={(e) => setUsername(e.target.value)}
            autoComplete="username" autoFocus required />
        </label>
        <label className="block space-y-1 text-sm">
          <span className="text-muted">{t("login.password")}</span>
          <input className={input} type="password" value={password} onChange={(e) => setPassword(e.target.value)}
            autoComplete="current-password" required />
        </label>
        {error && <p className="text-sm text-heat">{error}</p>}
        <button type="submit" disabled={busy}
          className="w-full rounded-lg bg-signal px-3 py-2 text-sm font-semibold text-white disabled:opacity-50">
          {t("login.submit")}
        </button>
      </form>
    </div>
  );
}
