import type { Lang } from "../api/types";
import { useUi } from "../lib/i18n";

export default function AppHeader({ isMock, serverUp }: { isMock: boolean; serverUp: boolean | null }) {
  const { t, lang, setLang } = useUi();
  return (
    <header className="no-print flex items-center justify-between gap-3 bg-paddy-900 px-4 py-2.5 text-white">
      <div className="flex items-center gap-2.5">
        <svg viewBox="0 0 32 32" className="h-9 w-9 shrink-0" aria-hidden>
          <rect width="32" height="32" rx="8" fill="#2B6338" />
          <path d="M16 26c0-7.5 3.4-12.4 8.6-14.6-.8 6.8-3.7 11.6-8.6 14.6Zm0 0c0-5.6-2.6-9.4-7.4-11.4.9 5.6 3 9.4 7.4 11.4Z" fill="#8DBF4A" />
          <circle cx="16" cy="8.5" r="2.6" fill="#F2F4EC" />
        </svg>
        <div className="leading-tight">
          <div className="font-display text-[19px] font-bold">{t.appName}</div>
          <div className="hidden text-[12.5px] text-paddy-100/80 sm:block">{t.tagline}</div>
        </div>
      </div>
      <div className="flex items-center gap-2.5">
        {isMock ? (
          <span className="whitespace-nowrap rounded-full bg-turmeric-soft px-2.5 py-1 text-xs font-bold text-turmeric" title={t.demoLong} data-testid="demo-badge">
            {t.demo}
          </span>
        ) : serverUp !== null && (
          <span className="flex items-center gap-1.5 text-xs text-paddy-100">
            <span className={`h-2 w-2 rounded-full ${serverUp ? "bg-sprout" : "bg-decline"}`} aria-hidden />
            <span className="hidden sm:inline">{serverUp ? t.serverOk : t.serverDown}</span>
          </span>
        )}
        <div className="flex rounded-lg bg-white/10 p-0.5 text-sm" role="group" aria-label="Language">
          {(["en", "ta"] as Lang[]).map((l) => (
            <button key={l} type="button" aria-pressed={lang === l} onClick={() => setLang(l)}
              className={`rounded-md px-2.5 py-1 font-bold ${lang === l ? "bg-white text-paddy-900" : "text-white/85"}`}>
              {l === "en" ? "EN" : "தமிழ்"}
            </button>
          ))}
        </div>
      </div>
    </header>
  );
}
