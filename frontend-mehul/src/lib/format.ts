import type { Lang } from "../api/types";

const LOCALE: Record<Lang, string> = { en: "en-IN", ta: "ta-IN" };

export const todayISO = () => new Date().toLocaleDateString("en-CA"); // YYYY-MM-DD, local time
export const daysAgoISO = (n: number) => new Date(Date.now() - n * 86_400_000).toLocaleDateString("en-CA");
export const daysBetween = (a: string, b: string) =>
  Math.round((new Date(b + "T00:00:00").getTime() - new Date(a + "T00:00:00").getTime()) / 86_400_000);

export function fmtDate(iso: string | null | undefined, lang: Lang, opts: Intl.DateTimeFormatOptions = { day: "numeric", month: "short", year: "numeric" }) {
  if (!iso) return "—";
  const d = new Date(iso.slice(0, 10) + "T00:00:00");
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleDateString(LOCALE[lang], opts);
}
export const fmtShort = (iso: string | null | undefined, lang: Lang) => fmtDate(iso, lang, { day: "numeric", month: "short" });

/** Numbers: null stays "—" (never 0). Digits are kept as published, not re-rounded silently. */
export function fmtNum(v: number | null | undefined, digits = 2) {
  return v === null || v === undefined || !Number.isFinite(v) ? "—" : v.toFixed(digits);
}
export function fmtSigned(v: number | null | undefined, digits = 2, suffix = "") {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(digits)}${suffix}`;
}
