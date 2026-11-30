import type { AnalysisInput, ApiErrorBody, CreateJobResponse, JobStatusResponse, ResultsResponse } from "./types";
import { toRequestBody } from "./adapter";
import { mockApi } from "./mock";
import { ApiError } from "./errors";

export { ApiError };

const BASE = (import.meta.env.VITE_API_BASE_URL ?? "").trim().replace(/\/+$/, "");
/** Demo mode unless explicitly switched off AND an API URL is set. */
export const USE_MOCK = import.meta.env.VITE_USE_MOCK !== "false" || !BASE;

async function call<T>(path: string, init?: RequestInit, timeoutMs = 20_000): Promise<T> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, {
      ...init,
      signal: ctrl.signal,
      headers: { Accept: "application/json", ...(init?.body ? { "Content-Type": "application/json" } : {}) },
    });
  } catch (e) {
    clearTimeout(timer);
    if ((e as Error).name === "AbortError") throw new ApiError("TIMEOUT", "The server took too long to answer.");
    throw new ApiError("NETWORK", "Could not reach the AgroPilot server. Check the internet connection, the API URL and CORS settings.");
  }
  clearTimeout(timer);
  const text = await res.text();
  let body: unknown = null;
  if (text) {
    try {
      body = JSON.parse(text);
    } catch {
      throw new ApiError("BAD_RESPONSE", `The server sent something that is not JSON (HTTP ${res.status}).`);
    }
  }
  if (!res.ok) {
    const err = (body as ApiErrorBody | null)?.error;
    throw new ApiError(err?.code ?? `HTTP_${res.status}`, err?.message ?? `Request failed (HTTP ${res.status}).`, err?.details ?? []);
  }
  return body as T;
}

const realApi = {
 createJob: (input: AnalysisInput) =>
  call<CreateJobResponse>(
    "/api/analyze",
    { method: "POST", body: JSON.stringify(toRequestBody(input)) },
    10 * 60_000
  ),
  jobStatus: (id: string) => call<JobStatusResponse>(`/api/analyze/${encodeURIComponent(id)}`),
  results: (id: string) => call<ResultsResponse>(`/api/results/${encodeURIComponent(id)}`, undefined, 30_000),
  health: () => call<unknown>("/api/health", undefined, 8_000),
};

export const api = USE_MOCK ? mockApi : realApi;
