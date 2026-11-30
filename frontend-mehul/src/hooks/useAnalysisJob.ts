import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import { ApiError } from "../api/errors";
import { toViewModel, type ViewModel } from "../api/adapter";
import type { AnalysisInput, JobStatusResponse } from "../api/types";

export type Phase =
  | { kind: "idle" }
  | { kind: "running"; jobId?: string; stage?: string | null; startedAt: number }
  | { kind: "done"; view: ViewModel }
  | { kind: "failed"; code: string; message: string; details: string[] };

const POLL_MS = 2500;
const MAX_WAIT_MS = 8 * 60_000;
const MAX_POLL_ERRORS = 4;

function jobError(st: JobStatusResponse) {
  const e = st.error;
  if (e && typeof e === "object") return { code: e.code, message: e.message, details: e.details ?? [] };
  return { code: "JOB_FAILED", message: typeof e === "string" && e ? e : "The analysis failed on the server.", details: [] };
}

/** POST /api/analyze -> poll GET /api/analyze/{id} -> GET /api/results/{id} (blueprint Section 5). */
export function useAnalysisJob() {
  const [phase, setPhase] = useState<Phase>({ kind: "idle" });
  const run = useRef(0);
  useEffect(() => () => void (run.current += 1), []);

  const reset = useCallback(() => {
    run.current += 1;
    setPhase({ kind: "idle" });
  }, []);

  const start = useCallback(async (input: AnalysisInput) => {
    const mine = ++run.current;
    const alive = () => run.current === mine;
    const startedAt = Date.now();
    const fail = (e: unknown) => {
      if (!alive()) return;
      const err = e instanceof ApiError ? e : new ApiError("UNEXPECTED", (e as Error)?.message ?? "Something went wrong.");
      setPhase({ kind: "failed", code: err.code, message: err.message, details: err.details });
    };
    setPhase({ kind: "running", startedAt, stage: "QUEUED" });

    let jobId: string;
    try {
      jobId = (await api.createJob(input)).job_id;
      if (!jobId) throw new ApiError("BAD_RESPONSE", "The server did not return an analysis ID.");
    } catch (e) {
      return fail(e);
    }
    if (!alive()) return;
    setPhase({ kind: "running", jobId, startedAt, stage: "QUEUED" });

    let errors = 0;
    while (alive()) {
      await new Promise((r) => setTimeout(r, POLL_MS));
      if (!alive()) return;
      if (Date.now() - startedAt > MAX_WAIT_MS)
        return fail(new ApiError("TIMEOUT", "The analysis is taking much longer than expected. Try again later."));
      try {
        const st = await api.jobStatus(jobId);
        errors = 0;
        if (!alive()) return;
        if (st.status === "FAILED") {
          const e = jobError(st);
          return fail(new ApiError(e.code, e.message, e.details));
        }
        if (st.status === "COMPLETED" || st.status === "PARTIAL") {
          const raw = await api.results(jobId);
          if (alive()) setPhase({ kind: "done", view: toViewModel(raw) });
          return;
        }
        setPhase({ kind: "running", jobId, startedAt, stage: st.stage ?? null });
      } catch (e) {
        if (++errors >= MAX_POLL_ERRORS) return fail(e);
      }
    }
  }, []);

  return { phase, start, reset };
}
