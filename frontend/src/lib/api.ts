import type {
  BatchSweepRequest,
  BatchSweepResponse,
  ExoplanetsResponse,
  HealthResponse,
  InverseSolveRequest,
  InverseSolveResponse,
  PredictRequest,
  PredictResponse,
  PresetsResponse,
  SbdbSearchResponse,
} from "../types/api";

const API_BASE_URL = (
  import.meta.env.VITE_API_URL || "http://localhost:8000"
).replace(/\/$/, "");

export type ConnectionStatus =
  | "connecting"
  | "connected"
  | "degraded"
  | "disconnected";

export type ApiErrorKind = "network" | "timeout" | "http";

export class ApiError extends Error {
  readonly kind: ApiErrorKind;
  readonly status?: number;

  constructor(message: string, kind: ApiErrorKind, status?: number) {
    super(message);
    this.name = "ApiError";
    this.kind = kind;
    this.status = status;
  }
}

export interface ApiActivityEvent {
  ok: boolean;
  path: string;
  kind?: ApiErrorKind;
  status?: number;
  message?: string;
}

type ApiActivityListener = (event: ApiActivityEvent) => void;
const activityListeners = new Set<ApiActivityListener>();

export function subscribeApiActivity(
  listener: ApiActivityListener
): () => void {
  activityListeners.add(listener);
  return () => {
    activityListeners.delete(listener);
  };
}

function notifyApiActivity(event: ApiActivityEvent): void {
  activityListeners.forEach((listener) => {
    try {
      listener(event);
    } catch {
      // Ignore subscriber errors
    }
  });
}

export function getApiBaseUrl(): string {
  return API_BASE_URL;
}

function formatErrorDetail(rawText: string, status: number): string {
  try {
    const parsed = JSON.parse(rawText) as { detail?: unknown };
    if (typeof parsed.detail === "string") {
      return `API ${status}: ${parsed.detail}`;
    }
    if (Array.isArray(parsed.detail) && parsed.detail.length > 0) {
      const first = parsed.detail[0] as { loc?: unknown[]; msg?: string };
      const loc = Array.isArray(first.loc) ? first.loc.slice(1).join(".") : "";
      if (first.msg) {
        return `Validation error (${status})${loc ? ` on ${loc}` : ""}: ${first.msg}`;
      }
    }
  } catch {
    // Non-JSON response body
  }
  return `API ${status}: ${rawText || "Unexpected server error"}`;
}

interface RequestOptions extends RequestInit {
  timeoutMs?: number;
}

async function requestJson<T>(path: string, init?: RequestOptions): Promise<T> {
  const { timeoutMs = 10000, signal: callerSignal, ...fetchInit } = init ?? {};
  const controller = new AbortController();
  let timedOut = false;

  const onCallerAbort = () => {
    controller.abort();
  };
  if (callerSignal) {
    if (callerSignal.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }
    callerSignal.addEventListener("abort", onCallerAbort, { once: true });
  }

  const timer = window.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...fetchInit,
      signal: controller.signal,
      headers: {
        "Content-Type": "application/json",
        ...(fetchInit.headers ?? {}),
      },
    });

    if (!response.ok) {
      const detail = await response.text();
      const message = formatErrorDetail(detail, response.status);
      const err = new ApiError(message, "http", response.status);
      notifyApiActivity({
        ok: false,
        path,
        kind: "http",
        status: response.status,
        message,
      });
      throw err;
    }

    const data = (await response.json()) as T;
    notifyApiActivity({ ok: true, path });
    return data;
  } catch (err) {
    if (timedOut) {
      const msg = `Request timed out after ${(timeoutMs / 1000).toFixed(0)}s while contacting ${API_BASE_URL}${path}.`;
      notifyApiActivity({ ok: false, path, kind: "timeout", message: msg });
      throw new ApiError(msg, "timeout");
    }
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    if (err instanceof ApiError) {
      throw err;
    }
    const msg = `Backend API unreachable at ${API_BASE_URL}. Ensure the FastAPI server is running.`;
    notifyApiActivity({ ok: false, path, kind: "network", message: msg });
    throw new ApiError(msg, "network");
  } finally {
    window.clearTimeout(timer);
    if (callerSignal) {
      callerSignal.removeEventListener("abort", onCallerAbort);
    }
  }
}

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health", { signal, timeoutMs: 5000 });
}

export function fetchPresets(signal?: AbortSignal): Promise<PresetsResponse> {
  return requestJson<PresetsResponse>("/api/presets", { signal, timeoutMs: 8000 });
}

export function predictCollision(
  payload: PredictRequest,
  signal?: AbortSignal
): Promise<PredictResponse> {
  return requestJson<PredictResponse>("/api/predict", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
    timeoutMs: 10000,
  });
}

export function predictBatchSweep(
  payload: BatchSweepRequest,
  signal?: AbortSignal
): Promise<BatchSweepResponse> {
  return requestJson<BatchSweepResponse>("/api/predict/batch", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
    timeoutMs: 12000,
  });
}

export function fetchExoplanets(
  search?: string,
  signal?: AbortSignal
): Promise<ExoplanetsResponse> {
  const params = new URLSearchParams();
  if (search && search.trim()) params.set("search", search.trim());
  const qs = params.toString();
  return requestJson<ExoplanetsResponse>(
    `/api/exoplanets${qs ? `?${qs}` : ""}`,
    { signal, timeoutMs: 15000 }
  );
}

export function searchSbdbBodies(
  q?: string,
  signal?: AbortSignal
): Promise<SbdbSearchResponse> {
  const params = new URLSearchParams();
  if (q && q.trim()) params.set("q", q.trim());
  const qs = params.toString();
  return requestJson<SbdbSearchResponse>(
    `/api/sbdb/search${qs ? `?${qs}` : ""}`,
    { signal, timeoutMs: 15000 }
  );
}

export function solveInverseCollision(
  payload: InverseSolveRequest,
  signal?: AbortSignal
): Promise<InverseSolveResponse> {
  return requestJson<InverseSolveResponse>("/api/inverse-solve", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
    timeoutMs: 15000,
  });
}
