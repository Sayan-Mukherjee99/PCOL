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

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`API ${response.status}: ${detail}`);
  }

  return (await response.json()) as T;
}

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health", { signal });
}

export function fetchPresets(signal?: AbortSignal): Promise<PresetsResponse> {
  return requestJson<PresetsResponse>("/api/presets", { signal });
}

export function predictCollision(
  payload: PredictRequest,
  signal?: AbortSignal
): Promise<PredictResponse> {
  return requestJson<PredictResponse>("/api/predict", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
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
    { signal }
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
    { signal }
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
  });
}
