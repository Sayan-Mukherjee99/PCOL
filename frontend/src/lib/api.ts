import type {
  ExoplanetsResponse,
  HealthResponse,
  PredictRequest,
  PredictResponse,
  PresetsResponse,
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
  return requestJson<HealthResponse>("/health", { signal });
}

export function fetchPresets(signal?: AbortSignal): Promise<PresetsResponse> {
  return requestJson<PresetsResponse>("/presets", { signal });
}

export function predictCollision(
  payload: PredictRequest,
  signal?: AbortSignal
): Promise<PredictResponse> {
  return requestJson<PredictResponse>("/predict", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

export function fetchExoplanets(
  query?: string,
  limit = 25,
  signal?: AbortSignal
): Promise<ExoplanetsResponse> {
  const searchParams = new URLSearchParams();
  if (query && query.trim()) {
    searchParams.set("q", query.trim());
  }
  searchParams.set("limit", String(limit));
  return requestJson<ExoplanetsResponse>(
    `/exoplanets?${searchParams.toString()}`,
    { signal }
  );
}
