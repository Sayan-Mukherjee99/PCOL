import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  type ConnectionStatus,
  fetchHealth,
  fetchPresets,
  predictCollision,
  subscribeApiActivity,
} from "../lib/api";
import {
  DEFAULT_COMPLEX_ANGLES,
  findMatchingPresetId,
  PARAM_BOUNDS,
  parseParamsFromSearch,
  syncUrlWithParams,
} from "../lib/presets";
import type {
  HealthResponse,
  PredictRequest,
  PredictResponse,
  PresetScenario,
} from "../types/api";

export const DEFAULT_PARAMS: PredictRequest = {
  target_mass: 0.9,
  projectile_mass: 0.13,
  impact_velocity_kms: 11.5,
  impact_angle_deg: 45,
  ...DEFAULT_COMPLEX_ANGLES,
};

export type SimulationPhase = "idle" | "approaching" | "post_impact";

export interface UseCollisionSimulationOptions {
  onPredictSuccess?: (
    input: PredictRequest,
    result: PredictResponse,
    sourceLabel: string,
    isSimulatedRun: boolean,
    chainIndex: number | null
  ) => void;
}

function presetToRequest(preset: PresetScenario): PredictRequest {
  return {
    target_mass: preset.target_mass,
    projectile_mass: preset.projectile_mass,
    impact_velocity_kms: preset.impact_velocity_kms,
    impact_angle_deg: preset.impact_angle_deg,
    orbital_inclination_deg:
      preset.orbital_inclination_deg ??
      DEFAULT_COMPLEX_ANGLES.orbital_inclination_deg,
    target_obliquity_deg:
      preset.target_obliquity_deg ??
      DEFAULT_COMPLEX_ANGLES.target_obliquity_deg,
    projectile_obliquity_deg:
      preset.projectile_obliquity_deg ??
      DEFAULT_COMPLEX_ANGLES.projectile_obliquity_deg,
    target_spin_crit:
      preset.target_spin_crit ?? DEFAULT_COMPLEX_ANGLES.target_spin_crit,
    target_core_fraction:
      preset.target_core_fraction ??
      DEFAULT_COMPLEX_ANGLES.target_core_fraction,
    projectile_core_fraction:
      preset.projectile_core_fraction ??
      DEFAULT_COMPLEX_ANGLES.projectile_core_fraction,
  };
}

export function useCollisionSimulation(options?: UseCollisionSimulationOptions) {
  const initialQueryRef = useRef<{
    params: PredictRequest;
    hasQueryParams: boolean;
  } | null>(null);
  if (initialQueryRef.current === null) {
    const search = typeof window !== "undefined" ? window.location.search : "";
    initialQueryRef.current = parseParamsFromSearch(search, DEFAULT_PARAMS);
  }

  const [presets, setPresets] = useState<PresetScenario[]>([]);
  const [activePresetId, setActivePresetId] = useState<string>(
    initialQueryRef.current.hasQueryParams ? "custom" : "theia-impact"
  );
  const [params, setParams] = useState<PredictRequest>(
    initialQueryRef.current.params
  );
  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [predictionParams, setPredictionParams] = useState<PredictRequest | null>(
    null
  );
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [connectionStatus, setConnectionStatus] =
    useState<ConnectionStatus>("connecting");
  const [connectionMessage, setConnectionMessage] = useState<string | null>(
    null
  );
  const [isPredicting, setIsPredicting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const [simRunId, setSimRunId] = useState<number>(0);
  const [simPhase, setSimPhase] = useState<SimulationPhase>("idle");
  const [chainIndex, setChainIndex] = useState<number | null>(null);

  const animFrameRef = useRef<number | null>(null);
  const predictAbortRef = useRef<AbortController | null>(null);
  const healthAbortRef = useRef<AbortController | null>(null);
  const presetsRef = useRef<PresetScenario[]>(presets);
  presetsRef.current = presets;
  const paramsRef = useRef<PredictRequest>(params);
  paramsRef.current = params;
  const predictionRef = useRef<PredictResponse | null>(prediction);
  predictionRef.current = prediction;
  const connectionStatusRef = useRef<ConnectionStatus>(connectionStatus);
  connectionStatusRef.current = connectionStatus;
  const errorRef = useRef<string | null>(error);
  errorRef.current = error;
  const retryAttemptRef = useRef<number>(0);
  const onPredictSuccessRef = useRef(options?.onPredictSuccess);
  onPredictSuccessRef.current = options?.onPredictSuccess;
  const activePresetIdRef = useRef(activePresetId);
  activePresetIdRef.current = activePresetId;
  const chainIndexRef = useRef<number | null>(chainIndex);
  chainIndexRef.current = chainIndex;

  const runPrediction = useCallback(
    async (
      input: PredictRequest,
      triggerAnimation: boolean,
      sourceLabel?: string,
      explicitChainIndex?: number | null
    ) => {
      predictAbortRef.current?.abort();
      const controller = new AbortController();
      predictAbortRef.current = controller;

      setIsPredicting(true);
      setError(null);

      try {
        const normalizedInput: PredictRequest = {
          ...input,
          orbital_inclination_deg: input.orbital_inclination_deg ?? 0.0,
          target_obliquity_deg: input.target_obliquity_deg ?? 0.0,
          projectile_obliquity_deg: input.projectile_obliquity_deg ?? 0.0,
          target_spin_crit: input.target_spin_crit ?? 0.0,
          target_core_fraction: input.target_core_fraction ?? 0.3,
          projectile_core_fraction: input.projectile_core_fraction ?? 0.3,
        };
        const result = await predictCollision(normalizedInput, controller.signal);
        setPrediction(result);
        setPredictionParams(normalizedInput);
        onPredictSuccessRef.current?.(
          normalizedInput,
          result,
          sourceLabel ?? activePresetIdRef.current,
          triggerAnimation,
          explicitChainIndex !== undefined
            ? explicitChainIndex
            : chainIndexRef.current
        );
        if (triggerAnimation) {
          setSimPhase("approaching");
          setSimRunId((prev) => prev + 1);
        }
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          setPrediction(null);
          setPredictionParams(null);
          setSimPhase("idle");
          setError(
            err instanceof Error
              ? err.message
              : "Failed to reach Orbital Impact API."
          );
        }
      } finally {
        if (!controller.signal.aborted) {
          setIsPredicting(false);
        }
      }
    },
    []
  );

  const checkHealth = useCallback(async (): Promise<boolean> => {
    healthAbortRef.current?.abort();
    const controller = new AbortController();
    healthAbortRef.current = controller;

    const prevStatus = connectionStatusRef.current;

    try {
      const res = await fetchHealth(controller.signal);
      if (controller.signal.aborted) return false;

      setHealth(res);
      retryAttemptRef.current = 0;

      if (res.status !== "ok") {
        setConnectionStatus("degraded");
        setConnectionMessage(`Backend health status: ${res.status}`);
        return false;
      }

      setConnectionStatus("connected");
      setConnectionMessage(null);

      if (
        prevStatus === "disconnected" ||
        prevStatus === "degraded" ||
        predictionRef.current === null ||
        errorRef.current !== null
      ) {
        if (presetsRef.current.length === 0) {
          fetchPresets(controller.signal)
            .then((presetRes) => {
              if (!controller.signal.aborted) {
                setPresets(presetRes.presets);
              }
            })
            .catch(() => {});
        }
        if (
          prevStatus === "disconnected" ||
          prevStatus === "degraded" ||
          (predictionRef.current === null && errorRef.current !== null)
        ) {
          void runPrediction(paramsRef.current, false);
        }
      }
      return true;
    } catch (err) {
      if ((err as Error).name === "AbortError") return false;
      retryAttemptRef.current += 1;

      if (err instanceof ApiError) {
        if (err.kind === "http" && err.status === 503) {
          setConnectionStatus("degraded");
          setConnectionMessage(err.message);
        } else if (err.kind === "timeout") {
          setConnectionStatus("degraded");
          setConnectionMessage(err.message);
        } else {
          setHealth(null);
          setConnectionStatus("disconnected");
          setConnectionMessage(err.message);
        }
      } else {
        setHealth(null);
        setConnectionStatus("disconnected");
        setConnectionMessage(
          "Backend API unreachable. Ensure the FastAPI server is running."
        );
      }
      return false;
    }
  }, [runPrediction]);

  // Sync URL query params whenever slider params settle
  useEffect(() => {
    if (animFrameRef.current === null) {
      syncUrlWithParams(params);
    }
  }, [params]);

  // Hydrate presets, health badge, and initial prediction on mount
  useEffect(() => {
    const controller = new AbortController();
    const initialFromUrl = initialQueryRef.current;

    if (initialFromUrl?.hasQueryParams) {
      syncUrlWithParams(initialFromUrl.params);
      void runPrediction(initialFromUrl.params, false);
    }

    fetchPresets(controller.signal)
      .then((res) => {
        setPresets(res.presets);
        if (initialFromUrl?.hasQueryParams) {
          setActivePresetId(
            findMatchingPresetId(paramsRef.current, res.presets)
          );
          return;
        }
        if (res.presets.length > 0) {
          const first = res.presets[0];
          setActivePresetId(first.id);
          const initial = presetToRequest(first);
          setParams(initial);
          syncUrlWithParams(initial);
          void runPrediction(initial, false);
        }
      })
      .catch(() => {
        if (!controller.signal.aborted && !initialFromUrl?.hasQueryParams) {
          syncUrlWithParams(DEFAULT_PARAMS);
          void runPrediction(DEFAULT_PARAMS, false);
        }
      });

    void checkHealth();

    return () => {
      controller.abort();
      healthAbortRef.current?.abort();
      if (animFrameRef.current !== null) {
        cancelAnimationFrame(animFrameRef.current);
      }
      predictAbortRef.current?.abort();
    };
  }, [runPrediction, checkHealth]);

  // React immediately to API failures/successes across the app and recover cleanly
  useEffect(() => {
    const unsubscribe = subscribeApiActivity((event) => {
      if (event.path === "/api/health") return;

      if (event.ok) {
        if (connectionStatusRef.current !== "connected") {
          void checkHealth();
        }
        return;
      }

      if (event.kind === "network") {
        setHealth(null);
        setConnectionStatus("disconnected");
        setConnectionMessage(event.message ?? "Backend API unreachable.");
      } else if (
        event.kind === "timeout" ||
        (event.kind === "http" && event.status !== undefined && event.status >= 500)
      ) {
        setConnectionStatus("degraded");
        setConnectionMessage(event.message ?? "Backend API degraded.");
        void checkHealth();
      }
    });

    return unsubscribe;
  }, [checkHealth]);

  // Low-overhead adaptive health monitor: slow 30s heartbeat when connected, backoff 3s..15s when offline
  useEffect(() => {
    let timerId: number | null = null;
    let disposed = false;

    const scheduleNext = () => {
      if (disposed) return;
      if (timerId !== null) window.clearTimeout(timerId);
      const status = connectionStatusRef.current;
      const delayMs =
        status === "connected"
          ? 30000
          : Math.min(15000, 3000 * Math.pow(1.5, Math.min(4, retryAttemptRef.current)));

      timerId = window.setTimeout(async () => {
        if (disposed) return;
        if (typeof document === "undefined" || document.visibilityState !== "hidden") {
          await checkHealth();
        }
        scheduleNext();
      }, delayMs);
    };

    scheduleNext();

    const handleResume = () => {
      if (document.visibilityState !== "hidden") {
        void checkHealth();
      }
    };
    const handleOnline = () => {
      void checkHealth();
    };

    window.addEventListener("online", handleOnline);
    document.addEventListener("visibilitychange", handleResume);

    return () => {
      disposed = true;
      if (timerId !== null) window.clearTimeout(timerId);
      window.removeEventListener("online", handleOnline);
      document.removeEventListener("visibilitychange", handleResume);
    };
  }, [checkHealth, connectionStatus]);

  const updateParam = useCallback(
    <K extends keyof PredictRequest>(key: K, value: PredictRequest[K]) => {
      if (animFrameRef.current !== null) {
        cancelAnimationFrame(animFrameRef.current);
        animFrameRef.current = null;
      }
      setActivePresetId("custom");
      setSimPhase("idle");
      setParams((prev) => ({ ...prev, [key]: value }));
    },
    []
  );

  const selectPreset = useCallback(
    (preset: PresetScenario) => {
      setActivePresetId(preset.id);
      setSimPhase("idle");
      setChainIndex(null);

      const start = { ...paramsRef.current };
      const target = presetToRequest(preset);

      if (animFrameRef.current !== null) {
        cancelAnimationFrame(animFrameRef.current);
      }

      syncUrlWithParams(target);

      const durationMs = 420;
      const startTime = performance.now();

      const interp = (
        a: number,
        b: number,
        ease: number,
        decimals: number
      ): number => Number((a + (b - a) * ease).toFixed(decimals));

      const step = (now: number) => {
        const elapsed = Math.min(1, (now - startTime) / durationMs);
        const ease = 1 - Math.pow(1 - elapsed, 3);

        setParams({
          target_mass: interp(
            start.target_mass,
            target.target_mass,
            ease,
            PARAM_BOUNDS.target_mass.decimals
          ),
          projectile_mass: interp(
            start.projectile_mass,
            target.projectile_mass,
            ease,
            PARAM_BOUNDS.projectile_mass.decimals
          ),
          impact_velocity_kms: interp(
            start.impact_velocity_kms,
            target.impact_velocity_kms,
            ease,
            PARAM_BOUNDS.impact_velocity_kms.decimals
          ),
          impact_angle_deg: interp(
            start.impact_angle_deg,
            target.impact_angle_deg,
            ease,
            PARAM_BOUNDS.impact_angle_deg.decimals
          ),
          orbital_inclination_deg: interp(
            start.orbital_inclination_deg,
            target.orbital_inclination_deg,
            ease,
            PARAM_BOUNDS.orbital_inclination_deg.decimals
          ),
          target_obliquity_deg: interp(
            start.target_obliquity_deg,
            target.target_obliquity_deg,
            ease,
            PARAM_BOUNDS.target_obliquity_deg.decimals
          ),
          projectile_obliquity_deg: interp(
            start.projectile_obliquity_deg,
            target.projectile_obliquity_deg,
            ease,
            PARAM_BOUNDS.projectile_obliquity_deg.decimals
          ),
          target_spin_crit: interp(
            start.target_spin_crit,
            target.target_spin_crit,
            ease,
            PARAM_BOUNDS.target_spin_crit.decimals
          ),
          target_core_fraction: interp(
            start.target_core_fraction,
            target.target_core_fraction,
            ease,
            PARAM_BOUNDS.target_core_fraction.decimals
          ),
          projectile_core_fraction: interp(
            start.projectile_core_fraction,
            target.projectile_core_fraction,
            ease,
            PARAM_BOUNDS.projectile_core_fraction.decimals
          ),
        });

        if (elapsed < 1) {
          animFrameRef.current = requestAnimationFrame(step);
        } else {
          setParams(target);
          animFrameRef.current = null;
        }
      };

      animFrameRef.current = requestAnimationFrame(step);
      void runPrediction(target, false, preset.name);
    },
    [runPrediction]
  );

  const simulateImpact = useCallback(() => {
    const matchedPreset = presetsRef.current.find(
      (p) => p.id === activePresetIdRef.current
    );
    const activeInput: PredictRequest = matchedPreset
      ? presetToRequest(matchedPreset)
      : paramsRef.current;

    if (animFrameRef.current !== null) {
      cancelAnimationFrame(animFrameRef.current);
      animFrameRef.current = null;
      if (matchedPreset) {
        setParams(activeInput);
      }
    }

    void runPrediction(
      activeInput,
      true,
      matchedPreset?.name ?? "Custom Run"
    );
  }, [runPrediction]);

  const reloadParamsAndSimulate = useCallback(
    (
      input: PredictRequest,
      label = "Reloaded Run",
      reloadedChainIndex: number | null = null
    ) => {
      if (animFrameRef.current !== null) {
        cancelAnimationFrame(animFrameRef.current);
        animFrameRef.current = null;
      }
      setActivePresetId("custom");
      setChainIndex(reloadedChainIndex);
      setParams(input);
      void runPrediction(input, true, label, reloadedChainIndex);
    },
    [runPrediction]
  );

  const chainRemnantToNextTarget = useCallback(() => {
    const currentPred = predictionRef.current;
    if (
      !currentPred ||
      currentPred.regime === "Catastrophic Disruption" ||
      currentPred.largest_remnant_mass < 0.05
    ) {
      return;
    }

    if (animFrameRef.current !== null) {
      cancelAnimationFrame(animFrameRef.current);
      animFrameRef.current = null;
    }

    const nextTargetMass = Number(
      Math.min(10.0, Math.max(0.001, currentPred.largest_remnant_mass)).toFixed(4)
    );
    const postCore =
      currentPred.post_impact_core_fraction ??
      currentPred.largest_remnant_iron_fraction;
    const nextCoreFraction =
      postCore !== undefined
        ? Number(
            Math.min(
              PARAM_BOUNDS.target_core_fraction.max,
              Math.max(PARAM_BOUNDS.target_core_fraction.min, postCore)
            ).toFixed(2)
          )
        : paramsRef.current.target_core_fraction;

    const nextInput: PredictRequest = {
      ...paramsRef.current,
      target_mass: nextTargetMass,
      target_core_fraction: nextCoreFraction,
    };

    const nextChainNumber = (chainIndexRef.current ?? 1) + 1;

    setActivePresetId("custom");
    setChainIndex(nextChainNumber);
    setSimPhase("idle");
    setSimRunId(0);
    setParams(nextInput);
    syncUrlWithParams(nextInput);
    void runPrediction(nextInput, false, `Chain #${nextChainNumber}`, nextChainNumber);
  }, [runPrediction]);

  const resetSimulation = useCallback(() => {
    const targetPreset =
      presetsRef.current.find((p) => p.id === activePresetIdRef.current) ??
      presetsRef.current[0];

    setSimPhase("idle");
    setSimRunId(0);
    setChainIndex(null);

    if (targetPreset) {
      selectPreset(targetPreset);
    } else {
      setActivePresetId("theia-impact");
      setParams(DEFAULT_PARAMS);
      syncUrlWithParams(DEFAULT_PARAMS);
      void runPrediction(DEFAULT_PARAMS, false);
    }
  }, [runPrediction, selectPreset]);

  const loadScenario = useCallback(
    (input: PredictRequest, label = "Reconstructed Scenario") => {
      if (animFrameRef.current !== null) {
        cancelAnimationFrame(animFrameRef.current);
        animFrameRef.current = null;
      }
      setActivePresetId("custom");
      setChainIndex(null);
      setSimPhase("idle");
      setSimRunId(0);
      setParams(input);
      syncUrlWithParams(input);
      void runPrediction(input, false, label);
    },
    [runPrediction]
  );

  return {
    presets,
    activePresetId,
    params,
    prediction,
    predictionParams,
    health,
    connectionStatus,
    connectionMessage,
    isPredicting,
    error,
    simRunId,
    simPhase,
    chainIndex,
    setSimPhase,
    updateParam,
    selectPreset,
    simulateImpact,
    reloadParamsAndSimulate,
    chainRemnantToNextTarget,
    resetSimulation,
    loadScenario,
    retryConnection: checkHealth,
  };
}

export type CollisionSimulationController = ReturnType<
  typeof useCollisionSimulation
>;
