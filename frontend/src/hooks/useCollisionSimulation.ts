import { useCallback, useEffect, useRef, useState } from "react";
import { fetchHealth, fetchPresets, predictCollision } from "../lib/api";
import {
  findMatchingPresetId,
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
  initial_core_fraction: 0.3,
  spin_rate: 0.0,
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
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [isPredicting, setIsPredicting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const [simRunId, setSimRunId] = useState<number>(0);
  const [simPhase, setSimPhase] = useState<SimulationPhase>("idle");
  const [chainIndex, setChainIndex] = useState<number | null>(null);

  const animFrameRef = useRef<number | null>(null);
  const predictAbortRef = useRef<AbortController | null>(null);
  const paramsRef = useRef<PredictRequest>(params);
  paramsRef.current = params;
  const predictionRef = useRef<PredictResponse | null>(prediction);
  predictionRef.current = prediction;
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
        const result = await predictCollision(input, controller.signal);
        setPrediction(result);
        onPredictSuccessRef.current?.(
          input,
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
          setError(
            err instanceof Error
              ? err.message
              : "Failed to reach Orbital Impact API."
          );
        }
      } finally {
        setIsPredicting(false);
      }
    },
    []
  );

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
          const initial: PredictRequest = {
            target_mass: first.target_mass,
            projectile_mass: first.projectile_mass,
            impact_velocity_kms: first.impact_velocity_kms,
            impact_angle_deg: first.impact_angle_deg,
            initial_core_fraction: first.initial_core_fraction ?? 0.3,
            spin_rate: first.spin_rate ?? 0.0,
          };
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

    fetchHealth(controller.signal)
      .then((res) => setHealth(res))
      .catch(() => {});

    return () => {
      controller.abort();
      if (animFrameRef.current !== null) {
        cancelAnimationFrame(animFrameRef.current);
      }
      predictAbortRef.current?.abort();
    };
  }, [runPrediction]);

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
      const target: PredictRequest = {
        target_mass: preset.target_mass,
        projectile_mass: preset.projectile_mass,
        impact_velocity_kms: preset.impact_velocity_kms,
        impact_angle_deg: preset.impact_angle_deg,
        initial_core_fraction: preset.initial_core_fraction ?? 0.3,
        spin_rate: preset.spin_rate ?? 0.0,
      };

      if (animFrameRef.current !== null) {
        cancelAnimationFrame(animFrameRef.current);
      }

      syncUrlWithParams(target);

      const durationMs = 420;
      const startTime = performance.now();

      const step = (now: number) => {
        const elapsed = Math.min(1, (now - startTime) / durationMs);
        // Apple ease-out cubic
        const ease = 1 - Math.pow(1 - elapsed, 3);

        const startCore = start.initial_core_fraction ?? 0.3;
        const targetCore = target.initial_core_fraction ?? 0.3;
        const startSpin = start.spin_rate ?? 0.0;
        const targetSpin = target.spin_rate ?? 0.0;

        setParams({
          target_mass: Number(
            (start.target_mass + (target.target_mass - start.target_mass) * ease).toFixed(2)
          ),
          projectile_mass: Number(
            (
              start.projectile_mass +
              (target.projectile_mass - start.projectile_mass) * ease
            ).toFixed(2)
          ),
          impact_velocity_kms: Number(
            (
              start.impact_velocity_kms +
              (target.impact_velocity_kms - start.impact_velocity_kms) * ease
            ).toFixed(1)
          ),
          impact_angle_deg: Number(
            (
              start.impact_angle_deg +
              (target.impact_angle_deg - start.impact_angle_deg) * ease
            ).toFixed(0)
          ),
          initial_core_fraction: Number(
            (startCore + (targetCore - startCore) * ease).toFixed(2)
          ),
          spin_rate: Number(
            (startSpin + (targetSpin - startSpin) * ease).toFixed(2)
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
    const matchedPreset = presets.find((p) => p.id === activePresetIdRef.current);
    const activeInput: PredictRequest = matchedPreset
      ? {
          target_mass: matchedPreset.target_mass,
          projectile_mass: matchedPreset.projectile_mass,
          impact_velocity_kms: matchedPreset.impact_velocity_kms,
          impact_angle_deg: matchedPreset.impact_angle_deg,
          initial_core_fraction:
            matchedPreset.initial_core_fraction ??
            paramsRef.current.initial_core_fraction ??
            0.3,
          spin_rate:
            matchedPreset.spin_rate ?? paramsRef.current.spin_rate ?? 0.0,
        }
      : paramsRef.current;

    if (matchedPreset && animFrameRef.current !== null) {
      cancelAnimationFrame(animFrameRef.current);
      animFrameRef.current = null;
      setParams(activeInput);
    }

    void runPrediction(
      activeInput,
      true,
      matchedPreset?.name ?? "Custom Run"
    );
  }, [presets, runPrediction]);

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
      Math.min(10.0, Math.max(0.1, currentPred.largest_remnant_mass)).toFixed(2)
    );
    const nextCoreFraction =
      currentPred.largest_remnant_iron_fraction !== undefined
        ? Number(
            Math.min(
              0.7,
              Math.max(0.1, currentPred.largest_remnant_iron_fraction)
            ).toFixed(2)
          )
        : paramsRef.current.initial_core_fraction;

    const nextInput: PredictRequest = {
      ...paramsRef.current,
      target_mass: nextTargetMass,
      ...(nextCoreFraction !== undefined
        ? { initial_core_fraction: nextCoreFraction }
        : {}),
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

  return {
    presets,
    activePresetId,
    params,
    prediction,
    health,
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
  };
}

export type CollisionSimulationController = ReturnType<
  typeof useCollisionSimulation
>;
