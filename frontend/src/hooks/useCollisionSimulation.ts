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
  orbital_inclination_deg: 0.0,
  target_obliquity_deg: 0.0,
  projectile_obliquity_deg: 0.0,
  target_spin_crit: 0.0,
  target_core_fraction: 0.3,
  projectile_core_fraction: 0.3,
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
        const coreFrac =
          input.target_core_fraction ?? input.initial_core_fraction ?? 0.3;
        const spinCrit = input.target_spin_crit ?? input.spin_rate ?? 0.0;
        const normalizedInput: PredictRequest = {
          ...input,
          orbital_inclination_deg: input.orbital_inclination_deg ?? 0.0,
          target_obliquity_deg: input.target_obliquity_deg ?? 0.0,
          projectile_obliquity_deg: input.projectile_obliquity_deg ?? 0.0,
          target_spin_crit: spinCrit,
          target_core_fraction: coreFrac,
          projectile_core_fraction: input.projectile_core_fraction ?? 0.3,
          initial_core_fraction: coreFrac,
          spin_rate: spinCrit,
        };
        const result = await predictCollision(normalizedInput, controller.signal);
        setPrediction(result);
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
          const targetCore =
            first.target_core_fraction ?? first.initial_core_fraction ?? 0.3;
          const spinCrit = first.target_spin_crit ?? first.spin_rate ?? 0.0;
          const initial: PredictRequest = {
            target_mass: first.target_mass,
            projectile_mass: first.projectile_mass,
            impact_velocity_kms: first.impact_velocity_kms,
            impact_angle_deg: first.impact_angle_deg,
            orbital_inclination_deg: first.orbital_inclination_deg ?? 0.0,
            target_obliquity_deg: first.target_obliquity_deg ?? 0.0,
            projectile_obliquity_deg: first.projectile_obliquity_deg ?? 0.0,
            target_spin_crit: spinCrit,
            target_core_fraction: targetCore,
            projectile_core_fraction: first.projectile_core_fraction ?? 0.3,
            initial_core_fraction: targetCore,
            spin_rate: spinCrit,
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
      setParams((prev) => {
        const next: PredictRequest = { ...prev, [key]: value };
        if (key === "target_core_fraction") {
          next.initial_core_fraction = value as number;
        } else if (key === "initial_core_fraction") {
          next.target_core_fraction = value as number;
        } else if (key === "target_spin_crit") {
          next.spin_rate = value as number;
        } else if (key === "spin_rate") {
          next.target_spin_crit = value as number;
        }
        return next;
      });
    },
    []
  );

  const selectPreset = useCallback(
    (preset: PresetScenario) => {
      setActivePresetId(preset.id);
      setSimPhase("idle");
      setChainIndex(null);

      const start = { ...paramsRef.current };
      const targetCore =
        preset.target_core_fraction ?? preset.initial_core_fraction ?? 0.3;
      const targetSpin = preset.target_spin_crit ?? preset.spin_rate ?? 0.0;
      const target: PredictRequest = {
        target_mass: preset.target_mass,
        projectile_mass: preset.projectile_mass,
        impact_velocity_kms: preset.impact_velocity_kms,
        impact_angle_deg: preset.impact_angle_deg,
        orbital_inclination_deg: preset.orbital_inclination_deg ?? 0.0,
        target_obliquity_deg: preset.target_obliquity_deg ?? 0.0,
        projectile_obliquity_deg: preset.projectile_obliquity_deg ?? 0.0,
        target_spin_crit: targetSpin,
        target_core_fraction: targetCore,
        projectile_core_fraction: preset.projectile_core_fraction ?? 0.3,
        initial_core_fraction: targetCore,
        spin_rate: targetSpin,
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

        const startCore =
          start.target_core_fraction ?? start.initial_core_fraction ?? 0.3;
        const startProjCore = start.projectile_core_fraction ?? 0.3;
        const targetProjCore = target.projectile_core_fraction ?? 0.3;
        const startSpin = start.target_spin_crit ?? start.spin_rate ?? 0.0;
        const startInc = start.orbital_inclination_deg ?? 0.0;
        const targetInc = target.orbital_inclination_deg ?? 0.0;
        const startTarObliq = start.target_obliquity_deg ?? 0.0;
        const targetTarObliq = target.target_obliquity_deg ?? 0.0;
        const startImpObliq = start.projectile_obliquity_deg ?? 0.0;
        const targetImpObliq = target.projectile_obliquity_deg ?? 0.0;

        const interpCore = Number(
          (startCore + (targetCore - startCore) * ease).toFixed(2)
        );
        const interpSpin = Number(
          (startSpin + (targetSpin - startSpin) * ease).toFixed(2)
        );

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
          orbital_inclination_deg: Number(
            (startInc + (targetInc - startInc) * ease).toFixed(0)
          ),
          target_obliquity_deg: Number(
            (startTarObliq + (targetTarObliq - startTarObliq) * ease).toFixed(0)
          ),
          projectile_obliquity_deg: Number(
            (startImpObliq + (targetImpObliq - startImpObliq) * ease).toFixed(0)
          ),
          target_spin_crit: interpSpin,
          target_core_fraction: interpCore,
          projectile_core_fraction: Number(
            (startProjCore + (targetProjCore - startProjCore) * ease).toFixed(2)
          ),
          initial_core_fraction: interpCore,
          spin_rate: interpSpin,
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
          orbital_inclination_deg:
            matchedPreset.orbital_inclination_deg ??
            paramsRef.current.orbital_inclination_deg ??
            0.0,
          target_obliquity_deg:
            matchedPreset.target_obliquity_deg ??
            paramsRef.current.target_obliquity_deg ??
            0.0,
          projectile_obliquity_deg:
            matchedPreset.projectile_obliquity_deg ??
            paramsRef.current.projectile_obliquity_deg ??
            0.0,
          target_spin_crit:
            matchedPreset.target_spin_crit ??
            matchedPreset.spin_rate ??
            paramsRef.current.target_spin_crit ??
            paramsRef.current.spin_rate ??
            0.0,
          target_core_fraction:
            matchedPreset.target_core_fraction ??
            matchedPreset.initial_core_fraction ??
            paramsRef.current.target_core_fraction ??
            paramsRef.current.initial_core_fraction ??
            0.3,
          projectile_core_fraction:
            matchedPreset.projectile_core_fraction ??
            paramsRef.current.projectile_core_fraction ??
            0.3,
          initial_core_fraction:
            matchedPreset.target_core_fraction ??
            matchedPreset.initial_core_fraction ??
            paramsRef.current.target_core_fraction ??
            paramsRef.current.initial_core_fraction ??
            0.3,
          spin_rate:
            matchedPreset.target_spin_crit ??
            matchedPreset.spin_rate ??
            paramsRef.current.target_spin_crit ??
            paramsRef.current.spin_rate ??
            0.0,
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
    const postCore =
      currentPred.post_impact_core_fraction ??
      currentPred.largest_remnant_iron_fraction;
    const nextCoreFraction =
      postCore !== undefined
        ? Number(Math.min(0.7, Math.max(0.1, postCore)).toFixed(2))
        : paramsRef.current.target_core_fraction ??
          paramsRef.current.initial_core_fraction;

    const nextInput: PredictRequest = {
      ...paramsRef.current,
      target_mass: nextTargetMass,
      ...(nextCoreFraction !== undefined
        ? {
            target_core_fraction: nextCoreFraction,
            initial_core_fraction: nextCoreFraction,
          }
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
