import {
  Component,
  type MutableRefObject,
  type ReactNode,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Line, OrbitControls, Stars } from "@react-three/drei";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import {
  Camera,
  Grid,
  Layers,
  Pause,
  Play,
  RotateCcw,
} from "lucide-react";
import * as THREE from "three";
import type { PredictRequest, PredictResponse } from "../../types/api";
import type { SimulationPhase } from "../../hooks/useCollisionSimulation";

interface CollisionViewport3DProps {
  params: PredictRequest;
  prediction: PredictResponse | null;
  simRunId: number;
  simPhase: SimulationPhase;
  onPhaseChange: (phase: SimulationPhase) => void;
}

type CameraPresetId = "free" | "top" | "edge" | "closeup";

const CAMERA_PRESETS: {
  id: CameraPresetId;
  label: string;
  position: [number, number, number];
  target: [number, number, number];
}[] = [
  {
    id: "free",
    label: "Free Orbit",
    position: [-2.15, 2.15, 9.6],
    target: [-2.15, 0.35, 0],
  },
  {
    id: "top",
    label: "Top-Down Orbital",
    position: [-2.1, 10.2, 0.85],
    target: [-2.1, 0.2, 0],
  },
  {
    id: "edge",
    label: "Edge-On Inclination",
    position: [-2.15, 0.3, 10.0],
    target: [-2.15, 0.3, 0],
  },
  {
    id: "closeup",
    label: "Close-Up Impact",
    position: [-0.85, 1.05, 4.1],
    target: [-0.45, 0.28, 0],
  },
];

const SIM_TOTAL_DURATION = 5.2;

class ViewportErrorBoundary extends Component<
  { children: ReactNode },
  { hasError: boolean }
> {
  state = { hasError: false };
  static getDerivedStateFromError() {
    return { hasError: true };
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="flex h-full w-full items-center justify-center bg-[#0B0D14] text-sm text-white/60">
          WebGL viewport unavailable in this browser context.
        </div>
      );
    }
    return this.props.children;
  }
}

function createRockyMoltenTextures(
  baseHex: string,
  crustHex: string,
  highlandHex: string,
  veinColor: string
): {
  map: THREE.CanvasTexture;
  emissiveMap: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
} {
  const width = 768;
  const height = 384;

  const albedoCanvas = document.createElement("canvas");
  albedoCanvas.width = width;
  albedoCanvas.height = height;
  const aCtx = albedoCanvas.getContext("2d");

  const emissiveCanvas = document.createElement("canvas");
  emissiveCanvas.width = width;
  emissiveCanvas.height = height;
  const eCtx = emissiveCanvas.getContext("2d");

  const bumpCanvas = document.createElement("canvas");
  bumpCanvas.width = width;
  bumpCanvas.height = height;
  const bCtx = bumpCanvas.getContext("2d");

  if (aCtx && eCtx && bCtx) {
    aCtx.fillStyle = baseHex;
    aCtx.fillRect(0, 0, width, height);

    eCtx.fillStyle = "#000000";
    eCtx.fillRect(0, 0, width, height);

    bCtx.fillStyle = "#808080";
    bCtx.fillRect(0, 0, width, height);

    // Continental / silicate crustal relief
    for (let i = 0; i < 48; i++) {
      const x = (i * 151 + 47) % width;
      const y = (i * 89 + 29) % height;
      const r = 24 + ((i * 29) % 52);
      const grad = aCtx.createRadialGradient(x, y, 4, x, y, r);
      grad.addColorStop(0, highlandHex);
      grad.addColorStop(1, "rgba(0,0,0,0)");
      aCtx.fillStyle = grad;
      aCtx.beginPath();
      aCtx.arc(x, y, r, 0, Math.PI * 2);
      aCtx.fill();

      const bGrad = bCtx.createRadialGradient(x, y, 3, x, y, r);
      bGrad.addColorStop(0, "rgba(235,235,235,0.45)");
      bGrad.addColorStop(1, "rgba(128,128,128,0)");
      bCtx.fillStyle = bGrad;
      bCtx.beginPath();
      bCtx.arc(x, y, r, 0, Math.PI * 2);
      bCtx.fill();
    }

    // Impact crater basins with raised rims
    for (let i = 0; i < 85; i++) {
      const x = (i * 113 + 31) % width;
      const y = (i * 67 + 19) % height;
      const r = 6 + ((i * 17) % 28);
      const grad = aCtx.createRadialGradient(x, y, 1, x, y, r);
      grad.addColorStop(0, crustHex);
      grad.addColorStop(0.72, baseHex);
      grad.addColorStop(1, "rgba(0,0,0,0)");
      aCtx.fillStyle = grad;
      aCtx.beginPath();
      aCtx.arc(x, y, r, 0, Math.PI * 2);
      aCtx.fill();

      bCtx.strokeStyle = "rgba(215,215,215,0.35)";
      bCtx.lineWidth = 1.6;
      bCtx.beginPath();
      bCtx.arc(x, y, r * 0.85, 0, Math.PI * 2);
      bCtx.stroke();
    }

    // Multi-layered tectonic magma fissures
    for (let i = 0; i < 24; i++) {
      const startX = (i * 163) % width;
      const startY = 34 + ((i * 53) % (height - 68));

      eCtx.strokeStyle = veinColor;
      eCtx.lineWidth = 2.8;
      eCtx.globalAlpha = 0.55;

      aCtx.strokeStyle = veinColor;
      aCtx.lineWidth = 1.6;

      bCtx.strokeStyle = "#303030";
      bCtx.lineWidth = 2.2;

      eCtx.beginPath();
      aCtx.beginPath();
      bCtx.beginPath();
      eCtx.moveTo(startX, startY);
      aCtx.moveTo(startX, startY);
      bCtx.moveTo(startX, startY);

      let cx = startX;
      let cy = startY;
      for (let seg = 0; seg < 5; seg++) {
        cx += 18 + ((i + seg * 3) % 28);
        cy += (seg % 2 === 0 ? 1 : -1) * (8 + ((i * 11 + seg) % 18));
        eCtx.lineTo(cx, cy);
        aCtx.lineTo(cx, cy);
        bCtx.lineTo(cx, cy);
      }
      eCtx.stroke();
      aCtx.stroke();
      bCtx.stroke();

      // Hot inner core filament along the fissure
      eCtx.globalAlpha = 1.0;
      eCtx.strokeStyle = "#FFE4A3";
      eCtx.lineWidth = 0.9;
      eCtx.stroke();
    }
  }

  const map = new THREE.CanvasTexture(albedoCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = THREE.RepeatWrapping;

  const emissiveMap = new THREE.CanvasTexture(emissiveCanvas);
  emissiveMap.colorSpace = THREE.SRGBColorSpace;
  emissiveMap.wrapS = THREE.RepeatWrapping;

  const bumpMap = new THREE.CanvasTexture(bumpCanvas);
  bumpMap.wrapS = THREE.RepeatWrapping;

  return { map, emissiveMap, bumpMap };
}

function AtmosphereRim({
  color,
  intensity = 0.72,
  scale = 1.08,
}: {
  color: string;
  intensity?: number;
  scale?: number;
}) {
  const uniforms = useMemo(
    () => ({
      uColor: { value: new THREE.Color(color) },
      uIntensity: { value: intensity },
    }),
    [color, intensity]
  );

  return (
    <mesh scale={scale}>
      <sphereGeometry args={[1, 44, 44]} />
      <shaderMaterial
        transparent
        depthWrite={false}
        side={THREE.BackSide}
        blending={THREE.AdditiveBlending}
        uniforms={uniforms}
        vertexShader={`
          varying vec3 vNormal;
          varying vec3 vViewPos;
          void main() {
            vNormal = normalize(normalMatrix * normal);
            vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
            vViewPos = -mvPosition.xyz;
            gl_Position = projectionMatrix * mvPosition;
          }
        `}
        fragmentShader={`
          uniform vec3 uColor;
          uniform float uIntensity;
          varying vec3 vNormal;
          varying vec3 vViewPos;
          void main() {
            vec3 viewDir = normalize(vViewPos);
            float rim = pow(clamp(0.72 - dot(vNormal, -viewDir), 0.0, 1.0), 2.6);
            gl_FragColor = vec4(uColor, rim * uIntensity);
          }
        `}
      />
    </mesh>
  );
}

const DEBRIS_COUNT = 220;

interface SceneProps extends CollisionViewport3DProps {
  replayNonce: number;
  cutaway: boolean;
  showPlaneGrid: boolean;
  playbackSpeed: number;
  isPaused: boolean;
  scrubTime: number | null;
  cameraPreset: CameraPresetId;
  cameraRequestNonce: number;
  onCameraUserDrag: () => void;
  onTimelineProgress: (progress: number) => void;
  elapsedRefOut: MutableRefObject<number>;
}

function CollisionScene({
  params,
  prediction,
  simRunId,
  replayNonce,
  cutaway,
  showPlaneGrid,
  playbackSpeed,
  isPaused,
  scrubTime,
  cameraPreset,
  cameraRequestNonce,
  onCameraUserDrag,
  onTimelineProgress,
  onPhaseChange,
  elapsedRefOut,
}: SceneProps) {
  const { camera, size } = useThree();
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const hasFramedRef = useRef(false);

  const cameraGoalRef = useRef<{
    active: boolean;
    pos: THREE.Vector3;
    target: THREE.Vector3;
  }>({
    active: false,
    pos: new THREE.Vector3(-2.15, 2.15, 9.6),
    target: new THREE.Vector3(-2.15, 0.35, 0),
  });

  useEffect(() => {
    if (hasFramedRef.current || size.height === 0) return;
    hasFramedRef.current = true;
    const aspect = size.width / size.height;
    if (aspect < 1.15) {
      const zoomFactor = 1.15 / Math.max(0.7, aspect);
      camera.position.z = 9.6 * zoomFactor;
      camera.updateProjectionMatrix();
    }
  }, [camera, size.width, size.height]);

  useEffect(() => {
    if (cameraRequestNonce === 0) return;
    const preset = CAMERA_PRESETS.find((p) => p.id === cameraPreset);
    if (!preset) return;
    cameraGoalRef.current = {
      active: true,
      pos: new THREE.Vector3(...preset.position),
      target: new THREE.Vector3(...preset.target),
    };
  }, [cameraPreset, cameraRequestNonce]);

  const targetRef = useRef<THREE.Group>(null);
  const projectileRef = useRef<THREE.Group>(null);
  const targetSpinRef = useRef<THREE.Group>(null);
  const projectileSpinRef = useRef<THREE.Group>(null);
  const targetCoreRef = useRef<THREE.Mesh>(null);
  const projectileCoreRef = useRef<THREE.Mesh>(null);
  const shockwaveRef = useRef<THREE.Mesh>(null);
  const accretionRingRef = useRef<THREE.Mesh>(null);
  const reticleOuterRef = useRef<THREE.Mesh>(null);
  const reticleInnerRef = useRef<THREE.Mesh>(null);
  const tracerPulseRef = useRef<THREE.Mesh>(null);
  const debrisRef = useRef<THREE.InstancedMesh>(null);

  const targetMatRef = useRef<THREE.MeshStandardMaterial>(null);
  const projectileMatRef = useRef<THREE.MeshStandardMaterial>(null);

  const initialCoreFraction = useMemo(
    () => THREE.MathUtils.clamp(params.target_core_fraction ?? 0.3, 0.05, 0.95),
    [params.target_core_fraction]
  );

  const projectileCoreFraction = useMemo(
    () =>
      THREE.MathUtils.clamp(params.projectile_core_fraction ?? 0.3, 0.05, 0.95),
    [params.projectile_core_fraction]
  );

  const postImpactCoreFraction = useMemo(() => {
    const serverCore =
      prediction?.post_impact_core_fraction ??
      prediction?.largest_remnant_iron_fraction;
    if (serverCore !== undefined) {
      return THREE.MathUtils.clamp(serverCore, 0.05, 0.98);
    }
    if (!prediction) return initialCoreFraction;
    const strippingBoost =
      1 / Math.max(0.32, 1 - prediction.debris_mass_fraction * 0.65);
    return THREE.MathUtils.clamp(
      initialCoreFraction * strippingBoost,
      initialCoreFraction,
      0.85
    );
  }, [prediction, initialCoreFraction]);

  const animatedCoreRatioRef = useRef<number>(
    THREE.MathUtils.clamp(Math.cbrt(initialCoreFraction), 0.28, 0.95)
  );

  const targetTextures = useMemo(
    () => createRockyMoltenTextures("#313A4D", "#5E4F49", "#48536B", "#FF6B2B"),
    []
  );
  const projectileTextures = useMemo(
    () => createRockyMoltenTextures("#634F44", "#8E7162", "#7C6659", "#FF9F0A"),
    []
  );

  const rTarget = useMemo(
    () => THREE.MathUtils.clamp(0.56 * Math.cbrt(params.target_mass), 0.22, 1.2),
    [params.target_mass]
  );
  const rProjectile = useMemo(
    () =>
      THREE.MathUtils.clamp(0.56 * Math.cbrt(params.projectile_mass), 0.12, 0.94),
    [params.projectile_mass]
  );

  const impactAngleRad = useMemo(
    () => THREE.MathUtils.degToRad(params.impact_angle_deg),
    [params.impact_angle_deg]
  );
  const inclinationRad = useMemo(
    () => THREE.MathUtils.degToRad(params.orbital_inclination_deg ?? 0),
    [params.orbital_inclination_deg]
  );
  const targetObliquityRad = useMemo(
    () => THREE.MathUtils.degToRad(params.target_obliquity_deg ?? 0),
    [params.target_obliquity_deg]
  );
  const projectileObliquityRad = useMemo(
    () => THREE.MathUtils.degToRad(params.projectile_obliquity_deg ?? 0),
    [params.projectile_obliquity_deg]
  );

  const contactY = useMemo(
    () => Math.sin(impactAngleRad) * (rTarget + rProjectile) * 0.9,
    [impactAngleRad, rTarget, rProjectile]
  );

  const contactPos = useMemo(
    () => new THREE.Vector3(-(rTarget * 0.42), contactY, 0),
    [rTarget, contactY]
  );

  const startPos = useMemo(() => {
    const dy = contactY * 0.45 + 0.2;
    const dz = 0.35;
    const tiltedY = dy * Math.cos(inclinationRad) - dz * Math.sin(inclinationRad);
    const tiltedZ = dy * Math.sin(inclinationRad) + dz * Math.cos(inclinationRad);
    return new THREE.Vector3(-4.9, contactY + tiltedY, tiltedZ);
  }, [contactY, inclinationRad]);

  const approachCurve = useMemo(() => {
    const midDy = contactY * 0.24 + 0.14;
    const midDz = 0.16;
    const mid = new THREE.Vector3(
      (startPos.x + contactPos.x) * 0.5,
      contactY +
        midDy * Math.cos(inclinationRad) -
        midDz * Math.sin(inclinationRad),
      midDy * Math.sin(inclinationRad) + midDz * Math.cos(inclinationRad)
    );
    return new THREE.QuadraticBezierCurve3(startPos, mid, contactPos);
  }, [startPos, contactPos, contactY, inclinationRad]);

  const trajectoryPoints = useMemo(
    () =>
      approachCurve
        .getPoints(56)
        .map((p) => [p.x, p.y, p.z] as [number, number, number]),
    [approachCurve]
  );

  const debrisSeeds = useMemo(() => {
    const dummy: Array<{
      dir: THREE.Vector3;
      speed: number;
      size: number;
      trailOffset: number;
    }> = [];
    for (let i = 0; i < DEBRIS_COUNT; i++) {
      const phi = ((i * 137.508) % 360) * (Math.PI / 180);
      const cosTheta = 1 - ((i + 0.5) / DEBRIS_COUNT) * 2;
      const sinTheta = Math.sqrt(Math.max(0, 1 - cosTheta * cosTheta));
      const dir = new THREE.Vector3(
        sinTheta * Math.cos(phi),
        sinTheta * Math.sin(phi),
        cosTheta
      ).normalize();
      dummy.push({
        dir,
        speed: 1.4 + ((i * 19) % 28) * 0.14,
        size: 0.024 + ((i * 7) % 10) * 0.005,
        trailOffset: (i / DEBRIS_COUNT) * 1.15,
      });
    }
    return dummy;
  }, []);

  const dummyObj = useMemo(() => new THREE.Object3D(), []);
  const hudReportCounterRef = useRef(0);

  const animStateRef = useRef<{
    active: boolean;
    elapsed: number;
    contactTriggered: boolean;
  }>({
    active: false,
    elapsed: 0,
    contactTriggered: false,
  });

  useEffect(() => {
    if (simRunId > 0 || replayNonce > 0) {
      animStateRef.current = {
        active: true,
        elapsed: 0,
        contactTriggered: false,
      };
      elapsedRefOut.current = 0;
      onTimelineProgress(0);
    } else {
      animStateRef.current = {
        active: false,
        elapsed: 0,
        contactTriggered: false,
      };
      elapsedRefOut.current = 0;
      onTimelineProgress(0);
    }
  }, [simRunId, replayNonce, elapsedRefOut, onTimelineProgress]);

  // Apply explicit timeline scrubber time when scrubbing
  useEffect(() => {
    if (scrubTime === null) return;
    animStateRef.current.active = true;
    animStateRef.current.elapsed = scrubTime;
    elapsedRefOut.current = scrubTime;
  }, [scrubTime, elapsedRefOut]);

  const regime = prediction?.regime ?? "Partial Accretion";

  useFrame((clockState, delta) => {
    const dt = Math.min(delta, 0.05);

    // Smooth camera preset lerp transition
    if (cameraGoalRef.current.active) {
      const lerpAlpha = 1 - Math.exp(-dt * 5.2);
      camera.position.lerp(cameraGoalRef.current.pos, lerpAlpha);
      if (controlsRef.current) {
        controlsRef.current.target.lerp(cameraGoalRef.current.target, lerpAlpha);
        controlsRef.current.update();
      }
      if (camera.position.distanceTo(cameraGoalRef.current.pos) < 0.03) {
        cameraGoalRef.current.active = false;
      }
    }

    const state = animStateRef.current;
    const target = targetRef.current;
    const projectile = projectileRef.current;
    const shockwave = shockwaveRef.current;
    const ring = accretionRingRef.current;
    const debris = debrisRef.current;

    if (!target || !projectile) return;

    const approachDuration = THREE.MathUtils.clamp(
      1.35 - (params.impact_velocity_kms - 5) * 0.011,
      0.65,
      1.35
    );

    const effectiveElapsed = scrubTime !== null ? scrubTime : state.elapsed;
    const isActive = state.active || scrubTime !== null;
    const isPostImpact = isActive && effectiveElapsed >= approachDuration;

    // Reticle pulse & tracer pulse along trajectory pre-impact
    if (reticleOuterRef.current && reticleInnerRef.current) {
      const showReticle = !isPostImpact;
      reticleOuterRef.current.visible = showReticle;
      reticleInnerRef.current.visible = showReticle;
      if (showReticle) {
        const pulse = 1 + Math.sin(clockState.clock.elapsedTime * 3.8) * 0.12;
        reticleOuterRef.current.scale.setScalar(pulse);
        reticleOuterRef.current.rotation.z += dt * 0.65;
        reticleInnerRef.current.rotation.z -= dt * 0.9;
      }
    }

    if (tracerPulseRef.current) {
      const showTracer = !isActive;
      tracerPulseRef.current.visible = showTracer;
      if (showTracer) {
        const tU = (clockState.clock.elapsedTime * 0.55) % 1;
        tracerPulseRef.current.position.copy(approachCurve.getPoint(tU));
      }
    }

    const desiredCoreFrac = isPostImpact
      ? postImpactCoreFraction
      : initialCoreFraction;
    const desiredCoreRatio = THREE.MathUtils.clamp(
      Math.cbrt(desiredCoreFrac),
      0.28,
      0.95
    );
    animatedCoreRatioRef.current = THREE.MathUtils.lerp(
      animatedCoreRatioRef.current,
      desiredCoreRatio,
      1 - Math.exp(-dt * 4.5)
    );

    if (targetCoreRef.current) {
      targetCoreRef.current.scale.setScalar(animatedCoreRatioRef.current);
      targetCoreRef.current.rotation.y += dt * 0.25;
    }
    if (projectileCoreRef.current) {
      const projCoreRatio = THREE.MathUtils.clamp(
        Math.cbrt(projectileCoreFraction),
        0.28,
        0.95
      );
      projectileCoreRef.current.scale.setScalar(projCoreRatio);
      projectileCoreRef.current.rotation.y += dt * 0.3;
    }

    const targetSpinSpeed = 0.15 + (params.target_spin_crit ?? 0) * 2.5;
    if (targetSpinRef.current) {
      if (cutaway) {
        targetSpinRef.current.rotation.y = 0;
      } else {
        targetSpinRef.current.rotation.y += dt * targetSpinSpeed * (isPaused ? 0.15 : 1);
      }
    }
    if (projectileSpinRef.current) {
      if (cutaway) {
        projectileSpinRef.current.rotation.y = 0;
      } else {
        projectileSpinRef.current.rotation.y += dt * 0.28 * (isPaused ? 0.15 : 1);
      }
    }

    if (!isActive) {
      target.position.set(0, 0, 0);
      target.scale.setScalar(rTarget);
      target.visible = true;

      projectile.position.copy(startPos);
      projectile.scale.setScalar(rProjectile);
      projectile.visible = true;

      if (targetMatRef.current) targetMatRef.current.emissiveIntensity = 0.32;
      if (projectileMatRef.current) projectileMatRef.current.emissiveIntensity = 0.28;
      if (shockwave) shockwave.visible = false;
      if (ring) ring.visible = false;
      if (debris) debris.visible = false;
      return;
    }

    if (scrubTime === null && !isPaused) {
      state.elapsed = Math.min(SIM_TOTAL_DURATION, state.elapsed + dt * playbackSpeed);
      elapsedRefOut.current = state.elapsed;
      hudReportCounterRef.current += 1;
      if (hudReportCounterRef.current % 3 === 0) {
        onTimelineProgress(
          THREE.MathUtils.clamp(state.elapsed / SIM_TOTAL_DURATION, 0, 1)
        );
      }
    }

    const tNow = scrubTime !== null ? scrubTime : state.elapsed;

    if (tNow < approachDuration) {
      if (state.contactTriggered) {
        state.contactTriggered = false;
        onPhaseChange("approaching");
      }
      const u = tNow / approachDuration;
      const curvedU = u * u * 0.85 + u * 0.15;
      projectile.position.copy(approachCurve.getPoint(curvedU));
      projectile.scale.setScalar(rProjectile);
      projectile.visible = true;

      target.position.set(0, 0, 0);
      target.scale.setScalar(rTarget);
      target.visible = true;

      if (targetMatRef.current) targetMatRef.current.emissiveIntensity = 0.32;
      if (projectileMatRef.current) projectileMatRef.current.emissiveIntensity = 0.28;
      if (shockwave) shockwave.visible = false;
      if (ring) ring.visible = false;
      if (debris) debris.visible = false;
      return;
    }

    if (!state.contactTriggered) {
      state.contactTriggered = true;
      onPhaseChange("post_impact");
    }

    const postT = tNow - approachDuration;

    if (shockwave) {
      if (postT < 0.85) {
        shockwave.visible = true;
        shockwave.position.copy(contactPos);
        const s = 0.3 + postT * 3.8;
        shockwave.scale.setScalar(s);
        const mat = shockwave.material as THREE.MeshBasicMaterial;
        mat.opacity = Math.max(0, (1 - postT / 0.85) * 0.65);
      } else {
        shockwave.visible = false;
      }
    }

    if (regime === "Perfect Merger" || regime === "Partial Accretion") {
      const coalesceProgress = Math.min(1, postT / 0.55);
      const mergedRadius = Math.cbrt(
        Math.pow(rTarget, 3) +
          Math.pow(rProjectile, 3) * (regime === "Perfect Merger" ? 1.0 : 0.72)
      );
      const currentTargetScale = THREE.MathUtils.lerp(
        rTarget,
        mergedRadius,
        coalesceProgress
      );

      target.position.set(
        THREE.MathUtils.lerp(0, 0.18, coalesceProgress),
        THREE.MathUtils.lerp(0, contactY * 0.18, coalesceProgress),
        0
      );
      target.scale.setScalar(currentTargetScale);
      target.visible = true;

      if (coalesceProgress < 1) {
        projectile.visible = true;
        projectile.position.lerpVectors(
          contactPos,
          target.position,
          coalesceProgress
        );
        projectile.scale.setScalar(rProjectile * (1 - coalesceProgress * 0.85));
      } else {
        projectile.visible = false;
      }

      if (targetMatRef.current) {
        targetMatRef.current.emissiveIntensity = Math.max(
          0.48,
          2.4 * Math.exp(-postT * 0.65)
        );
      }

      const hasDisk =
        regime === "Partial Accretion" ||
        (prediction?.debris_disk_mass_ratio ?? 0) > 0.002;
      if (ring) {
        if (hasDisk) {
          ring.visible = true;
          ring.position.copy(target.position);
          ring.rotation.z = postT * 0.4;
          const ringScale = mergedRadius * 1.45 * Math.min(1, postT / 0.6);
          ring.scale.setScalar(Math.max(0.01, ringScale));
        } else {
          ring.visible = false;
        }
      }

      if (debris) {
        if (hasDisk) {
          debris.visible = true;
          const diskDensity = Math.min(
            1,
            0.35 + (prediction?.debris_disk_mass_ratio ?? 0.02) * 14
          );
          const activeCount = Math.max(40, Math.round(DEBRIS_COUNT * diskDensity));
          for (let i = 0; i < DEBRIS_COUNT; i++) {
            if (i >= activeCount) {
              dummyObj.scale.setScalar(0.0001);
              dummyObj.updateMatrix();
              debris.setMatrixAt(i, dummyObj.matrix);
              continue;
            }
            const seed = debrisSeeds[i];
            const angle = postT * (1.2 + (i % 5) * 0.15) + i;
            const orbitR = mergedRadius * (1.42 + (i % 11) * 0.075);
            dummyObj.position.set(
              target.position.x + Math.cos(angle) * orbitR,
              target.position.y + seed.dir.y * 0.12,
              Math.sin(angle) * orbitR
            );
            dummyObj.scale.setScalar(seed.size * 0.85);
            dummyObj.updateMatrix();
            debris.setMatrixAt(i, dummyObj.matrix);
          }
          debris.instanceMatrix.needsUpdate = true;
        } else {
          debris.visible = false;
        }
      }
    } else if (regime === "Hit-and-Run") {
      const travel = postT * (1.35 + params.impact_velocity_kms * 0.025);
      const deflectY = Math.max(0.18, Math.sin(impactAngleRad) * 0.65);
      const inclinedY = deflectY * Math.cos(inclinationRad);
      const inclinedZ = deflectY * Math.sin(inclinationRad);

      projectile.visible = true;
      projectile.position.set(
        contactPos.x + travel * 1.55,
        contactPos.y + travel * inclinedY * 0.72,
        travel * (inclinedZ * 0.72 - 0.15)
      );
      projectile.scale.setScalar(rProjectile * 0.92);

      target.visible = true;
      target.position.set(
        travel * 0.35,
        -travel * inclinedY * 0.25,
        -travel * inclinedZ * 0.25 + travel * 0.08
      );
      target.scale.setScalar(rTarget * 0.97);

      if (targetMatRef.current) {
        targetMatRef.current.emissiveIntensity = Math.max(
          0.38,
          1.6 * Math.exp(-postT * 0.8)
        );
      }
      if (projectileMatRef.current) {
        projectileMatRef.current.emissiveIntensity = Math.max(
          0.38,
          1.9 * Math.exp(-postT * 0.7)
        );
      }
      if (ring) ring.visible = false;

      if (debris) {
        debris.visible = true;
        for (let i = 0; i < DEBRIS_COUNT; i++) {
          const seed = debrisSeeds[i];
          const wakeT = Math.max(0, travel - seed.trailOffset * 1.8);
          dummyObj.position.set(
            contactPos.x + wakeT * 1.15 + seed.dir.x * 0.18 * Math.min(2, postT),
            contactPos.y +
              wakeT * deflectY * 0.45 +
              seed.dir.y * 0.16 * Math.min(2, postT),
            seed.dir.z * 0.18 * Math.min(2, postT)
          );
          const fade = Math.max(0.01, 1 - postT * 0.16);
          dummyObj.scale.setScalar(seed.size * fade);
          dummyObj.updateMatrix();
          debris.setMatrixAt(i, dummyObj.matrix);
        }
        debris.instanceMatrix.needsUpdate = true;
      }
    } else {
      const shatterFade = Math.max(0, 1 - postT / 0.22);
      target.visible = true;
      target.scale.setScalar(
        Math.max(rTarget * 0.24, rTarget * shatterFade + rTarget * 0.24)
      );
      projectile.visible = postT < 0.18;
      if (projectile.visible) {
        projectile.scale.setScalar(rProjectile * shatterFade);
      }

      if (targetMatRef.current) {
        targetMatRef.current.emissiveIntensity = Math.max(
          0.95,
          3.0 * Math.exp(-postT * 0.5)
        );
      }
      if (ring) ring.visible = false;

      if (debris) {
        debris.visible = true;
        const speedBoost = 0.85 + params.impact_velocity_kms * 0.022;
        for (let i = 0; i < DEBRIS_COUNT; i++) {
          const seed = debrisSeeds[i];
          const dist = postT * seed.speed * speedBoost;
          dummyObj.position.set(
            contactPos.x * 0.5 + seed.dir.x * dist + postT * 0.55,
            contactPos.y * 0.5 + seed.dir.y * dist,
            seed.dir.z * dist
          );
          dummyObj.rotation.set(postT * 2.1, postT * 1.5, i);
          const scaleFactor = Math.max(0.15, 1.35 - postT * 0.12);
          dummyObj.scale.setScalar(seed.size * scaleFactor);
          dummyObj.updateMatrix();
          debris.setMatrixAt(i, dummyObj.matrix);
        }
        debris.instanceMatrix.needsUpdate = true;
      }
    }
  });

  return (
    <>
      <color attach="background" args={["#0B0D14"]} />
      <Stars
        radius={48}
        depth={28}
        count={1400}
        factor={2.4}
        saturation={0.12}
        fade
        speed={0.35}
      />

      {/* Studio Lighting: solar key + cool back-rim + soft hemisphere fill */}
      <ambientLight intensity={0.38} />
      <hemisphereLight args={["#93C5FD", "#1F2937", 0.45]} />
      <directionalLight position={[7, 8, 6]} intensity={2.6} color="#FFF6EC" />
      <directionalLight position={[-7, -3, -5]} intensity={1.15} color="#38BDF8" />
      <pointLight position={[0, 0.5, 2.5]} intensity={0.7} color="#FF7A2F" />

      {/* Toggleable Equatorial / Orbital Reference Plane Grid */}
      {showPlaneGrid && (
        <group position={[-1.4, 0, 0]} rotation={[inclinationRad, 0, 0]}>
          <gridHelper
            args={[11, 22, "#38BDF8", "#1E293B"]}
            position={[0, -0.02, 0]}
          />
          <mesh rotation={[-Math.PI / 2, 0, 0]} position={[1.4, 0, 0]}>
            <ringGeometry args={[rTarget * 1.55, rTarget * 1.59, 64]} />
            <meshBasicMaterial
              color="#38BDF8"
              transparent
              opacity={0.28}
              side={THREE.DoubleSide}
            />
          </mesh>
        </group>
      )}

      {/* Dual-layered glowing dashed trajectory arc */}
      <Line
        points={trajectoryPoints}
        color="#0EA5E9"
        lineWidth={3.2}
        transparent
        opacity={0.22}
      />
      <Line
        points={trajectoryPoints}
        color="#7DD3FC"
        lineWidth={1.6}
        dashed
        dashScale={5}
        dashSize={0.3}
        gapSize={0.16}
        transparent
        opacity={0.85}
      />

      {/* Pre-impact animated energy pulse traveling along trajectory */}
      <mesh ref={tracerPulseRef} visible={false}>
        <sphereGeometry args={[0.048, 16, 16]} />
        <meshBasicMaterial color="#BAE6FD" transparent opacity={0.9} />
      </mesh>

      {/* Impact-point surface target reticle */}
      <group position={contactPos} rotation={[0, Math.PI / 2, 0]}>
        <mesh ref={reticleOuterRef}>
          <ringGeometry args={[rProjectile * 0.62, rProjectile * 0.72, 32]} />
          <meshBasicMaterial
            color="#38BDF8"
            transparent
            opacity={0.75}
            side={THREE.DoubleSide}
          />
        </mesh>
        <mesh ref={reticleInnerRef}>
          <ringGeometry args={[rProjectile * 0.3, rProjectile * 0.38, 24]} />
          <meshBasicMaterial
            color="#FFD166"
            transparent
            opacity={0.85}
            side={THREE.DoubleSide}
          />
        </mesh>
      </group>

      {/* Target Planet */}
      <group ref={targetRef} position={[0, 0, 0]}>
        <group rotation={[0, 0, targetObliquityRad]}>
          <mesh>
            <cylinderGeometry args={[0.022, 0.022, 2.75, 16]} />
            <meshStandardMaterial
              color="#7DD3FC"
              emissive="#38BDF8"
              emissiveIntensity={1.35}
              transparent
              opacity={0.86}
              roughness={0.25}
            />
          </mesh>
          <mesh position={[0, 1.39, 0]}>
            <coneGeometry args={[0.055, 0.14, 16]} />
            <meshStandardMaterial
              color="#BAE6FD"
              emissive="#38BDF8"
              emissiveIntensity={1.6}
              transparent
              opacity={0.92}
            />
          </mesh>

          <group ref={targetSpinRef}>
            {cutaway ? (
              <>
                <mesh>
                  <sphereGeometry
                    args={[1, 48, 48, Math.PI / 2, Math.PI * 1.5]}
                  />
                  <meshStandardMaterial
                    ref={targetMatRef}
                    map={targetTextures.map}
                    emissiveMap={targetTextures.emissiveMap}
                    bumpMap={targetTextures.bumpMap}
                    bumpScale={0.04}
                    emissive="#FF6B2B"
                    emissiveIntensity={0.32}
                    roughness={0.72}
                    metalness={0.14}
                    side={THREE.DoubleSide}
                  />
                </mesh>
                <mesh>
                  <circleGeometry args={[1, 48, Math.PI / 2, Math.PI]} />
                  <meshStandardMaterial
                    color="#8A3B1E"
                    emissive="#FF5E1A"
                    emissiveIntensity={0.34}
                    roughness={0.62}
                    metalness={0.16}
                    side={THREE.DoubleSide}
                  />
                </mesh>
                <mesh rotation={[0, -Math.PI / 2, 0]}>
                  <circleGeometry args={[1, 48, -Math.PI / 2, Math.PI]} />
                  <meshStandardMaterial
                    color="#7A3218"
                    emissive="#FF5E1A"
                    emissiveIntensity={0.28}
                    roughness={0.62}
                    metalness={0.16}
                    side={THREE.DoubleSide}
                  />
                </mesh>
                <mesh ref={targetCoreRef}>
                  <sphereGeometry args={[1, 48, 48]} />
                  <meshStandardMaterial
                    color="#D8DEE9"
                    emissive="#F59E0B"
                    emissiveIntensity={0.32}
                    metalness={0.88}
                    roughness={0.22}
                  />
                </mesh>
              </>
            ) : (
              <>
                <mesh>
                  <sphereGeometry args={[1, 56, 56]} />
                  <meshStandardMaterial
                    ref={targetMatRef}
                    map={targetTextures.map}
                    emissiveMap={targetTextures.emissiveMap}
                    bumpMap={targetTextures.bumpMap}
                    bumpScale={0.045}
                    emissive="#FF6B2B"
                    emissiveIntensity={0.32}
                    roughness={0.72}
                    metalness={0.16}
                  />
                </mesh>
                <AtmosphereRim color="#38BDF8" intensity={0.75} scale={1.08} />
              </>
            )}
          </group>
        </group>
      </group>

      {/* Projectile Planet */}
      <group ref={projectileRef} position={startPos}>
        <group rotation={[0, 0, projectileObliquityRad]}>
          <mesh>
            <cylinderGeometry args={[0.026, 0.026, 2.75, 16]} />
            <meshStandardMaterial
              color="#FDE68A"
              emissive="#F59E0B"
              emissiveIntensity={1.35}
              transparent
              opacity={0.86}
              roughness={0.25}
            />
          </mesh>
          <mesh position={[0, 1.39, 0]}>
            <coneGeometry args={[0.06, 0.15, 16]} />
            <meshStandardMaterial
              color="#FEF3C7"
              emissive="#F59E0B"
              emissiveIntensity={1.6}
              transparent
              opacity={0.92}
            />
          </mesh>

          <group ref={projectileSpinRef}>
            {cutaway ? (
              <>
                <mesh>
                  <sphereGeometry
                    args={[1, 40, 40, Math.PI / 2, Math.PI * 1.5]}
                  />
                  <meshStandardMaterial
                    ref={projectileMatRef}
                    map={projectileTextures.map}
                    emissiveMap={projectileTextures.emissiveMap}
                    bumpMap={projectileTextures.bumpMap}
                    bumpScale={0.035}
                    emissive="#FF9F0A"
                    emissiveIntensity={0.28}
                    roughness={0.68}
                    metalness={0.18}
                    side={THREE.DoubleSide}
                  />
                </mesh>
                <mesh>
                  <circleGeometry args={[1, 40, Math.PI / 2, Math.PI]} />
                  <meshStandardMaterial
                    color="#9A4824"
                    emissive="#FF8800"
                    emissiveIntensity={0.3}
                    roughness={0.6}
                    metalness={0.16}
                    side={THREE.DoubleSide}
                  />
                </mesh>
                <mesh rotation={[0, -Math.PI / 2, 0]}>
                  <circleGeometry args={[1, 40, -Math.PI / 2, Math.PI]} />
                  <meshStandardMaterial
                    color="#843C1D"
                    emissive="#FF8800"
                    emissiveIntensity={0.26}
                    roughness={0.6}
                    metalness={0.16}
                    side={THREE.DoubleSide}
                  />
                </mesh>
                <mesh ref={projectileCoreRef}>
                  <sphereGeometry args={[1, 36, 36]} />
                  <meshStandardMaterial
                    color="#E2E8F0"
                    emissive="#F59E0B"
                    emissiveIntensity={0.28}
                    metalness={0.88}
                    roughness={0.22}
                  />
                </mesh>
              </>
            ) : (
              <>
                <mesh>
                  <sphereGeometry args={[1, 48, 48]} />
                  <meshStandardMaterial
                    ref={projectileMatRef}
                    map={projectileTextures.map}
                    emissiveMap={projectileTextures.emissiveMap}
                    bumpMap={projectileTextures.bumpMap}
                    bumpScale={0.04}
                    emissive="#FF9F0A"
                    emissiveIntensity={0.28}
                    roughness={0.68}
                    metalness={0.18}
                  />
                </mesh>
                <AtmosphereRim color="#FF9F0A" intensity={0.68} scale={1.09} />
              </>
            )}
          </group>
        </group>
      </group>

      {/* Shockwave flash */}
      <mesh ref={shockwaveRef} visible={false} rotation={[0, Math.PI / 2, 0]}>
        <ringGeometry args={[0.35, 0.55, 48]} />
        <meshBasicMaterial
          color="#FFD166"
          transparent
          opacity={0.6}
          side={THREE.DoubleSide}
        />
      </mesh>

      {/* Partial accretion debris disk */}
      <mesh
        ref={accretionRingRef}
        visible={false}
        rotation={[Math.PI / 2.3, 0.2, 0]}
      >
        <torusGeometry args={[1, 0.045, 16, 96]} />
        <meshBasicMaterial color="#FF9F0A" transparent opacity={0.42} />
      </mesh>

      {/* 3D Particle Debris Cloud */}
      <instancedMesh
        ref={debrisRef}
        args={[undefined, undefined, DEBRIS_COUNT]}
        visible={false}
      >
        <dodecahedronGeometry args={[1, 0]} />
        <meshStandardMaterial
          color="#FF9F43"
          emissive="#FF5E1A"
          emissiveIntensity={1.4}
          roughness={0.6}
        />
      </instancedMesh>

      <OrbitControls
        ref={controlsRef}
        target={[-2.15, 0.35, 0]}
        enableDamping
        dampingFactor={0.06}
        minDistance={2.8}
        maxDistance={18}
        onStart={() => {
          cameraGoalRef.current.active = false;
          onCameraUserDrag();
        }}
      />
    </>
  );
}

const REGIME_DOT_COLOR: Record<string, string> = {
  "Perfect Merger": "bg-[#34C759]",
  "Partial Accretion": "bg-[#0071E3]",
  "Hit-and-Run": "bg-[#FF9F0A]",
  "Catastrophic Disruption": "bg-[#FF3B30]",
};

export function CollisionViewport3D(props: CollisionViewport3DProps) {
  const [replayNonce, setReplayNonce] = useState(0);
  const [cutaway, setCutaway] = useState(false);
  const [showPlaneGrid, setShowPlaneGrid] = useState(true);
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(1);
  const [isPaused, setIsPaused] = useState(false);
  const [timelineProgress, setTimelineProgress] = useState(0);
  const [scrubTime, setScrubTime] = useState<number | null>(null);
  const [cameraPreset, setCameraPreset] = useState<CameraPresetId>("free");
  const [cameraRequestNonce, setCameraRequestNonce] = useState(0);
  const elapsedRefOut = useRef(0);

  const regime = props.prediction?.regime ?? "Analyzing";
  const dotClass = REGIME_DOT_COLOR[regime] ?? "bg-[#0071E3]";

  useEffect(() => {
    setScrubTime(null);
    setIsPaused(false);
    if (props.simRunId === 0) {
      setReplayNonce(0);
      setTimelineProgress(0);
    }
  }, [props.simRunId]);

  const totalInput = props.params.target_mass + props.params.projectile_mass;
  const fallbackVesc =
    11.186 *
    Math.sqrt(
      totalInput /
        (Math.cbrt(Math.max(1e-6, props.params.target_mass)) +
          Math.cbrt(Math.max(1e-6, props.params.projectile_mass)))
    );
  const vEsc = props.prediction?.escape_velocity_kms ?? fallbackVesc;
  const vRatio =
    props.prediction?.v_mutual ??
    props.params.impact_velocity_kms / Math.max(1e-6, fallbackVesc);
  const remRatio =
    props.prediction && totalInput > 0
      ? props.prediction.largest_remnant_mass / totalInput
      : null;
  const coreZlr =
    props.prediction?.post_impact_core_fraction ??
    props.prediction?.largest_remnant_iron_fraction ??
    null;

  const handleCameraPreset = (id: CameraPresetId) => {
    setCameraPreset(id);
    setCameraRequestNonce((n) => n + 1);
  };

  const handleReplay = () => {
    setScrubTime(null);
    setIsPaused(false);
    setReplayNonce((n) => n + 1);
  };

  return (
    <div className="relative h-[300px] sm:h-[400px] lg:h-full min-h-[300px] sm:min-h-[400px] lg:min-h-0 w-full bg-[#0B0D14] select-none">
      <ViewportErrorBoundary>
        <Canvas
          dpr={[1, 2]}
          camera={{ position: [-2.15, 2.15, 9.6], fov: 46 }}
          gl={{ antialias: true }}
        >
          <CollisionScene
            {...props}
            replayNonce={replayNonce}
            cutaway={cutaway}
            showPlaneGrid={showPlaneGrid}
            playbackSpeed={playbackSpeed}
            isPaused={isPaused}
            scrubTime={scrubTime}
            cameraPreset={cameraPreset}
            cameraRequestNonce={cameraRequestNonce}
            onCameraUserDrag={() => setCameraPreset("free")}
            onTimelineProgress={(p) => {
              if (scrubTime === null) {
                setTimelineProgress(p);
              }
            }}
            elapsedRefOut={elapsedRefOut}
          />
        </Canvas>
      </ViewportErrorBoundary>

      {/* Top Overlay: Left Status + Live Telemetry HUD Pills | Right Controls */}
      <div className="pointer-events-none absolute top-3 inset-x-3 sm:top-3.5 sm:inset-x-3.5 flex flex-wrap items-start justify-between gap-2">
        <div className="flex flex-col items-start gap-1.5 max-w-[70%]">
          <div className="flex items-center gap-2 rounded-full bg-white/10 backdrop-blur-md border border-white/15 px-3 py-1 text-[11px] sm:text-[12px] font-medium text-white shadow-sm">
            <span className={`h-2 w-2 rounded-full ${dotClass}`} />
            <span>{regime}</span>
            <span className="text-white/40">·</span>
            <span className="text-white/80">
              {props.simPhase === "post_impact"
                ? "Post-Impact"
                : props.simPhase === "approaching"
                  ? "Impact Approach"
                  : "Orbital Ready"}
            </span>
          </div>

          {/* Floating Glassmorphic Live Telemetry Pills */}
          <div className="hidden sm:flex flex-wrap items-center gap-1.5">
            <span className="rounded-full bg-white/10 backdrop-blur-md border border-white/15 px-2.5 py-0.5 text-[10px] font-medium text-white/90 tabular-nums">
              v_esc <strong className="text-white">{vEsc.toFixed(1)} km/s</strong>
            </span>
            <span className="rounded-full bg-white/10 backdrop-blur-md border border-white/15 px-2.5 py-0.5 text-[10px] font-medium text-white/90 tabular-nums">
              v/v_esc <strong className="text-[#7DD3FC]">{vRatio.toFixed(2)}×</strong>
            </span>
            <span className="rounded-full bg-white/10 backdrop-blur-md border border-white/15 px-2.5 py-0.5 text-[10px] font-medium text-white/90 tabular-nums">
              M_lr/M_tot{" "}
              <strong className="text-white">
                {remRatio !== null ? `${(remRatio * 100).toFixed(0)}%` : "—"}
              </strong>
            </span>
            <span className="rounded-full bg-white/10 backdrop-blur-md border border-white/15 px-2.5 py-0.5 text-[10px] font-medium text-white/90 tabular-nums">
              Z_lr{" "}
              <strong className="text-[#FDE68A]">
                {coreZlr !== null ? `${(coreZlr * 100).toFixed(0)}%` : "—"}
              </strong>
            </span>
          </div>
        </div>

        <div className="pointer-events-auto flex flex-col items-end gap-1.5">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              aria-pressed={showPlaneGrid}
              onClick={() => setShowPlaneGrid((prev) => !prev)}
              title="Toggle orbital plane grid"
              className={`inline-flex items-center gap-1 rounded-full backdrop-blur-md border px-2.5 py-1.5 text-[11px] font-medium transition-colors ${
                showPlaneGrid
                  ? "bg-white/15 border-white/25 text-white"
                  : "bg-[#1D1D1F]/70 hover:bg-[#1D1D1F]/90 border-white/15 text-white/70"
              }`}
            >
              <Grid className="h-3 w-3" />
              <span className="hidden sm:inline">Orbital Grid</span>
            </button>

            <button
              type="button"
              aria-pressed={cutaway}
              onClick={() => setCutaway((prev) => !prev)}
              className={`inline-flex items-center gap-1.5 rounded-full backdrop-blur-md border px-3 py-1.5 text-[11px] sm:text-[12px] font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#5AC8FA]/60 ${
                cutaway
                  ? "bg-[#0071E3]/85 border-[#5AC8FA]/50 text-white shadow-sm"
                  : "bg-white/10 hover:bg-white/20 border-white/15 text-white/90"
              }`}
            >
              <Layers className="h-3.5 w-3.5" />
              <span>Cutaway View</span>
            </button>
          </div>

          {cutaway && (
            <div className="pointer-events-none flex items-center gap-2.5 rounded-full bg-[#1D1D1F]/75 backdrop-blur-md border border-white/10 px-3 py-1 text-[10px] font-medium text-white/80">
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[#D8DEE9] ring-1 ring-[#F59E0B]/70" />
                <span>Iron Core</span>
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[#FF5E1A]" />
                <span>Silicate Mantle</span>
              </span>
            </div>
          )}
        </div>
      </div>

      {/* Bottom Controls Row: Timeline Scrubber & Speed (Bottom-Left) + Camera Presets (Bottom-Right) */}
      <div className="pointer-events-none absolute bottom-3 inset-x-3 sm:bottom-3.5 sm:inset-x-3.5 flex flex-wrap items-end justify-between gap-2">
        {/* Timeline Scrubber & Speed Toggle */}
        <div className="pointer-events-auto flex items-center gap-2 rounded-full bg-white/10 backdrop-blur-md border border-white/15 px-2.5 py-1 text-[11px] text-white">
          <button
            type="button"
            onClick={() => {
              if (props.simRunId === 0 && scrubTime === null) {
                handleReplay();
                return;
              }
              setScrubTime(null);
              setIsPaused((p) => !p);
            }}
            aria-label={isPaused ? "Resume playback" : "Pause playback"}
            className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-white/15 hover:bg-white/25 transition-colors"
          >
            {isPaused || (props.simRunId === 0 && scrubTime === null) ? (
              <Play className="h-2.5 w-2.5 fill-current" />
            ) : (
              <Pause className="h-2.5 w-2.5 fill-current" />
            )}
          </button>

          <input
            type="range"
            aria-label="Simulation timeline scrubber"
            min={0}
            max={100}
            step={1}
            value={Math.round(timelineProgress * 100)}
            onChange={(e) => {
              const frac = parseFloat(e.target.value) / 100;
              setTimelineProgress(frac);
              setScrubTime(frac * SIM_TOTAL_DURATION);
              setIsPaused(true);
            }}
            onMouseUp={() => setScrubTime(null)}
            onTouchEnd={() => setScrubTime(null)}
            className="h-1 w-16 sm:w-24 cursor-pointer accent-[#38BDF8]"
          />

          <div className="flex items-center gap-0.5 rounded-full bg-black/25 p-0.5 text-[10px] font-medium tabular-nums">
            {[0.5, 1, 2].map((spd) => (
              <button
                key={spd}
                type="button"
                onClick={() => setPlaybackSpeed(spd)}
                className={`rounded-full px-1.5 py-0.5 transition-colors ${
                  playbackSpeed === spd
                    ? "bg-[#0071E3] text-white"
                    : "text-white/70 hover:text-white"
                }`}
              >
                {spd}×
              </button>
            ))}
          </div>

          {props.simRunId > 0 && (
            <button
              type="button"
              onClick={handleReplay}
              title="Replay impact"
              className="inline-flex items-center gap-1 rounded-full bg-white/15 hover:bg-white/25 px-2 py-0.5 text-[10px] font-medium text-white transition-colors"
            >
              <RotateCcw className="h-2.5 w-2.5" />
              <span className="hidden sm:inline">Replay</span>
            </button>
          )}
        </div>

        {/* Compact Camera Angle Presets (Bottom-Right) */}
        <div className="pointer-events-auto flex items-center gap-1 rounded-full bg-white/10 backdrop-blur-md border border-white/15 p-1 text-[10px] font-medium">
          <Camera className="ml-1.5 mr-0.5 h-3 w-3 text-[#7DD3FC] shrink-0 hidden sm:block" />
          {CAMERA_PRESETS.map((preset) => {
            const active = cameraPreset === preset.id;
            const shortName =
              preset.id === "free"
                ? "Free Orbit"
                : preset.id === "top"
                  ? "Top-Down"
                  : preset.id === "edge"
                    ? "Edge-On"
                    : "Close-Up";
            return (
              <button
                key={preset.id}
                type="button"
                title={preset.label}
                onClick={() => handleCameraPreset(preset.id)}
                className={`whitespace-nowrap rounded-full px-2 py-0.5 transition-colors ${
                  active
                    ? "bg-white text-[#1D1D1F] shadow-sm"
                    : "text-white/75 hover:text-white"
                }`}
              >
                <span className="hidden md:inline">{preset.label}</span>
                <span className="md:hidden">{shortName}</span>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
