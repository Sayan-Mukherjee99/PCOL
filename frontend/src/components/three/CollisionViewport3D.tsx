import { Component, type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Line, OrbitControls, Stars } from "@react-three/drei";
import { Layers, RotateCcw } from "lucide-react";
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

function createRockyMoltenTexture(
  baseHex: string,
  crustHex: string,
  veinColor: string
): { map: THREE.CanvasTexture; emissiveMap: THREE.CanvasTexture } {
  const width = 512;
  const height = 256;

  const albedoCanvas = document.createElement("canvas");
  albedoCanvas.width = width;
  albedoCanvas.height = height;
  const aCtx = albedoCanvas.getContext("2d");

  const emissiveCanvas = document.createElement("canvas");
  emissiveCanvas.width = width;
  emissiveCanvas.height = height;
  const eCtx = emissiveCanvas.getContext("2d");

  if (aCtx && eCtx) {
    aCtx.fillStyle = baseHex;
    aCtx.fillRect(0, 0, width, height);

    eCtx.fillStyle = "#000000";
    eCtx.fillRect(0, 0, width, height);

    // Crater / basaltic patches
    for (let i = 0; i < 65; i++) {
      const x = (i * 97 + 31) % width;
      const y = (i * 59 + 23) % height;
      const r = 8 + ((i * 19) % 34);
      const grad = aCtx.createRadialGradient(x, y, 2, x, y, r);
      grad.addColorStop(0, crustHex);
      grad.addColorStop(1, "rgba(0,0,0,0)");
      aCtx.fillStyle = grad;
      aCtx.beginPath();
      aCtx.arc(x, y, r, 0, Math.PI * 2);
      aCtx.fill();
    }

    // Glowing tectonic magma veins
    eCtx.strokeStyle = veinColor;
    eCtx.lineWidth = 2.2;
    aCtx.strokeStyle = veinColor;
    aCtx.lineWidth = 1.4;
    for (let i = 0; i < 18; i++) {
      const startX = (i * 137) % width;
      const startY = 30 + ((i * 43) % (height - 60));
      eCtx.beginPath();
      aCtx.beginPath();
      eCtx.moveTo(startX, startY);
      aCtx.moveTo(startX, startY);
      let cx = startX;
      let cy = startY;
      for (let seg = 0; seg < 4; seg++) {
        cx += 18 + ((i + seg) % 24);
        cy += ((seg % 2 === 0 ? 1 : -1) * (10 + ((i * 7) % 18)));
        eCtx.lineTo(cx, cy);
        aCtx.lineTo(cx, cy);
      }
      eCtx.stroke();
      aCtx.stroke();
    }
  }

  const map = new THREE.CanvasTexture(albedoCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = THREE.RepeatWrapping;

  const emissiveMap = new THREE.CanvasTexture(emissiveCanvas);
  emissiveMap.colorSpace = THREE.SRGBColorSpace;
  emissiveMap.wrapS = THREE.RepeatWrapping;

  return { map, emissiveMap };
}

const DEBRIS_COUNT = 220;

interface SceneProps extends CollisionViewport3DProps {
  replayNonce: number;
  cutaway: boolean;
}

function CollisionScene({
  params,
  prediction,
  simRunId,
  replayNonce,
  cutaway,
  onPhaseChange,
}: SceneProps) {
  const { camera, size } = useThree();
  const hasFramedRef = useRef(false);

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

  const targetRef = useRef<THREE.Group>(null);
  const projectileRef = useRef<THREE.Group>(null);
  const targetSpinRef = useRef<THREE.Group>(null);
  const projectileSpinRef = useRef<THREE.Group>(null);
  const targetCoreRef = useRef<THREE.Mesh>(null);
  const projectileCoreRef = useRef<THREE.Mesh>(null);
  const shockwaveRef = useRef<THREE.Mesh>(null);
  const accretionRingRef = useRef<THREE.Mesh>(null);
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
    () => createRockyMoltenTexture("#3B4254", "#6B5B53", "#FF6B2B"),
    []
  );
  const projectileTextures = useMemo(
    () => createRockyMoltenTexture("#6E5A4F", "#9E8272", "#FF9F0A"),
    []
  );

  // Cube-root physical radius scaling (clamped so dwarf planets remain legible)
  const rTarget = useMemo(
    () => THREE.MathUtils.clamp(0.56 * Math.cbrt(params.target_mass), 0.22, 1.2),
    [params.target_mass]
  );
  const rProjectile = useMemo(
    () => THREE.MathUtils.clamp(0.56 * Math.cbrt(params.projectile_mass), 0.12, 0.94),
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

  // Vertical offset proportional to sin(theta) = b
  const contactY = useMemo(
    () => Math.sin(impactAngleRad) * (rTarget + rProjectile) * 0.9,
    [impactAngleRad, rTarget, rProjectile]
  );

  const contactPos = useMemo(
    () => new THREE.Vector3(-(rTarget * 0.42), contactY, 0),
    [rTarget, contactY]
  );

  // Tilt the incoming trajectory plane around the X-axis by orbital_inclination_deg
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
      contactY + midDy * Math.cos(inclinationRad) - midDz * Math.sin(inclinationRad),
      midDy * Math.sin(inclinationRad) + midDz * Math.cos(inclinationRad)
    );
    return new THREE.QuadraticBezierCurve3(startPos, mid, contactPos);
  }, [startPos, contactPos, contactY, inclinationRad]);

  const trajectoryPoints = useMemo(
    () =>
      approachCurve
        .getPoints(48)
        .map((p) => [p.x, p.y, p.z] as [number, number, number]),
    [approachCurve]
  );

  // Precomputed deterministic velocities/phases for debris particles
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

  // Playback timer refs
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
    } else {
      animStateRef.current = {
        active: false,
        elapsed: 0,
        contactTriggered: false,
      };
    }
  }, [simRunId, replayNonce]);

  const regime = prediction?.regime ?? "Partial Accretion";

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    const state = animStateRef.current;
    const target = targetRef.current;
    const projectile = projectileRef.current;
    const shockwave = shockwaveRef.current;
    const ring = accretionRingRef.current;
    const debris = debrisRef.current;

    if (!target || !projectile) return;

    // Speed-scaled approach duration (faster velocity = brisker impact)
    const approachDuration = THREE.MathUtils.clamp(
      1.35 - (params.impact_velocity_kms - 5) * 0.011,
      0.65,
      1.35
    );

    const isPostImpact = state.active && state.elapsed >= approachDuration;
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

    // Spin planet meshes around their tilted polar axis proportional to target_spin_crit
    const targetSpinSpeed = 0.15 + (params.target_spin_crit ?? 0) * 2.5;
    if (targetSpinRef.current) {
      if (cutaway) {
        targetSpinRef.current.rotation.y = 0;
      } else {
        targetSpinRef.current.rotation.y += dt * targetSpinSpeed;
      }
    }
    if (projectileSpinRef.current) {
      if (cutaway) {
        projectileSpinRef.current.rotation.y = 0;
      } else {
        projectileSpinRef.current.rotation.y += dt * 0.28;
      }
    }

    // Reset state when idle (not actively simulating)
    if (!state.active) {
      target.position.set(0, 0, 0);
      target.scale.setScalar(rTarget);
      target.visible = true;

      projectile.position.copy(startPos);
      projectile.scale.setScalar(rProjectile);
      projectile.visible = true;

      if (targetMatRef.current) {
        targetMatRef.current.emissiveIntensity = 0.28;
      }
      if (projectileMatRef.current) {
        projectileMatRef.current.emissiveIntensity = 0.24;
      }
      if (shockwave) shockwave.visible = false;
      if (ring) ring.visible = false;
      if (debris) debris.visible = false;
      return;
    }

    state.elapsed += dt;

    if (state.elapsed < approachDuration) {
      const u = state.elapsed / approachDuration;
      // Accelerating curve (ease-in)
      const curvedU = u * u * 0.85 + u * 0.15;
      const pos = approachCurve.getPoint(curvedU);
      projectile.position.copy(pos);
      projectile.scale.setScalar(rProjectile);
      projectile.visible = true;

      target.position.set(0, 0, 0);
      target.scale.setScalar(rTarget);
      target.visible = true;

      if (shockwave) shockwave.visible = false;
      if (ring) ring.visible = false;
      if (debris) debris.visible = false;
      return;
    }

    // Contact reached!
    if (!state.contactTriggered) {
      state.contactTriggered = true;
      onPhaseChange("post_impact");
    }

    const postT = state.elapsed - approachDuration;

    // Expanding shockwave flash for first 0.75s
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
      // Smoothly coalesce into larger glowing molten body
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

      // Molten emissive peak cooling down smoothly
      if (targetMatRef.current) {
        const heat = Math.max(0.45, 2.4 * Math.exp(-postT * 0.65));
        targetMatRef.current.emissiveIntensity = heat;
      }

      // Partial Accretion or significant circumplanetary debris disk renders instanced orbiting debris
      const hasDisk =
        regime === "Partial Accretion" ||
        (prediction?.debris_disk_mass_ratio ?? 0) > 0.002;
      if (ring) {
        if (hasDisk) {
          ring.visible = true;
          ring.position.copy(target.position);
          ring.rotation.z += dt * 0.4;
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
            dummyObj.scale.setScalar(seed.size * 0.8);
            dummyObj.updateMatrix();
            debris.setMatrixAt(i, dummyObj.matrix);
          }
          debris.instanceMatrix.needsUpdate = true;
        } else {
          debris.visible = false;
        }
      }
    } else if (regime === "Hit-and-Run") {
      // Both bodies continue onward along deflected trajectories with glowing debris trail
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
          0.35,
          1.6 * Math.exp(-postT * 0.8)
        );
      }
      if (projectileMatRef.current) {
        projectileMatRef.current.emissiveIntensity = Math.max(
          0.35,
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
            contactPos.y + wakeT * deflectY * 0.45 + seed.dir.y * 0.16 * Math.min(2, postT),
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
      // Catastrophic Disruption: shatter into expanding 3D particle debris cloud
      const shatterFade = Math.max(0, 1 - postT / 0.22);
      target.visible = true;
      target.scale.setScalar(Math.max(rTarget * 0.24, rTarget * shatterFade + rTarget * 0.24));
      projectile.visible = postT < 0.18;
      if (projectile.visible) {
        projectile.scale.setScalar(rProjectile * shatterFade);
      }

      if (targetMatRef.current) {
        targetMatRef.current.emissiveIntensity = Math.max(
          0.9,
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
        radius={45}
        depth={25}
        count={1200}
        factor={2.2}
        saturation={0.1}
        fade
        speed={0.4}
      />

      <ambientLight intensity={0.45} />
      <directionalLight position={[6, 7, 5]} intensity={2.2} color="#FFF8F0" />
      <directionalLight position={[-6, -3, -4]} intensity={0.85} color="#4A90E2" />
      <pointLight position={[0, 0, 2]} intensity={0.6} color="#FF7A2F" />

      {/* Glowing approach trajectory arc */}
      <Line
        points={trajectoryPoints}
        color="#38BDF8"
        lineWidth={1.6}
        transparent
        opacity={0.75}
      />

      {/* Target Planet */}
      <group ref={targetRef} position={[0, 0, 0]}>
        <group rotation={[0, 0, targetObliquityRad]}>
          {/* Glowing Polar Spin-Axis Rod */}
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
                {/* Silicate Mantle (3/4 cutaway shell opening front-left quadrant) */}
                <mesh>
                  <sphereGeometry args={[1, 48, 48, Math.PI / 2, Math.PI * 1.5]} />
                  <meshStandardMaterial
                    ref={targetMatRef}
                    map={targetTextures.map}
                    emissiveMap={targetTextures.emissiveMap}
                    emissive="#FF6B2B"
                    emissiveIntensity={0.28}
                    roughness={0.72}
                    metalness={0.14}
                    side={THREE.DoubleSide}
                  />
                </mesh>
                {/* Mantle Cross-Section Slice Caps */}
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
                {/* Metallic Iron Core */}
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
              <mesh>
                <sphereGeometry args={[1, 48, 48]} />
                <meshStandardMaterial
                  ref={targetMatRef}
                  map={targetTextures.map}
                  emissiveMap={targetTextures.emissiveMap}
                  emissive="#FF6B2B"
                  emissiveIntensity={0.28}
                  roughness={0.72}
                  metalness={0.14}
                />
              </mesh>
            )}
          </group>
        </group>
      </group>

      {/* Projectile Planet */}
      <group ref={projectileRef} position={startPos}>
        <group rotation={[0, 0, projectileObliquityRad]}>
          {/* Glowing Polar Spin-Axis Rod */}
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
                  <sphereGeometry args={[1, 40, 40, Math.PI / 2, Math.PI * 1.5]} />
                  <meshStandardMaterial
                    ref={projectileMatRef}
                    map={projectileTextures.map}
                    emissiveMap={projectileTextures.emissiveMap}
                    emissive="#FF9F0A"
                    emissiveIntensity={0.24}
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
              <mesh>
                <sphereGeometry args={[1, 40, 40]} />
                <meshStandardMaterial
                  ref={projectileMatRef}
                  map={projectileTextures.map}
                  emissiveMap={projectileTextures.emissiveMap}
                  emissive="#FF9F0A"
                  emissiveIntensity={0.24}
                  roughness={0.68}
                  metalness={0.18}
                />
              </mesh>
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
      <mesh ref={accretionRingRef} visible={false} rotation={[Math.PI / 2.3, 0.2, 0]}>
        <torusGeometry args={[1, 0.045, 16, 96]} />
        <meshBasicMaterial color="#FF9F0A" transparent opacity={0.42} />
      </mesh>

      {/* 3D Particle Debris Cloud */}
      <instancedMesh ref={debrisRef} args={[undefined, undefined, DEBRIS_COUNT]} visible={false}>
        <dodecahedronGeometry args={[1, 0]} />
        <meshStandardMaterial
          color="#FF9F43"
          emissive="#FF5E1A"
          emissiveIntensity={1.4}
          roughness={0.6}
        />
      </instancedMesh>

      <OrbitControls
        target={[-2.15, 0.35, 0]}
        enableDamping
        dampingFactor={0.06}
        minDistance={3.2}
        maxDistance={18}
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
  const regime = props.prediction?.regime ?? "Analyzing";
  const dotClass = REGIME_DOT_COLOR[regime] ?? "bg-[#0071E3]";

  useEffect(() => {
    if (props.simRunId === 0) {
      setReplayNonce(0);
    }
  }, [props.simRunId]);

  return (
    <div className="relative h-[300px] sm:h-[400px] lg:h-full min-h-[300px] sm:min-h-[400px] lg:min-h-0 w-full bg-[#0B0D14] select-none">
      <ViewportErrorBoundary>
        <Canvas
          dpr={[1, 2]}
          camera={{ position: [-2.15, 2.15, 9.6], fov: 46 }}
          gl={{ antialias: true }}
        >
          <CollisionScene {...props} replayNonce={replayNonce} cutaway={cutaway} />
        </Canvas>
      </ViewportErrorBoundary>

      {/* Top overlay: Regime status pill (left) + Cutaway View toggle (right) */}
      <div className="pointer-events-none absolute top-3 inset-x-3 sm:top-4 sm:inset-x-4 flex flex-wrap items-start justify-between gap-2">
        <div className="flex items-center gap-2 rounded-full bg-[#1D1D1F]/75 backdrop-blur-md border border-white/10 px-3.5 py-1.5 text-[12px] font-medium text-white">
          <span className={`h-2 w-2 rounded-full ${dotClass}`} />
          <span>{regime}</span>
          <span className="text-white/45">·</span>
          <span className="text-white/75 capitalize">
            {props.simPhase === "post_impact"
              ? "Post-Impact"
              : props.simPhase === "approaching"
                ? "Impact Approach"
                : "Orbital Ready"}
          </span>
        </div>

        <div className="pointer-events-auto flex flex-col items-end gap-1.5">
          <button
            type="button"
            aria-pressed={cutaway}
            onClick={() => setCutaway((prev) => !prev)}
            className={`inline-flex items-center gap-1.5 rounded-full backdrop-blur-md border px-3.5 py-1.5 text-[12px] font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#5AC8FA]/60 ${
              cutaway
                ? "bg-[#0071E3]/85 border-[#5AC8FA]/50 text-white shadow-sm"
                : "bg-[#1D1D1F]/75 hover:bg-[#1D1D1F]/90 border-white/15 text-white/90"
            }`}
          >
            <Layers className="h-3.5 w-3.5" />
            <span>Cutaway View</span>
          </button>

          {cutaway && (
            <div className="pointer-events-none flex items-center gap-2.5 rounded-full bg-[#1D1D1F]/70 backdrop-blur-md border border-white/10 px-3 py-1 text-[10px] font-medium text-white/80">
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

      {/* Bottom-left subtle camera hint */}
      <div className="pointer-events-none absolute bottom-4 left-4 text-[11px] text-white/50">
        Drag to orbit · Scroll to zoom
      </div>

      {/* Bottom-right Replay button */}
      {props.simRunId > 0 && (
        <button
          type="button"
          onClick={() => setReplayNonce((n) => n + 1)}
          className="absolute bottom-4 right-4 inline-flex items-center gap-1.5 rounded-full bg-white/15 hover:bg-white/25 backdrop-blur-md border border-white/15 px-3 py-1.5 text-[12px] font-medium text-white transition-colors"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          <span>Replay</span>
        </button>
      )}
    </div>
  );
}
