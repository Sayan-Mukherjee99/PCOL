import { Component, type ReactNode, useMemo, useRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { ContactShadows, Float, OrbitControls } from "@react-three/drei";
import * as THREE from "three";

interface ErrorBoundaryProps {
  children: ReactNode;
  fallback: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
}

class CanvasErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { hasError: false };

  static getDerivedStateFromError(): ErrorBoundaryState {
    return { hasError: true };
  }

  render() {
    if (this.state.hasError) {
      return this.props.fallback;
    }
    return this.props.children;
  }
}

function createPlanetaryTexture(): THREE.CanvasTexture {
  const width = 1024;
  const height = 512;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");

  if (ctx) {
    // Soft deep-blue to slate terrestrial base
    const baseGrad = ctx.createLinearGradient(0, 0, 0, height);
    baseGrad.addColorStop(0, "#E2E8F0");
    baseGrad.addColorStop(0.14, "#1E4E8C");
    baseGrad.addColorStop(0.5, "#153E75");
    baseGrad.addColorStop(0.86, "#1E4E8C");
    baseGrad.addColorStop(1, "#E2E8F0");
    ctx.fillStyle = baseGrad;
    ctx.fillRect(0, 0, width, height);

    // Subtle silicate / basaltic continental bands
    const continents = [
      { x: 260, y: 210, rx: 130, ry: 68, color: "rgba(182, 162, 134, 0.72)" },
      { x: 340, y: 280, rx: 95, ry: 55, color: "rgba(155, 139, 118, 0.65)" },
      { x: 640, y: 195, rx: 165, ry: 75, color: "rgba(196, 178, 150, 0.72)" },
      { x: 750, y: 310, rx: 110, ry: 58, color: "rgba(148, 134, 116, 0.64)" },
      { x: 110, y: 270, rx: 90, ry: 46, color: "rgba(175, 158, 135, 0.60)" },
      { x: 920, y: 250, rx: 105, ry: 52, color: "rgba(175, 158, 135, 0.62)" },
    ];
    for (const c of continents) {
      const grad = ctx.createRadialGradient(c.x, c.y, 10, c.x, c.y, c.rx);
      grad.addColorStop(0, c.color);
      grad.addColorStop(1, "rgba(182, 162, 134, 0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.ellipse(c.x, c.y, c.rx, c.ry, 0.25, 0, Math.PI * 2);
      ctx.fill();
    }

    // Soft atmospheric cloud streaks
    ctx.fillStyle = "rgba(255, 255, 255, 0.24)";
    for (let i = 0; i < 36; i++) {
      const y = 70 + ((i * 37) % (height - 140));
      const x = (i * 173) % width;
      const w = 120 + ((i * 53) % 180);
      const h = 8 + (i % 9);
      ctx.beginPath();
      ctx.ellipse(x, y, w, h, 0.04, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = THREE.RepeatWrapping;
  texture.needsUpdate = true;
  return texture;
}

function PlanetarySystem() {
  const planetRef = useRef<THREE.Mesh>(null);
  const orbitGroupRef = useRef<THREE.Group>(null);
  const moonletRef = useRef<THREE.Mesh>(null);

  const planetTexture = useMemo(() => createPlanetaryTexture(), []);

  useFrame((state, delta) => {
    const t = state.clock.getElapsedTime();
    if (planetRef.current) {
      planetRef.current.rotation.y += delta * 0.14;
    }
    if (moonletRef.current) {
      const radius = 1.85;
      moonletRef.current.position.x = Math.cos(t * 0.55) * radius;
      moonletRef.current.position.z = Math.sin(t * 0.55) * radius;
      moonletRef.current.rotation.y += delta * 0.4;
    }
    if (orbitGroupRef.current) {
      orbitGroupRef.current.rotation.y = Math.sin(t * 0.12) * 0.08;
    }
  });

  return (
    <Float speed={1.5} rotationIntensity={0.08} floatIntensity={0.22}>
      <group rotation={[0.18, -0.3, 0.12]}>
        {/* Primary Target Planet */}
        <mesh ref={planetRef} castShadow receiveShadow>
          <sphereGeometry args={[1.08, 64, 64]} />
          <meshPhysicalMaterial
            map={planetTexture}
            roughness={0.48}
            metalness={0.06}
            clearcoat={0.28}
            clearcoatRoughness={0.42}
          />
        </mesh>

        {/* Subtle Fresnel-style Atmospheric Rim */}
        <mesh scale={1.035}>
          <sphereGeometry args={[1.08, 48, 48]} />
          <meshBasicMaterial
            color="#66B2FF"
            transparent
            opacity={0.14}
            side={THREE.BackSide}
          />
        </mesh>

        {/* Delicate Orbital Trajectory & Companion Impactor */}
        <group ref={orbitGroupRef} rotation={[0.24, 0, -0.18]}>
          <mesh rotation={[Math.PI / 2, 0, 0]}>
            <torusGeometry args={[1.85, 0.0055, 16, 128]} />
            <meshBasicMaterial color="#86868B" transparent opacity={0.45} />
          </mesh>

          <mesh ref={moonletRef} position={[1.85, 0, 0]} castShadow>
            <sphereGeometry args={[0.19, 32, 32]} />
            <meshStandardMaterial
              color="#A1887F"
              roughness={0.62}
              metalness={0.12}
            />
          </mesh>
        </group>
      </group>
    </Float>
  );
}

function OrbFallback() {
  return (
    <div className="flex h-full w-full items-center justify-center">
      <div className="relative flex h-64 w-64 items-center justify-center rounded-full bg-gradient-to-br from-[#2B6CB0] via-[#1A365D] to-[#0F172A] shadow-[0_32px_64px_rgba(0,0,0,0.14)]">
        <div className="h-72 w-72 rounded-full border border-[#D2D2D7]/70 rotate-12" />
      </div>
    </div>
  );
}

export function HeroOrbShowcase() {
  return (
    <div className="relative mx-auto w-full max-w-[780px] h-[360px] sm:h-[430px] select-none">
      <CanvasErrorBoundary fallback={<OrbFallback />}>
        <Canvas
          shadows
          dpr={[1, 2]}
          camera={{ position: [0, 0.35, 4.35], fov: 38 }}
          gl={{ antialias: true, alpha: true }}
        >
          <ambientLight intensity={0.8} />
          <directionalLight
            position={[5, 6, 5]}
            intensity={2.15}
            color="#FFFDF9"
            castShadow
          />
          <directionalLight
            position={[-6, 1.5, -4]}
            intensity={0.95}
            color="#CFE4FF"
          />
          <pointLight position={[0, -4, 3]} intensity={0.4} color="#F5F5F7" />

          <PlanetarySystem />

          <ContactShadows
            position={[0, -1.6, 0]}
            opacity={0.2}
            scale={6.2}
            blur={2.5}
            far={3.4}
            color="#1D1D1F"
          />

          <OrbitControls
            enableZoom={false}
            enablePan={false}
            enableDamping
            dampingFactor={0.05}
            minPolarAngle={Math.PI * 0.28}
            maxPolarAngle={Math.PI * 0.68}
          />
        </Canvas>
      </CanvasErrorBoundary>

      <div className="pointer-events-none mt-1 flex items-center justify-center gap-2 text-[12px] text-[#6E6E73]">
        <span>Drag to inspect 3D orbital geometry</span>
      </div>
    </div>
  );
}
