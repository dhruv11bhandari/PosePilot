import { Canvas } from "@react-three/fiber";
import { OrbitControls, Grid } from "@react-three/drei";
import { useMemo } from "react";
import * as THREE from "three";
import type { MotionFrame } from "../services/types";
import { JOINT_PARENT } from "../services/types";

interface Props {
  frame: MotionFrame | null;
  wireframe: boolean;
  showRaw: boolean;
}

function Skeleton({ frame, wireframe, showRaw }: Props) {
  const jointNames = useMemo(() => Object.keys(JOINT_PARENT), []);
  if (!frame) return null;
  const positions = showRaw ? frame.positions_raw : frame.positions_processed;

  const bones = jointNames
    .map((name, i) => {
      const parent = JOINT_PARENT[name];
      if (!parent) return null;
      const pi = jointNames.indexOf(parent);
      const a = positions[i];
      const b = positions[pi];
      if (!a || !b) return null;
      return { name, a, b, conf: Math.min(frame.confidences[i], frame.confidences[pi]) };
    })
    .filter((b): b is NonNullable<typeof b> => b !== null);

  return (
    <group>
      {bones.map(({ name, a, b, conf }) => {
        const start = new THREE.Vector3(...a);
        const end = new THREE.Vector3(...b);
        const mid = start.clone().add(end).multiplyScalar(0.5);
        const length = start.distanceTo(end);
        const dir = end.clone().sub(start).normalize();
        const quaternion = new THREE.Quaternion().setFromUnitVectors(
          new THREE.Vector3(0, 1, 0), dir.lengthSq() > 0 ? dir : new THREE.Vector3(0, 1, 0)
        );
        const inContact = frame.foot_contact[name];
        return (
          <mesh key={name} position={mid} quaternion={quaternion}>
            <cylinderGeometry args={[0.012, 0.012, length, 8]} />
            <meshStandardMaterial
              color={inContact ? "#ffffff" : new THREE.Color().setScalar(0.3 + 0.65 * conf)}
              wireframe={wireframe}
              emissive={inContact ? "#ffffff" : "#000000"}
              emissiveIntensity={inContact ? 0.3 : 0}
            />
          </mesh>
        );
      })}
      {jointNames.map((name, i) => {
        const p = positions[i];
        if (!p) return null;
        const conf = frame.confidences[i];
        return (
          <mesh key={name} position={new THREE.Vector3(...p)}>
            <sphereGeometry args={[0.022, 12, 12]} />
            <meshStandardMaterial color={new THREE.Color().setScalar(0.4 + 0.6 * conf)} wireframe={wireframe} />
          </mesh>
        );
      })}
    </group>
  );
}

export function Viewport3D(props: Props) {
  return (
    <Canvas camera={{ position: [1.2, 0.42, 1.55], fov: 45 }} style={{ background: "#0a0a0a" }}>
      <ambientLight intensity={0.65} />
      <directionalLight position={[2, 3, 2]} intensity={0.9} />
      <directionalLight position={[-2, 1, -2]} intensity={0.25} />
      <Grid
        args={[6, 6]}
        cellColor="#1a1a1a"
        sectionColor="#262626"
        position={[0, -0.02, 0]}
        fadeDistance={6}
        infiniteGrid
      />
      <Skeleton {...props} />
      <OrbitControls makeDefault target={[0, -0.1, 0]} />
    </Canvas>
  );
}
