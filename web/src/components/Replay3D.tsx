import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { artifactUrl } from "../api";
import { Clock } from "../playback";

// The filmed rollout in 3D (rewardsmith/sim/replay.py), on the clock the reward x-ray
// follows. Drag to orbit, scroll to zoom; the camera keeps the robot in view.

type Geom = {
  body: number;
  type: "sphere" | "capsule" | "ellipsoid" | "cylinder" | "box" | "mesh";
  size: number[];
  pos: number[];
  quat: number[];
  rgba: number[];
  mesh?: string;
};

export type Replay = {
  body: string;
  dt: number;
  bodies: string[];
  frames: number[][];
  geoms: Geom[];
};

type Meshes = Record<string, { v: number[]; f: number[] }>;

const GROUND = 0x15140f;
const RULE = 0x34312a;

export async function loadReplay(path: string): Promise<{ replay: Replay; meshes: Meshes }> {
  const replay: Replay = await fetch(artifactUrl(path)).then((r) => {
    if (!r.ok) throw new Error(`replay: ${r.status}`);
    return r.json();
  });
  const meshes: Meshes = replay.geoms.some((g) => g.type === "mesh")
    ? await fetch(`/meshes/${encodeURIComponent(replay.body)}.json`).then((r) => (r.ok ? r.json() : {}))
    : {};
  return { replay, meshes };
}

// MuJoCo quaternions are w, x, y, z.
const quat = (q: number[], at = 0) => new THREE.Quaternion(q[at + 1], q[at + 2], q[at + 3], q[at]);

function shape(g: Geom, meshes: Meshes): THREE.BufferGeometry | null {
  const [a, b, c] = g.size;
  // Capsules and cylinders run along MuJoCo's local z; three.js builds them along y.
  const upright = (geo: THREE.BufferGeometry) => geo.rotateX(Math.PI / 2);
  switch (g.type) {
    case "box":
      return new THREE.BoxGeometry(2 * a, 2 * b, 2 * c);
    case "sphere":
      return new THREE.SphereGeometry(a, 24, 16);
    case "ellipsoid":
      return new THREE.SphereGeometry(1, 24, 16).scale(a, b, c);
    case "capsule":
      return upright(new THREE.CapsuleGeometry(a, 2 * b, 6, 16));
    case "cylinder":
      return upright(new THREE.CylinderGeometry(a, a, 2 * b, 32));
    case "mesh": {
      const m = g.mesh ? meshes[g.mesh] : undefined;
      if (!m) return null;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.Float32BufferAttribute(m.v, 3));
      geo.setIndex(m.f);
      geo.computeVertexNormals();
      return geo;
    }
  }
}

export default function Replay3D({
  replay,
  meshes,
  clock,
}: {
  replay: Replay;
  meshes: Meshes;
  clock: Clock;
}) {
  const host = useRef<HTMLDivElement>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch {
      setFailed(true);
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    el.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(GROUND);
    scene.add(new THREE.HemisphereLight(0xfffaf0, GROUND, 1.6));
    const sun = new THREE.DirectionalLight(0xfffaf0, 2.2);
    sun.position.set(3, -4, 6);
    scene.add(sun);
    const grid = new THREE.GridHelper(40, 80, RULE, RULE);
    grid.rotateX(Math.PI / 2); // MuJoCo's floor is the x-y plane, z up
    scene.add(grid);

    const groups = replay.bodies.map(() => new THREE.Group());
    groups.forEach((g) => scene.add(g));
    for (const g of replay.geoms) {
      const geo = shape(g, meshes);
      if (!geo) continue;
      const [r, gr, b, alpha] = g.rgba;
      const mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(r, gr, b),
        transparent: alpha < 1,
        opacity: alpha,
        roughness: 0.75,
        metalness: 0.05,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(g.pos[0], g.pos[1], g.pos[2]);
      mesh.quaternion.copy(quat(g.quat));
      groups[g.body]?.add(mesh);
    }

    const camera = new THREE.PerspectiveCamera(40, 16 / 9, 0.05, 200);
    camera.up.set(0, 0, 1);
    const trunk = Math.max(1, replay.bodies.findIndex((n) => n === "trunk" || n === "pelvis" || n === "torso"));
    // Start on the robot where the replay opens (the video's moment), not where it started.
    const first = replay.frames[Math.min(replay.frames.length - 1, Math.floor(clock.currentTime / replay.dt))];
    const focus = new THREE.Vector3(first[trunk * 7], first[trunk * 7 + 1], 0.25);
    camera.position.set(focus.x - 1.2, focus.y - 1.7, 0.9);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.copy(focus);
    controls.enableDamping = true;
    controls.update();

    const resize = () => {
      const w = el.clientWidth;
      const h = el.clientHeight;
      if (!w || !h) return;
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(el);
    resize();

    const p0 = new THREE.Vector3();
    const p1 = new THREE.Vector3();
    const q1 = new THREE.Quaternion();
    const last = replay.frames.length - 1;
    let frame = 0;
    const draw = () => {
      const at = Math.min(last, clock.currentTime / replay.dt);
      const i = Math.floor(at);
      const k = Math.min(last, i + 1);
      const mix = at - i;
      const a = replay.frames[i];
      const b = replay.frames[k];
      groups.forEach((g, n) => {
        const o = n * 7;
        p0.set(a[o], a[o + 1], a[o + 2]);
        p1.set(b[o], b[o + 1], b[o + 2]);
        g.position.copy(p0.lerp(p1, mix));
        g.quaternion.copy(quat(a, o + 3)).slerp(q1.copy(quat(b, o + 3)), mix);
      });
      // Follow the robot: move the camera and its target by how far the trunk moved.
      const t = groups[trunk].position;
      const shift = new THREE.Vector3(t.x - controls.target.x, t.y - controls.target.y, 0).multiplyScalar(0.08);
      controls.target.add(shift);
      camera.position.add(shift);
      controls.update();
      renderer.render(scene, camera);
      frame = requestAnimationFrame(draw);
    };
    draw();

    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      controls.dispose();
      scene.traverse((o) => {
        if (o instanceof THREE.Mesh) {
          o.geometry.dispose();
          (o.material as THREE.Material).dispose();
        }
      });
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, [replay, meshes, clock]);

  if (failed) {
    return (
      <div className="well-empty">
        <strong>3D needs WebGL</strong>
        <span>This browser couldn't start it. The video still shows the run.</span>
      </div>
    );
  }
  return <div className="replay3d" ref={host} aria-label="3D replay: drag to orbit, scroll to zoom" />;
}
