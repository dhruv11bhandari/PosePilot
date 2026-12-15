import { useEffect, useRef, useState } from "react";

interface ClipFrame {
  t: number;
  p: number[][];
  fc: [boolean, boolean];
}

interface ClipData {
  fps: number;
  joints: string[];
  bones: [number, number][];
  frames: ClipFrame[];
}

interface Props {
  onLaunchDemo: () => void;
}

const TRAIL_JOINTS = [7, 10, 14, 18]; // LeftWrist, RightWrist, LeftToe, RightToe

export function StageMotionCanvas({ onLaunchDemo }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [clip, setClip] = useState<ClipData | null>(null);
  const [playing, setPlaying] = useState(true);
  const [showTrails, setShowTrails] = useState(true);
  const [slowMo, setSlowMo] = useState(false);
  const [yawOffset, setYawOffset] = useState(0);
  const pointerYawRef = useRef(0);

  useEffect(() => {
    let active = true;
    fetch("/data/demo-motion-clip.json")
      .then((r) => (r.ok ? r.json() : null))
      .then((data: ClipData | null) => {
        if (active && data?.frames?.length) setClip(data);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !clip) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const stars = Array.from({ length: 58 }, (_, i) => ({
      x: ((i * 97) % 100) / 100,
      y: ((i * 53) % 62) / 100,
      r: 0.7 + (i % 3) * 0.55,
      phase: i * 0.8,
    }));

    let raf = 0;
    let lastTs = performance.now();
    let simTime = 0;
    const moonBuf = document.createElement("canvas");
    const moonCtx = moonBuf.getContext("2d");

    const project = (pt: number[], w: number, h: number, yawDeg: number) => {
      const yaw = (yawDeg * Math.PI) / 180;
      const pitch = (10 * Math.PI) / 180;
      const cy = Math.cos(yaw);
      const sy = Math.sin(yaw);
      const cp = Math.cos(pitch);
      const sp = Math.sin(pitch);

      const [x, y, z] = pt;
      const xr = x * cy + z * sy;
      const zr = -x * sy + z * cy;
      const yr = y * cp - zr * sp;
      const z2 = y * sp + zr * cp;
      const persp = 2.6 / Math.max(0.9, 2.6 - z2 * 0.45);
      const scale = Math.min(w, h) * 0.44;
      return [w * 0.52 + xr * scale * persp, h * 0.53 - yr * scale * persp] as const;
    };

    const draw = (now: number) => {
      const dt = Math.min(0.05, (now - lastTs) / 1000);
      lastTs = now;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      const targetW = Math.max(320, Math.round(rect.width * dpr));
      const targetH = Math.max(220, Math.round(rect.height * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const w = canvas.width;
      const h = canvas.height;

      if (playing && !reducedMotion) {
        simTime += dt * (slowMo ? 0.45 : 1.0);
      }

      const totalFrames = clip.frames.length;
      const idx = Math.floor(simTime * clip.fps) % totalFrames;

      // Background midnight sky
      const bg = ctx.createLinearGradient(0, 0, 0, h);
      bg.addColorStop(0, "#060914");
      bg.addColorStop(0.65, "#0e1730");
      bg.addColorStop(1, "#070b17");
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      // Twinkling starfield
      for (const s of stars) {
        const pulse = reducedMotion ? 0.65 : 0.35 + 0.55 * Math.sin(now * 0.0018 + s.phase);
        ctx.fillStyle = `rgba(232, 238, 255, ${pulse.toFixed(2)})`;
        ctx.beginPath();
        ctx.arc(s.x * w, s.y * h, s.r * dpr, 0, Math.PI * 2);
        ctx.fill();
      }

      // Crescent moon glow & crescent disc (DreamWorks atmosphere)
      const mx = w * 0.82;
      const my = h * 0.22;
      const mr = Math.min(w, h) * 0.11;
      const halo = ctx.createRadialGradient(mx, my, mr * 0.3, mx, my, mr * 2.8);
      halo.addColorStop(0, "rgba(225, 236, 255, 0.32)");
      halo.addColorStop(1, "rgba(225, 236, 255, 0)");
      ctx.fillStyle = halo;
      ctx.beginPath();
      ctx.arc(mx, my, mr * 2.8, 0, Math.PI * 2);
      ctx.fill();

      if (moonCtx) {
        const size = Math.ceil(mr * 2.4);
        if (moonBuf.width !== size || moonBuf.height !== size) {
          moonBuf.width = size;
          moonBuf.height = size;
        } else {
          moonCtx.clearRect(0, 0, size, size);
        }
        const c = size / 2;
        moonCtx.save();
        moonCtx.beginPath();
        moonCtx.arc(c, c, mr, 0, Math.PI * 2);
        moonCtx.fillStyle = "#eef3ff";
        moonCtx.fill();
        moonCtx.globalCompositeOperation = "destination-out";
        moonCtx.beginPath();
        moonCtx.arc(c + mr * 0.35, c - mr * 0.16, mr * 0.86, 0, Math.PI * 2);
        moonCtx.fill();
        moonCtx.restore();
        ctx.drawImage(moonBuf, mx - c, my - c);
      }

      // Perspective studio floor grid
      const horizonY = h * 0.68;
      ctx.strokeStyle = "rgba(155, 180, 230, 0.13)";
      ctx.lineWidth = Math.max(1, dpr * 0.75);
      for (let i = -8; i <= 8; i++) {
        ctx.beginPath();
        ctx.moveTo(w * 0.5, horizonY - 12 * dpr);
        ctx.lineTo(w * 0.5 + i * w * 0.11, h);
        ctx.stroke();
      }
      for (let k = 1; k <= 6; k++) {
        const gy = horizonY + ((k / 6) ** 1.7) * (h - horizonY);
        ctx.beginPath();
        ctx.moveTo(0, gy);
        ctx.lineTo(w, gy);
        ctx.stroke();
      }

      // Warm amber stage floor spotlight
      const spot = ctx.createRadialGradient(w * 0.52, h * 0.81, 10, w * 0.52, h * 0.81, w * 0.34);
      spot.addColorStop(0, "rgba(240, 195, 109, 0.22)");
      spot.addColorStop(1, "rgba(240, 195, 109, 0)");
      ctx.fillStyle = spot;
      ctx.fillRect(0, horizonY - 20, w, h - horizonY + 20);

      const autoOrbit = reducedMotion ? 24 : 24 + Math.sin(now * 0.0005) * 14;
      const activeYaw = autoOrbit + yawOffset + pointerYawRef.current;

      // Golden & silver motion trails
      if (showTrails) {
        const trailLen = 18;
        for (const ji of TRAIL_JOINTS) {
          ctx.beginPath();
          for (let step = 0; step < trailLen; step++) {
            const fi = (idx - trailLen + 1 + step + totalFrames) % totalFrames;
            const [px, py] = project(clip.frames[fi].p[ji], w, h, activeYaw);
            if (step === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.strokeStyle = ji === 7 || ji === 10
            ? "rgba(240, 195, 109, 0.62)"
            : "rgba(185, 212, 255, 0.52)";
          ctx.lineWidth = 2.2 * dpr;
          ctx.stroke();
        }
      }

      // Current skeleton pose
      const frame = clip.frames[idx];
      const pts2d = frame.p.map((pt) => project(pt, w, h, activeYaw));

      // Foot contact rings
      const footChecks: [boolean, number][] = [
        [frame.fc[0], 14],
        [frame.fc[1], 18],
      ];
      for (const [locked, jointIdx] of footChecks) {
        if (!locked) continue;
        const [fx, fy] = pts2d[jointIdx];
        ctx.strokeStyle = "rgba(240, 195, 109, 0.88)";
        ctx.lineWidth = 2 * dpr;
        ctx.beginPath();
        ctx.ellipse(fx, fy, 20 * dpr, 6.5 * dpr, 0, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Bones
      ctx.lineCap = "round";
      ctx.shadowColor = "rgba(240, 195, 109, 0.45)";
      ctx.shadowBlur = 10 * dpr;
      ctx.strokeStyle = "#eef3ff";
      ctx.lineWidth = 3.2 * dpr;
      for (const [a, b] of clip.bones) {
        ctx.beginPath();
        ctx.moveTo(pts2d[a][0], pts2d[a][1]);
        ctx.lineTo(pts2d[b][0], pts2d[b][1]);
        ctx.stroke();
      }
      ctx.shadowBlur = 0;

      // Joints
      for (let i = 0; i < pts2d.length; i++) {
        const [jx, jy] = pts2d[i];
        ctx.fillStyle = i === 4 || i === 7 || i === 10 ? "#f0c36d" : "#eef3ff";
        ctx.beginPath();
        ctx.arc(jx, jy, (i === 4 ? 5.2 : 3.6) * dpr, 0, Math.PI * 2);
        ctx.fill();
      }

      if (!reducedMotion) {
        raf = requestAnimationFrame(draw);
      }
    };

    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [clip, playing, showTrails, slowMo, yawOffset]);

  return (
    <div className="dw-stage-card">
      <div
        style={{ position: "relative", aspectRatio: "16 / 10", background: "#060914" }}
        onPointerMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const normX = (e.clientX - rect.left) / rect.width - 0.5;
          pointerYawRef.current = normX * 36;
        }}
        onPointerLeave={() => {
          pointerYawRef.current = 0;
        }}
      >
        <canvas
          ref={canvasRef}
          aria-label="Interactive animated 3D skeleton performing on a moonlit soundstage"
          style={{ width: "100%", height: "100%", display: "block" }}
        />
      </div>
      <div className="dw-stage-controls">
        <button className="chip dw-chip" aria-pressed={playing} onClick={() => setPlaying((p) => !p)}>
          {playing ? "Pause" : "Play"}
        </button>
        <button className="chip dw-chip" aria-pressed={showTrails} onClick={() => setShowTrails((t) => !t)}>
          Trails
        </button>
        <button className="chip dw-chip" aria-pressed={slowMo} onClick={() => setSlowMo((s) => !s)}>
          Slow motion
        </button>
        <button className="chip dw-chip" aria-pressed={yawOffset !== 0} onClick={() => setYawOffset((y) => (y + 45) % 180)}>
          Rotate
        </button>
        <div style={{ flex: 1 }} />
        <button className="dw-chip" style={{ borderColor: "rgba(240, 195, 109, 0.5)", color: "#f0c36d" }} onClick={onLaunchDemo}>
          Open sample in studio →
        </button>
      </div>
    </div>
  );
}
