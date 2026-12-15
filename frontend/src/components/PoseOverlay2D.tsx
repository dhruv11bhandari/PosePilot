import { useEffect, useRef } from "react";
import type { MotionFrame } from "../services/types";

interface Props {
  frame: MotionFrame | null;
  videoWidth: number;
  videoHeight: number;
}

// BlazePose connections, expressed as landmark indices in MediaPipe's 33-point pose.
const POSE_CONNECTIONS: [number, number][] = [
  [0, 11], [0, 12], [11, 12],
  [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [27, 29], [29, 31], [27, 31],
  [24, 26], [26, 28], [28, 30], [30, 32], [28, 32],
];

/** Draws the detected MediaPipe image landmarks over the matching video pixels. */
export function PoseOverlay2D({ frame, videoWidth, videoHeight }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const draw = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const width = rect.width;
      const height = rect.height;
      if (!width || !height) return;
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const points = frame?.landmarks_2d;
      if (!points?.length) return;
      const visibility = frame?.landmark_visibility ?? [];

      // The video uses object-fit: contain. Match its letterboxed display rectangle.
      const scale = Math.min(width / videoWidth, height / videoHeight);
      const displayedWidth = videoWidth * scale;
      const displayedHeight = videoHeight * scale;
      const offsetX = (width - displayedWidth) / 2;
      const offsetY = (height - displayedHeight) / 2;
      const project = (point: number[]) => [
        offsetX + point[0] * displayedWidth,
        offsetY + point[1] * displayedHeight,
      ];
      const confidence = (index: number) => visibility[index] ?? 1;

      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.lineWidth = Math.max(2, Math.min(4, displayedWidth * 0.0025));
      ctx.shadowColor = "rgba(0, 0, 0, 0.8)";
      ctx.shadowBlur = 4;
      for (const [a, b] of POSE_CONNECTIONS) {
        if (!points[a] || !points[b] || Math.min(confidence(a), confidence(b)) < 0.25) continue;
        const [x1, y1] = project(points[a]);
        const [x2, y2] = project(points[b]);
        ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
      }

      ctx.shadowBlur = 5;
      for (let i = 0; i < points.length; i += 1) {
        if (!points[i] || confidence(i) < 0.25) continue;
        const [x, y] = project(points[i]);
        const radius = Math.max(3, Math.min(5, displayedWidth * 0.0035));
        ctx.beginPath();
        ctx.arc(x, y, radius, 0, Math.PI * 2);
        ctx.fillStyle = "#fff";
        ctx.fill();
      }
      ctx.shadowBlur = 0;
    };

    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [frame, videoWidth, videoHeight]);

  return <canvas ref={canvasRef} aria-hidden="true" style={{ width: "100%", height: "100%", display: "block" }} />;
}
