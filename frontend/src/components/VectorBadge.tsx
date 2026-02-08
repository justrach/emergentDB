"use client";

import { useEffect, useRef } from "react";

const LINE_COUNT = 4;
const ROTATION_SPEED = 0.004;
const FOV = 500;

interface Line3D {
  dx: number;
  dy: number;
  dz: number;
  baseColor: [number, number, number];
  width: number;
}

function project(x: number, y: number, z: number, cx: number, cy: number): { sx: number; sy: number; scale: number } {
  const scale = FOV / (FOV + z);
  return { sx: cx + x * scale, sy: cy + y * scale, scale };
}

function lerp(a: number, b: number, t: number) {
  return a + (b - a) * t;
}

export function VectorBadge() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const mouseRef = useRef({ x: -1000, y: -1000 });
  const rafRef = useRef<number>(0);
  const angleRef = useRef({ rx: -0.3, ry: 0.5 });
  const velRef = useRef({ rx: 0, ry: 0 });
  const smoothMouseRef = useRef({ x: -1000, y: -1000 });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let w = 0, h = 0;

    const resize = () => {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      w = rect.width;
      h = rect.height;
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      ctx.scale(dpr, dpr);
    };

    resize();

    const isDark = () => document.documentElement.classList.contains("dark");

    const getLightLines = (): Line3D[] => [
      { dx: 1, dy: 0.3, dz: 0.2, baseColor: [26, 26, 26], width: 3 },
      { dx: -0.4, dy: 1, dz: 0.3, baseColor: [70, 70, 70], width: 3 },
      { dx: 0.2, dy: -0.3, dz: 1, baseColor: [120, 120, 120], width: 3 },
      { dx: -0.7, dy: -0.6, dz: -0.5, baseColor: [160, 160, 160], width: 3 },
    ];

    const getDarkLines = (): Line3D[] => [
      { dx: 1, dy: 0.3, dz: 0.2, baseColor: [230, 230, 230], width: 3 },
      { dx: -0.4, dy: 1, dz: 0.3, baseColor: [180, 180, 180], width: 3 },
      { dx: 0.2, dy: -0.3, dz: 1, baseColor: [130, 130, 130], width: 3 },
      { dx: -0.7, dy: -0.6, dz: -0.5, baseColor: [90, 90, 90], width: 3 },
    ];

    const len = Math.min(w, h) * 0.35;
    let lines: Line3D[] = isDark() ? getDarkLines() : getLightLines();

    const handleMouse = (e: MouseEvent) => {
      const rect = canvas.getBoundingClientRect();
      mouseRef.current = { x: e.clientX - rect.left, y: e.clientY - rect.top };
    };
    const handleLeave = () => { mouseRef.current = { x: -1000, y: -1000 }; };

    const normalizeLines = (ls: Line3D[]) => {
      for (const l of ls) {
        const mag = Math.sqrt(l.dx * l.dx + l.dy * l.dy + l.dz * l.dz);
        l.dx /= mag; l.dy /= mag; l.dz /= mag;
      }
    };
    normalizeLines(lines);

    const themeObserver = new MutationObserver(() => {
      lines = isDark() ? getDarkLines() : getLightLines();
      normalizeLines(lines);
    });
    themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });

    canvas.addEventListener("mousemove", handleMouse);
    canvas.addEventListener("mouseleave", handleLeave);
    window.addEventListener("resize", resize);

    const draw = () => {
      ctx.clearRect(0, 0, w, h);

      const cx = w * 0.5;
      const cy = h * 0.5;
      const rawMx = mouseRef.current.x;
      const rawMy = mouseRef.current.y;
      const mouseActive = rawMx > -500;

      // Smooth mouse position for fluid feel
      if (mouseActive) {
        smoothMouseRef.current.x = lerp(smoothMouseRef.current.x, rawMx, 0.12);
        smoothMouseRef.current.y = lerp(smoothMouseRef.current.y, rawMy, 0.12);
      } else {
        smoothMouseRef.current.x = lerp(smoothMouseRef.current.x, -1000, 0.05);
        smoothMouseRef.current.y = lerp(smoothMouseRef.current.y, -1000, 0.05);
      }

      const mx = smoothMouseRef.current.x;
      const my = smoothMouseRef.current.y;

      // Physics-based rotation with momentum
      if (mouseActive) {
        const targetVelRy = (rawMx - cx) * 0.00008;
        const targetVelRx = (rawMy - cy) * 0.00008;
        velRef.current.ry = lerp(velRef.current.ry, targetVelRy, 0.06);
        velRef.current.rx = lerp(velRef.current.rx, targetVelRx, 0.06);
      } else {
        velRef.current.ry = lerp(velRef.current.ry, ROTATION_SPEED, 0.02);
        velRef.current.rx = lerp(velRef.current.rx, ROTATION_SPEED * 0.3, 0.02);
      }

      angleRef.current.ry += velRef.current.ry;
      angleRef.current.rx += velRef.current.rx;

      const cosRx = Math.cos(angleRef.current.rx);
      const sinRx = Math.sin(angleRef.current.rx);
      const cosRy = Math.cos(angleRef.current.ry);
      const sinRy = Math.sin(angleRef.current.ry);

      const rotate = (x: number, y: number, z: number) => {
        const rx = x * cosRy - z * sinRy;
        let rz = x * sinRy + z * cosRy;
        const ry = y * cosRx - rz * sinRx;
        rz = y * sinRx + rz * cosRx;
        return { x: rx, y: ry, z: rz };
      };

      // Draw subtle axis guides
      const axisLen = len * 0.55;
      const axesDirs = [
        { x: axisLen, y: 0, z: 0 },
        { x: 0, y: axisLen, z: 0 },
        { x: 0, y: 0, z: axisLen },
      ];

      const origin = project(0, 0, 0, cx, cy);

      for (const axis of axesDirs) {
        const r = rotate(axis.x, axis.y, axis.z);
        const p = project(r.x, r.y, r.z, cx, cy);

        ctx.beginPath();
        ctx.moveTo(origin.sx, origin.sy);
        ctx.lineTo(p.sx, p.sy);
        ctx.strokeStyle = isDark() ? "rgba(255, 255, 255, 0.08)" : "rgba(0, 0, 0, 0.05)";
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 5]);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Origin dot
      ctx.beginPath();
      ctx.arc(origin.sx, origin.sy, 4, 0, Math.PI * 2);
      ctx.fillStyle = isDark() ? "rgba(255, 255, 255, 0.15)" : "rgba(0, 0, 0, 0.1)";
      ctx.fill();

      // Compute projected tips for depth sorting
      const projected: { idx: number; tip: { sx: number; sy: number; scale: number }; r: { x: number; y: number; z: number }; z: number }[] = [];
      for (let i = 0; i < LINE_COUNT; i++) {
        const l = lines[i];
        const r = rotate(l.dx * len, l.dy * len, l.dz * len);
        const tip = project(r.x, r.y, r.z, cx, cy);
        projected.push({ idx: i, tip, r, z: r.z });
      }
      projected.sort((a, b) => b.z - a.z); // far first

      // Draw lines
      for (const p of projected) {
        const l = lines[p.idx];
        const { tip } = p;
        const depthAlpha = 0.25 + (tip.scale - 0.5) * 1.5;
        const alpha = Math.max(0.12, Math.min(1, depthAlpha));

        // Mouse proximity to this line's tip — boost thickness and brightness
        let hoverBoost = 0;
        if (mx > -500) {
          const dx = tip.sx - mx, dy = tip.sy - my;
          const dist = Math.sqrt(dx * dx + dy * dy);
          if (dist < 100) {
            hoverBoost = (1 - dist / 100);
          }
        }

        const lineWidth = l.width + hoverBoost * 3;
        const finalAlpha = Math.min(1, alpha + hoverBoost * 0.4);
        const [br, bg, bb] = l.baseColor;
        const hoverTarget = isDark() ? 255 : 0;
        const r = Math.round(lerp(br, hoverTarget, hoverBoost * 0.5));
        const g = Math.round(lerp(bg, hoverTarget, hoverBoost * 0.5));
        const b = Math.round(lerp(bb, hoverTarget, hoverBoost * 0.5));

        // Line
        ctx.beginPath();
        ctx.moveTo(origin.sx, origin.sy);
        ctx.lineTo(tip.sx, tip.sy);
        ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${finalAlpha})`;
        ctx.lineWidth = lineWidth;
        ctx.lineCap = "round";
        ctx.stroke();

        // Tip dot — grows on hover
        const dotSize = (3 + hoverBoost * 4) * tip.scale;
        ctx.beginPath();
        ctx.arc(tip.sx, tip.sy, dotSize, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${finalAlpha})`;
        ctx.fill();
      }

      rafRef.current = requestAnimationFrame(draw);
    };

    rafRef.current = requestAnimationFrame(draw);

    return () => {
      cancelAnimationFrame(rafRef.current);
      themeObserver.disconnect();
      canvas.removeEventListener("mousemove", handleMouse);
      canvas.removeEventListener("mouseleave", handleLeave);
      window.removeEventListener("resize", resize);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      className="w-full h-full"
      style={{ touchAction: "none" }}
    />
  );
}
