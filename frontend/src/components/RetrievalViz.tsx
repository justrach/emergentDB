"use client";

import { useEffect, useRef, useCallback } from "react";

const PARTICLE_COUNT = 120;
const BEAM_RADIUS = 200;
const TOP_K = 5;

interface Particle {
  x: number;
  y: number;
  baseX: number;
  baseY: number;
  phase: number;
  speed: number;
  size: number;
  baseAlpha: number;
}

export function RetrievalViz() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const mouseRef = useRef({ x: -1000, y: -1000 });
  const particlesRef = useRef<Particle[]>([]);
  const rafRef = useRef<number>(0);
  const timeRef = useRef(0);

  const initParticles = useCallback((w: number, h: number) => {
    const particles: Particle[] = [];
    for (let i = 0; i < PARTICLE_COUNT; i++) {
      const x = Math.random() * w;
      const y = Math.random() * h;
      particles.push({
        x, y, baseX: x, baseY: y,
        phase: Math.random() * Math.PI * 2,
        speed: 0.2 + Math.random() * 0.5,
        size: 1 + Math.random() * 1.5,
        baseAlpha: 0.12 + Math.random() * 0.14,
      });
    }
    particlesRef.current = particles;
  }, []);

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
    initParticles(w, h);

    const handleMouse = (e: MouseEvent) => {
      const rect = canvas.getBoundingClientRect();
      mouseRef.current = { x: e.clientX - rect.left, y: e.clientY - rect.top };
    };
    const handleLeave = () => { mouseRef.current = { x: -1000, y: -1000 }; };

    window.addEventListener("resize", resize);
    canvas.addEventListener("mousemove", handleMouse);
    canvas.addEventListener("mouseleave", handleLeave);

    const getCanvasColors = () => {
      const style = getComputedStyle(document.documentElement);
      return {
        clear: style.getPropertyValue("--canvas-clear").trim(),
        particle: style.getPropertyValue("--canvas-particle").trim(),
        grid: style.getPropertyValue("--canvas-grid").trim(),
      };
    };

    let colors = getCanvasColors();
    const observer = new MutationObserver(() => { colors = getCanvasColors(); });
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });

    const draw = () => {
      const mx = mouseRef.current.x;
      const my = mouseRef.current.y;
      const time = timeRef.current;
      timeRef.current += 0.016;

      ctx.fillStyle = `rgba(${colors.clear}, 0.3)`;
      ctx.fillRect(0, 0, w, h);

      // Subtle grid
      ctx.strokeStyle = `rgba(${colors.grid}, 0.02)`;
      ctx.lineWidth = 0.5;
      const gridSize = 60;
      for (let gx = 0; gx < w; gx += gridSize) { ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke(); }
      for (let gy = 0; gy < h; gy += gridSize) { ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke(); }

      const particles = particlesRef.current;

      // Update positions
      for (const p of particles) {
        p.x = p.baseX + Math.sin(time * p.speed + p.phase) * 15;
        p.y = p.baseY + Math.cos(time * p.speed * 0.7 + p.phase) * 12;
        p.baseX += Math.sin(time * 0.1 + p.phase) * 0.03;
        p.baseY += Math.cos(time * 0.1 + p.phase * 1.3) * 0.03;
        if (p.baseX < -20) p.baseX = w + 20;
        if (p.baseX > w + 20) p.baseX = -20;
        if (p.baseY < -20) p.baseY = h + 20;
        if (p.baseY > h + 20) p.baseY = -20;
      }

      const mouseActive = mx > -500 && my > -500;

      // Mouse interaction — connect nearest particles
      if (mouseActive) {
        const distances: { idx: number; dist: number }[] = [];
        for (let i = 0; i < particles.length; i++) {
          const p = particles[i];
          const dx = p.x - mx, dy = p.y - my;
          distances.push({ idx: i, dist: Math.sqrt(dx * dx + dy * dy) });
        }
        distances.sort((a, b) => a.dist - b.dist);

        for (let k = 0; k < Math.min(TOP_K, distances.length); k++) {
          const d = distances[k];
          if (d.dist > BEAM_RADIUS) break;
          const p = particles[d.idx];
          ctx.beginPath();
          ctx.moveTo(mx, my);
          ctx.lineTo(p.x, p.y);
          ctx.strokeStyle = `rgba(${colors.particle}, ${Math.max(0, 1 - d.dist / BEAM_RADIUS) * 0.25})`;
          ctx.lineWidth = 0.8;
          ctx.stroke();
        }
      }

      // Draw particles — simple grey dots, no glow
      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];
        let alpha = p.baseAlpha;
        let size = p.size;

        if (mouseActive) {
          const dx = p.x - mx, dy = p.y - my;
          const dist = Math.sqrt(dx * dx + dy * dy);
          if (dist < BEAM_RADIUS) {
            const proximity = 1 - dist / BEAM_RADIUS;
            alpha = p.baseAlpha + proximity * 0.35;
            size = p.size + proximity * 2;
          }
        }

        ctx.beginPath();
        ctx.arc(p.x, p.y, size, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${colors.particle}, ${alpha})`;
        ctx.fill();
      }

      rafRef.current = requestAnimationFrame(draw);
    };

    rafRef.current = requestAnimationFrame(draw);

    return () => {
      cancelAnimationFrame(rafRef.current);
      observer.disconnect();
      window.removeEventListener("resize", resize);
      canvas.removeEventListener("mousemove", handleMouse);
      canvas.removeEventListener("mouseleave", handleLeave);
    };
  }, [initParticles]);

  return (
    <canvas
      ref={canvasRef}
      className="absolute inset-0 w-full h-full"
      style={{ touchAction: "none" }}
    />
  );
}
