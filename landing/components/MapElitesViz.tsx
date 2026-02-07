import { useEffect, useRef, useCallback } from "react";

const PARTICLE_COUNT = 150;
const BEAM_RADIUS = 250;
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
  trail: { x: number; y: number }[];
}

interface QueryPulse {
  x: number;
  y: number;
  radius: number;
  maxRadius: number;
  alpha: number;
}

export default function MapElitesViz() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const mouseRef = useRef({ x: -1000, y: -1000 });
  const particlesRef = useRef<Particle[]>([]);
  const pulsesRef = useRef<QueryPulse[]>([]);
  const rafRef = useRef<number>(0);
  const timeRef = useRef(0);

  const initParticles = useCallback((w: number, h: number) => {
    const particles: Particle[] = [];
    for (let i = 0; i < PARTICLE_COUNT; i++) {
      const x = Math.random() * w;
      const y = Math.random() * h;
      particles.push({
        x,
        y,
        baseX: x,
        baseY: y,
        phase: Math.random() * Math.PI * 2,
        speed: 0.3 + Math.random() * 0.7,
        size: 1.5 + Math.random() * 2,
        baseAlpha: 0.1 + Math.random() * 0.2,
        trail: [],
      });
    }
    particlesRef.current = particles;
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let w = 0;
    let h = 0;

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
    const handleLeave = () => {
      mouseRef.current = { x: -1000, y: -1000 };
    };

    window.addEventListener("resize", resize);
    canvas.addEventListener("mousemove", handleMouse);
    canvas.addEventListener("mouseleave", handleLeave);

    const draw = () => {
      const mx = mouseRef.current.x;
      const my = mouseRef.current.y;
      const time = timeRef.current;
      timeRef.current += 0.016;

      // Fade out previous frame (trail effect)
      ctx.fillStyle = "rgba(10, 10, 10, 0.25)";
      ctx.fillRect(0, 0, w, h);

      // Subtle background grid
      ctx.strokeStyle = "rgba(204, 255, 0, 0.02)";
      ctx.lineWidth = 0.5;
      const gridSize = 60;
      for (let gx = 0; gx < w; gx += gridSize) {
        ctx.beginPath();
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, h);
        ctx.stroke();
      }
      for (let gy = 0; gy < h; gy += gridSize) {
        ctx.beginPath();
        ctx.moveTo(0, gy);
        ctx.lineTo(w, gy);
        ctx.stroke();
      }

      const particles = particlesRef.current;

      // Move particles with sine/cosine drift
      for (const p of particles) {
        p.x = p.baseX + Math.sin(time * p.speed + p.phase) * 20;
        p.y = p.baseY + Math.cos(time * p.speed * 0.7 + p.phase) * 15;

        // Slowly drift base position
        p.baseX += Math.sin(time * 0.1 + p.phase) * 0.05;
        p.baseY += Math.cos(time * 0.1 + p.phase * 1.3) * 0.05;

        // Wrap around
        if (p.baseX < -20) p.baseX = w + 20;
        if (p.baseX > w + 20) p.baseX = -20;
        if (p.baseY < -20) p.baseY = h + 20;
        if (p.baseY > h + 20) p.baseY = -20;

        // Store trail
        p.trail.push({ x: p.x, y: p.y });
        if (p.trail.length > 5) p.trail.shift();
      }

      // Calculate distances to cursor
      const mouseActive = mx > -500 && my > -500;
      const distances: { idx: number; dist: number }[] = [];

      if (mouseActive) {
        for (let i = 0; i < particles.length; i++) {
          const p = particles[i];
          const dx = p.x - mx;
          const dy = p.y - my;
          const dist = Math.sqrt(dx * dx + dy * dy);
          distances.push({ idx: i, dist });
        }
        distances.sort((a, b) => a.dist - b.dist);

        // Draw search beam (radial gradient spotlight)
        const beamGrad = ctx.createRadialGradient(mx, my, 0, mx, my, BEAM_RADIUS);
        beamGrad.addColorStop(0, "rgba(204, 255, 0, 0.06)");
        beamGrad.addColorStop(0.5, "rgba(204, 255, 0, 0.02)");
        beamGrad.addColorStop(1, "rgba(204, 255, 0, 0)");
        ctx.fillStyle = beamGrad;
        ctx.fillRect(0, 0, w, h);

        // Draw connecting lines to top K nearest
        for (let k = 0; k < Math.min(TOP_K, distances.length); k++) {
          const d = distances[k];
          if (d.dist > BEAM_RADIUS) break;
          const p = particles[d.idx];
          const lineAlpha = Math.max(0, 1 - d.dist / BEAM_RADIUS) * 0.4;

          ctx.beginPath();
          ctx.moveTo(mx, my);
          ctx.lineTo(p.x, p.y);
          ctx.strokeStyle = `rgba(204, 255, 0, ${lineAlpha})`;
          ctx.lineWidth = 1;
          ctx.stroke();
        }
      }

      // Draw particles
      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];
        let alpha = p.baseAlpha;
        let size = p.size;

        if (mouseActive) {
          const dx = p.x - mx;
          const dy = p.y - my;
          const dist = Math.sqrt(dx * dx + dy * dy);
          if (dist < BEAM_RADIUS) {
            const proximity = 1 - dist / BEAM_RADIUS;
            alpha = p.baseAlpha + proximity * 0.8;
            size = p.size + proximity * 3;
          }
        }

        // Check if illuminated by any pulse
        const pulses = pulsesRef.current;
        for (const pulse of pulses) {
          const pdx = p.x - pulse.x;
          const pdy = p.y - pulse.y;
          const pdist = Math.sqrt(pdx * pdx + pdy * pdy);
          const ringDist = Math.abs(pdist - pulse.radius);
          if (ringDist < 30) {
            const pulseInfluence = (1 - ringDist / 30) * pulse.alpha;
            alpha = Math.min(1, alpha + pulseInfluence * 0.5);
          }
        }

        // Draw trail
        for (let t = 0; t < p.trail.length - 1; t++) {
          const trailAlpha = (t / p.trail.length) * alpha * 0.3;
          ctx.beginPath();
          ctx.arc(p.trail[t].x, p.trail[t].y, size * 0.5, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(204, 255, 0, ${trailAlpha})`;
          ctx.fill();
        }

        // Draw particle glow
        const glowGrad = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, size * 3);
        glowGrad.addColorStop(0, `rgba(204, 255, 0, ${alpha * 0.3})`);
        glowGrad.addColorStop(1, "rgba(204, 255, 0, 0)");
        ctx.fillStyle = glowGrad;
        ctx.beginPath();
        ctx.arc(p.x, p.y, size * 3, 0, Math.PI * 2);
        ctx.fill();

        // Draw particle core
        ctx.beginPath();
        ctx.arc(p.x, p.y, size, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(204, 255, 0, ${alpha})`;
        ctx.fill();
      }

      // Query pulses (ambient "alive" behavior)
      if (Math.random() < 0.005) {
        pulsesRef.current.push({
          x: Math.random() * w,
          y: Math.random() * h,
          radius: 0,
          maxRadius: 150 + Math.random() * 100,
          alpha: 0.4,
        });
      }

      // Update and draw pulses
      for (let i = pulsesRef.current.length - 1; i >= 0; i--) {
        const pulse = pulsesRef.current[i];
        pulse.radius += 2;
        pulse.alpha *= 0.98;

        if (pulse.radius > pulse.maxRadius || pulse.alpha < 0.01) {
          pulsesRef.current.splice(i, 1);
          continue;
        }

        ctx.beginPath();
        ctx.arc(pulse.x, pulse.y, pulse.radius, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(204, 255, 0, ${pulse.alpha * 0.15})`;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }

      // Vignette
      const vignetteGrad = ctx.createRadialGradient(w / 2, h / 2, w * 0.25, w / 2, h / 2, w * 0.7);
      vignetteGrad.addColorStop(0, "rgba(10, 10, 10, 0)");
      vignetteGrad.addColorStop(1, "rgba(10, 10, 10, 0.6)");
      ctx.fillStyle = vignetteGrad;
      ctx.fillRect(0, 0, w, h);

      rafRef.current = requestAnimationFrame(draw);
    };

    rafRef.current = requestAnimationFrame(draw);

    return () => {
      cancelAnimationFrame(rafRef.current);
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
