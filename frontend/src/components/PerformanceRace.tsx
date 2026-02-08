"use client";

import { useState, useEffect, useRef, useCallback } from "react";
import { motion, useInView } from "framer-motion";

interface ScaleData {
  scale: number;
  emergent: number;
  chroma: number;
  lance: number;
  emergentRecall: number;
  chromaRecall: number;
  lanceRecall: number;
}

const BENCHMARK_DATA: ScaleData[] = [
  { scale: 1000, emergent: 42.9, chroma: 1078.67, lance: 8271.64, emergentRecall: 1.0, chromaRecall: 0.99, lanceRecall: 1.0 },
  { scale: 10000, emergent: 122.0, chroma: 1933.28, lance: 7442.38, emergentRecall: 1.0, chromaRecall: 0.765, lanceRecall: 1.0 },
  { scale: 50000, emergent: 280.4, chroma: 2698.94, lance: 12348.24, emergentRecall: 0.995, chromaRecall: 0.6, lanceRecall: 1.0 },
];

const SCALE_LABELS: Record<number, string> = {
  1000: "1K",
  10000: "10K",
  50000: "50K",
};

export function PerformanceRace() {
  const [selectedScale, setSelectedScale] = useState(1000);
  const [animating, setAnimating] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  const isInView = useInView(ref, { once: false, amount: 0.4 });
  const hasTriggered = useRef(false);

  const data = BENCHMARK_DATA.find(d => d.scale === selectedScale)!;
  const speedupVsLance = (data.lance / data.emergent).toFixed(0);
  const speedupVsChroma = (data.chroma / data.emergent).toFixed(0);

  const triggerRace = useCallback(() => {
    setAnimating(false);
    requestAnimationFrame(() => {
      setAnimating(true);
    });
  }, []);

  useEffect(() => {
    if (isInView && !hasTriggered.current) {
      hasTriggered.current = true;
      triggerRace();
    }
  }, [isInView, triggerRace]);

  useEffect(() => {
    if (hasTriggered.current) {
      triggerRace();
    }
  }, [selectedScale, triggerRace]);

  const maxLatency = data.lance;

  const bars = [
    { name: "EmergentDB", latency: data.emergent, color: "var(--accent)", glowColor: "rgba(0,0,0,0.08)" },
    { name: "ChromaDB", latency: data.chroma, color: "#b0b0b0", glowColor: "transparent" },
    { name: "LanceDB", latency: data.lance, color: "#d0d0d0", glowColor: "transparent" },
  ];

  return (
    <section className="py-20 px-6 bg-[var(--background-secondary)]" ref={ref}>
      <div className="max-w-4xl mx-auto">
        <div className="text-center mb-12">
          <h2 className="text-3xl md:text-4xl font-bold mb-3">Not all databases are equal.</h2>
          <p className="text-[var(--foreground-muted)]">768-dimensional vectors. 99%+ recall.</p>
        </div>

        {/* Scale selector */}
        <div className="flex items-center mb-10">
          <div className="flex gap-2">
            {BENCHMARK_DATA.map(d => (
              <button
                key={d.scale}
                onClick={() => setSelectedScale(d.scale)}
                className={`px-4 py-2 rounded-lg font-mono text-sm transition-all ${
                  selectedScale === d.scale
                    ? "bg-[var(--accent)] text-[var(--accent-foreground)]"
                    : "bg-[var(--background-tertiary)] text-[var(--foreground-muted)] hover:bg-[var(--border)] hover:text-[var(--foreground)]"
                }`}
              >
                {SCALE_LABELS[d.scale]}
              </button>
            ))}
          </div>
        </div>

        {/* Race bars */}
        <div className="space-y-6">
          {bars.map((bar) => {
            const widthPercent = Math.max(3, (bar.latency / maxLatency) * 100);
            const isEmergent = bar.name === "EmergentDB";
            const multiplier = isEmergent ? null : `${(bar.latency / data.emergent).toFixed(0)}x slower`;

            return (
              <div key={bar.name} className="space-y-2">
                <div className="flex items-center justify-between text-sm">
                  <span className={`font-mono ${isEmergent ? "text-[var(--foreground)] font-semibold" : "text-[var(--foreground-subtle)]"}`}>
                    {bar.name}
                  </span>
                  <span className={`font-mono ${isEmergent ? "text-[var(--foreground)]" : "text-[var(--foreground-subtle)]"}`}>
                    {bar.latency.toFixed(1)} <span className="text-[var(--foreground-subtle)]">us</span>
                  </span>
                </div>
                <div className="h-8 bg-[var(--background-tertiary)] rounded overflow-hidden relative">
                  <div
                    className="h-full rounded transition-all ease-out"
                    style={{
                      width: animating ? `${widthPercent}%` : "0%",
                      backgroundColor: bar.color,
                      boxShadow: isEmergent && animating ? `0 0 20px ${bar.glowColor}` : "none",
                      transitionDuration: isEmergent ? "0.6s" : `${1.2 + (bar.latency / maxLatency) * 0.6}s`,
                    }}
                  />
                </div>
                {multiplier && (
                  <motion.span
                    initial={{ opacity: 0, x: -8 }}
                    animate={animating ? { opacity: 1, x: 0 } : { opacity: 0, x: -8 }}
                    transition={{ duration: 0.6, ease: "easeOut", delay: 1.0 }}
                    className="text-xs text-[var(--foreground-subtle)] font-mono"
                  >
                    {multiplier}
                  </motion.span>
                )}
              </div>
            );
          })}
        </div>

        {/* Speedup callouts */}
        <motion.div
          initial={{ opacity: 0, y: 12 }}
          animate={animating ? { opacity: 1, y: 0 } : { opacity: 0, y: 12 }}
          transition={{ duration: 0.8, ease: "easeOut", delay: 0.3 }}
          className="flex items-center justify-center gap-12 mt-10 pt-8 border-t border-[var(--border-subtle)]"
        >
          <div className="text-center">
            <div className="text-4xl font-bold text-[var(--foreground)]">{speedupVsLance}x</div>
            <p className="text-xs text-[var(--foreground-subtle)] mt-1">faster than LanceDB</p>
          </div>
          <div className="text-center">
            <div className="text-4xl font-bold text-[var(--foreground)]">{speedupVsChroma}x</div>
            <p className="text-xs text-[var(--foreground-subtle)] mt-1">faster than ChromaDB</p>
          </div>
        </motion.div>

        {/* Recall note */}
        <motion.p
          initial={{ opacity: 0 }}
          animate={animating ? { opacity: 1 } : { opacity: 0 }}
          transition={{ duration: 0.8, ease: "easeOut", delay: 0.5 }}
          className="text-center text-xs text-[var(--foreground-subtle)] mt-6"
        >
          EmergentDB: {(data.emergentRecall * 100).toFixed(0)}% recall | ChromaDB: {(data.chromaRecall * 100).toFixed(0)}% recall | LanceDB: {(data.lanceRecall * 100).toFixed(0)}% recall
        </motion.p>
      </div>
    </section>
  );
}
