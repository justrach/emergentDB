"use client";

import dynamic from "next/dynamic";
import { PerformanceRace } from "@/components/PerformanceRace";
import { CodeBlock } from "@/components/CodeBlock";

const RetrievalViz = dynamic(() => import("@/components/RetrievalViz").then(m => ({ default: m.RetrievalViz })), { ssr: false });
const TypewriterText = dynamic(() => import("@/components/TypewriterText").then(m => ({ default: m.TypewriterText })), { ssr: false });
const VectorBadge = dynamic(() => import("@/components/VectorBadge").then(m => ({ default: m.VectorBadge })), { ssr: false });

export default function Home() {
  return (
    <div className="bg-[var(--background)]">
      {/* Hero Section */}
      <section className="relative min-h-[90vh] flex items-center overflow-hidden">
        {/* Background particles */}
        <div className="absolute inset-0 opacity-40">
          <RetrievalViz />
        </div>

        <div className="relative z-10 w-full max-w-6xl mx-auto px-6 pt-24 flex items-center">
          {/* Left: Text content */}
          <div className="flex-1 max-w-xl">
            <h1 className="text-5xl md:text-6xl lg:text-7xl font-bold leading-[1.1] mb-6 text-[var(--foreground)]">
              Evolution is <TypewriterText />
            </h1>

            <p className="text-base md:text-lg text-[var(--foreground-muted)] mb-8 leading-relaxed max-w-md">
              Powered by <strong className="text-[var(--foreground)] font-semibold">Helix</strong>. Sub-millisecond retrieval. 100% recall.
            </p>

            <div className="flex items-center gap-8 mb-8">
              <div>
                <div className="text-2xl md:text-3xl font-bold tracking-tight text-[var(--foreground)]">&lt;1ms</div>
                <div className="text-xs text-[var(--foreground-subtle)] mt-1">Internal latency</div>
              </div>
              <div>
                <div className="text-2xl md:text-3xl font-bold tracking-tight text-[var(--foreground)]">9.6/10</div>
                <div className="text-xs text-[var(--foreground-subtle)] mt-1">RAG quality</div>
              </div>
              <div>
                <div className="text-2xl md:text-3xl font-bold tracking-tight text-[var(--foreground)]">12M/s</div>
                <div className="text-xs text-[var(--foreground-subtle)] mt-1">Inserts per second</div>
              </div>
              <div>
                <div className="text-2xl md:text-3xl font-bold tracking-tight text-[var(--foreground)]">1M</div>
                <div className="text-xs text-[var(--foreground-subtle)] mt-1">Vectors tested</div>
              </div>
            </div>

            <div className="flex items-center gap-3 mb-6">
              <a
                href="/docs"
                className="inline-flex items-center gap-2 px-6 py-3 rounded-lg bg-[var(--accent)] text-[var(--accent-foreground)] font-semibold text-sm transition-all duration-200 hover:bg-[var(--accent-muted)] active:scale-95"
              >
                Get started for free
                <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M17 8l4 4m0 0l-4 4m4-4H3" />
                </svg>
              </a>
              <a
                href="https://github.com/justrach/emergentDB"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center px-6 py-3 rounded-lg border border-[var(--border)] text-[var(--foreground)] font-semibold text-sm transition-all duration-200 hover:bg-[var(--background-secondary)] hover:border-[var(--border-hover)] active:scale-95"
              >
                View on GitHub
              </a>
            </div>

          </div>

          {/* Right: Vector Graph */}
          <div className="hidden md:block flex-1 h-[500px] relative">
            <VectorBadge />
          </div>
        </div>
      </section>

      {/* Performance Race */}
      <PerformanceRace />

      {/* Code Example */}
      <section className="py-24 px-6">
        <div className="max-w-4xl mx-auto">
          <div className="text-center mb-12">
            <h2 className="text-3xl md:text-4xl font-bold">Simple to use.</h2>
          </div>

          <CodeBlock
            filename="example.rs"
            language="rust"
            className="rounded-2xl"
            code={`use vector_core::index::emergent::{EmergentConfig, EmergentIndex};

// Create with search-optimized preset
let config = EmergentConfig::search_first();
let mut index = EmergentIndex::new(config);

// Insert your vectors
for (id, embedding) in vectors {
    index.insert(id, embedding)?;
}

// Evolve to find optimal configuration
let elite = index.evolve()?;
println!("Selected: {} (fitness: {:.3})",
    elite.genome.index_type, elite.fitness);

// Search - now 44-193x faster than LanceDB
let results = index.search(&query, 10)?;`}
          />
        </div>
      </section>

      {/* CTA */}
      <section className="py-32 px-6">
        <div className="max-w-2xl mx-auto text-center">
          <h2 className="text-3xl font-bold mb-4">Ready to evolve?</h2>
          <p className="text-[var(--foreground-muted)] mb-8">Open source and free to use.</p>
          <a
            href="/docs"
            className="inline-flex items-center gap-2 px-8 py-3.5 rounded-lg bg-[var(--accent)] text-[var(--accent-foreground)] font-semibold text-sm transition-all duration-200 hover:bg-[var(--accent-muted)] active:scale-95"
          >
            Read the Docs
            <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M17 8l4 4m0 0l-4 4m4-4H3" />
            </svg>
          </a>
        </div>
      </section>
    </div>
  );
}
