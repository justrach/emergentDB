import { BenchmarkRunner } from "@/components/BenchmarkRunner";
import { ArchitectureDiagram } from "@/components/ArchitectureDiagram";
import { StatCard } from "@/components/StatCard";
import { RetrievalViz } from "@/components/RetrievalViz";

export default function Home() {
  return (
    <div className="bg-[#09090B]">
      {/* Hero Section */}
      <section className="relative min-h-[90vh] flex items-center justify-center overflow-hidden">
        <div className="absolute inset-0 opacity-60">
          <RetrievalViz />
        </div>
        <div className="absolute inset-0 bg-gradient-to-b from-[#09090B]/40 via-[#09090B]/60 to-[#09090B] pointer-events-none" />

        <div className="relative z-10 text-center px-6 max-w-4xl pt-16">
          <div className="inline-flex items-center gap-2 px-4 py-2 rounded-full bg-[var(--accent)]/10 border border-[var(--accent)]/30 mb-8">
            <span className="w-2 h-2 rounded-full bg-[var(--accent)] animate-pulse" />
            <span className="text-sm text-[var(--accent)] font-medium">Self-Optimizing Vector Database</span>
          </div>

          <h1 className="text-5xl md:text-7xl font-bold leading-tight mb-6">
            <span className="text-white">44-193x Faster</span>
            <br />
            <span className="text-[var(--accent)]">Vector Search</span>
          </h1>

          <p className="text-xl text-zinc-400 max-w-2xl mx-auto mb-12">
            EmergentDB automatically discovers the optimal index configuration for your workload using MAP-Elites evolution.{" "}
            <span className="text-white font-medium">Zero tuning. 99%+ recall.</span>
          </p>

          {/* Key stats */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 max-w-4xl mx-auto">
            <StatCard title="Search Latency" value="42.9μs" subtitle="at 1K vectors" highlight />
            <StatCard title="vs LanceDB" value="193x" subtitle="faster at 1K" trend="up" trendValue="faster" />
            <StatCard title="vs ChromaDB" value="25x" subtitle="faster at 1K" trend="up" trendValue="faster" />
            <StatCard title="Recall@10" value="99%+" subtitle="accuracy floor" />
          </div>

          <div className="mt-10 flex items-center justify-center gap-4">
            <a href="/docs" className="inline-flex items-center justify-center px-6 py-3 rounded-full bg-[var(--accent)] text-[#09090B] font-semibold text-sm transition-all duration-200 hover:shadow-[0_0_24px_rgba(204,255,0,0.25)] active:scale-95">
              Get Started
            </a>
            <a
              href="https://github.com/justrach/emergentDB"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center justify-center px-6 py-3 rounded-full border border-[#27272a] text-white font-semibold text-sm transition-all duration-200 hover:bg-white/5 hover:border-white/20 active:scale-95"
            >
              View on GitHub
            </a>
          </div>
        </div>
      </section>

      {/* Why EmergentDB Section */}
      <section className="py-20 px-6 bg-[#0e0e13]">
        <div className="max-w-6xl mx-auto">
          <div className="text-center mb-16">
            <span className="mono-label text-[var(--accent)]">The Problem</span>
            <h2 className="text-3xl md:text-4xl font-bold mt-4 mb-6">
              Big Vectors Are Slow
            </h2>
            <p className="text-zinc-400 max-w-2xl mx-auto">
              As embedding dimensions grow (768-3072), traditional vector databases struggle.
              HNSW builds are slow. Flat search doesn&apos;t scale. You&apos;re left guessing which index works best.
            </p>
          </div>

          <div className="grid md:grid-cols-3 gap-6">
            <div className="bg-[#141419] rounded-xl p-6 border border-[#27272a] hover:border-[var(--accent)]/20 transition-colors">
              <div className="w-12 h-12 rounded-lg bg-red-500/10 flex items-center justify-center mb-4">
                <svg className="w-6 h-6 text-red-500" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                </svg>
              </div>
              <h3 className="font-semibold text-lg mb-2">Manual Tuning Hell</h3>
              <p className="text-sm text-zinc-400">HNSW M=16? M=32? ef_construction=100? Most teams guess and hope for the best.</p>
            </div>

            <div className="bg-[#141419] rounded-xl p-6 border border-[#27272a] hover:border-[var(--accent)]/20 transition-colors">
              <div className="w-12 h-12 rounded-lg bg-yellow-500/10 flex items-center justify-center mb-4">
                <svg className="w-6 h-6 text-yellow-500" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 10V3L4 14h7v7l9-11h-7z" />
                </svg>
              </div>
              <h3 className="font-semibold text-lg mb-2">Workload Mismatch</h3>
              <p className="text-sm text-zinc-400">Optimal config for 1K vectors ≠ optimal for 100K. Databases don&apos;t adapt.</p>
            </div>

            <div className="bg-[#141419] rounded-xl p-6 border border-[#27272a] hover:border-[var(--accent)]/20 transition-colors">
              <div className="w-12 h-12 rounded-lg bg-purple-500/10 flex items-center justify-center mb-4">
                <svg className="w-6 h-6 text-purple-500" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
                </svg>
              </div>
              <h3 className="font-semibold text-lg mb-2">Recall vs Speed</h3>
              <p className="text-sm text-zinc-400">Fast search often means lower recall. You shouldn&apos;t have to choose.</p>
            </div>
          </div>
        </div>
      </section>

      {/* How It Works */}
      <section id="how-it-works" className="py-20 px-6">
        <div className="max-w-6xl mx-auto">
          <div className="text-center mb-12">
            <span className="mono-label text-[var(--accent)]">The Solution</span>
            <h2 className="text-3xl md:text-4xl font-bold mt-4">Dual Quality-Diversity System</h2>
          </div>

          <ArchitectureDiagram />

          <div className="grid md:grid-cols-2 gap-8 mt-12">
            <div className="bg-[#0e0e13] rounded-xl p-6 border border-[#27272a]">
              <div className="flex items-center gap-3 mb-4">
                <div className="w-10 h-10 rounded-lg bg-[var(--accent)]/20 flex items-center justify-center">
                  <span className="text-[var(--accent)] font-bold text-sm">QD&#8321;</span>
                </div>
                <h3 className="font-semibold text-lg">IndexQD</h3>
              </div>
              <p className="text-sm text-zinc-400 mb-4">3D behavior space: Recall x Latency x Memory. Evolves the optimal index type (HNSW, Flat, IVF) and hyperparameters for your data distribution.</p>
              <div className="flex flex-wrap gap-2">
                <span className="px-2 py-1 text-xs bg-[#141419] rounded border border-[#27272a]">HNSW M=16-64</span>
                <span className="px-2 py-1 text-xs bg-[#141419] rounded border border-[#27272a]">ef_construction=50-400</span>
                <span className="px-2 py-1 text-xs bg-[#141419] rounded border border-[#27272a]">ef_search=10-200</span>
              </div>
            </div>

            <div className="bg-[#0e0e13] rounded-xl p-6 border border-[#27272a]">
              <div className="flex items-center gap-3 mb-4">
                <div className="w-10 h-10 rounded-lg bg-[var(--accent)]/20 flex items-center justify-center">
                  <span className="text-[var(--accent)] font-bold text-sm">QD&#8322;</span>
                </div>
                <h3 className="font-semibold text-lg">InsertQD</h3>
              </div>
              <p className="text-sm text-zinc-400 mb-4">2D behavior space: Throughput x Efficiency. Discovers the fastest SIMD insertion strategy for your hardware and batch sizes.</p>
              <div className="flex flex-wrap gap-2">
                <span className="px-2 py-1 text-xs bg-[#141419] rounded border border-[#27272a]">SIMD-Unrolled</span>
                <span className="px-2 py-1 text-xs bg-[#141419] rounded border border-[#27272a]">SIMD-Chunked</span>
                <span className="px-2 py-1 text-xs bg-[#141419] rounded border border-[#27272a]">5.6M vec/s</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Benchmark Section */}
      <section id="benchmark" className="py-20 px-6 bg-[#0e0e13]">
        <div className="max-w-6xl mx-auto">
          <div className="text-center mb-12">
            <span className="mono-label text-[var(--accent)]">Live Benchmark</span>
            <h2 className="text-3xl md:text-4xl font-bold mt-4 mb-4">Real Performance Comparison</h2>
            <p className="text-zinc-400 max-w-xl mx-auto">
              768-dimensional vectors (OpenAI text-embedding-3-small size). All benchmarks run on the same hardware with 99%+ recall.
            </p>
          </div>
          <BenchmarkRunner />
        </div>
      </section>

      {/* Code Example */}
      <section className="py-20 px-6">
        <div className="max-w-6xl mx-auto">
          <div className="text-center mb-12">
            <span className="mono-label text-[var(--accent)]">Quick Start</span>
            <h2 className="text-3xl md:text-4xl font-bold mt-4">Simple API</h2>
          </div>

          <div className="bg-[#141419] rounded-xl overflow-hidden border border-[#27272a]">
            <div className="flex items-center gap-2 px-4 py-3 bg-[#1a1a1f] border-b border-[#27272a]">
              <div className="w-3 h-3 rounded-full bg-red-500" />
              <div className="w-3 h-3 rounded-full bg-yellow-500" />
              <div className="w-3 h-3 rounded-full bg-green-500" />
              <span className="ml-3 text-xs text-zinc-500 font-mono">example.rs</span>
            </div>
            <pre className="p-6 overflow-x-auto text-sm">
              <code className="font-mono text-zinc-300">
{`use vector_core::index::emergent::{EmergentConfig, EmergentIndex};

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
              </code>
            </pre>
          </div>
        </div>
      </section>

      {/* CTA */}
      <section className="py-24 px-6 bg-[#0e0e13]">
        <div className="max-w-2xl mx-auto text-center glass-card p-12">
          <h2 className="text-3xl font-bold mb-4">Ready to evolve your search?</h2>
          <p className="text-zinc-400 mb-8">Get started with EmergentDB in minutes. Open source and free to use.</p>
          <a href="/docs" className="inline-flex items-center justify-center px-6 py-3 rounded-full bg-[var(--accent)] text-[#09090B] font-semibold text-sm transition-all duration-200 hover:shadow-[0_0_24px_rgba(204,255,0,0.25)] active:scale-95">
            Read the Docs
          </a>
        </div>
      </section>
    </div>
  );
}
