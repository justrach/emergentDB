export default function DocsPage() {
  return (
    <div className="bg-[#09090B]">
      <section className="py-20 px-6">
        <div className="max-w-4xl mx-auto">
          <div className="mb-12">
            <span className="mono-label text-[var(--accent)]">Documentation</span>
            <h1 className="text-4xl md:text-5xl font-bold mt-4 mb-4">Getting Started</h1>
            <p className="text-zinc-400 text-lg">
              EmergentDB is a self-optimizing vector database written in Rust. Get up and running in minutes.
            </p>
          </div>

          {/* Quick Start */}
          <div className="space-y-12">
            <div>
              <h2 className="text-2xl font-bold mb-4 flex items-center gap-3">
                <span className="w-8 h-8 rounded-lg bg-[var(--accent)]/20 flex items-center justify-center text-sm text-[var(--accent)] font-mono">1</span>
                Build &amp; Run
              </h2>
              <div className="bg-[#141419] rounded-xl overflow-hidden border border-[#27272a]">
                <div className="flex items-center gap-2 px-4 py-3 bg-[#1a1a1f] border-b border-[#27272a]">
                  <div className="w-3 h-3 rounded-full bg-red-500" />
                  <div className="w-3 h-3 rounded-full bg-yellow-500" />
                  <div className="w-3 h-3 rounded-full bg-green-500" />
                  <span className="ml-3 text-xs text-zinc-500 font-mono">terminal</span>
                </div>
                <pre className="p-6 overflow-x-auto text-sm">
                  <code className="font-mono text-zinc-300">
{`# Clone and build
git clone https://github.com/justrach/emergentDB.git
cd emergentDB
cargo build --release

# Start the server (in-memory mode)
cargo run --release -p api-server

# With persistence (vectors survive restart)
DATA_DIR=./data cargo run --release -p api-server

# Custom port and dimension
PORT=8080 VECTOR_DIM=768 DATA_DIR=./mydata cargo run --release -p api-server`}
                  </code>
                </pre>
              </div>
            </div>

            <div>
              <h2 className="text-2xl font-bold mb-4 flex items-center gap-3">
                <span className="w-8 h-8 rounded-lg bg-[var(--accent)]/20 flex items-center justify-center text-sm text-[var(--accent)] font-mono">2</span>
                Insert Vectors
              </h2>
              <div className="bg-[#141419] rounded-xl overflow-hidden border border-[#27272a]">
                <div className="flex items-center gap-2 px-4 py-3 bg-[#1a1a1f] border-b border-[#27272a]">
                  <div className="w-3 h-3 rounded-full bg-red-500" />
                  <div className="w-3 h-3 rounded-full bg-yellow-500" />
                  <div className="w-3 h-3 rounded-full bg-green-500" />
                  <span className="ml-3 text-xs text-zinc-500 font-mono">terminal</span>
                </div>
                <pre className="p-6 overflow-x-auto text-sm">
                  <code className="font-mono text-zinc-300">
{`# Insert a single vector
curl -X POST http://localhost:3000/vectors/insert \\
  -H "Content-Type: application/json" \\
  -d '{
    "id": 1,
    "vector": [0.1, 0.2, 0.3, ...],
    "metadata": {"source": "document.pdf"}
  }'

# Batch insert
curl -X POST http://localhost:3000/vectors/batch_insert \\
  -H "Content-Type: application/json" \\
  -d '{
    "vectors": [
      {"id": 1, "vector": [...], "metadata": {}},
      {"id": 2, "vector": [...], "metadata": {}}
    ]
  }'`}
                  </code>
                </pre>
              </div>
            </div>

            <div>
              <h2 className="text-2xl font-bold mb-4 flex items-center gap-3">
                <span className="w-8 h-8 rounded-lg bg-[var(--accent)]/20 flex items-center justify-center text-sm text-[var(--accent)] font-mono">3</span>
                Search
              </h2>
              <div className="bg-[#141419] rounded-xl overflow-hidden border border-[#27272a]">
                <div className="flex items-center gap-2 px-4 py-3 bg-[#1a1a1f] border-b border-[#27272a]">
                  <div className="w-3 h-3 rounded-full bg-red-500" />
                  <div className="w-3 h-3 rounded-full bg-yellow-500" />
                  <div className="w-3 h-3 rounded-full bg-green-500" />
                  <span className="ml-3 text-xs text-zinc-500 font-mono">terminal</span>
                </div>
                <pre className="p-6 overflow-x-auto text-sm">
                  <code className="font-mono text-zinc-300">
{`# k-NN search
curl -X POST http://localhost:3000/vectors/search \\
  -H "Content-Type: application/json" \\
  -d '{
    "query": [0.1, 0.2, 0.3, ...],
    "k": 5
  }'

# Response:
# {
#   "results": [
#     {"id": 42, "score": 0.8521},
#     {"id": 17, "score": 0.7834}
#   ],
#   "latency_ms": 1
# }`}
                  </code>
                </pre>
              </div>
            </div>

            {/* Rust Library API */}
            <div>
              <h2 className="text-2xl font-bold mb-6 border-t border-[#27272a] pt-12">Rust Library API</h2>
              <p className="text-zinc-400 mb-6">
                Use EmergentDB directly as a Rust crate for maximum performance.
              </p>
              <div className="bg-[#141419] rounded-xl overflow-hidden border border-[#27272a]">
                <div className="flex items-center gap-2 px-4 py-3 bg-[#1a1a1f] border-b border-[#27272a]">
                  <div className="w-3 h-3 rounded-full bg-red-500" />
                  <div className="w-3 h-3 rounded-full bg-yellow-500" />
                  <div className="w-3 h-3 rounded-full bg-green-500" />
                  <span className="ml-3 text-xs text-zinc-500 font-mono">main.rs</span>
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

// Search — now 44-193x faster
let results = index.search(&query, 10)?;`}
                  </code>
                </pre>
              </div>
            </div>

            {/* Configuration Presets */}
            <div>
              <h2 className="text-2xl font-bold mb-6">Configuration Presets</h2>
              <div className="bg-[#141419] rounded-xl overflow-hidden border border-[#27272a]">
                <div className="flex items-center gap-2 px-4 py-3 bg-[#1a1a1f] border-b border-[#27272a]">
                  <div className="w-3 h-3 rounded-full bg-red-500" />
                  <div className="w-3 h-3 rounded-full bg-yellow-500" />
                  <div className="w-3 h-3 rounded-full bg-green-500" />
                  <span className="ml-3 text-xs text-zinc-500 font-mono">config.rs</span>
                </div>
                <pre className="p-6 overflow-x-auto text-sm">
                  <code className="font-mono text-zinc-300">
{`// Maximum search speed (default)
EmergentConfig::search_first()
// Weights: 50% recall, 40% speed, 5% memory, 5% build

// Balanced (equal weight to all objectives)
EmergentConfig::balanced()

// Memory-constrained environments
EmergentConfig::memory_efficient()

// Fast ingestion priority
EmergentConfig::fast_ingest()`}
                  </code>
                </pre>
              </div>
            </div>

            {/* REST API Reference */}
            <div>
              <h2 className="text-2xl font-bold mb-6 border-t border-[#27272a] pt-12">REST API Reference</h2>
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-[#27272a]">
                      <th className="text-left py-3 px-4 font-semibold text-zinc-300">Method</th>
                      <th className="text-left py-3 px-4 font-semibold text-zinc-300">Path</th>
                      <th className="text-left py-3 px-4 font-semibold text-zinc-300">Description</th>
                    </tr>
                  </thead>
                  <tbody className="text-zinc-400">
                    <tr className="border-b border-[#27272a]/50">
                      <td className="py-3 px-4"><code className="text-[var(--accent)] font-mono text-xs">GET</code></td>
                      <td className="py-3 px-4 font-mono text-xs">/health</td>
                      <td className="py-3 px-4">Health check</td>
                    </tr>
                    <tr className="border-b border-[#27272a]/50">
                      <td className="py-3 px-4"><code className="text-[var(--accent)] font-mono text-xs">POST</code></td>
                      <td className="py-3 px-4 font-mono text-xs">/vectors/search</td>
                      <td className="py-3 px-4">k-NN vector search</td>
                    </tr>
                    <tr className="border-b border-[#27272a]/50">
                      <td className="py-3 px-4"><code className="text-[var(--accent)] font-mono text-xs">POST</code></td>
                      <td className="py-3 px-4 font-mono text-xs">/vectors/insert</td>
                      <td className="py-3 px-4">Insert single vector</td>
                    </tr>
                    <tr className="border-b border-[#27272a]/50">
                      <td className="py-3 px-4"><code className="text-[var(--accent)] font-mono text-xs">POST</code></td>
                      <td className="py-3 px-4 font-mono text-xs">/vectors/batch_insert</td>
                      <td className="py-3 px-4">Bulk insert vectors</td>
                    </tr>
                    <tr className="border-b border-[#27272a]/50">
                      <td className="py-3 px-4"><code className="text-[var(--accent)] font-mono text-xs">POST</code></td>
                      <td className="py-3 px-4 font-mono text-xs">/ingest</td>
                      <td className="py-3 px-4">Ingest document with embedding</td>
                    </tr>
                    <tr className="border-b border-[#27272a]/50">
                      <td className="py-3 px-4"><code className="text-[var(--accent)] font-mono text-xs">POST</code></td>
                      <td className="py-3 px-4 font-mono text-xs">/ingest/batch</td>
                      <td className="py-3 px-4">Batch ingest documents</td>
                    </tr>
                    <tr className="border-b border-[#27272a]/50">
                      <td className="py-3 px-4"><code className="text-[var(--accent)] font-mono text-xs">GET</code></td>
                      <td className="py-3 px-4 font-mono text-xs">/ingest/stats</td>
                      <td className="py-3 px-4">Get ingestion statistics</td>
                    </tr>
                    <tr className="border-b border-[#27272a]/50">
                      <td className="py-3 px-4"><code className="text-[var(--accent)] font-mono text-xs">POST</code></td>
                      <td className="py-3 px-4 font-mono text-xs">/qd/evolve</td>
                      <td className="py-3 px-4">Run MAP-Elites evolution</td>
                    </tr>
                    <tr>
                      <td className="py-3 px-4"><code className="text-[var(--accent)] font-mono text-xs">POST</code></td>
                      <td className="py-3 px-4 font-mono text-xs">/tools/call</td>
                      <td className="py-3 px-4">LLM tool interface</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>

            {/* Precomputed Configurations */}
            <div>
              <h2 className="text-2xl font-bold mb-4">Precomputed Configurations</h2>
              <p className="text-zinc-400 mb-6">
                Skip evolution entirely with pre-tuned configurations for common dataset sizes.
              </p>
              <div className="bg-[#141419] rounded-xl overflow-hidden border border-[#27272a]">
                <div className="flex items-center gap-2 px-4 py-3 bg-[#1a1a1f] border-b border-[#27272a]">
                  <div className="w-3 h-3 rounded-full bg-red-500" />
                  <div className="w-3 h-3 rounded-full bg-yellow-500" />
                  <div className="w-3 h-3 rounded-full bg-green-500" />
                  <span className="ml-3 text-xs text-zinc-500 font-mono">precomputed.rs</span>
                </div>
                <pre className="p-6 overflow-x-auto text-sm">
                  <code className="font-mono text-zinc-300">
{`use vector_core::{PrecomputedElitesGrid, EmergentIndex, EmergentConfig};

let mut index = EmergentIndex::new(EmergentConfig::fast());

// Insert your vectors
for (id, embedding) in vectors {
    index.insert(id, embedding)?;
}

// Apply best configuration for your scale
let grid = PrecomputedElitesGrid::new();
let elite = grid.recommend(vectors.len(), "balanced");
index.apply_precomputed_elite(elite)?;

// Now search at 44μs with 100% recall
let results = index.search(&query, 10)?;`}
                  </code>
                </pre>
              </div>

              <div className="overflow-x-auto mt-6">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-[#27272a]">
                      <th className="text-left py-3 px-4 font-semibold text-zinc-300">Priority</th>
                      <th className="text-left py-3 px-4 font-semibold text-zinc-300">Parameters</th>
                      <th className="text-left py-3 px-4 font-semibold text-zinc-300">Expected Recall</th>
                      <th className="text-left py-3 px-4 font-semibold text-zinc-300">Best For</th>
                    </tr>
                  </thead>
                  <tbody className="text-zinc-400">
                    <tr className="border-b border-[#27272a]/50">
                      <td className="py-3 px-4 font-mono text-[var(--accent)]">speed</td>
                      <td className="py-3 px-4 font-mono text-xs">m=8, ef=50</td>
                      <td className="py-3 px-4">75-100%</td>
                      <td className="py-3 px-4">Low-latency apps</td>
                    </tr>
                    <tr className="border-b border-[#27272a]/50">
                      <td className="py-3 px-4 font-mono text-[var(--accent)]">balanced</td>
                      <td className="py-3 px-4 font-mono text-xs">m=16, ef=100</td>
                      <td className="py-3 px-4">92-100%</td>
                      <td className="py-3 px-4">General use</td>
                    </tr>
                    <tr className="border-b border-[#27272a]/50">
                      <td className="py-3 px-4 font-mono text-[var(--accent)]">accuracy</td>
                      <td className="py-3 px-4 font-mono text-xs">m=24, ef=200</td>
                      <td className="py-3 px-4">98-100%</td>
                      <td className="py-3 px-4">Precision-critical</td>
                    </tr>
                    <tr>
                      <td className="py-3 px-4 font-mono text-[var(--accent)]">max</td>
                      <td className="py-3 px-4 font-mono text-xs">m=48, ef=500</td>
                      <td className="py-3 px-4">99-100%</td>
                      <td className="py-3 px-4">Maximum quality</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>

            {/* Build Optimization */}
            <div>
              <h2 className="text-2xl font-bold mb-4 border-t border-[#27272a] pt-12">Platform Optimization</h2>
              <div className="bg-[#141419] rounded-xl overflow-hidden border border-[#27272a]">
                <div className="flex items-center gap-2 px-4 py-3 bg-[#1a1a1f] border-b border-[#27272a]">
                  <div className="w-3 h-3 rounded-full bg-red-500" />
                  <div className="w-3 h-3 rounded-full bg-yellow-500" />
                  <div className="w-3 h-3 rounded-full bg-green-500" />
                  <span className="ml-3 text-xs text-zinc-500 font-mono">terminal</span>
                </div>
                <pre className="p-6 overflow-x-auto text-sm">
                  <code className="font-mono text-zinc-300">
{`# Apple Silicon (M1/M2/M3/M4) — uses ARM NEON SIMD
RUSTFLAGS="-C target-cpu=apple-m1" cargo build --release

# x86 — uses AVX2 SIMD
RUSTFLAGS="-C target-cpu=native" cargo build --release

# Generic release
cargo build --release`}
                  </code>
                </pre>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
