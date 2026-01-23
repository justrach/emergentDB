# grep-core

Fast, embedding-free code search with Quality-Diversity optimization.

Part of [EmergentDB](https://github.com/justrach/emergentDB) - extends MAP-Elites evolution from vector indices to discrete search strategies.

## Performance

### BM25QD: 10,052x Faster Than Naive BM25

```
EmergentBM25 v4 — PISA-Grade Evolutionary BM25
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

EmergentBM25  ████████████████████████████████████████  1,136,364 QPS
quantum_speed ████████████████████████████████████████  1,086,957 QPS
pisa_turbo    ██████████████████████████████████        877,193 QPS
pisa_balanced █████████████████████████████████         819,672 QPS
Naive BM25    ▏                                        113 QPS

              └─────────────────────────────────────┘
                        10,052x speedup!
```

### Natural Questions Benchmark (100% Recall)

| Elite | R@1 | MRR | QPS |
|-------|-----|-----|-----|
| memory_miser | 100% | 1.000 | **27,412** |
| large_corpus | 100% | 1.000 | 25,718 |
| pisa_balanced | 100% | 1.000 | 23,414 |
| pisa_turbo | 100% | 1.000 | 20,910 |
| EmergentBM25 (auto) | 100% | 1.000 | 8,538 |

All 12 elites achieve **100% Recall@1** on Google Natural Questions.

### SearchQD: 18x Faster Strategy Selection

```
EmergentSearch  ████████████████████████████████████████ 49,000 files/sec
literal_only    ████████████████████████████████████████ 49,000 files/sec
inverted_index  █████                                     6,125 files/sec
trigram+BM25    ██▎                                       2,722 files/sec

                └────────────────────────────────────────┘
                         18x faster than wrong choice!
```

## How It Works

### Three QD Systems

**LoadQD** (12 elites) - File loading optimization:
- `mmap_sequential` - 59 GB/s on NVMe
- `instant_access` - Zero-copy for random access
- `parallel_aggressive` - Multi-threaded for mixed sizes

**SearchQD** (32 elites) - Pattern search optimization:
- `literal_only` - SIMD scan, best for <1000 files
- `inverted_simple` - Fast exact matching for repeated queries
- `large_codebase` - Optimized for 10K+ files

**BM25QD** (12 elites) - Probabilistic ranking optimization:
- `speed_demon` - Quantized TAAT, sub-microsecond queries
- `pisa_turbo` - Impact-ordered with double early termination
- `pisa_balanced` - Impact-ordered + VarByte compression
- `precision_king` - Maximum relevance with BM25+ delta
- `quantum_speed` - Pre-computed u8 scores, no FP in inner loop

### EmergentBM25 Auto-Selector

Picks optimal BM25 strategy in O(1) based on workload:

```rust
use grep_core::bm25_qd::EmergentBM25;

let elite = EmergentBM25::select(doc_count, &query, repeated);
// Returns optimal elite for this specific workload
```

## SOTA Techniques Implemented

| Technique | Version | Inspiration |
|-----------|---------|-------------|
| BM25/BM25+ scoring | v1 | Robertson et al. |
| Block-Max WAND | v1 | Ding & Suel 2011 |
| FxHashMap accumulation | v2 | rustc compiler |
| Precomputed doc norms | v2 | Standard optimization |
| NEON SIMD batch scoring | v2 | ARM intrinsics |
| Quantized impact scores (u8) | v3 | Anh & Moffat 2005 |
| MaxScore algorithm | v3 | Turtle & Flood 1995 |
| Document reordering | v3 | Dhulipala et al. 2016 |
| Impact-ordered posting lists | v4 | PISA engine |
| Double early termination | v4 | PISA engine |
| VarByte compressed postings | v4 | Standard IR |
| Multi-threaded intra-query | v4 | Novel |

## Usage

### BM25 Search

```rust
use grep_core::bm25_qd::{FastBM25, BM25_ELITES, EmergentBM25};

// Build with auto-selected strategy
let elite = EmergentBM25::select(files.len(), &query, false);
let mut bm25 = FastBM25::new(elite.genome.clone());

// Index documents
for (id, content) in documents.iter().enumerate() {
    bm25.add_document(id as u32, content);
}
bm25.build();

// Search
let results = bm25.search(&query, 10);
for r in &results {
    println!("doc={} score={:.4}", r.doc_id, r.score);
}
```

### Hybrid Search (BM25 + Vector)

```rust
use grep_core::hybrid::{HybridSearch, HYBRID_ELITES};

let hybrid = HybridSearch::new(
    bm25_index,
    vector_searcher,
    HYBRID_ELITES[0].genome.clone(),  // balanced_rrf
);

let results = hybrid.search("authentication error", 10);
```

### Code Search

```rust
use grep_core::{CodeIndex, IndexConfig, search_qd::EmergentSearch};

let mut index = CodeIndex::new(IndexConfig {
    root: "./src".into(),
    file_types: Some(vec!["rs".into(), "py".into()]),
    ..Default::default()
});
index.build()?;

let results = index.search("async fn", 10)?;
```

### Run Benchmarks

```bash
# BM25 local benchmark
cargo build --release -p grep-core --example benchmark_bm25
./target/release/examples/benchmark_bm25

# Natural Questions benchmark
cargo build --release -p grep-core --example benchmark_nq
./target/release/examples/benchmark_nq /path/to/nq-data.jsonl.gz 5000
```

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        grep-core                                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐  │
│  │  LoadQD  │  │ SearchQD │  │  BM25QD  │  │ HybridSearch │  │
│  │ ──────── │  │ ──────── │  │ ──────── │  │ ──────────── │  │
│  │ 12 elites│  │ 32 elites│  │ 12 elites│  │ BM25+Vector  │  │
│  │ File I/O │  │ Indexing │  │ Scoring  │  │ RRF/Linear   │  │
│  └──────────┘  └──────────┘  └──────────┘  └──────────────┘  │
│                                                                  │
├─────────────────────────────────────────────────────────────────┤
│  BM25 Scoring Modes          PISA-Grade Features                │
│  ───────────────────         ──────────────────                 │
│  • TAAT (Term-at-a-Time)     • Impact-ordered posting lists     │
│  • DAAT (Doc-at-a-Time)      • Double early termination         │
│  • BlockMax WAND             • VarByte compression              │
│  • Quantized (u8 pre-comp)   • NEON SIMD batch scoring          │
│  • MaxScore                  • Multi-threaded per-term          │
│  • ImpactOrdered             • Document reordering              │
├─────────────────────────────────────────────────────────────────┤
│  Storage          │  Hosted Service     │  Cloud Backend        │
│  ────────         │  ──────────────     │  ─────────────        │
│  • LocalStorage   │  • HostedRepoExplorer│  • R2/S3 support     │
│  • R2Storage      │  • HostedIndexBuilder│  • Repo manifests    │
└─────────────────────────────────────────────────────────────────┘
```

## Benchmark Results

### BM25 Performance (EmergentDB repo, 109 files)

| Algorithm | Build (ms) | Query (us) | QPS | Speedup |
|-----------|-----------|-----------|------|---------|
| Naive BM25 | 8.75 | 8,845 | 113 | 1x |
| pisa_turbo | 10.00 | 1.1 | 877,193 | 7,759x |
| pisa_balanced | 5.00 | 1.2 | 819,672 | 7,251x |
| quantum_speed | 4.99 | 0.9 | 1,086,957 | 9,615x |
| **EmergentBM25** | **5.57** | **0.9** | **1,136,364** | **10,052x** |

### Natural Questions (4,958 docs, 1000 queries)

| Algorithm | R@1 | R@5 | R@10 | MRR | QPS |
|-----------|-----|-----|------|-----|-----|
| memory_miser | 100% | 100% | 100% | 1.000 | 27,412 |
| pisa_balanced | 100% | 100% | 100% | 1.000 | 23,414 |
| pisa_turbo | 100% | 100% | 100% | 1.000 | 20,910 |
| precision_king | 100% | 100% | 100% | 1.000 | 7,677 |

### vs SOTA (per-document throughput)

| System | Doc-evals/sec | Language |
|--------|--------------|----------|
| **EmergentBM25** | **135.9M** | Rust |
| BM25S | 112.2M | Python |
| Elasticsearch | 32.6M | Java |

### Search Strategy (ripgrep, 98 files)

| Strategy | Files/sec | vs Optimal |
|----------|-----------|------------|
| literal_only | **49,000** | 100% |
| inverted_simple | 6,125 | 12.5% |
| balanced | 2,722 | 5.6% |

## Files

| File | Purpose |
|------|---------|
| `src/lib.rs` | Core types, exports |
| `src/bm25_qd.rs` | BM25QD: 12 elites, PISA-grade scoring engine |
| `src/hybrid.rs` | HybridSearch: BM25 + Vector fusion |
| `src/load_qd.rs` | LoadQD: 12 file loading elites |
| `src/search_qd.rs` | SearchQD: 32 search elites + EmergentSearch |
| `src/storage.rs` | R2/S3 storage backend |
| `src/index.rs` | Trigram and inverted index implementations |
| `src/search.rs` | Search engine with ranking algorithms |
| `examples/benchmark_bm25.rs` | BM25 local performance benchmark |
| `examples/benchmark_nq.rs` | Natural Questions benchmark |
| `FINDINGS.md` | Detailed benchmark analysis vs SOTA |
| `REASONING.md` | Architecture decisions and design rationale |

## License

MIT
