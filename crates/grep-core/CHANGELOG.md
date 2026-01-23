# Changelog

## v4.0 - PISA-Grade Engine

### Added
- Impact-ordered posting lists with double early termination
- VarByte compressed posting lists (2-3x memory reduction)
- Multi-threaded intra-query parallelism (rayon per-term)
- 3 new PISA-grade elites: pisa_turbo, pisa_balanced, pisa_parallel
- PostingCompression and QueryParallelism genome parameters

### Performance
- NQ benchmark: 27,412 QPS (2.5x improvement over v3)
- Local benchmark: 1,136,364 QPS (10,052x over naive)
- All 12 elites maintain 100% Recall@1

## v3.0 - Quantized + MaxScore

### Added
- Quantized impact scores (u8 pre-computed, no FP in inner loop)
- MaxScore algorithm (essential/non-essential term partitioning)
- Document reordering (ByDominantTerm, Frequency)
- 2 new elites: quantum_speed, quantum_code

### Performance
- NQ benchmark: 10,836 QPS
- Local benchmark: 1,000,000 QPS (8,680x over naive)

## v2.0 - Hardware Optimization

### Added
- FxHashMap for 3-5x faster integer key hashing
- Precomputed document norms (eliminate per-query division)
- NEON SIMD batch scoring (4 postings per cycle on aarch64)

### Performance
- NQ benchmark: 10,800 QPS (2.7x over v1)
- Local benchmark: 1,041,667 QPS (8,537x over naive)

## v1.0 - Foundation

### Added
- BM25Genome: 15-parameter evolutionary genome
- FastBM25 engine with parallel tokenization
- TAAT, DAAT, BlockMax WAND scoring modes
- 8 precomputed elites: speed_demon, balanced, precision_king,
  memory_miser, code_search, fuzzy_ngram, large_corpus, maxscore_balanced
- EmergentBM25 auto-selector with query classification
- HybridSearch: BM25 + Vector fusion with 7 strategies
- Storage module: LocalStorage, R2/S3 backend

### Performance
- NQ benchmark: ~5,000 QPS
- Local benchmark: ~120,000 QPS (1,000x over naive)
