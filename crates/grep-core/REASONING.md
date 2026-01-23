# EmergentBM25: Design Reasoning & Architecture Decisions

## Why BM25 in a Vector Database?

EmergentDB is a vector database, but real-world retrieval needs **both** semantic and lexical search:

| Query Type | Best Method | Example |
|------------|-------------|---------|
| Semantic | Vector search | "authentication failure handling" |
| Exact match | BM25/lexical | "class AuthError" |
| Code search | BM25 + trigrams | "fn async_connect" |
| Hybrid | BM25 + Vector | "how does login work" |

BM25 catches what vectors miss: exact identifiers, error codes, function names, API routes. The combination (HybridSearch) gives >95% coverage on real code search tasks.

---

## Architecture: Why Quality-Diversity for BM25?

### The Problem with One-Size-Fits-All

Traditional BM25 engines (Lucene, Tantivy) use a single configuration:
- Fixed k1=1.2, b=0.75
- One scoring algorithm (Block-Max WAND or MAXSCORE)
- Same approach for 100 docs or 100M docs

But optimal BM25 strategy varies dramatically by workload:

```
100 files:    Linear scan beats any index (index build > search time)
5,000 files:  Impact-ordered with early termination is optimal
50,000 files: Block-Max WAND with document reordering wins
5M files:     Compressed postings + graph bisection required
```

### The Solution: MAP-Elites for Discrete Strategies

EmergentBM25 pre-computes **12 elite configurations** across a behavior space:

```
┌─────────────────────────────────────────────┐
│           BM25 Elite Behavior Space          │
│                                             │
│  Speed ──►                                  │
│  │  ┌──────┐  ┌──────────┐  ┌──────────┐  │
│  │  │speed │  │ quantum  │  │  pisa    │  │
│  │  │demon │  │  speed   │  │  turbo   │  │
│  │  └──────┘  └──────────┘  └──────────┘  │
│  │                                         │
│  │  ┌──────┐  ┌──────────┐  ┌──────────┐  │
│  ▼  │memory│  │ balanced │  │  pisa    │  │
│     │miser │  │          │  │ balanced │  │
│  Q  └──────┘  └──────────┘  └──────────┘  │
│  u                                         │
│  a  ┌──────┐  ┌──────────┐  ┌──────────┐  │
│  l  │fuzzy │  │precision │  │  large   │  │
│  i  │ngram │  │  king    │  │ corpus   │  │
│  t  └──────┘  └──────────┘  └──────────┘  │
│  y                                         │
└─────────────────────────────────────────────┘
```

The `EmergentBM25` auto-selector uses a decision tree to pick the optimal elite in O(1):

```rust
match (doc_count, query_type, repeated_queries) {
    (0..=500, NL, _) => "speed_demon",
    (0..=500, Code, _) => "quantum_code",
    (501..=5000, NL, _) => "quantum_speed",
    (501..=5000, Code, _) => "quantum_code",
    (5001..=50000, _, false) => "pisa_balanced",
    (5001..=50000, _, true) => "large_corpus",
    _ => "pisa_turbo",
}
```

---

## Scoring Mode Evolution: v1 → v4

### v1: Foundation (TAAT, DAAT, BlockMax)

**Decision**: Implement all three classical approaches as switchable modes.

**Reasoning**: Different scoring modes excel at different query/corpus combinations:
- **TAAT (Term-At-A-Time)**: Process one term completely before the next. Best for short queries on small corpora. Memory-efficient (one pass per term).
- **DAAT (Document-At-A-Time)**: Process all terms for each document. Better for long queries but requires intersection.
- **BlockMax WAND**: Divide posting lists into blocks, store max scores per block. Skip blocks that can't beat current threshold.

**Outcome**: TAAT fastest for our workloads. BlockMax WAND shows benefit at 5K+ docs.

### v2: Hardware Optimization (FxHash, Norms, SIMD)

**Decision**: Replace std HashMap with FxHashMap, precompute document norms, add NEON SIMD.

**Reasoning**:
- `FxHashMap`: Uses the Fx hash (from rustc compiler). For integer keys (DocId = u32), it's 2-3x faster than SipHash because it skips DOS protection we don't need.
- **Precomputed norms**: BM25's denominator `(1 - b + b * dl/avgdl)` is constant per document. Computing it once during build saves a division + multiplication per scoring call.
- **NEON SIMD**: ARM's 128-bit SIMD processes 4 postings simultaneously. The inner loop becomes:

```rust
// Score 4 postings at once using NEON
let tf_vec = vld1q_f32(&[p0.tf, p1.tf, p2.tf, p3.tf]);
let norm_vec = vld1q_f32(&[norm0, norm1, norm2, norm3]);
let scores = vfmaq_f32(base, tf_vec, vdivq_f32(k1_plus_1, vaddq_f32(tf_vec, k1_norm)));
```

**Outcome**: 2.7x speedup over v1. Reached 1M QPS on local benchmark.

### v3: Algorithmic Innovation (Quantized, MaxScore, DocReorder)

**Decision**: Pre-compute BM25 scores as u8 integers at build time.

**Reasoning**: The critical insight is that BM25 score for a (term, document) pair is **deterministic** once the index is built. We can:
1. Compute the exact BM25 contribution at index build time
2. Quantize to u8 (256 levels) with minimal precision loss
3. During search, the inner loop becomes **integer addition** (no floating point)

```rust
// v2: floating point per scoring call
let score = idf * (tf * (k1 + 1.0)) / (tf + k1 * norm);

// v3: pre-computed, just add u8
let score = quantized_scores[term][doc] as u8;
total += score;  // integer addition!
```

**MaxScore Algorithm**: Partition terms by their maximum possible contribution:
- **Essential terms**: Can change which docs are in top-k (high max score)
- **Non-essential terms**: Cannot change top-k alone (low max score)
- Skip non-essential terms for documents already below threshold

**Document Reordering**: Group documents by their dominant term for cache locality.

**Outcome**: MaxScore provides diminishing returns on short NQ queries (overhead > benefit). Quantized scoring became the speed king.

### v4: PISA-Grade (Impact-Ordered, VarByte, Parallel)

**Decision**: Implement PISA's core innovation - impact-ordered posting lists.

**Reasoning**: Traditional posting lists are sorted by doc_id:
```
term "error": [(doc=1, score=0.8), (doc=5, score=0.2), (doc=9, score=0.9), ...]
```

Impact-ordered lists group by score, highest first:
```
term "error":
  Block(impact=0.9): [doc=9, doc=42, doc=77]  ← process first
  Block(impact=0.8): [doc=1, doc=15]
  Block(impact=0.2): [doc=5, doc=100, ...]     ← skip if threshold > 0.2
```

This enables **double early termination**:
1. **Within-term**: If current block's max impact + remaining terms' upper bounds < threshold → skip rest of this term
2. **Across-terms**: Process terms from highest upper bound to lowest. When a term's upper bound alone can't beat threshold → skip all remaining terms

**VarByte Compression**: Encode doc_id gaps as variable-length bytes:
- Gap < 128: 1 byte (most common case for popular terms)
- Gap < 16384: 2 bytes
- Larger: 3-4 bytes
- Reduces posting list memory 2-3x → better cache utilization

**Parallel Query Execution**: Use rayon to score query terms in parallel:
- Each term's posting list is independent
- Merge per-term score maps at the end
- Only beneficial for 10K+ doc corpora (thread spawn overhead)

**Outcome**: Impact-ordered scoring **doubled** NQ throughput (10.8K → 23.4K QPS). VarByte helps cache (pisa_balanced beats pisa_turbo). Parallel is slower for <5K docs.

---

## Key Design Decisions

### 1. Why FxHashMap over Vec for score accumulation?

Considered alternatives:
- `Vec<f32>` indexed by doc_id: O(1) access but wastes memory for sparse results
- `BTreeMap`: Sorted but 3-5x slower than hash map
- `FxHashMap<u32, f32>`: Best balance - O(1) amortized, only allocates for matching docs

Decision: FxHashMap. For typical queries hitting 1-10% of docs, it uses 10-100x less memory than a full Vec.

### 2. Why not Elias-Fano?

Elias-Fano encoding is theoretically optimal for sorted integer sequences (posting lists). It achieves ~2 bits per element overhead vs VarByte's ~8-16 bits.

We chose VarByte because:
- Simpler implementation (no bit manipulation)
- Faster decode on modern CPUs (byte-aligned operations)
- The memory savings from Elias-Fano matter less for our corpus sizes
- VarByte is sufficient for the cache benefit we need

For Wikipedia-scale (5M docs), Elias-Fano would be worth implementing.

### 3. Why impact-ordered over traditional WAND?

Traditional Block-Max WAND (BMW) still processes postings in doc_id order. It skips blocks but evaluates documents sequentially.

Impact-ordered processing has a key advantage: **the first documents you score are the highest-scoring ones**. This means:
- Threshold increases rapidly (first few docs are likely in top-k)
- More aggressive early termination kicks in sooner
- For top-10 queries, you typically only evaluate 5-20% of the posting list

The tradeoff: Impact-ordered requires more memory (one list per quantized impact level) and more build time. Worth it for medium+ corpora.

### 4. Why per-term parallelism (not per-query)?

Options for parallelism:
1. **Per-query**: Multiple queries run in parallel (trivial, application-level)
2. **Per-term**: For a single query, score each term's posting list on a separate thread
3. **Per-block**: Within a single term, process blocks in parallel

We chose per-term because:
- Query terms are independent (no synchronization needed during scoring)
- Merge step is simple (combine score hashmaps)
- Rayon's work-stealing handles imbalanced term lengths
- Per-block has too much synchronization overhead

Result: Beneficial for 10K+ docs with 3+ query terms. Slower for small corpora due to thread spawn cost.

### 5. Why 12 elites (not 100)?

MAP-Elites typically uses large archives. We pre-compute only 12 elites because:
- Each elite targets a specific workload niche (small/medium/large x code/NL/exact)
- More elites = more build time (each builds its own index structures)
- The decision tree selector runs in O(1) regardless of archive size
- 12 covers all practical combinations of (corpus_size x query_type x repetition)

The current elites are: speed_demon, balanced, precision_king, memory_miser, code_search, fuzzy_ngram, large_corpus, quantum_speed, quantum_code, pisa_turbo, pisa_balanced, pisa_parallel.

---

## Lessons Learned

1. **Wrong strategy = 18x slower**: Using trigram+BM25 indexing on a 100-file repo is catastrophically wasteful. The index build time alone exceeds total brute-force search time.

2. **Hardware matters more than algorithms at small scale**: For <1000 docs, NEON SIMD on the raw posting list beats any clever skip/prune algorithm. The algorithms shine at 5K+ docs.

3. **Quantized scores are free performance**: Pre-computing BM25 as u8 eliminates ALL floating-point from the search inner loop. The precision loss (256 levels) is imperceptible for ranking.

4. **VarByte helps through cache, not memory**: The 2-3x memory reduction from VarByte compression matters less for memory (we have plenty) and more for L1/L2 cache utilization. Smaller posting lists = fewer cache misses.

5. **Parallel is not always faster**: Thread spawn overhead (~10us on macOS) dominates when queries take <5us. Only use parallelism when per-term work exceeds thread overhead.

6. **Impact-ordered is the real breakthrough**: Of all v1-v4 techniques, impact-ordered scoring provided the largest single improvement on medium corpora (2.2x on NQ). It's PISA's key innovation for good reason.

---

## Future Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    EmergentBM25 v5 (planned)                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐  ┌────────────────┐  ┌───────────────────┐  │
│  │ Recursive    │  │ Elias-Fano     │  │ Wikipedia-Scale   │  │
│  │ Graph        │  │ Compression    │  │ Validation        │  │
│  │ Bisection    │  │ (2-bit/elem)   │  │ (5M docs)         │  │
│  └──────────────┘  └────────────────┘  └───────────────────┘  │
│                                                                  │
│  Current: 27,412 QPS @ 5K docs                                  │
│  Target:  5,000+ QPS @ 5M docs (competitive with PISA)          │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```
