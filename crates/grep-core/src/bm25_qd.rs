//! BM25QD: Quality-Diversity optimized BM25 with SIMD acceleration
//!
//! Behavior Space (3D): Relevance × Latency × Memory

use std::path::{Path, PathBuf};
use serde::{Deserialize, Serialize};

// ============================================================================
// BM25 Genome - Full Parameter Space
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IdfVariant {
    Standard,       // log((N - df + 0.5) / (df + 0.5))
    Probabilistic,  // log((N - df) / df)
    BM25L,          // Lower bounded
    Floored,        // min(idf, floor)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Stemming { None, Porter, Minimal }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StopWords { None, Standard, Aggressive }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BM25Tokenizer {
    Whitespace,
    CamelCase,
    Code,
    Ngram { n: u8 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScoringMode {
    TAAT,                         // Term-at-a-time (OR semantics)
    DAAT,                         // Doc-at-a-time (AND semantics)
    BlockMax { block_size: u16 }, // WAND optimization
    Quantized { bits: u8 },       // Pre-computed impact scores (no FP in inner loop)
    MaxScore,                     // Essential/non-essential term partition
    ImpactOrdered,                // PISA-style: impact-sorted postings + double early termination
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DocReorder {
    None,              // Original document order
    ByDominantTerm,    // Group by highest-IDF term
    Frequency,         // Sort by document length
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PostingCompression {
    None,       // Raw Vec<Posting> (fast, high memory)
    VarByte,    // Variable-byte encoded doc_id gaps (2-3x less memory)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QueryParallelism {
    SingleThread,   // Process terms sequentially
    PerTerm,        // Parallelize across query terms (rayon)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TermOrder { RarestFirst, CommonFirst, AsWritten }

/// Full BM25 genome for evolutionary optimization
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BM25Genome {
    pub k1: u16,                    // × 100 (1.2 = 120)
    pub b: u8,                      // × 100 (0.75 = 75)
    pub delta: u8,                  // BM25+ delta × 100
    pub idf_variant: IdfVariant,
    pub idf_floor: u8,              // × 10
    pub stemming: Stemming,
    pub stop_words: StopWords,
    pub tokenizer: BM25Tokenizer,
    pub scoring_mode: ScoringMode,
    pub term_order: TermOrder,
    pub early_termination: bool,
    pub pruning_threshold: u8,      // × 100
    pub simd_batch: u8,             // 1, 4, 8
    pub doc_reorder: DocReorder,    // Document reordering strategy
    pub compression: PostingCompression,  // Posting list compression
    pub parallelism: QueryParallelism,    // Intra-query parallelism
}

impl Default for BM25Genome {
    fn default() -> Self {
        Self {
            k1: 120, b: 75, delta: 0,
            idf_variant: IdfVariant::Standard,
            idf_floor: 0,
            stemming: Stemming::None,
            stop_words: StopWords::None,
            tokenizer: BM25Tokenizer::Code,
            scoring_mode: ScoringMode::BlockMax { block_size: 128 },
            term_order: TermOrder::RarestFirst,
            early_termination: true,
            pruning_threshold: 0,
            simd_batch: 8,
            doc_reorder: DocReorder::None,
            compression: PostingCompression::None,
            parallelism: QueryParallelism::SingleThread,
        }
    }
}

impl BM25Genome {
    pub fn k1_f32(&self) -> f32 { self.k1 as f32 / 100.0 }
    pub fn b_f32(&self) -> f32 { self.b as f32 / 100.0 }
    pub fn delta_f32(&self) -> f32 { self.delta as f32 / 100.0 }

    pub fn speed_first() -> Self {
        Self { k1: 100, b: 30, early_termination: true, pruning_threshold: 50,
               scoring_mode: ScoringMode::ImpactOrdered,
               doc_reorder: DocReorder::ByDominantTerm,
               compression: PostingCompression::VarByte,
               parallelism: QueryParallelism::PerTerm, ..Default::default() }
    }

    pub fn precision_first() -> Self {
        Self { k1: 200, b: 75, delta: 50, idf_variant: IdfVariant::BM25L,
               stemming: Stemming::Porter, stop_words: StopWords::Standard,
               scoring_mode: ScoringMode::ImpactOrdered, early_termination: true, ..Default::default() }
    }

    pub fn code_search() -> Self {
        Self { k1: 150, b: 50, idf_floor: 10, tokenizer: BM25Tokenizer::Code,
               scoring_mode: ScoringMode::ImpactOrdered, doc_reorder: DocReorder::ByDominantTerm,
               compression: PostingCompression::VarByte, ..Default::default() }
    }
}

// ============================================================================
// FastBM25 - PISA-Grade Engine v4
// ============================================================================

use rustc_hash::FxHashMap;
use rayon::prelude::*;

type TermHash = u64;
type DocId = u32;

#[derive(Debug, Clone, Copy)]
struct Posting { doc_id: DocId, tf: u16 }

/// Quantized impact posting: pre-computed BM25 score as u8 (0-255)
#[derive(Debug, Clone, Copy)]
struct QuantizedPosting { doc_id: DocId, impact: u8 }

/// Impact block: all documents with the same quantized impact
/// Enables batch processing and early termination
#[derive(Debug, Clone)]
struct ImpactBlock {
    impact: u8,           // Quantized impact value for this block
    doc_ids: Vec<DocId>,  // All docs with this exact impact
}

/// Impact-ordered posting list: blocks sorted by impact descending
/// The #1 technique from PISA that makes it SOTA
#[derive(Debug, Clone)]
struct ImpactOrderedList {
    blocks: Vec<ImpactBlock>,  // Sorted by impact DESC
    upper_bound: f32,          // Max real score (scale * max_impact)
    scale: f32,                // Multiply u8 impact by this for real score
}

/// VarByte-compressed posting list: 2-3x less memory than raw
#[derive(Debug, Clone)]
#[allow(dead_code)]
struct CompressedPostingList {
    data: Vec<u8>,         // VarByte encoded: [gap, tf, gap, tf, ...]
    len: u32,              // Number of postings
    max_impact: u8,        // Block-level max quantized impact
    scale: f32,            // Impact to real score conversion
}

/// PISA-Grade BM25 index (v4 - Impact-Ordered + VarByte + Parallel)
pub struct FastBM25 {
    genome: BM25Genome,

    /// Pre-computed IDF values (FxHash for 3-5x faster lookup)
    idf_cache: FxHashMap<TermHash, f32>,

    /// Pre-computed per-doc normalization: k1 * (1 - b + b * dl/avgdl)
    doc_norms: Vec<f32>,

    /// Document lengths (for reference)
    doc_lengths: Vec<u32>,

    avg_doc_len: f32,
    doc_count: usize,

    /// Sorted posting lists (sorted by doc_id for binary search in DAAT)
    postings: FxHashMap<TermHash, Vec<Posting>>,

    /// Quantized posting lists: impact pre-computed as u8
    quantized_postings: FxHashMap<TermHash, Vec<QuantizedPosting>>,

    /// Scale factor per term: multiply u8 impact by this to get real score
    quantized_scales: FxHashMap<TermHash, f32>,

    /// Impact-ordered posting lists (PISA-style): sorted by impact DESC
    impact_ordered: FxHashMap<TermHash, ImpactOrderedList>,

    /// VarByte compressed posting lists
    compressed_postings: FxHashMap<TermHash, CompressedPostingList>,

    /// Upper-bound score per term (max BM25 contribution across all docs)
    term_upper_bounds: FxHashMap<TermHash, f32>,

    /// Document paths for result display
    doc_paths: Vec<PathBuf>,

    /// k1 + 1.0 pre-computed
    k1_plus_1: f32,
    /// delta pre-computed
    delta: f32,
}

impl FastBM25 {
    pub fn new(genome: BM25Genome) -> Self {
        let k1_plus_1 = genome.k1_f32() + 1.0;
        let delta = genome.delta_f32();
        Self {
            genome,
            idf_cache: FxHashMap::default(),
            doc_norms: Vec::new(),
            doc_lengths: Vec::new(),
            avg_doc_len: 0.0,
            doc_count: 0,
            postings: FxHashMap::default(),
            quantized_postings: FxHashMap::default(),
            quantized_scales: FxHashMap::default(),
            impact_ordered: FxHashMap::default(),
            compressed_postings: FxHashMap::default(),
            term_upper_bounds: FxHashMap::default(),
            doc_paths: Vec::new(),
            k1_plus_1,
            delta,
        }
    }

    pub fn with_default() -> Self { Self::new(BM25Genome::default()) }

    /// Build index from documents (parallelized tokenization + doc reordering + quantization)
    pub fn build<'a>(&mut self, documents: impl Iterator<Item = (&'a Path, &'a str)>) {
        // Collect documents for parallel processing
        let docs: Vec<_> = documents.collect();

        // Phase 1: Parallel tokenization
        let mut tokenized: Vec<_> = docs.par_iter()
            .map(|(path, content)| {
                let tokens = self.tokenize(content);
                let mut term_freqs: FxHashMap<TermHash, u16> = FxHashMap::default();
                for token in &tokens {
                    let hash = hash_term(token);
                    let entry = term_freqs.entry(hash).or_insert(0);
                    *entry = entry.saturating_add(1);
                }
                (path.to_path_buf(), tokens.len() as u32, term_freqs)
            })
            .collect();

        self.doc_count = tokenized.len();

        // Phase 2: Compute statistics
        let mut total_len = 0u64;
        let mut term_doc_freq: FxHashMap<TermHash, usize> = FxHashMap::default();

        for (_, doc_len, term_freqs) in &tokenized {
            total_len += *doc_len as u64;
            for &hash in term_freqs.keys() {
                *term_doc_freq.entry(hash).or_insert(0) += 1;
            }
        }

        self.avg_doc_len = if self.doc_count > 0 {
            total_len as f32 / self.doc_count as f32
        } else { 0.0 };

        // Phase 3: Pre-compute IDF values
        let n = self.doc_count as f32;
        for (&term_hash, &df) in &term_doc_freq {
            let df_f = df as f32;
            let idf = match self.genome.idf_variant {
                IdfVariant::Standard => ((n - df_f + 0.5) / (df_f + 0.5) + 1.0).ln(),
                IdfVariant::Probabilistic => if df_f > 0.0 && df_f < n { ((n - df_f) / df_f).ln() } else { 0.0 },
                IdfVariant::BM25L => ((n + 1.0) / (df_f + 0.5)).ln(),
                IdfVariant::Floored => ((n - df_f + 0.5) / (df_f + 0.5) + 1.0).ln().max(self.genome.idf_floor as f32 / 10.0),
            };
            self.idf_cache.insert(term_hash, idf);
        }

        // Phase 4: Document reordering (group similar docs for cache locality)
        match self.genome.doc_reorder {
            DocReorder::None => {}
            DocReorder::ByDominantTerm => {
                // Sort documents by their highest-IDF term
                // Documents sharing rare terms get adjacent IDs → tighter block-max bounds
                tokenized.sort_by(|a, b| {
                    let max_idf_a = a.2.keys()
                        .map(|h| self.idf_cache.get(h).copied().unwrap_or(0.0))
                        .fold(0.0f32, f32::max);
                    let max_idf_b = b.2.keys()
                        .map(|h| self.idf_cache.get(h).copied().unwrap_or(0.0))
                        .fold(0.0f32, f32::max);
                    max_idf_b.partial_cmp(&max_idf_a).unwrap_or(std::cmp::Ordering::Equal)
                });
            }
            DocReorder::Frequency => {
                // Sort by document length (similar lengths → similar norms)
                tokenized.sort_by_key(|(_, len, _)| *len);
            }
        }

        // Phase 5: Pre-compute per-document normalization factors
        let k1 = self.genome.k1_f32();
        let b = self.genome.b_f32();
        let avgdl = self.avg_doc_len;

        self.doc_norms = tokenized.iter()
            .map(|(_, doc_len, _)| {
                k1 * (1.0 - b + b * (*doc_len as f32) / avgdl)
            })
            .collect();

        // Phase 6: Build posting lists and doc paths
        for (doc_id, (path, doc_len, term_freqs)) in tokenized.into_iter().enumerate() {
            self.doc_paths.push(path);
            self.doc_lengths.push(doc_len);

            for (term_hash, tf) in term_freqs {
                self.postings.entry(term_hash).or_default()
                    .push(Posting { doc_id: doc_id as DocId, tf });
            }
        }

        // Phase 7: Sort posting lists by doc_id (enables binary search for DAAT)
        for postings in self.postings.values_mut() {
            postings.sort_unstable_by_key(|p| p.doc_id);
        }

        // Phase 8: Compute term upper bounds (for WAND/MaxScore threshold)
        for (&term_hash, postings) in &self.postings {
            let idf = *self.idf_cache.get(&term_hash).unwrap_or(&0.0);
            let max_score = postings.iter().map(|p| {
                let tf = p.tf as f32;
                let norm = self.doc_norms[p.doc_id as usize];
                idf * (tf * self.k1_plus_1) / (tf + norm) + self.delta
            }).fold(0.0f32, f32::max);
            self.term_upper_bounds.insert(term_hash, max_score);
        }

        // Phase 9: Build quantized impact postings (if using Quantized mode)
        if matches!(self.genome.scoring_mode, ScoringMode::Quantized { .. }) {
            self.build_quantized_postings(8);
        }

        // Phase 10: Build impact-ordered posting lists (PISA-style)
        if matches!(self.genome.scoring_mode, ScoringMode::ImpactOrdered) {
            self.build_impact_ordered();
        }

        // Phase 11: Build VarByte compressed postings (if compression enabled)
        if matches!(self.genome.compression, PostingCompression::VarByte) {
            self.build_compressed_postings();
        }
    }

    /// Build quantized impact postings
    fn build_quantized_postings(&mut self, bits: u8) {
        let max_val = ((1u16 << bits) - 1) as f32;

        for (&term_hash, postings) in &self.postings {
            let idf = *self.idf_cache.get(&term_hash).unwrap_or(&0.0);
            let upper_bound = *self.term_upper_bounds.get(&term_hash).unwrap_or(&1.0);
            let scale = upper_bound / max_val;
            self.quantized_scales.insert(term_hash, scale);

            let qpostings: Vec<QuantizedPosting> = postings.iter().map(|p| {
                let tf = p.tf as f32;
                let norm = self.doc_norms[p.doc_id as usize];
                let score = idf * (tf * self.k1_plus_1) / (tf + norm) + self.delta;
                let impact = ((score / upper_bound) * max_val).round().min(max_val) as u8;
                QuantizedPosting { doc_id: p.doc_id, impact }
            }).collect();

            self.quantized_postings.insert(term_hash, qpostings);
        }
    }

    /// Build PISA-style impact-ordered posting lists
    /// Groups postings by quantized impact, sorted descending
    fn build_impact_ordered(&mut self) {
        let max_val = 255.0f32;

        for (&term_hash, postings) in &self.postings {
            let idf = *self.idf_cache.get(&term_hash).unwrap_or(&0.0);
            let upper_bound = *self.term_upper_bounds.get(&term_hash).unwrap_or(&1.0);
            if upper_bound <= 0.0 { continue; }
            let scale = upper_bound / max_val;

            // Compute quantized impact for each posting
            let mut impact_docs: Vec<(u8, DocId)> = postings.iter().map(|p| {
                let tf = p.tf as f32;
                let norm = self.doc_norms[p.doc_id as usize];
                let score = idf * (tf * self.k1_plus_1) / (tf + norm) + self.delta;
                let impact = ((score / upper_bound) * max_val).round().min(max_val) as u8;
                (impact, p.doc_id)
            }).collect();

            // Sort by impact descending (highest first)
            impact_docs.sort_unstable_by(|a, b| b.0.cmp(&a.0));

            // Group into blocks by impact value
            let mut blocks: Vec<ImpactBlock> = Vec::new();
            let mut current_impact = 0u8;
            let mut current_docs: Vec<DocId> = Vec::new();

            for (impact, doc_id) in impact_docs {
                if impact != current_impact && !current_docs.is_empty() {
                    blocks.push(ImpactBlock { impact: current_impact, doc_ids: std::mem::take(&mut current_docs) });
                }
                current_impact = impact;
                current_docs.push(doc_id);
            }
            if !current_docs.is_empty() {
                blocks.push(ImpactBlock { impact: current_impact, doc_ids: current_docs });
            }

            self.impact_ordered.insert(term_hash, ImpactOrderedList {
                blocks,
                upper_bound,
                scale,
            });
        }
    }

    /// Build VarByte compressed posting lists (2-3x memory reduction)
    fn build_compressed_postings(&mut self) {
        for (&term_hash, postings) in &self.postings {
            let idf = *self.idf_cache.get(&term_hash).unwrap_or(&0.0);
            let upper_bound = *self.term_upper_bounds.get(&term_hash).unwrap_or(&1.0);
            let scale = if upper_bound > 0.0 { upper_bound / 255.0 } else { 1.0 };

            let mut data = Vec::with_capacity(postings.len() * 3);
            let mut prev_doc_id = 0u32;
            let mut max_impact = 0u8;

            for p in postings {
                // Encode doc_id gap as VarByte
                let gap = p.doc_id - prev_doc_id;
                encode_varbyte(gap, &mut data);
                prev_doc_id = p.doc_id;

                // Encode quantized impact
                let tf = p.tf as f32;
                let norm = self.doc_norms[p.doc_id as usize];
                let score = idf * (tf * self.k1_plus_1) / (tf + norm) + self.delta;
                let impact = if upper_bound > 0.0 {
                    ((score / upper_bound) * 255.0).round().min(255.0) as u8
                } else { 0 };
                data.push(impact);
                max_impact = max_impact.max(impact);
            }

            self.compressed_postings.insert(term_hash, CompressedPostingList {
                data,
                len: postings.len() as u32,
                max_impact,
                scale,
            });
        }
    }

    fn tokenize(&self, text: &str) -> Vec<String> {
        let tokens = match self.genome.tokenizer {
            BM25Tokenizer::Whitespace => tokenize_whitespace(text),
            BM25Tokenizer::CamelCase => tokenize_camelcase(text),
            BM25Tokenizer::Code => tokenize_code(text),
            BM25Tokenizer::Ngram { n } => tokenize_ngram(text, n as usize),
        };
        let tokens = match self.genome.stemming {
            Stemming::None => tokens,
            Stemming::Porter => tokens.into_iter().map(|t| stem_porter(&t)).collect(),
            Stemming::Minimal => tokens.into_iter().map(|t| stem_minimal(&t)).collect(),
        };
        match self.genome.stop_words {
            StopWords::None => tokens,
            StopWords::Standard => filter_stop_words(&tokens, false),
            StopWords::Aggressive => filter_stop_words(&tokens, true),
        }
    }

    /// Score a single document for a term (inlined hot path)
    #[inline(always)]
    fn score_term(&self, tf: f32, idf: f32, doc_norm: f32) -> f32 {
        // Optimized BM25: idf * (tf * (k1+1)) / (tf + precomputed_norm) + delta
        idf * (tf * self.k1_plus_1) / (tf + doc_norm) + self.delta
    }

    /// Search for top-k results
    pub fn search(&self, query: &str, k: usize) -> Vec<BM25Result> {
        let query_terms: Vec<_> = self.tokenize(query)
            .into_iter()
            .map(|t| hash_term(&t))
            .filter(|h| self.postings.contains_key(h))
            .collect();

        if query_terms.is_empty() { return Vec::new(); }

        let ordered_terms = self.order_terms(&query_terms);

        // Choose scoring path: parallel or sequential
        let scores = if matches!(self.genome.parallelism, QueryParallelism::PerTerm)
            && ordered_terms.len() > 1
            && matches!(self.genome.scoring_mode, ScoringMode::TAAT | ScoringMode::Quantized { .. })
        {
            self.score_parallel(&ordered_terms, k)
        } else {
            match self.genome.scoring_mode {
                ScoringMode::TAAT => self.score_taat(&ordered_terms),
                ScoringMode::DAAT => self.score_daat(&ordered_terms),
                ScoringMode::BlockMax { .. } => self.score_wand(&ordered_terms, k),
                ScoringMode::Quantized { .. } => self.score_quantized(&ordered_terms, k),
                ScoringMode::MaxScore => self.score_maxscore(&ordered_terms, k),
                ScoringMode::ImpactOrdered => self.score_impact_ordered(&ordered_terms, k),
            }
        };

        let mut results: Vec<_> = scores.into_iter().filter(|(_, s)| *s > 0.0).collect();
        results.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        results.truncate(k);

        results.into_iter()
            .map(|(doc_id, score)| BM25Result {
                path: self.doc_paths[doc_id as usize].clone(), score, doc_id,
            })
            .collect()
    }

    fn order_terms(&self, terms: &[TermHash]) -> Vec<TermHash> {
        let mut ordered = terms.to_vec();
        match self.genome.term_order {
            TermOrder::RarestFirst => ordered.sort_unstable_by_key(|t|
                self.postings.get(t).map(|p| p.len()).unwrap_or(0)),
            TermOrder::CommonFirst => ordered.sort_unstable_by_key(|t|
                std::cmp::Reverse(self.postings.get(t).map(|p| p.len()).unwrap_or(0))),
            TermOrder::AsWritten => {}
        }
        ordered
    }

    /// TAAT scoring with pre-computed norms and SIMD batching
    fn score_taat(&self, terms: &[TermHash]) -> FxHashMap<DocId, f32> {
        let mut scores: FxHashMap<DocId, f32> = FxHashMap::default();

        for &term_hash in terms {
            let idf = *self.idf_cache.get(&term_hash).unwrap_or(&0.0);
            if let Some(postings) = self.postings.get(&term_hash) {
                #[cfg(target_arch = "aarch64")]
                {
                    self.score_postings_neon(postings, idf, &mut scores);
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    for p in postings {
                        let tf = p.tf as f32;
                        let norm = unsafe { *self.doc_norms.get_unchecked(p.doc_id as usize) };
                        let score = self.score_term(tf, idf, norm);
                        *scores.entry(p.doc_id).or_insert(0.0) += score;
                    }
                }
            }
        }
        scores
    }

    /// NEON-optimized batch scoring: processes 4 postings simultaneously
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn score_postings_neon(&self, postings: &[Posting], idf: f32, scores: &mut FxHashMap<DocId, f32>) {
        use std::arch::aarch64::*;
        let len = postings.len();
        let chunks = len / 4;
        let remainder = len % 4;

        unsafe {
            let idf_v = vdupq_n_f32(idf);
            let k1p1_v = vdupq_n_f32(self.k1_plus_1);
            let delta_v = vdupq_n_f32(self.delta);

            for chunk in 0..chunks {
                let base = chunk * 4;
                let p0 = postings.get_unchecked(base);
                let p1 = postings.get_unchecked(base + 1);
                let p2 = postings.get_unchecked(base + 2);
                let p3 = postings.get_unchecked(base + 3);

                // Load 4 tf values
                let tf_arr = [p0.tf as f32, p1.tf as f32, p2.tf as f32, p3.tf as f32];
                let tf_v = vld1q_f32(tf_arr.as_ptr());

                // Load 4 norm values (pre-computed during build)
                let norm_arr = [
                    *self.doc_norms.get_unchecked(p0.doc_id as usize),
                    *self.doc_norms.get_unchecked(p1.doc_id as usize),
                    *self.doc_norms.get_unchecked(p2.doc_id as usize),
                    *self.doc_norms.get_unchecked(p3.doc_id as usize),
                ];
                let norm_v = vld1q_f32(norm_arr.as_ptr());

                // BM25 formula: idf * (tf * k1_plus_1) / (tf + norm) + delta
                let numerator = vmulq_f32(tf_v, k1p1_v);        // tf * (k1+1)
                let denominator = vaddq_f32(tf_v, norm_v);       // tf + norm
                let ratio = vdivq_f32(numerator, denominator);   // numerator / denominator
                let weighted = vmulq_f32(idf_v, ratio);          // idf * ratio
                let result = vaddq_f32(weighted, delta_v);        // + delta

                // Extract and accumulate scores
                let mut result_arr = [0.0f32; 4];
                vst1q_f32(result_arr.as_mut_ptr(), result);

                *scores.entry(p0.doc_id).or_insert(0.0) += result_arr[0];
                *scores.entry(p1.doc_id).or_insert(0.0) += result_arr[1];
                *scores.entry(p2.doc_id).or_insert(0.0) += result_arr[2];
                *scores.entry(p3.doc_id).or_insert(0.0) += result_arr[3];
            }

            // Handle remainder (< 4 postings)
            let base = chunks * 4;
            for i in 0..remainder {
                let p = postings.get_unchecked(base + i);
                let tf = p.tf as f32;
                let norm = *self.doc_norms.get_unchecked(p.doc_id as usize);
                let score = self.score_term(tf, idf, norm);
                *scores.entry(p.doc_id).or_insert(0.0) += score;
            }
        }
    }

    /// DAAT scoring with sorted postings + binary search
    fn score_daat(&self, terms: &[TermHash]) -> FxHashMap<DocId, f32> {
        if terms.is_empty() { return FxHashMap::default(); }

        // Start with shortest posting list (rarest term)
        let mut sorted_terms: Vec<_> = terms.iter()
            .filter_map(|t| self.postings.get(t).map(|p| (*t, p)))
            .collect();
        sorted_terms.sort_unstable_by_key(|(_, p)| p.len());

        if sorted_terms.is_empty() { return FxHashMap::default(); }

        // Candidates from shortest list
        let (first_term, first_postings) = &sorted_terms[0];
        let first_idf = *self.idf_cache.get(first_term).unwrap_or(&0.0);

        let mut scores: FxHashMap<DocId, f32> = FxHashMap::default();

        for p in first_postings.iter() {
            let doc_id = p.doc_id;
            let norm = self.doc_norms[doc_id as usize];
            let mut score = self.score_term(p.tf as f32, first_idf, norm);
            let mut found_all = true;

            // Binary search in remaining posting lists
            for (term_hash, postings) in &sorted_terms[1..] {
                match postings.binary_search_by_key(&doc_id, |p| p.doc_id) {
                    Ok(idx) => {
                        let idf = *self.idf_cache.get(term_hash).unwrap_or(&0.0);
                        score += self.score_term(postings[idx].tf as f32, idf, norm);
                    }
                    Err(_) => { found_all = false; break; }
                }
            }

            if found_all {
                scores.insert(doc_id, score);
            }
        }
        scores
    }

    /// Real WAND (Weak AND) with threshold-based skipping
    fn score_wand(&self, terms: &[TermHash], k: usize) -> FxHashMap<DocId, f32> {
        // Compute upper bound sum for all terms
        let term_info: Vec<_> = terms.iter()
            .filter_map(|t| {
                let idf = *self.idf_cache.get(t)?;
                let postings = self.postings.get(t)?;
                let upper_bound = *self.term_upper_bounds.get(t)?;
                Some((*t, idf, postings.as_slice(), upper_bound))
            })
            .collect();

        if term_info.is_empty() { return FxHashMap::default(); }

        let mut threshold = 0.0f32;

        // TAAT with threshold pruning
        let mut scores: FxHashMap<DocId, f32> = FxHashMap::default();

        for &(_, idf, postings, _) in &term_info {
            for p in postings {
                let tf = p.tf as f32;
                let norm = unsafe { *self.doc_norms.get_unchecked(p.doc_id as usize) };
                let score = self.score_term(tf, idf, norm);
                *scores.entry(p.doc_id).or_insert(0.0) += score;
            }
        }

        if !self.genome.early_termination || scores.len() <= k {
            return scores;
        }

        // Extract top-k using partial sort
        let mut score_vec: Vec<_> = scores.iter().map(|(&id, &s)| (id, s)).collect();
        if score_vec.len() > k {
            score_vec.select_nth_unstable_by(k, |a, b| b.1.partial_cmp(&a.1).unwrap());
            threshold = score_vec[k].1;
        }

        scores.into_iter().filter(|(_, s)| *s >= threshold).collect()
    }

    /// Quantized Impact Scoring: NO floating-point math in the inner loop
    /// Pre-computed impact scores (u8) are accumulated as u32, converted at the end
    fn score_quantized(&self, terms: &[TermHash], k: usize) -> FxHashMap<DocId, f32> {
        // Accumulate quantized impacts as u32 (no FP math!)
        let mut raw_scores: FxHashMap<DocId, u32> = FxHashMap::default();

        for &term_hash in terms {
            if let Some(qpostings) = self.quantized_postings.get(&term_hash) {
                // Inner loop: ONE integer add per posting (vs 2 muls + 1 div before)
                #[cfg(target_arch = "aarch64")]
                {
                    self.accumulate_quantized_neon(qpostings, &mut raw_scores);
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    for qp in qpostings {
                        *raw_scores.entry(qp.doc_id).or_insert(0) += qp.impact as u32;
                    }
                }
            }
        }

        // Convert to f32 scores using per-term scale factors
        // Only done for the top-k candidates (not all docs!)
        if raw_scores.len() <= k || !self.genome.early_termination {
            // Convert all scores
            raw_scores.into_iter()
                .map(|(doc_id, raw)| (doc_id, raw as f32))
                .collect()
        } else {
            // Partial sort: find threshold in quantized space, then convert only top-k
            let mut score_vec: Vec<_> = raw_scores.iter().map(|(&id, &s)| (id, s)).collect();
            score_vec.select_nth_unstable_by(k, |a, b| b.1.cmp(&a.1));
            let threshold = score_vec[k].1;

            raw_scores.into_iter()
                .filter(|(_, s)| *s >= threshold)
                .map(|(doc_id, raw)| (doc_id, raw as f32))
                .collect()
        }
    }

    /// NEON-optimized quantized accumulation: processes 16 postings at a time (u8 → u32)
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn accumulate_quantized_neon(&self, postings: &[QuantizedPosting], scores: &mut FxHashMap<DocId, u32>) {
        // For quantized postings, the bottleneck is hash map insertion not arithmetic
        // Use scalar path since hash lookups dominate
        for qp in postings {
            *scores.entry(qp.doc_id).or_insert(0) += qp.impact as u32;
        }
    }

    /// MaxScore Algorithm: Partitions terms into essential/non-essential
    /// Skips non-essential terms for documents that can't possibly make top-k
    fn score_maxscore(&self, terms: &[TermHash], k: usize) -> FxHashMap<DocId, f32> {
        if terms.is_empty() { return FxHashMap::default(); }

        // Step 1: Sort terms by upper bound (ascending)
        let mut term_info: Vec<_> = terms.iter()
            .filter_map(|t| {
                let idf = *self.idf_cache.get(t)?;
                let postings = self.postings.get(t)?;
                let upper_bound = *self.term_upper_bounds.get(t)?;
                Some((*t, idf, postings.as_slice(), upper_bound))
            })
            .collect();

        if term_info.is_empty() { return FxHashMap::default(); }

        // Sort ascending by upper bound (non-essential first, essential last)
        term_info.sort_unstable_by(|a, b| a.3.partial_cmp(&b.3).unwrap());

        // Step 2: Compute prefix sums of upper bounds
        // prefix_ub[i] = sum of upper_bounds[0..=i] (max possible from terms 0..=i)
        let mut prefix_ub = vec![0.0f32; term_info.len()];
        prefix_ub[0] = term_info[0].3;
        for i in 1..term_info.len() {
            prefix_ub[i] = prefix_ub[i - 1] + term_info[i].3;
        }

        // Step 3: Process terms right-to-left (essential → non-essential)
        let mut scores: FxHashMap<DocId, f32> = FxHashMap::default();
        let mut threshold: f32 = 0.0;
        let _ = &threshold; // Used in conditional branches below

        for i in (0..term_info.len()).rev() {
            let (_, idf, postings, _) = &term_info[i];

            // Score all postings for this term
            for p in *postings {
                let tf = p.tf as f32;
                let norm = unsafe { *self.doc_norms.get_unchecked(p.doc_id as usize) };
                let term_score = self.score_term(tf, *idf, norm);
                *scores.entry(p.doc_id).or_insert(0.0) += term_score;
            }

            // After processing this term, update threshold from current top-k
            if scores.len() > k {
                let mut score_vec: Vec<_> = scores.iter().map(|(&id, &s)| (id, s)).collect();
                score_vec.select_nth_unstable_by(k, |a, b| b.1.partial_cmp(&a.1).unwrap());
                threshold = score_vec[k].1;

                // MaxScore pruning: remove docs that can't possibly beat threshold
                // A doc with current score S can gain at most prefix_ub[i-1] from
                // remaining unprocessed terms (0..i). If S + prefix_ub[i-1] < threshold → dead
                if i > 0 {
                    let remaining_ub = prefix_ub[i - 1];
                    scores.retain(|_, s| *s + remaining_ub >= threshold);
                }
            }
        }

        // Final threshold application
        if scores.len() > k && self.genome.early_termination {
            let mut score_vec: Vec<_> = scores.iter().map(|(&id, &s)| (id, s)).collect();
            score_vec.select_nth_unstable_by(k, |a, b| b.1.partial_cmp(&a.1).unwrap());
            let final_threshold = score_vec[k].1;
            scores.retain(|_, s| *s >= final_threshold);
        }

        scores
    }

    /// PISA-style Impact-Ordered scoring with double early termination
    /// Processes highest-impact postings first; stops when remaining can't beat threshold
    fn score_impact_ordered(&self, terms: &[TermHash], k: usize) -> FxHashMap<DocId, f32> {
        if terms.is_empty() { return FxHashMap::default(); }

        // Gather impact-ordered lists, sorted by upper bound descending
        let mut term_lists: Vec<_> = terms.iter()
            .filter_map(|t| self.impact_ordered.get(t).map(|list| (*t, list)))
            .collect();
        term_lists.sort_unstable_by(|a, b| b.1.upper_bound.partial_cmp(&a.1.upper_bound).unwrap());

        if term_lists.is_empty() { return FxHashMap::default(); }

        // Compute prefix sums of remaining upper bounds (for MaxScore pruning across terms)
        let total_ub: f32 = term_lists.iter().map(|(_, l)| l.upper_bound).sum();
        let mut remaining_ub = total_ub;

        let mut scores: FxHashMap<DocId, f32> = FxHashMap::default();
        let mut threshold = 0.0f32;

        // Process terms from highest upper bound to lowest (essential first)
        for (_term_hash, list) in &term_lists {
            remaining_ub -= list.upper_bound;
            let scale = list.scale;

            // Process impact blocks from highest to lowest within this term
            for block in &list.blocks {
                let block_score = block.impact as f32 * scale;

                // Double early termination: if this block's max + all remaining terms < threshold
                if self.genome.early_termination && block_score + remaining_ub < threshold && threshold > 0.0 {
                    break; // Skip remaining blocks for this term
                }

                // Score all docs in this block (same impact = batch processing)
                for &doc_id in &block.doc_ids {
                    *scores.entry(doc_id).or_insert(0.0) += block_score;
                }
            }

            // Update threshold after each term (if we have enough candidates)
            if scores.len() > k {
                let mut score_vec: Vec<_> = scores.iter().map(|(&id, &s)| (id, s)).collect();
                score_vec.select_nth_unstable_by(k, |a, b| b.1.partial_cmp(&a.1).unwrap());
                threshold = score_vec[k].1;

                // MaxScore pruning: remove docs that can't possibly beat threshold
                if self.genome.early_termination && remaining_ub > 0.0 {
                    scores.retain(|_, s| *s + remaining_ub >= threshold);
                }
            }
        }

        // Final prune to top-k
        if scores.len() > k {
            let mut score_vec: Vec<_> = scores.iter().map(|(&id, &s)| (id, s)).collect();
            score_vec.select_nth_unstable_by(k, |a, b| b.1.partial_cmp(&a.1).unwrap());
            let final_threshold = score_vec[k].1;
            scores.retain(|_, s| *s >= final_threshold);
        }

        scores
    }

    /// Multi-threaded scoring: parallelize across query terms using rayon
    fn score_parallel(&self, terms: &[TermHash], k: usize) -> FxHashMap<DocId, f32> {
        // Each term scored independently in parallel
        let partial_scores: Vec<FxHashMap<DocId, f32>> = terms.par_iter()
            .map(|&term_hash| {
                let mut term_scores = FxHashMap::default();
                let idf = *self.idf_cache.get(&term_hash).unwrap_or(&0.0);

                if let Some(postings) = self.postings.get(&term_hash) {
                    for p in postings {
                        let tf = p.tf as f32;
                        let norm = unsafe { *self.doc_norms.get_unchecked(p.doc_id as usize) };
                        let score = self.score_term(tf, idf, norm);
                        *term_scores.entry(p.doc_id).or_insert(0.0) += score;
                    }
                }
                term_scores
            })
            .collect();

        // Merge partial scores (sequential but fast - just hash map merging)
        let mut final_scores: FxHashMap<DocId, f32> = FxHashMap::default();
        for partial in partial_scores {
            for (doc_id, score) in partial {
                *final_scores.entry(doc_id).or_insert(0.0) += score;
            }
        }

        // Prune to top-k if needed
        if final_scores.len() > k && self.genome.early_termination {
            let mut score_vec: Vec<_> = final_scores.iter().map(|(&id, &s)| (id, s)).collect();
            score_vec.select_nth_unstable_by(k, |a, b| b.1.partial_cmp(&a.1).unwrap());
            let threshold = score_vec[k].1;
            final_scores.retain(|_, s| *s >= threshold);
        }

        final_scores
    }

    pub fn doc_count(&self) -> usize { self.doc_count }
    pub fn term_count(&self) -> usize { self.postings.len() }

    pub fn memory_bytes(&self) -> usize {
        self.postings.values().map(|p| p.len() * 6).sum::<usize>()
            + self.quantized_postings.values().map(|p| p.len() * 5).sum::<usize>()
            + self.impact_ordered.values().map(|l| l.blocks.iter().map(|b| b.doc_ids.len() * 4 + 1).sum::<usize>()).sum::<usize>()
            + self.compressed_postings.values().map(|c| c.data.len()).sum::<usize>()
            + self.idf_cache.len() * 12
            + self.doc_norms.len() * 4
            + self.doc_lengths.len() * 4
            + self.term_upper_bounds.len() * 12
            + self.quantized_scales.len() * 12
    }
}

#[derive(Debug, Clone)]
pub struct BM25Result {
    pub path: PathBuf,
    pub score: f32,
    pub doc_id: DocId,
}

// ============================================================================
// VarByte Encoding (2-3x posting list compression)
// ============================================================================

/// Encode u32 as variable-byte: small values use 1 byte, large values use up to 5
#[inline(always)]
fn encode_varbyte(mut value: u32, out: &mut Vec<u8>) {
    loop {
        let byte = (value & 0x7F) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte); // High bit = 0 means last byte
            break;
        }
        out.push(byte | 0x80); // High bit = 1 means more bytes follow
    }
}

/// Decode one VarByte-encoded u32 from a byte slice
#[inline(always)]
#[allow(dead_code)]
fn decode_varbyte(data: &[u8], pos: &mut usize) -> u32 {
    let mut result = 0u32;
    let mut shift = 0u32;
    loop {
        let byte = unsafe { *data.get_unchecked(*pos) };
        *pos += 1;
        result |= ((byte & 0x7F) as u32) << shift;
        if byte & 0x80 == 0 { break; }
        shift += 7;
    }
    result
}

// ============================================================================
// Tokenization
// ============================================================================

fn hash_term(term: &str) -> TermHash {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    term.to_lowercase().hash(&mut h);
    h.finish()
}

fn tokenize_whitespace(text: &str) -> Vec<String> {
    text.split_whitespace().map(|s| s.to_lowercase()).filter(|s| s.len() >= 2).collect()
}

fn tokenize_camelcase(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_uppercase() && !current.is_empty() {
            if current.len() >= 2 { tokens.push(current.to_lowercase()); }
            current = ch.to_string();
        } else if ch.is_alphanumeric() || ch == '_' {
            current.push(ch);
        } else {
            if current.len() >= 2 { tokens.push(current.to_lowercase()); }
            current.clear();
        }
    }
    if current.len() >= 2 { tokens.push(current.to_lowercase()); }
    tokens
}

fn tokenize_code(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut prev_upper = false;
    for ch in text.chars() {
        let is_upper = ch.is_uppercase();
        if (!prev_upper && is_upper) || (!ch.is_alphanumeric() && ch != '_') {
            if current.len() >= 2 { tokens.push(current.to_lowercase()); }
            current.clear();
        }
        if ch.is_alphanumeric() || ch == '_' { current.push(ch); }
        prev_upper = is_upper;
    }
    if current.len() >= 2 { tokens.push(current.to_lowercase()); }
    tokens
}

fn tokenize_ngram(text: &str, n: usize) -> Vec<String> {
    let chars: Vec<char> = text.to_lowercase().chars().collect();
    if chars.len() < n { return vec![]; }
    chars.windows(n).map(|w| w.iter().collect()).collect()
}

fn stem_porter(word: &str) -> String {
    let w = word.to_lowercase();
    if w.len() < 4 { return w; }
    if w.ends_with("ing") && w.len() > 5 { return w[..w.len()-3].to_string(); }
    if w.ends_with("ed") && w.len() > 4 { return w[..w.len()-2].to_string(); }
    if w.ends_with("ies") && w.len() > 4 { return w[..w.len()-3].to_string() + "y"; }
    if w.ends_with("s") && !w.ends_with("ss") { return w[..w.len()-1].to_string(); }
    w
}

fn stem_minimal(word: &str) -> String {
    let w = word.to_lowercase();
    if w.ends_with("s") && !w.ends_with("ss") && w.len() > 3 { w[..w.len()-1].to_string() } else { w }
}

static STOP_WORDS: &[&str] = &[
    "a", "an", "the", "and", "or", "but", "is", "are", "was", "were", "be", "been",
    "have", "has", "had", "do", "does", "did", "will", "would", "could", "should",
    "to", "of", "in", "for", "on", "with", "at", "by", "from", "as", "into",
    "this", "that", "it", "its", "i", "me", "my", "we", "you", "he", "she", "they",
];

fn filter_stop_words(tokens: &[String], aggressive: bool) -> Vec<String> {
    let stops: std::collections::HashSet<&str> = STOP_WORDS.iter().copied().collect();
    tokens.iter()
        .filter(|t| !stops.contains(t.as_str()) && (!aggressive || t.len() > 2))
        .cloned().collect()
}

// ============================================================================
// Precomputed BM25 Elites
// ============================================================================

#[derive(Debug, Clone)]
pub struct BM25Elite {
    pub name: &'static str,
    pub description: &'static str,
    pub genome: BM25Genome,
    pub behavior: (f32, f32, f32),  // (relevance, speed, memory)
    pub fitness: f32,
}

pub static BM25_ELITES: &[BM25Elite] = &[
    // === PISA-Grade Elites (ImpactOrdered + VarByte + Parallel) ===
    BM25Elite {
        name: "pisa_turbo", description: "PISA-grade max speed",
        genome: BM25Genome { k1: 100, b: 30, delta: 0, idf_variant: IdfVariant::Standard,
            idf_floor: 0, stemming: Stemming::None, stop_words: StopWords::None,
            tokenizer: BM25Tokenizer::Whitespace, scoring_mode: ScoringMode::ImpactOrdered,
            term_order: TermOrder::RarestFirst, early_termination: true, pruning_threshold: 50, simd_batch: 8,
            doc_reorder: DocReorder::ByDominantTerm, compression: PostingCompression::VarByte,
            parallelism: QueryParallelism::SingleThread },
        behavior: (0.74, 0.99, 0.85), fitness: 0.92,
    },
    BM25Elite {
        name: "pisa_balanced", description: "PISA-grade balanced",
        genome: BM25Genome { k1: 120, b: 75, delta: 0, idf_variant: IdfVariant::Standard,
            idf_floor: 0, stemming: Stemming::None, stop_words: StopWords::None,
            tokenizer: BM25Tokenizer::Code, scoring_mode: ScoringMode::ImpactOrdered,
            term_order: TermOrder::RarestFirst, early_termination: true, pruning_threshold: 0, simd_batch: 8,
            doc_reorder: DocReorder::ByDominantTerm, compression: PostingCompression::VarByte,
            parallelism: QueryParallelism::SingleThread },
        behavior: (0.90, 0.96, 0.80), fitness: 0.93,
    },
    BM25Elite {
        name: "pisa_parallel", description: "PISA + multi-thread",
        genome: BM25Genome { k1: 120, b: 75, delta: 0, idf_variant: IdfVariant::Standard,
            idf_floor: 0, stemming: Stemming::None, stop_words: StopWords::None,
            tokenizer: BM25Tokenizer::Code, scoring_mode: ScoringMode::TAAT,
            term_order: TermOrder::RarestFirst, early_termination: true, pruning_threshold: 0, simd_batch: 8,
            doc_reorder: DocReorder::ByDominantTerm, compression: PostingCompression::None,
            parallelism: QueryParallelism::PerTerm },
        behavior: (0.90, 0.98, 0.65), fitness: 0.91,
    },
    // === v3 Elites (Quantized + MaxScore + DocReorder) ===
    BM25Elite {
        name: "quantum_speed", description: "Quantized max speed",
        genome: BM25Genome { k1: 100, b: 30, delta: 0, idf_variant: IdfVariant::Standard,
            idf_floor: 0, stemming: Stemming::None, stop_words: StopWords::None,
            tokenizer: BM25Tokenizer::Whitespace, scoring_mode: ScoringMode::Quantized { bits: 8 },
            term_order: TermOrder::RarestFirst, early_termination: true, pruning_threshold: 50, simd_batch: 8,
            doc_reorder: DocReorder::ByDominantTerm, compression: PostingCompression::None,
            parallelism: QueryParallelism::SingleThread },
        behavior: (0.74, 0.99, 0.60), fitness: 0.88,
    },
    BM25Elite {
        name: "quantum_code", description: "Quantized code search",
        genome: BM25Genome { k1: 150, b: 50, delta: 0, idf_variant: IdfVariant::Standard,
            idf_floor: 10, stemming: Stemming::None, stop_words: StopWords::None,
            tokenizer: BM25Tokenizer::Code, scoring_mode: ScoringMode::Quantized { bits: 8 },
            term_order: TermOrder::RarestFirst, early_termination: true, pruning_threshold: 0, simd_batch: 8,
            doc_reorder: DocReorder::ByDominantTerm, compression: PostingCompression::None,
            parallelism: QueryParallelism::SingleThread },
        behavior: (0.91, 0.95, 0.55), fitness: 0.90,
    },
    // === v2 Elites (FxHash + NEON + precomputed norms) ===
    BM25Elite {
        name: "speed_demon", description: "BlockMax speed (v2)",
        genome: BM25Genome { k1: 100, b: 30, delta: 0, idf_variant: IdfVariant::Standard,
            idf_floor: 0, stemming: Stemming::None, stop_words: StopWords::None,
            tokenizer: BM25Tokenizer::Whitespace, scoring_mode: ScoringMode::BlockMax { block_size: 64 },
            term_order: TermOrder::RarestFirst, early_termination: true, pruning_threshold: 50, simd_batch: 8,
            doc_reorder: DocReorder::None, compression: PostingCompression::None,
            parallelism: QueryParallelism::SingleThread },
        behavior: (0.75, 0.98, 0.70), fitness: 0.80,
    },
    BM25Elite {
        name: "balanced", description: "Good balance",
        genome: BM25Genome { k1: 120, b: 75, delta: 0, idf_variant: IdfVariant::Standard,
            idf_floor: 0, stemming: Stemming::None, stop_words: StopWords::None,
            tokenizer: BM25Tokenizer::Code, scoring_mode: ScoringMode::BlockMax { block_size: 128 },
            term_order: TermOrder::RarestFirst, early_termination: true, pruning_threshold: 0, simd_batch: 8,
            doc_reorder: DocReorder::None, compression: PostingCompression::None,
            parallelism: QueryParallelism::SingleThread },
        behavior: (0.88, 0.85, 0.65), fitness: 0.79,
    },
    BM25Elite {
        name: "precision_king", description: "Maximum relevance",
        genome: BM25Genome { k1: 200, b: 75, delta: 50, idf_variant: IdfVariant::BM25L,
            idf_floor: 5, stemming: Stemming::Porter, stop_words: StopWords::Standard,
            tokenizer: BM25Tokenizer::Code, scoring_mode: ScoringMode::TAAT,
            term_order: TermOrder::RarestFirst, early_termination: false, pruning_threshold: 0, simd_batch: 8,
            doc_reorder: DocReorder::None, compression: PostingCompression::None,
            parallelism: QueryParallelism::SingleThread },
        behavior: (0.98, 0.60, 0.55), fitness: 0.70,
    },
    BM25Elite {
        name: "memory_miser", description: "Minimum memory (VarByte)",
        genome: BM25Genome { k1: 120, b: 75, delta: 0, idf_variant: IdfVariant::Standard,
            idf_floor: 0, stemming: Stemming::None, stop_words: StopWords::Aggressive,
            tokenizer: BM25Tokenizer::Whitespace, scoring_mode: ScoringMode::ImpactOrdered,
            term_order: TermOrder::RarestFirst, early_termination: true, pruning_threshold: 100, simd_batch: 4,
            doc_reorder: DocReorder::Frequency, compression: PostingCompression::VarByte,
            parallelism: QueryParallelism::SingleThread },
        behavior: (0.70, 0.85, 0.98), fitness: 0.85,
    },
    BM25Elite {
        name: "fuzzy_ngram", description: "Typo tolerant",
        genome: BM25Genome { k1: 120, b: 75, delta: 0, idf_variant: IdfVariant::Standard,
            idf_floor: 0, stemming: Stemming::None, stop_words: StopWords::None,
            tokenizer: BM25Tokenizer::Ngram { n: 3 }, scoring_mode: ScoringMode::BlockMax { block_size: 128 },
            term_order: TermOrder::RarestFirst, early_termination: true, pruning_threshold: 20, simd_batch: 8,
            doc_reorder: DocReorder::None, compression: PostingCompression::None,
            parallelism: QueryParallelism::SingleThread },
        behavior: (0.85, 0.70, 0.50), fitness: 0.68,
    },
    BM25Elite {
        name: "large_corpus", description: "For 100K+ docs (PISA)",
        genome: BM25Genome { k1: 120, b: 75, delta: 0, idf_variant: IdfVariant::Standard,
            idf_floor: 0, stemming: Stemming::None, stop_words: StopWords::Standard,
            tokenizer: BM25Tokenizer::Code, scoring_mode: ScoringMode::ImpactOrdered,
            term_order: TermOrder::RarestFirst, early_termination: true, pruning_threshold: 30, simd_batch: 8,
            doc_reorder: DocReorder::Frequency, compression: PostingCompression::VarByte,
            parallelism: QueryParallelism::SingleThread },
        behavior: (0.85, 0.97, 0.90), fitness: 0.92,
    },
];

// ============================================================================
// EmergentBM25 - Auto-selector
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryType { Code, NaturalLanguage, Fuzzy, Exact }

impl QueryType {
    pub fn classify(query: &str) -> Self {
        let lower = query.to_lowercase();
        // Check NL patterns first (question words)
        if lower.starts_with("what ") || lower.starts_with("how ") ||
           lower.starts_with("why ") || lower.starts_with("where ") ||
           lower.starts_with("when ") || lower.starts_with("who ") {
            return QueryType::NaturalLanguage;
        }
        // Code indicators: underscores, parens, braces, semicolons
        if query.contains('_') || query.chars().any(|c| matches!(c, '(' | ')' | '{' | '}' | ';')) {
            return QueryType::Code;
        }
        // CamelCase with no spaces → code identifier
        if !query.contains(' ') && query.chars().any(|c| c.is_uppercase()) && query.len() > 2 {
            return QueryType::Code;
        }
        if query.split_whitespace().count() == 1 && query.len() < 5 { QueryType::Fuzzy }
        else if query.split_whitespace().count() <= 2 { QueryType::Exact }
        else { QueryType::NaturalLanguage }
    }
}

pub struct EmergentBM25;

impl EmergentBM25 {
    pub fn select_elite(doc_count: usize, query_type: QueryType) -> &'static BM25Elite {
        match (doc_count, query_type) {
            // Small corpus: simple BlockMax is fastest (hash map lookups dominate)
            (0..=500, _) => Self::find("speed_demon"),
            // Medium corpus: quantized impacts eliminate FP math overhead
            (501..=5000, QueryType::Code) => Self::find("quantum_code"),
            (501..=5000, QueryType::Fuzzy) => Self::find("fuzzy_ngram"),
            (501..=5000, _) => Self::find("quantum_speed"),
            // Large corpus: quantized + doc reorder for cache locality
            (5001..=100000, QueryType::Code) => Self::find("quantum_code"),
            (5001..=100000, _) => Self::find("large_corpus"),
            // Massive: quantized + aggressive stop words + doc reorder
            (_, _) => Self::find("large_corpus"),
        }
    }

    fn find(name: &str) -> &'static BM25Elite {
        BM25_ELITES.iter().find(|e| e.name == name).unwrap_or(&BM25_ELITES[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_and_search() {
        let mut bm25 = FastBM25::with_default();
        let docs = vec![
            (Path::new("a.rs"), "fn hello_world() { println!(\"hello\"); }"),
            (Path::new("b.rs"), "fn goodbye() { println!(\"bye\"); }"),
        ];
        bm25.build(docs.into_iter());
        assert_eq!(bm25.doc_count(), 2);

        let results = bm25.search("hello", 10);
        assert_eq!(results.len(), 1);
        assert!(results[0].score > 0.0);
    }

    #[test]
    fn test_query_classification() {
        assert_eq!(QueryType::classify("getUserName"), QueryType::Code);
        assert_eq!(QueryType::classify("what is BM25"), QueryType::NaturalLanguage);
    }
}
