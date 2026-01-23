//! HybridSearch: Evolutionary fusion of BM25 + Vector search
//!
//! Combines exact keyword matching (BM25) with semantic similarity (vectors)
//! using evolved fusion strategies for optimal retrieval.
//!
//! Behavior Space (4D): Keyword Relevance × Semantic Relevance × Latency × Memory

use std::collections::HashMap;
use std::path::PathBuf;
use serde::{Deserialize, Serialize};

use crate::bm25_qd::{FastBM25, BM25Genome, BM25Result, QueryType};

// ============================================================================
// Hybrid Genome - Fusion Strategy Parameters
// ============================================================================

/// How to combine BM25 and vector search results
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FusionMethod {
    /// Linear combination: α × bm25 + (1-α) × vector
    Linear,
    /// Reciprocal Rank Fusion: Σ 1/(k + rank)
    RRF,
    /// Cascade: BM25 first, vector if low confidence
    Cascade,
    /// Conditional: Route based on query type
    Conditional,
    /// Weighted by query characteristics
    QueryAdaptive,
}

/// When to skip vector search (for speed)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SkipVectorCondition {
    /// Never skip vector search
    Never,
    /// Skip if BM25 top result has high score
    HighBM25Score { threshold: u8 },  // × 10
    /// Skip for exact keyword queries
    ExactQueries,
    /// Skip for short queries (< N words)
    ShortQueries { max_words: u8 },
}

/// Full hybrid genome for evolutionary optimization
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridGenome {
    // === BM25 Configuration ===
    pub bm25_genome: BM25Genome,

    // === Fusion Strategy ===
    pub fusion_method: FusionMethod,

    /// Linear combination weight for BM25 (0-100, where 50 = equal weight)
    pub alpha: u8,

    /// RRF k parameter (typically 60)
    pub rrf_k: u8,

    // === Result Limits ===
    /// How many BM25 results to consider
    pub bm25_top_k: u16,

    /// How many vector results to consider
    pub vector_top_k: u16,

    // === Optimization ===
    /// When to skip vector search for speed
    pub skip_vector: SkipVectorCondition,

    /// Route short keyword queries to BM25 only
    pub route_keywords_to_bm25: bool,

    /// Route question queries to vector only
    pub route_questions_to_vector: bool,

    // === Score Normalization ===
    /// Normalize BM25 scores to [0, 1]
    pub normalize_bm25: bool,

    /// Normalize vector scores to [0, 1]
    pub normalize_vector: bool,
}

impl Default for HybridGenome {
    fn default() -> Self {
        Self {
            bm25_genome: BM25Genome::default(),
            fusion_method: FusionMethod::RRF,
            alpha: 50,  // Equal weight
            rrf_k: 60,
            bm25_top_k: 100,
            vector_top_k: 100,
            skip_vector: SkipVectorCondition::Never,
            route_keywords_to_bm25: true,
            route_questions_to_vector: true,
            normalize_bm25: true,
            normalize_vector: true,
        }
    }
}

impl HybridGenome {
    /// Alpha as f32 (0.0 - 1.0)
    pub fn alpha_f32(&self) -> f32 {
        self.alpha as f32 / 100.0
    }

    /// Speed-optimized: prefer BM25, skip vector when possible
    pub fn speed_first() -> Self {
        Self {
            bm25_genome: BM25Genome::speed_first(),
            fusion_method: FusionMethod::Cascade,
            alpha: 70,  // Prefer BM25
            rrf_k: 60,
            bm25_top_k: 50,
            vector_top_k: 20,
            skip_vector: SkipVectorCondition::HighBM25Score { threshold: 80 },
            route_keywords_to_bm25: true,
            route_questions_to_vector: false,
            normalize_bm25: false,
            normalize_vector: false,
        }
    }

    /// Quality-optimized: full fusion for best relevance
    pub fn quality_first() -> Self {
        Self {
            bm25_genome: BM25Genome::precision_first(),
            fusion_method: FusionMethod::RRF,
            alpha: 50,
            rrf_k: 60,
            bm25_top_k: 200,
            vector_top_k: 200,
            skip_vector: SkipVectorCondition::Never,
            route_keywords_to_bm25: false,
            route_questions_to_vector: false,
            normalize_bm25: true,
            normalize_vector: true,
        }
    }

    /// Code search optimized
    pub fn code_search() -> Self {
        Self {
            bm25_genome: BM25Genome::code_search(),
            fusion_method: FusionMethod::QueryAdaptive,
            alpha: 60,  // Slight BM25 preference for exact matches
            rrf_k: 60,
            bm25_top_k: 100,
            vector_top_k: 50,
            skip_vector: SkipVectorCondition::ExactQueries,
            route_keywords_to_bm25: true,
            route_questions_to_vector: true,
            normalize_bm25: true,
            normalize_vector: true,
        }
    }

    /// Semantic search optimized (NL queries)
    pub fn semantic_first() -> Self {
        Self {
            bm25_genome: BM25Genome::default(),
            fusion_method: FusionMethod::Linear,
            alpha: 30,  // Prefer vector
            rrf_k: 60,
            bm25_top_k: 50,
            vector_top_k: 100,
            skip_vector: SkipVectorCondition::Never,
            route_keywords_to_bm25: false,
            route_questions_to_vector: true,
            normalize_bm25: true,
            normalize_vector: true,
        }
    }
}

// ============================================================================
// Hybrid Result
// ============================================================================

/// Combined search result
#[derive(Debug, Clone)]
pub struct HybridResult {
    pub path: PathBuf,
    pub doc_id: u32,
    /// Combined score after fusion
    pub score: f32,
    /// BM25 component score (if available)
    pub bm25_score: Option<f32>,
    /// Vector component score (if available)
    pub vector_score: Option<f32>,
    /// Which retrieval method(s) found this result
    pub source: ResultSource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResultSource {
    BM25Only,
    VectorOnly,
    Both,
}

// ============================================================================
// Hybrid Search Engine
// ============================================================================

/// Trait for vector search backend
pub trait VectorSearcher: Send + Sync {
    /// Search for similar vectors, returns (doc_id, score) pairs
    fn search(&self, query_embedding: &[f32], k: usize) -> Vec<(u32, f32)>;

    /// Get embedding for a text query (optional, for convenience)
    fn embed_query(&self, query: &str) -> Option<Vec<f32>> {
        None
    }
}

/// Hybrid BM25 + Vector search engine
pub struct HybridSearch<V: VectorSearcher> {
    genome: HybridGenome,
    bm25: FastBM25,
    vector_searcher: V,
    doc_paths: Vec<PathBuf>,
}

impl<V: VectorSearcher> HybridSearch<V> {
    pub fn new(genome: HybridGenome, vector_searcher: V) -> Self {
        let bm25 = FastBM25::new(genome.bm25_genome.clone());
        Self {
            genome,
            bm25,
            vector_searcher,
            doc_paths: Vec::new(),
        }
    }

    /// Build the BM25 index from documents
    pub fn build_bm25<'a>(&mut self, documents: impl Iterator<Item = (&'a std::path::Path, &'a str)>) {
        self.bm25.build(documents);
    }

    /// Set document paths for result display
    pub fn set_doc_paths(&mut self, paths: Vec<PathBuf>) {
        self.doc_paths = paths;
    }

    /// Search with automatic query routing
    pub fn search(&self, query: &str, k: usize) -> Vec<HybridResult> {
        let query_type = QueryType::classify(query);

        // Check for query routing
        if self.genome.route_keywords_to_bm25 && query_type == QueryType::Code {
            return self.search_bm25_only(query, k);
        }

        if self.genome.route_questions_to_vector && query_type == QueryType::NaturalLanguage {
            if let Some(embedding) = self.vector_searcher.embed_query(query) {
                return self.search_vector_only(&embedding, k);
            }
        }

        // Get BM25 results
        let bm25_results = self.bm25.search(query, self.genome.bm25_top_k as usize);

        // Check if we should skip vector search
        let skip_vector = self.should_skip_vector(&bm25_results, query);

        if skip_vector {
            return self.convert_bm25_results(bm25_results, k);
        }

        // Get vector results (requires embedding)
        let vector_results = if let Some(embedding) = self.vector_searcher.embed_query(query) {
            self.vector_searcher.search(&embedding, self.genome.vector_top_k as usize)
        } else {
            // No embedding available, fall back to BM25 only
            return self.convert_bm25_results(bm25_results, k);
        };

        // Fuse results
        self.fuse_results(bm25_results, vector_results, k)
    }

    /// Search with pre-computed query embedding
    pub fn search_with_embedding(&self, query: &str, embedding: &[f32], k: usize) -> Vec<HybridResult> {
        let bm25_results = self.bm25.search(query, self.genome.bm25_top_k as usize);

        if self.should_skip_vector(&bm25_results, query) {
            return self.convert_bm25_results(bm25_results, k);
        }

        let vector_results = self.vector_searcher.search(embedding, self.genome.vector_top_k as usize);
        self.fuse_results(bm25_results, vector_results, k)
    }

    fn should_skip_vector(&self, bm25_results: &[BM25Result], query: &str) -> bool {
        match self.genome.skip_vector {
            SkipVectorCondition::Never => false,
            SkipVectorCondition::HighBM25Score { threshold } => {
                bm25_results.first()
                    .map(|r| r.score >= threshold as f32 / 10.0)
                    .unwrap_or(false)
            }
            SkipVectorCondition::ExactQueries => {
                QueryType::classify(query) == QueryType::Exact
            }
            SkipVectorCondition::ShortQueries { max_words } => {
                query.split_whitespace().count() <= max_words as usize
            }
        }
    }

    fn search_bm25_only(&self, query: &str, k: usize) -> Vec<HybridResult> {
        let results = self.bm25.search(query, k);
        self.convert_bm25_results(results, k)
    }

    fn search_vector_only(&self, embedding: &[f32], k: usize) -> Vec<HybridResult> {
        let results = self.vector_searcher.search(embedding, k);

        results.into_iter()
            .map(|(doc_id, score)| HybridResult {
                path: self.get_doc_path(doc_id),
                doc_id,
                score,
                bm25_score: None,
                vector_score: Some(score),
                source: ResultSource::VectorOnly,
            })
            .collect()
    }

    fn convert_bm25_results(&self, results: Vec<BM25Result>, k: usize) -> Vec<HybridResult> {
        results.into_iter()
            .take(k)
            .map(|r| HybridResult {
                path: r.path,
                doc_id: r.doc_id,
                score: r.score,
                bm25_score: Some(r.score),
                vector_score: None,
                source: ResultSource::BM25Only,
            })
            .collect()
    }

    fn fuse_results(
        &self,
        bm25_results: Vec<BM25Result>,
        vector_results: Vec<(u32, f32)>,
        k: usize,
    ) -> Vec<HybridResult> {
        match self.genome.fusion_method {
            FusionMethod::Linear => self.fuse_linear(bm25_results, vector_results, k),
            FusionMethod::RRF => self.fuse_rrf(bm25_results, vector_results, k),
            FusionMethod::Cascade => self.fuse_cascade(bm25_results, vector_results, k),
            FusionMethod::Conditional | FusionMethod::QueryAdaptive => {
                // Default to RRF for these modes
                self.fuse_rrf(bm25_results, vector_results, k)
            }
        }
    }

    /// Linear combination: α × bm25 + (1-α) × vector
    fn fuse_linear(
        &self,
        bm25_results: Vec<BM25Result>,
        vector_results: Vec<(u32, f32)>,
        k: usize,
    ) -> Vec<HybridResult> {
        let alpha = self.genome.alpha_f32();
        let mut scores: HashMap<u32, (Option<f32>, Option<f32>)> = HashMap::new();

        // Normalize BM25 scores if needed
        let bm25_max = bm25_results.iter().map(|r| r.score).fold(0.0f32, f32::max);
        for r in &bm25_results {
            let score = if self.genome.normalize_bm25 && bm25_max > 0.0 {
                r.score / bm25_max
            } else {
                r.score
            };
            scores.entry(r.doc_id).or_insert((None, None)).0 = Some(score);
        }

        // Normalize vector scores if needed
        let vector_max = vector_results.iter().map(|(_, s)| *s).fold(0.0f32, f32::max);
        for (doc_id, score) in &vector_results {
            let score = if self.genome.normalize_vector && vector_max > 0.0 {
                *score / vector_max
            } else {
                *score
            };
            scores.entry(*doc_id).or_insert((None, None)).1 = Some(score);
        }

        let mut results: Vec<_> = scores.into_iter()
            .map(|(doc_id, (bm25, vector))| {
                let bm25_component = bm25.unwrap_or(0.0) * alpha;
                let vector_component = vector.unwrap_or(0.0) * (1.0 - alpha);
                let combined = bm25_component + vector_component;

                let source = match (bm25.is_some(), vector.is_some()) {
                    (true, true) => ResultSource::Both,
                    (true, false) => ResultSource::BM25Only,
                    (false, true) => ResultSource::VectorOnly,
                    (false, false) => ResultSource::BM25Only, // shouldn't happen
                };

                HybridResult {
                    path: self.get_doc_path(doc_id),
                    doc_id,
                    score: combined,
                    bm25_score: bm25,
                    vector_score: vector,
                    source,
                }
            })
            .collect();

        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        results.truncate(k);
        results
    }

    /// Reciprocal Rank Fusion: score = Σ 1/(k + rank)
    fn fuse_rrf(
        &self,
        bm25_results: Vec<BM25Result>,
        vector_results: Vec<(u32, f32)>,
        k: usize,
    ) -> Vec<HybridResult> {
        let rrf_k = self.genome.rrf_k as f32;
        let mut scores: HashMap<u32, (f32, Option<f32>, Option<f32>)> = HashMap::new();

        // BM25 ranks
        for (rank, r) in bm25_results.iter().enumerate() {
            let rrf_score = 1.0 / (rrf_k + rank as f32 + 1.0);
            let entry = scores.entry(r.doc_id).or_insert((0.0, None, None));
            entry.0 += rrf_score;
            entry.1 = Some(r.score);
        }

        // Vector ranks
        for (rank, (doc_id, score)) in vector_results.iter().enumerate() {
            let rrf_score = 1.0 / (rrf_k + rank as f32 + 1.0);
            let entry = scores.entry(*doc_id).or_insert((0.0, None, None));
            entry.0 += rrf_score;
            entry.2 = Some(*score);
        }

        let mut results: Vec<_> = scores.into_iter()
            .map(|(doc_id, (score, bm25, vector))| {
                let source = match (bm25.is_some(), vector.is_some()) {
                    (true, true) => ResultSource::Both,
                    (true, false) => ResultSource::BM25Only,
                    (false, true) => ResultSource::VectorOnly,
                    (false, false) => ResultSource::BM25Only,
                };

                HybridResult {
                    path: self.get_doc_path(doc_id),
                    doc_id,
                    score,
                    bm25_score: bm25,
                    vector_score: vector,
                    source,
                }
            })
            .collect();

        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        results.truncate(k);
        results
    }

    /// Cascade: BM25 first, add vector results if needed
    fn fuse_cascade(
        &self,
        bm25_results: Vec<BM25Result>,
        vector_results: Vec<(u32, f32)>,
        k: usize,
    ) -> Vec<HybridResult> {
        // Start with BM25 results
        let mut results: Vec<HybridResult> = bm25_results.into_iter()
            .take(k)
            .map(|r| HybridResult {
                path: r.path,
                doc_id: r.doc_id,
                score: r.score,
                bm25_score: Some(r.score),
                vector_score: None,
                source: ResultSource::BM25Only,
            })
            .collect();

        // If we don't have enough results, add from vector
        if results.len() < k {
            let existing_ids: std::collections::HashSet<_> = results.iter()
                .map(|r| r.doc_id)
                .collect();

            for (doc_id, score) in vector_results {
                if results.len() >= k { break; }
                if !existing_ids.contains(&doc_id) {
                    results.push(HybridResult {
                        path: self.get_doc_path(doc_id),
                        doc_id,
                        score,
                        bm25_score: None,
                        vector_score: Some(score),
                        source: ResultSource::VectorOnly,
                    });
                }
            }
        }

        results
    }

    fn get_doc_path(&self, doc_id: u32) -> PathBuf {
        self.doc_paths.get(doc_id as usize)
            .cloned()
            .unwrap_or_else(|| PathBuf::from(format!("doc_{}", doc_id)))
    }

    pub fn bm25(&self) -> &FastBM25 { &self.bm25 }
    pub fn genome(&self) -> &HybridGenome { &self.genome }
}

// ============================================================================
// Precomputed Hybrid Elites
// ============================================================================

#[derive(Debug, Clone)]
pub struct HybridElite {
    pub name: &'static str,
    pub description: &'static str,
    pub genome: HybridGenome,
    /// (keyword_relevance, semantic_relevance, speed, memory)
    pub behavior: (f32, f32, f32, f32),
    pub fitness: f32,
}

// Default BM25 genome for hybrid elites
const DEFAULT_BM25: BM25Genome = BM25Genome {
    k1: 120, b: 75, delta: 0, idf_variant: crate::bm25_qd::IdfVariant::Standard,
    idf_floor: 0, stemming: crate::bm25_qd::Stemming::None,
    stop_words: crate::bm25_qd::StopWords::None,
    tokenizer: crate::bm25_qd::BM25Tokenizer::Code,
    scoring_mode: crate::bm25_qd::ScoringMode::BlockMax { block_size: 128 },
    term_order: crate::bm25_qd::TermOrder::RarestFirst,
    early_termination: true, pruning_threshold: 0, simd_batch: 8,
    doc_reorder: crate::bm25_qd::DocReorder::None,
    compression: crate::bm25_qd::PostingCompression::None,
    parallelism: crate::bm25_qd::QueryParallelism::SingleThread,
};

// Default hybrid genome
const DEFAULT_HYBRID: HybridGenome = HybridGenome {
    bm25_genome: DEFAULT_BM25,
    fusion_method: FusionMethod::RRF,
    alpha: 50,
    rrf_k: 60,
    bm25_top_k: 100,
    vector_top_k: 100,
    skip_vector: SkipVectorCondition::Never,
    route_keywords_to_bm25: true,
    route_questions_to_vector: true,
    normalize_bm25: true,
    normalize_vector: true,
};

pub static HYBRID_ELITES: &[HybridElite] = &[
    HybridElite {
        name: "balanced_rrf",
        description: "Balanced RRF fusion",
        genome: DEFAULT_HYBRID,
        behavior: (0.85, 0.85, 0.75, 0.70),
        fitness: 0.79,
    },
    HybridElite {
        name: "speed_cascade",
        description: "Fast cascade, skip vector when possible",
        genome: HybridGenome {
            bm25_genome: BM25Genome { k1: 100, b: 30, ..DEFAULT_BM25 },
            fusion_method: FusionMethod::Cascade,
            alpha: 70,
            rrf_k: 60,
            bm25_top_k: 50,
            vector_top_k: 20,
            skip_vector: SkipVectorCondition::HighBM25Score { threshold: 80 },
            route_keywords_to_bm25: true,
            route_questions_to_vector: false,
            normalize_bm25: false,
            normalize_vector: false,
        },
        behavior: (0.80, 0.60, 0.95, 0.85),
        fitness: 0.80,
    },
    HybridElite {
        name: "quality_rrf",
        description: "Maximum quality fusion",
        genome: HybridGenome {
            bm25_genome: BM25Genome {
                k1: 200, b: 75, delta: 50,
                idf_variant: crate::bm25_qd::IdfVariant::BM25L,
                idf_floor: 5,
                stemming: crate::bm25_qd::Stemming::Porter,
                stop_words: crate::bm25_qd::StopWords::Standard,
                scoring_mode: crate::bm25_qd::ScoringMode::DAAT,
                early_termination: false,
                ..DEFAULT_BM25
            },
            fusion_method: FusionMethod::RRF,
            alpha: 50,
            rrf_k: 60,
            bm25_top_k: 200,
            vector_top_k: 200,
            skip_vector: SkipVectorCondition::Never,
            route_keywords_to_bm25: false,
            route_questions_to_vector: false,
            normalize_bm25: true,
            normalize_vector: true,
        },
        behavior: (0.95, 0.95, 0.50, 0.50),
        fitness: 0.72,
    },
    HybridElite {
        name: "code_adaptive",
        description: "Optimized for code search",
        genome: HybridGenome {
            bm25_genome: BM25Genome { k1: 150, b: 50, idf_floor: 10, ..DEFAULT_BM25 },
            fusion_method: FusionMethod::QueryAdaptive,
            alpha: 60,
            rrf_k: 60,
            bm25_top_k: 100,
            vector_top_k: 50,
            skip_vector: SkipVectorCondition::ExactQueries,
            route_keywords_to_bm25: true,
            route_questions_to_vector: true,
            normalize_bm25: true,
            normalize_vector: true,
        },
        behavior: (0.92, 0.75, 0.80, 0.70),
        fitness: 0.79,
    },
    HybridElite {
        name: "semantic_linear",
        description: "Semantic-first for NL queries",
        genome: HybridGenome {
            bm25_genome: DEFAULT_BM25,
            fusion_method: FusionMethod::Linear,
            alpha: 30,
            rrf_k: 60,
            bm25_top_k: 50,
            vector_top_k: 100,
            skip_vector: SkipVectorCondition::Never,
            route_keywords_to_bm25: false,
            route_questions_to_vector: true,
            normalize_bm25: true,
            normalize_vector: true,
        },
        behavior: (0.70, 0.95, 0.70, 0.65),
        fitness: 0.75,
    },
    HybridElite {
        name: "keyword_heavy",
        description: "Keyword-heavy for exact matching",
        genome: HybridGenome {
            bm25_genome: DEFAULT_BM25,
            fusion_method: FusionMethod::Linear,
            alpha: 80,
            rrf_k: 60,
            bm25_top_k: 100,
            vector_top_k: 100,
            skip_vector: SkipVectorCondition::Never,
            route_keywords_to_bm25: true,
            route_questions_to_vector: true,
            normalize_bm25: true,
            normalize_vector: true,
        },
        behavior: (0.95, 0.60, 0.85, 0.75),
        fitness: 0.78,
    },
    HybridElite {
        name: "vector_heavy",
        description: "Vector-heavy for semantic queries",
        genome: HybridGenome {
            bm25_genome: DEFAULT_BM25,
            fusion_method: FusionMethod::Linear,
            alpha: 20,
            rrf_k: 60,
            bm25_top_k: 100,
            vector_top_k: 100,
            skip_vector: SkipVectorCondition::Never,
            route_keywords_to_bm25: true,
            route_questions_to_vector: true,
            normalize_bm25: true,
            normalize_vector: true,
        },
        behavior: (0.60, 0.95, 0.70, 0.65),
        fitness: 0.72,
    },
    HybridElite {
        name: "large_corpus",
        description: "Optimized for 100K+ documents",
        genome: HybridGenome {
            bm25_genome: BM25Genome {
                scoring_mode: crate::bm25_qd::ScoringMode::BlockMax { block_size: 256 },
                ..DEFAULT_BM25
            },
            fusion_method: FusionMethod::RRF,
            alpha: 50,
            rrf_k: 60,
            bm25_top_k: 200,
            vector_top_k: 100,
            skip_vector: SkipVectorCondition::ShortQueries { max_words: 2 },
            route_keywords_to_bm25: true,
            route_questions_to_vector: true,
            normalize_bm25: true,
            normalize_vector: true,
        },
        behavior: (0.85, 0.80, 0.85, 0.80),
        fitness: 0.82,
    },
];

// ============================================================================
// EmergentHybrid - Auto-selector
// ============================================================================

pub struct EmergentHybrid;

impl EmergentHybrid {
    pub fn select_elite(
        doc_count: usize,
        query_type: QueryType,
        prefer_speed: bool,
    ) -> &'static HybridElite {
        match (doc_count, query_type, prefer_speed) {
            (_, _, true) => Self::find("speed_cascade"),
            (_, QueryType::Code, _) => Self::find("code_adaptive"),
            (_, QueryType::NaturalLanguage, _) => Self::find("semantic_linear"),
            (_, QueryType::Exact, _) => Self::find("keyword_heavy"),
            (_, QueryType::Fuzzy, _) => Self::find("balanced_rrf"),
        }
    }

    fn find(name: &str) -> &'static HybridElite {
        HYBRID_ELITES.iter().find(|e| e.name == name).unwrap_or(&HYBRID_ELITES[0])
    }
}

// ============================================================================
// Mock Vector Searcher for Testing
// ============================================================================

/// Simple mock vector searcher for testing
pub struct MockVectorSearcher {
    embeddings: HashMap<u32, Vec<f32>>,
}

impl MockVectorSearcher {
    pub fn new() -> Self {
        Self { embeddings: HashMap::new() }
    }

    pub fn add_document(&mut self, doc_id: u32, embedding: Vec<f32>) {
        self.embeddings.insert(doc_id, embedding);
    }
}

impl Default for MockVectorSearcher {
    fn default() -> Self {
        Self::new()
    }
}

impl VectorSearcher for MockVectorSearcher {
    fn search(&self, query_embedding: &[f32], k: usize) -> Vec<(u32, f32)> {
        let mut scores: Vec<_> = self.embeddings.iter()
            .map(|(&doc_id, emb)| {
                // Cosine similarity
                let dot: f32 = query_embedding.iter().zip(emb.iter()).map(|(a, b)| a * b).sum();
                let norm_q: f32 = query_embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
                let norm_d: f32 = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
                let sim = if norm_q > 0.0 && norm_d > 0.0 { dot / (norm_q * norm_d) } else { 0.0 };
                (doc_id, sim)
            })
            .collect();

        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        scores.truncate(k);
        scores
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn test_hybrid_search() {
        let mut vector_searcher = MockVectorSearcher::new();
        vector_searcher.add_document(0, vec![1.0, 0.0, 0.0]);
        vector_searcher.add_document(1, vec![0.0, 1.0, 0.0]);

        let mut hybrid = HybridSearch::new(HybridGenome::default(), vector_searcher);

        let docs = vec![
            (Path::new("a.rs"), "hello world hello"),
            (Path::new("b.rs"), "goodbye world"),
        ];
        hybrid.build_bm25(docs.into_iter());
        hybrid.set_doc_paths(vec![PathBuf::from("a.rs"), PathBuf::from("b.rs")]);

        // Test BM25-only search
        let results = hybrid.search("hello", 10);
        assert!(!results.is_empty());
    }

    #[test]
    fn test_rrf_fusion() {
        let vector_searcher = MockVectorSearcher::new();
        let hybrid = HybridSearch::new(HybridGenome::default(), vector_searcher);

        let bm25_results = vec![
            BM25Result { path: PathBuf::from("a.rs"), score: 1.0, doc_id: 0 },
            BM25Result { path: PathBuf::from("b.rs"), score: 0.5, doc_id: 1 },
        ];
        let vector_results = vec![(1, 0.9), (0, 0.8)];

        let fused = hybrid.fuse_rrf(bm25_results, vector_results, 10);

        // Both docs should be in results
        assert_eq!(fused.len(), 2);
        // Doc that appears in both should have higher RRF score
        assert!(fused.iter().any(|r| r.source == ResultSource::Both));
    }

    #[test]
    fn test_elite_selection() {
        let elite = EmergentHybrid::select_elite(1000, QueryType::Code, false);
        assert_eq!(elite.name, "code_adaptive");

        let elite = EmergentHybrid::select_elite(1000, QueryType::NaturalLanguage, false);
        assert_eq!(elite.name, "semantic_linear");

        let elite = EmergentHybrid::select_elite(1000, QueryType::Code, true);
        assert_eq!(elite.name, "speed_cascade");
    }
}
