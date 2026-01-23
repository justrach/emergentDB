//! End-to-end integration test: BM25 + Vector → HybridSearch
//!
//! Demonstrates how all pieces of grep-core connect:
//!
//! ```text
//! Documents ─┬─→ FastBM25 (lexical index)    ─┐
//!             │                                 │
//!             └─→ VectorSearcher (embeddings) ─┤
//!                                               ▼
//!                                       HybridSearch
//!                                       (RRF fusion)
//!                                               │
//!                                               ▼
//!                                      HybridResult[]
//!                                  (combined rankings)
//! ```

use std::path::{Path, PathBuf};
use grep_core::bm25_qd::{FastBM25, BM25Genome, BM25_ELITES, EmergentBM25, QueryType, ScoringMode};
use grep_core::hybrid::{
    HybridSearch, HybridGenome, HybridResult, FusionMethod,
    MockVectorSearcher, VectorSearcher, ResultSource,
    HYBRID_ELITES, EmergentHybrid,
};

/// Simulates a real codebase with both text and embeddings
fn build_test_corpus() -> (Vec<(&'static str, &'static str)>, MockVectorSearcher) {
    let docs = vec![
        ("src/auth.rs", "pub fn authenticate(user: &str, password: &str) -> Result<Token, AuthError> { validate_credentials(user, password) }"),
        ("src/db.rs", "pub fn connect_database(url: &str) -> Result<Pool, DbError> { Pool::new(url).map_err(DbError::from) }"),
        ("src/handler.rs", "pub async fn login_handler(req: Request) -> Response { let creds = req.json::<Credentials>().await?; authenticate(&creds.user, &creds.pass) }"),
        ("src/error.rs", "pub enum AppError { Auth(AuthError), Database(DbError), NotFound, Internal(String) }"),
        ("src/config.rs", "pub struct Config { pub db_url: String, pub port: u16, pub max_connections: u32, pub timeout_ms: u64 }"),
        ("src/middleware.rs", "pub fn auth_middleware(req: Request) -> Result<Request, AuthError> { verify_token(req.header(\"Authorization\")) }"),
        ("src/search.rs", "pub fn search_documents(query: &str, index: &Index) -> Vec<SearchResult> { index.query(query).rank_by_relevance() }"),
        ("src/cache.rs", "pub struct LruCache<K, V> { capacity: usize, map: HashMap<K, V>, order: VecDeque<K> }"),
    ];

    // Create mock vector embeddings (simulating what Gemini/OpenAI would produce)
    // Each embedding is a simple 4-dim vector for testing
    let mut vector_searcher = MockVectorSearcher::new();

    // Auth-related docs get similar embeddings (clustered in semantic space)
    vector_searcher.add_document(0, vec![0.9, 0.1, 0.0, 0.0]);  // auth.rs
    vector_searcher.add_document(5, vec![0.85, 0.15, 0.0, 0.0]); // middleware.rs (auth-related)
    vector_searcher.add_document(2, vec![0.7, 0.3, 0.0, 0.0]);   // handler.rs (login-related)

    // DB-related docs cluster together
    vector_searcher.add_document(1, vec![0.0, 0.9, 0.1, 0.0]);   // db.rs
    vector_searcher.add_document(4, vec![0.0, 0.7, 0.3, 0.0]);   // config.rs (has db_url)

    // Error handling
    vector_searcher.add_document(3, vec![0.4, 0.4, 0.2, 0.0]);   // error.rs (mixed)

    // Search/cache (different cluster)
    vector_searcher.add_document(6, vec![0.0, 0.0, 0.9, 0.1]);   // search.rs
    vector_searcher.add_document(7, vec![0.0, 0.0, 0.1, 0.9]);   // cache.rs

    (docs, vector_searcher)
}

// ============================================================================
// Test 1: BM25-only path (exact keyword match)
// ============================================================================

#[test]
fn test_bm25_finds_exact_identifiers() {
    let (docs, _) = build_test_corpus();

    let mut bm25 = FastBM25::new(BM25Genome {
        scoring_mode: ScoringMode::TAAT,
        ..Default::default()
    });
    bm25.build(docs.iter().map(|(p, c)| (Path::new(*p), *c)));

    // Exact identifier search - BM25 excels here
    let results = bm25.search("authenticate", 5);
    assert!(!results.is_empty());
    // auth.rs should rank highest (has "authenticate" as function name)
    assert!(results[0].path.to_str().unwrap().contains("auth"));

    // Search for database connection
    let results = bm25.search("connect_database", 5);
    assert!(!results.is_empty());
    assert!(results[0].path.to_str().unwrap().contains("db"));
}

// ============================================================================
// Test 2: Vector-only path (semantic similarity)
// ============================================================================

#[test]
fn test_vector_finds_semantic_matches() {
    let (_, vector_searcher) = build_test_corpus();

    // Query: "authentication" - embedding close to auth cluster
    let query_embedding = vec![0.88, 0.12, 0.0, 0.0];
    let results = vector_searcher.search(&query_embedding, 3);

    assert_eq!(results.len(), 3);
    // Top results should be auth-related docs (0=auth.rs, 5=middleware.rs, 2=handler.rs)
    assert_eq!(results[0].0, 0);  // auth.rs is closest
    assert_eq!(results[1].0, 5);  // middleware.rs next
}

// ============================================================================
// Test 3: Hybrid search - RRF fusion combines both signals
// ============================================================================

#[test]
fn test_hybrid_rrf_combines_bm25_and_vector() {
    let (docs, vector_searcher) = build_test_corpus();

    let genome = HybridGenome {
        fusion_method: FusionMethod::RRF,
        rrf_k: 60,
        bm25_top_k: 10,
        vector_top_k: 10,
        route_keywords_to_bm25: false,  // Don't route, test fusion
        route_questions_to_vector: false,
        normalize_bm25: true,
        normalize_vector: true,
        ..Default::default()
    };

    let mut hybrid = HybridSearch::new(genome, vector_searcher);
    let doc_paths: Vec<PathBuf> = docs.iter().map(|(p, _)| PathBuf::from(p)).collect();
    hybrid.build_bm25(docs.iter().map(|(p, c)| (Path::new(*p), *c)));
    hybrid.set_doc_paths(doc_paths);

    // Search with pre-computed embedding (simulating "authentication" query)
    let query_embedding = vec![0.88, 0.12, 0.0, 0.0];
    let results = hybrid.search_with_embedding("authenticate", &query_embedding, 5);

    assert!(!results.is_empty());

    // Results that appear in BOTH BM25 and vector should rank higher
    let both_results: Vec<_> = results.iter()
        .filter(|r| r.source == ResultSource::Both)
        .collect();
    if !both_results.is_empty() {
        // If a doc appears in both, it should be ranked highly
        assert!(both_results[0].score > 0.0);
    }
}

// ============================================================================
// Test 4: Query routing - code queries go to BM25, NL to vector
// ============================================================================

#[test]
fn test_query_routing() {
    let (docs, vector_searcher) = build_test_corpus();

    let genome = HybridGenome {
        route_keywords_to_bm25: true,
        route_questions_to_vector: true,
        ..Default::default()
    };

    let mut hybrid = HybridSearch::new(genome, vector_searcher);
    hybrid.build_bm25(docs.iter().map(|(p, c)| (Path::new(*p), *c)));

    // Code query → routed to BM25 only
    let results = hybrid.search("fn authenticate(", 5);
    assert!(!results.is_empty());
    // All results should be BM25Only (code query was routed)
    for r in &results {
        assert_eq!(r.source, ResultSource::BM25Only);
    }
}

// ============================================================================
// Test 5: Linear fusion with alpha weighting
// ============================================================================

#[test]
fn test_linear_fusion_alpha() {
    let (docs, vector_searcher) = build_test_corpus();

    // BM25-heavy (alpha=0.8 means 80% BM25 weight)
    let bm25_heavy = HybridGenome {
        fusion_method: FusionMethod::Linear,
        alpha: 80,
        route_keywords_to_bm25: false,
        route_questions_to_vector: false,
        ..Default::default()
    };

    let mut hybrid = HybridSearch::new(bm25_heavy, vector_searcher);
    hybrid.build_bm25(docs.iter().map(|(p, c)| (Path::new(*p), *c)));

    let query_embedding = vec![0.88, 0.12, 0.0, 0.0];
    let results = hybrid.search_with_embedding("AuthError", &query_embedding, 5);
    assert!(!results.is_empty());
    // BM25 weight dominates, so exact match for "AuthError" should rank high
}

// ============================================================================
// Test 6: Cascade fusion - vector as fallback
// ============================================================================

#[test]
fn test_cascade_fusion() {
    let (docs, vector_searcher) = build_test_corpus();

    let genome = HybridGenome {
        fusion_method: FusionMethod::Cascade,
        skip_vector: grep_core::hybrid::SkipVectorCondition::HighBM25Score { threshold: 80 },
        route_keywords_to_bm25: false,
        route_questions_to_vector: false,
        ..Default::default()
    };

    let mut hybrid = HybridSearch::new(genome, vector_searcher);
    hybrid.build_bm25(docs.iter().map(|(p, c)| (Path::new(*p), *c)));

    // High-confidence BM25 match → should skip vector
    let results = hybrid.search("connect_database", 5);
    assert!(!results.is_empty());
}

// ============================================================================
// Test 7: EmergentHybrid auto-selector
// ============================================================================

#[test]
fn test_emergent_hybrid_selection() {
    // Code search → should pick code_adaptive
    let elite = EmergentHybrid::select_elite(1000, QueryType::Code, false);
    assert_eq!(elite.name, "code_adaptive");

    // NL query → should pick semantic_linear
    let elite = EmergentHybrid::select_elite(1000, QueryType::NaturalLanguage, false);
    assert_eq!(elite.name, "semantic_linear");

    // Repeated speed-critical → speed_cascade
    let elite = EmergentHybrid::select_elite(1000, QueryType::Code, true);
    assert_eq!(elite.name, "speed_cascade");

    // Large corpus + Exact → keyword_heavy (exact matches prefer BM25)
    let elite = EmergentHybrid::select_elite(200000, QueryType::Exact, false);
    assert_eq!(elite.name, "keyword_heavy");
}

// ============================================================================
// Test 8: Full pipeline - EmergentBM25 + HybridSearch together
// ============================================================================

#[test]
fn test_full_pipeline_emergent_hybrid() {
    let (docs, vector_searcher) = build_test_corpus();

    // Step 1: EmergentBM25 selects optimal BM25 elite for this corpus
    let bm25_elite = EmergentBM25::select_elite(docs.len(), QueryType::Code);
    println!("Selected BM25 elite: {} ({})", bm25_elite.name, bm25_elite.description);

    // Step 2: EmergentHybrid selects optimal fusion strategy
    let hybrid_elite = EmergentHybrid::select_elite(docs.len(), QueryType::Code, false);
    println!("Selected Hybrid elite: {} ({})", hybrid_elite.name, hybrid_elite.description);

    // Step 3: Build hybrid search with selected strategies
    let mut genome = hybrid_elite.genome.clone();
    genome.bm25_genome = bm25_elite.genome.clone();

    let mut hybrid = HybridSearch::new(genome, vector_searcher);
    hybrid.build_bm25(docs.iter().map(|(p, c)| (Path::new(*p), *c)));

    // Step 4: Search
    let results = hybrid.search("fn authenticate", 5);
    assert!(!results.is_empty(), "Full pipeline should find results");
    println!("Results for 'fn authenticate':");
    for r in &results {
        println!("  {} (score={:.4}, source={:?})", r.path.display(), r.score, r.source);
    }
}

// ============================================================================
// Test 9: All 7 hybrid elites work
// ============================================================================

#[test]
fn test_all_hybrid_elites() {
    let (docs, _) = build_test_corpus();

    for elite in HYBRID_ELITES {
        let vector_searcher = MockVectorSearcher::new();
        let mut hybrid = HybridSearch::new(elite.genome.clone(), vector_searcher);
        hybrid.build_bm25(docs.iter().map(|(p, c)| (Path::new(*p), *c)));

        // Every elite should handle a basic query without panicking
        let results = hybrid.search("error", 5);
        // Not asserting non-empty since some elites may route to vector-only
        // and MockVectorSearcher has no embeddings here
        println!("Elite '{}': {} results", elite.name, results.len());
    }
}
