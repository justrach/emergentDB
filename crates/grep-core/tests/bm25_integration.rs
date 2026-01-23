//! Integration tests for BM25QD engine

use std::path::Path;
use grep_core::bm25_qd::{FastBM25, BM25Genome, BM25_ELITES, EmergentBM25, QueryType, ScoringMode};

#[test]
fn test_basic_bm25_search() {
    let mut bm25 = FastBM25::with_default();

    let docs = vec![
        ("doc1.rs", "fn main() { println!(\"hello world\"); }"),
        ("doc2.rs", "fn search(query: &str) -> Vec<Result> { search_index(query) }"),
        ("doc3.rs", "struct Config { timeout: u64, retries: u8 }"),
        ("doc4.rs", "fn search_all(pattern: &str) -> Option<Match> { None }"),
    ];

    bm25.build(docs.iter().map(|(p, c)| (Path::new(*p), *c)));

    let results = bm25.search("search", 10);
    assert!(!results.is_empty(), "Should find results for 'search'");
}

#[test]
fn test_taat_elite_returns_results() {
    // Test with TAAT mode (simplest, most reliable)
    let docs = vec![
        ("a.rs", "use std::collections::HashMap;"),
        ("b.rs", "let map: HashMap<String, Vec<u8>> = HashMap::new();"),
        ("c.rs", "fn process(data: &[u8]) -> Result<(), Error> { Ok(()) }"),
    ];

    let genome = BM25Genome {
        scoring_mode: ScoringMode::TAAT,
        ..Default::default()
    };
    let mut bm25 = FastBM25::new(genome);
    bm25.build(docs.iter().map(|(p, c)| (Path::new(*p), *c)));
    let results = bm25.search("HashMap", 10);
    assert!(!results.is_empty(), "TAAT should find 'HashMap'");
}

#[test]
fn test_quantized_scoring() {
    let docs = vec![
        ("a.txt", "the quick brown fox jumps over the lazy dog"),
        ("b.txt", "a quick red fox runs through the forest"),
        ("c.txt", "the dog sleeps by the fire"),
    ];

    let genome = BM25Genome {
        scoring_mode: ScoringMode::Quantized { bits: 8 },
        ..Default::default()
    };
    let mut bm25 = FastBM25::new(genome);
    bm25.build(docs.iter().map(|(p, c)| (Path::new(*p), *c)));
    let results = bm25.search("fox", 10);
    assert!(!results.is_empty(), "Quantized should find 'fox'");
}

#[test]
fn test_query_type_classification() {
    // NL queries contain question words
    assert_eq!(QueryType::classify("what is BM25"), QueryType::NaturalLanguage);
    // Code queries have code-like patterns
    assert_eq!(QueryType::classify("fn main()"), QueryType::Code);
}

#[test]
fn test_emergent_selects_valid_elite() {
    let elite = EmergentBM25::select_elite(100, QueryType::Code);
    assert!(!elite.name.is_empty());

    let elite = EmergentBM25::select_elite(10000, QueryType::NaturalLanguage);
    assert!(!elite.name.is_empty());

    let elite = EmergentBM25::select_elite(100000, QueryType::Exact);
    assert!(!elite.name.is_empty());
}

#[test]
fn test_empty_corpus() {
    let mut bm25 = FastBM25::with_default();
    let docs: Vec<(&str, &str)> = vec![];
    bm25.build(docs.iter().map(|(p, c)| (Path::new(*p), *c)));
    let results = bm25.search("anything", 10);
    assert!(results.is_empty());
}

#[test]
fn test_bm25_elites_exist() {
    assert!(BM25_ELITES.len() >= 11, "Should have at least 11 elites");
    for elite in BM25_ELITES {
        assert!(!elite.name.is_empty());
        assert!(!elite.description.is_empty());
        assert!(elite.fitness > 0.0);
    }
}

#[test]
fn test_impact_ordered_scoring() {
    let docs: Vec<(&str, &str)> = (0..100)
        .map(|i| {
            // Create enough docs for impact-ordered to work well
            if i % 3 == 0 {
                ("a.rs", "fn search_handler(req: Request) -> Response { search(req) }")
            } else if i % 3 == 1 {
                ("b.rs", "struct Database { connection: Pool, timeout: Duration }")
            } else {
                ("c.rs", "fn process_batch(items: Vec<Item>) -> Vec<Result> { vec![] }")
            }
        })
        .collect();

    let genome = BM25Genome {
        scoring_mode: ScoringMode::ImpactOrdered,
        ..Default::default()
    };
    let mut bm25 = FastBM25::new(genome);
    bm25.build(docs.iter().map(|(p, c)| (Path::new(*p), *c)));
    let results = bm25.search("search", 10);
    assert!(!results.is_empty(), "ImpactOrdered should find 'search'");
}
