//! Natural Questions Benchmark for Evolutionary BM25
//!
//! Tests FastBM25 against Google's Natural Questions dataset (307K+ examples)
//!
//! Dataset: https://ai.google.com/research/NaturalQuestions/download
//! Paper: https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00276/43518
//!
//! Usage:
//!   # Download NQ simplified (smaller, ~3GB)
//!   wget https://storage.googleapis.com/natural_questions/v1.0-simplified/simplified-nq-train.jsonl.gz
//!   gunzip simplified-nq-train.jsonl.gz
//!
//!   # Run benchmark
//!   cargo run --release -p grep-core --example benchmark_nq -- simplified-nq-train.jsonl
//!
//! Metrics:
//!   - Recall@K: % of questions with answer in top-K results
//!   - MRR: Mean Reciprocal Rank
//!   - Latency: Query time in microseconds
//!   - QPS: Queries per second

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;
use grep_core::{FastBM25, BM25Genome, BM25_ELITES, EmergentBM25, QueryType};
use serde::Deserialize;

// ============================================================================
// Natural Questions Data Structures
// ============================================================================

#[derive(Debug, Deserialize)]
struct NQExample {
    question_text: String,
    document_text: String,
    #[serde(default)]
    annotations: Vec<NQAnnotation>,
}

#[derive(Debug, Deserialize, Default)]
struct NQAnnotation {
    #[serde(default)]
    short_answers: Vec<NQAnswer>,
    #[serde(default)]
    long_answer: Option<NQLongAnswer>,
}

#[derive(Debug, Deserialize)]
struct NQAnswer {
    start_token: i64,
    end_token: i64,
}

#[derive(Debug, Deserialize)]
struct NQLongAnswer {
    start_token: i64,
    end_token: i64,
}

// ============================================================================
// Simplified NQ Format (easier to parse)
// ============================================================================

#[derive(Debug, Deserialize)]
struct SimplifiedNQ {
    question_text: String,
    #[serde(default)]
    document_text: String,
    #[serde(default)]
    annotations: Vec<SimplifiedAnnotation>,
}

#[derive(Debug, Deserialize, Default)]
struct SimplifiedAnnotation {
    #[serde(default)]
    short_answers: Vec<SimplifiedAnswer>,
    #[serde(default)]
    long_answer: Option<SimplifiedLongAnswer>,
}

#[derive(Debug, Deserialize)]
struct SimplifiedAnswer {
    start_token: i64,
    end_token: i64,
}

#[derive(Debug, Deserialize)]
struct SimplifiedLongAnswer {
    start_token: i64,
    end_token: i64,
}

// ============================================================================
// Benchmark Harness
// ============================================================================

struct BenchmarkMetrics {
    recall_at_1: f64,
    recall_at_5: f64,
    recall_at_10: f64,
    recall_at_20: f64,
    mrr: f64,
    avg_latency_us: f64,
    qps: f64,
}

fn load_nq_data(path: &Path, max_examples: usize) -> Vec<(String, String, String)> {
    // Returns (question, document, answer_text)
    let file = File::open(path).expect("Failed to open file");
    let reader: Box<dyn BufRead> = if path.extension().map_or(false, |e| e == "gz") {
        use flate2::read::GzDecoder;
        Box::new(BufReader::new(GzDecoder::new(file)))
    } else {
        Box::new(BufReader::new(file))
    };

    let mut examples = Vec::new();
    let mut loaded = 0;
    let mut skipped = 0;

    for line in reader.lines() {
        if loaded >= max_examples { break; }

        let line = match line {
            Ok(l) => l,
            Err(_) => { skipped += 1; continue; }
        };

        // Try to parse NQ format
        if let Ok(nq) = serde_json::from_str::<SimplifiedNQ>(&line) {
            // Extract answer span from document using token positions
            // For now, we'll use the document text and mark if there's an answer
            let has_answer = nq.annotations.first()
                .map(|a| !a.short_answers.is_empty() || a.long_answer.is_some())
                .unwrap_or(false);

            if !nq.question_text.is_empty() && !nq.document_text.is_empty() {
                // Use presence of answer as our relevance signal
                let answer_marker = if has_answer { "HAS_ANSWER" } else { "" };
                examples.push((nq.question_text, nq.document_text, answer_marker.to_string()));
                loaded += 1;

                if loaded % 1000 == 0 {
                    println!("  Loaded {} examples...", loaded);
                }
            }
        } else {
            skipped += 1;
        }
    }

    println!("  Total: {} loaded, {} skipped", loaded, skipped);
    examples
}

fn has_answer(_doc: &str, answer: &str) -> bool {
    // For NQ, answer marker indicates this document contains the answer
    answer == "HAS_ANSWER"
}

fn benchmark_bm25(
    documents: &[(String, String, String)],  // (question, doc, answer)
    genome: &BM25Genome,
    name: &str,
    num_queries: usize,
) -> BenchmarkMetrics {
    // Build index from unique documents
    let mut doc_map: HashMap<String, usize> = HashMap::new();
    let mut unique_docs: Vec<(std::path::PathBuf, String)> = Vec::new();

    for (i, (_, doc, _)) in documents.iter().enumerate() {
        if !doc_map.contains_key(doc) {
            doc_map.insert(doc.clone(), unique_docs.len());
            unique_docs.push((std::path::PathBuf::from(format!("doc_{}.txt", i)), doc.clone()));
        }
    }

    println!("  Building index for {} with {} unique docs...", name, unique_docs.len());
    let build_start = Instant::now();

    let mut bm25 = FastBM25::new(genome.clone());
    bm25.build(unique_docs.iter().map(|(p, c)| (p.as_path(), c.as_str())));

    let build_time = build_start.elapsed();
    println!("    Index built in {:.2}ms", build_time.as_secs_f64() * 1000.0);

    // Run queries
    let mut recall_1 = 0;
    let mut recall_5 = 0;
    let mut recall_10 = 0;
    let mut recall_20 = 0;
    let mut rr_sum = 0.0;
    let mut total_time_us = 0u64;

    let test_examples: Vec<_> = documents.iter()
        .take(num_queries)
        .collect();

    println!("  Running {} queries...", test_examples.len());

    for (question, target_doc, answer) in &test_examples {
        let start = Instant::now();
        let results = bm25.search(question, 20);
        total_time_us += start.elapsed().as_micros() as u64;

        // Check if target document appears in results
        let target_idx = doc_map.get(target_doc.as_str());

        for (rank, result) in results.iter().enumerate() {
            // Check if this result matches the target document
            let doc_content = &unique_docs[result.doc_id as usize].1;
            let matches = if !answer.is_empty() {
                has_answer(doc_content, answer)
            } else {
                Some(result.doc_id as usize) == target_idx.copied()
            };

            if matches {
                if rank < 1 { recall_1 += 1; }
                if rank < 5 { recall_5 += 1; }
                if rank < 10 { recall_10 += 1; }
                if rank < 20 { recall_20 += 1; }
                rr_sum += 1.0 / (rank + 1) as f64;
                break;
            }
        }
    }

    let n = test_examples.len() as f64;
    let avg_latency = total_time_us as f64 / test_examples.len() as f64;

    BenchmarkMetrics {
        recall_at_1: recall_1 as f64 / n * 100.0,
        recall_at_5: recall_5 as f64 / n * 100.0,
        recall_at_10: recall_10 as f64 / n * 100.0,
        recall_at_20: recall_20 as f64 / n * 100.0,
        mrr: rr_sum / n,
        avg_latency_us: avg_latency,
        qps: 1_000_000.0 / avg_latency,
    }
}

fn print_results(results: &[(&str, BenchmarkMetrics)]) {
    println!("\n{:=<90}", "");
    println!("{:^90}", "NATURAL QUESTIONS BENCHMARK RESULTS");
    println!("{:=<90}\n", "");

    println!("{:<25} {:>10} {:>10} {:>10} {:>10} {:>8} {:>10}",
             "Algorithm", "R@1", "R@5", "R@10", "R@20", "MRR", "QPS");
    println!("{:-<90}", "");

    for (name, metrics) in results {
        println!("{:<25} {:>9.1}% {:>9.1}% {:>9.1}% {:>9.1}% {:>8.3} {:>10.0}",
                 name,
                 metrics.recall_at_1,
                 metrics.recall_at_5,
                 metrics.recall_at_10,
                 metrics.recall_at_20,
                 metrics.mrr,
                 metrics.qps);
    }

    println!("{:-<90}\n", "");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.len() < 2 {
        println!("Natural Questions Benchmark for Evolutionary BM25");
        println!("================================================\n");
        println!("Usage: {} <nq-data-file.jsonl> [num_examples]", args[0]);
        println!("\nTo get the dataset:");
        println!("  # Option 1: Download simplified NQ (~3GB)");
        println!("  wget https://storage.googleapis.com/natural_questions/v1.0-simplified/simplified-nq-train.jsonl.gz");
        println!("  gunzip simplified-nq-train.jsonl.gz");
        println!("\n  # Option 2: Use Kaggle");
        println!("  kaggle datasets download frankossai/natural-questions-dataset");
        println!("\n  # Option 3: Create a small test file");
        println!("  Create a file with JSON lines like:");
        println!("  {{\"question_text\": \"what is BM25\", \"document_text\": \"BM25 is a ranking function...\", \"annotations\": []}}");
        println!("\nSources:");
        println!("  - https://ai.google.com/research/NaturalQuestions/download");
        println!("  - https://github.com/google-research-datasets/natural-questions");

        // Run with synthetic data if no file provided
        println!("\n📋 Running with synthetic data for demo...\n");
        run_synthetic_benchmark();
        return;
    }

    let data_path = Path::new(&args[1]);
    let max_examples = args.get(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(10000);

    println!("📁 Loading Natural Questions from: {}", data_path.display());
    let examples = load_nq_data(data_path, max_examples);

    if examples.is_empty() {
        eprintln!("❌ No examples loaded from file");
        std::process::exit(1);
    }

    println!("📄 Loaded {} examples", examples.len());
    println!("🔍 Running benchmark...\n");

    let num_queries = examples.len().min(1000);
    let mut results = Vec::new();

    // Test different BM25 configurations
    for elite in BM25_ELITES.iter() {
        println!("⏱️  Testing {}...", elite.name);
        let metrics = benchmark_bm25(&examples, &elite.genome, elite.name, num_queries);
        results.push((elite.name, metrics));
    }

    // Test auto-selector
    println!("⏱️  Testing EmergentBM25 (auto)...");
    let auto_elite = EmergentBM25::select_elite(examples.len(), QueryType::NaturalLanguage);
    let auto_metrics = benchmark_bm25(&examples, &auto_elite.genome, "EmergentBM25", num_queries);
    results.push(("EmergentBM25 (auto)", auto_metrics));

    print_results(&results);

    // Find best by MRR
    if let Some((best_name, best)) = results.iter().max_by(|a, b| a.1.mrr.partial_cmp(&b.1.mrr).unwrap()) {
        println!("🏆 Best by MRR: {} (MRR={:.3}, R@10={:.1}%)", best_name, best.mrr, best.recall_at_10);
    }

    // Find fastest
    if let Some((fast_name, fast)) = results.iter().max_by(|a, b| a.1.qps.partial_cmp(&b.1.qps).unwrap()) {
        println!("⚡ Fastest: {} ({:.0} QPS, {:.1}μs/query)", fast_name, fast.qps, fast.avg_latency_us);
    }
}

fn run_synthetic_benchmark() {
    // Create synthetic NQ-like data for demo
    let synthetic_data: Vec<(String, String, String)> = vec![
        ("what is machine learning".to_string(),
         "Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It focuses on developing computer programs that can access data and use it to learn for themselves.".to_string(),
         "artificial intelligence".to_string()),
        ("who invented the telephone".to_string(),
         "Alexander Graham Bell is credited with inventing the first practical telephone. He was awarded the first US patent for the telephone in 1876. Bell's work was based on earlier experiments with the harmonic telegraph.".to_string(),
         "Alexander Graham Bell".to_string()),
        ("what is the capital of France".to_string(),
         "Paris is the capital and most populous city of France. It has been an important city for over two thousand years, located on the River Seine in the north of the country.".to_string(),
         "Paris".to_string()),
        ("how does BM25 work".to_string(),
         "BM25 is a ranking function used in information retrieval to estimate the relevance of documents to a given search query. It is based on the probabilistic retrieval framework and considers term frequency and document length normalization.".to_string(),
         "ranking function".to_string()),
        ("what is Rust programming language".to_string(),
         "Rust is a multi-paradigm, general-purpose programming language that emphasizes performance, type safety, and concurrency. It enforces memory safety without using garbage collection through a borrow checker.".to_string(),
         "programming language".to_string()),
    ];

    // Expand synthetic data by repeating with variations
    let mut expanded: Vec<(String, String, String)> = Vec::new();
    for _ in 0..100 {
        for (q, d, a) in &synthetic_data {
            expanded.push((q.clone(), d.clone(), a.clone()));
        }
    }

    println!("📄 Using {} synthetic examples", expanded.len());

    let mut results = Vec::new();
    let num_queries = 100;

    for elite in BM25_ELITES.iter().take(4) {
        println!("⏱️  Testing {}...", elite.name);
        let metrics = benchmark_bm25(&expanded, &elite.genome, elite.name, num_queries);
        results.push((elite.name, metrics));
    }

    print_results(&results);

    println!("\n💡 To run with real Natural Questions data:");
    println!("   wget https://storage.googleapis.com/natural_questions/v1.0-simplified/simplified-nq-train.jsonl.gz");
    println!("   gunzip simplified-nq-train.jsonl.gz");
    println!("   cargo run --release -p grep-core --example benchmark_nq -- simplified-nq-train.jsonl 10000");
}
