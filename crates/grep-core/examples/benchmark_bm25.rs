//! BM25 Benchmark: Naive vs Evolutionary BM25
//!
//! Compares:
//! 1. Naive BM25 (simple implementation from search_qd.rs)
//! 2. FastBM25 with different elite configurations
//! 3. EmergentBM25 auto-selector
//!
//! Usage:
//!   cargo run --release -p grep-core --example benchmark_bm25 [repo_path]
//!
//! Standard IR Benchmarks:
//! - BEIR: https://github.com/beir-cellar/beir (18 datasets)
//! - MS MARCO: https://microsoft.github.io/msmarco/
//! - TREC: https://trec.nist.gov/data.html
//! - CodeSearchNet: https://github.com/github/CodeSearchNet (code search)
//!
//! For quick local testing, we benchmark on real code repositories.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use grep_core::{
    // Naive BM25 from search_qd
    BM25 as NaiveBM25,
    // Evolutionary BM25
    FastBM25, BM25Genome, BM25_ELITES, EmergentBM25, QueryType,
    // File loading
    CodeIndex, IndexConfig, FileEntry,
};

// ============================================================================
// Naive BM25 Wrapper (for fair comparison)
// ============================================================================

struct NaiveBM25Index {
    bm25: NaiveBM25,
    doc_paths: Vec<PathBuf>,
    doc_contents: Vec<String>,
}

impl NaiveBM25Index {
    fn build(documents: Vec<(PathBuf, String)>) -> Self {
        let docs: Vec<_> = documents.iter()
            .map(|(p, c)| (p.as_path(), c.as_str()))
            .collect();

        let bm25 = NaiveBM25::build(1.2, 0.75, docs.iter().copied());

        Self {
            bm25,
            doc_paths: documents.iter().map(|(p, _)| p.clone()).collect(),
            doc_contents: documents.into_iter().map(|(_, c)| c).collect(),
        }
    }

    fn search(&self, query: &str, k: usize) -> Vec<(PathBuf, f64)> {
        let query_terms: Vec<String> = query.split_whitespace()
            .map(|s| s.to_lowercase())
            .filter(|s| s.len() >= 2)
            .collect();

        let mut scores: Vec<_> = self.doc_contents.iter()
            .enumerate()
            .map(|(i, content)| {
                let score = self.bm25.score(&query_terms, content);
                (i, score)
            })
            .filter(|(_, score)| *score > 0.0)
            .collect();

        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        scores.truncate(k);

        scores.into_iter()
            .map(|(i, score)| (self.doc_paths[i].clone(), score))
            .collect()
    }
}

// ============================================================================
// Benchmark Harness
// ============================================================================

struct BenchmarkResult {
    name: String,
    build_time_ms: f64,
    avg_query_time_us: f64,
    memory_bytes: usize,
    avg_results: f64,
    qps: f64,  // Queries per second
}

fn collect_files(root: &Path, max_files: usize) -> Vec<(PathBuf, String)> {
    let mut files = Vec::new();
    collect_files_recursive(root, &mut files, max_files);
    files
}

fn collect_files_recursive(dir: &Path, files: &mut Vec<(PathBuf, String)>, max: usize) {
    if files.len() >= max { return; }

    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };

    for entry in entries.flatten() {
        if files.len() >= max { return; }

        let path = entry.path();
        if path.is_dir() {
            // Skip hidden and target dirs
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !name.starts_with('.') && name != "target" && name != "node_modules" {
                collect_files_recursive(&path, files, max);
            }
        } else if is_text_file(&path) {
            if let Ok(content) = std::fs::read_to_string(&path) {
                if content.len() < 1_000_000 {  // Skip very large files
                    files.push((path, content));
                }
            }
        }
    }
}

fn is_text_file(path: &Path) -> bool {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    matches!(ext, "rs" | "py" | "js" | "ts" | "tsx" | "jsx" | "go" | "java" |
             "c" | "cpp" | "h" | "hpp" | "md" | "txt" | "json" | "toml" | "yaml" | "yml")
}

// Standard test queries
const TEST_QUERIES: &[&str] = &[
    "function",
    "async fn",
    "error",
    "impl",
    "pub struct",
    "use std",
    "test",
    "config",
    "search",
    "index",
    "parse",
    "result",
    "option",
    "vec",
    "string",
    "hashmap",
    "iterator",
    "trait",
    "derive",
    "macro",
];

fn benchmark_naive(documents: &[(PathBuf, String)], queries: &[&str], runs: usize) -> BenchmarkResult {
    // Build
    let start = Instant::now();
    let index = NaiveBM25Index::build(documents.to_vec());
    let build_time = start.elapsed();

    // Warm up
    for query in queries.iter().take(3) {
        let _ = index.search(query, 10);
    }

    // Benchmark queries
    let mut total_time = Duration::ZERO;
    let mut total_results = 0usize;

    for _ in 0..runs {
        for query in queries {
            let start = Instant::now();
            let results = index.search(query, 10);
            total_time += start.elapsed();
            total_results += results.len();
        }
    }

    let total_queries = runs * queries.len();
    let avg_query_us = total_time.as_micros() as f64 / total_queries as f64;

    BenchmarkResult {
        name: "Naive BM25".to_string(),
        build_time_ms: build_time.as_secs_f64() * 1000.0,
        avg_query_time_us: avg_query_us,
        memory_bytes: documents.iter().map(|(_, c)| c.len()).sum(),
        avg_results: total_results as f64 / total_queries as f64,
        qps: 1_000_000.0 / avg_query_us,
    }
}

fn benchmark_fast_bm25(
    documents: &[(PathBuf, String)],
    queries: &[&str],
    runs: usize,
    elite_name: &str,
    genome: BM25Genome,
) -> BenchmarkResult {
    // Build
    let start = Instant::now();
    let mut index = FastBM25::new(genome);
    index.build(documents.iter().map(|(p, c)| (p.as_path(), c.as_str())));
    let build_time = start.elapsed();

    // Warm up
    for query in queries.iter().take(3) {
        let _ = index.search(query, 10);
    }

    // Benchmark queries
    let mut total_time = Duration::ZERO;
    let mut total_results = 0usize;

    for _ in 0..runs {
        for query in queries {
            let start = Instant::now();
            let results = index.search(query, 10);
            total_time += start.elapsed();
            total_results += results.len();
        }
    }

    let total_queries = runs * queries.len();
    let avg_query_us = total_time.as_micros() as f64 / total_queries as f64;

    BenchmarkResult {
        name: format!("FastBM25 ({})", elite_name),
        build_time_ms: build_time.as_secs_f64() * 1000.0,
        avg_query_time_us: avg_query_us,
        memory_bytes: index.memory_bytes(),
        avg_results: total_results as f64 / total_queries as f64,
        qps: 1_000_000.0 / avg_query_us,
    }
}

fn benchmark_emergent(
    documents: &[(PathBuf, String)],
    queries: &[&str],
    runs: usize,
) -> BenchmarkResult {
    // Auto-select elite based on corpus
    let elite = EmergentBM25::select_elite(documents.len(), QueryType::Code);

    // Build
    let start = Instant::now();
    let mut index = FastBM25::new(elite.genome.clone());
    index.build(documents.iter().map(|(p, c)| (p.as_path(), c.as_str())));
    let build_time = start.elapsed();

    // Warm up
    for query in queries.iter().take(3) {
        let _ = index.search(query, 10);
    }

    // Benchmark queries
    let mut total_time = Duration::ZERO;
    let mut total_results = 0usize;

    for _ in 0..runs {
        for query in queries {
            let start = Instant::now();
            let results = index.search(query, 10);
            total_time += start.elapsed();
            total_results += results.len();
        }
    }

    let total_queries = runs * queries.len();
    let avg_query_us = total_time.as_micros() as f64 / total_queries as f64;

    BenchmarkResult {
        name: format!("EmergentBM25 (auto: {})", elite.name),
        build_time_ms: build_time.as_secs_f64() * 1000.0,
        avg_query_time_us: avg_query_us,
        memory_bytes: index.memory_bytes(),
        avg_results: total_results as f64 / total_queries as f64,
        qps: 1_000_000.0 / avg_query_us,
    }
}

fn print_results(results: &[BenchmarkResult]) {
    println!("\n{:=<80}", "");
    println!("{:^80}", "BM25 BENCHMARK RESULTS");
    println!("{:=<80}", "");
    println!();

    println!("{:<30} {:>12} {:>12} {:>12} {:>10}",
             "Algorithm", "Build (ms)", "Query (μs)", "QPS", "Memory");
    println!("{:-<80}", "");

    let baseline_qps = results.first().map(|r| r.qps).unwrap_or(1.0);

    for result in results {
        let speedup = result.qps / baseline_qps;
        let memory_kb = result.memory_bytes as f64 / 1024.0;

        println!("{:<30} {:>12.2} {:>12.1} {:>12.0} {:>9.0}KB",
                 result.name,
                 result.build_time_ms,
                 result.avg_query_time_us,
                 result.qps,
                 memory_kb);

        if speedup != 1.0 {
            println!("{:<30} {:>12} {:>12} {:>11.1}x", "", "", "", speedup);
        }
    }

    println!("{:-<80}", "");
    println!();

    // Find best
    if let Some(best) = results.iter().max_by(|a, b| a.qps.partial_cmp(&b.qps).unwrap()) {
        let speedup = best.qps / baseline_qps;
        println!("🏆 Best: {} ({:.1}x faster than naive)", best.name, speedup);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    let repo_path = if args.len() > 1 {
        PathBuf::from(&args[1])
    } else {
        // Default to current directory
        std::env::current_dir().unwrap()
    };

    println!("📁 Scanning repository: {}", repo_path.display());

    // Collect files
    let max_files = 5000;
    let documents = collect_files(&repo_path, max_files);

    if documents.is_empty() {
        eprintln!("❌ No text files found in {}", repo_path.display());
        std::process::exit(1);
    }

    let total_size: usize = documents.iter().map(|(_, c)| c.len()).sum();
    println!("📄 Found {} files ({:.1} MB)", documents.len(), total_size as f64 / 1_000_000.0);
    println!("🔍 Running {} queries × 5 runs each\n", TEST_QUERIES.len());

    let runs = 5;
    let mut results = Vec::new();

    // 1. Naive BM25
    print!("⏱️  Benchmarking Naive BM25...");
    std::io::Write::flush(&mut std::io::stdout()).unwrap();
    results.push(benchmark_naive(&documents, TEST_QUERIES, runs));
    println!(" done");

    // 2. FastBM25 with different elites
    for elite in BM25_ELITES.iter().take(5) {
        print!("⏱️  Benchmarking FastBM25 ({})...", elite.name);
        std::io::Write::flush(&mut std::io::stdout()).unwrap();
        results.push(benchmark_fast_bm25(&documents, TEST_QUERIES, runs, elite.name, elite.genome.clone()));
        println!(" done");
    }

    // 3. EmergentBM25 auto-selector
    print!("⏱️  Benchmarking EmergentBM25 (auto-select)...");
    std::io::Write::flush(&mut std::io::stdout()).unwrap();
    results.push(benchmark_emergent(&documents, TEST_QUERIES, runs));
    println!(" done");

    // Print results
    print_results(&results);

    // Print recommended approach
    println!("\n📊 Recommendations:");
    println!("   • For small corpora (<1K docs): Use 'speed_demon' elite");
    println!("   • For code search: Use 'code_search' elite");
    println!("   • For general use: Use EmergentBM25 auto-selector");
    println!("   • For best relevance: Use 'precision_king' elite");

    println!("\n📚 Standard IR Benchmark Datasets:");
    println!("   • BEIR: pip install beir (18 datasets)");
    println!("   • MS MARCO: ~8.8M passages, standard for retrieval");
    println!("   • CodeSearchNet: 2M+ code snippets with NL queries");
    println!("   • Natural Questions: Google's QA dataset");
}
