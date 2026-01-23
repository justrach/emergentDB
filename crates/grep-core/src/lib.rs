//! grep-core: Fast text/code search for LLM agents
//!
//! A lightweight, embedding-free search engine for code and text.
//! Designed for AI agents that need to search through codebases quickly.
//!
//! # Features
//! - Regex and literal pattern matching
//! - File type filtering (by extension or gitignore-style globs)
//! - Parallel search across files
//! - Memory-mapped file reading for large codebases
//! - Ranked results by relevance (match count, recency, file importance)
//! - R2/S3 storage backend for hosted deployments
//! - **BM25QD**: Evolutionary BM25 with SIMD optimization and Block-Max WAND
//! - **HybridSearch**: Fused BM25 + vector search with evolved fusion strategies

mod index;
mod search;
mod ranking;
mod repo;
pub mod load_qd;
pub mod search_qd;
pub mod storage;
pub mod bm25_qd;
pub mod hybrid;

pub use index::{CodeIndex, IndexConfig, FileEntry};
pub use search::{SearchQuery, SearchResult, Match, Searcher, search, search_regex};
pub use ranking::{RankingStrategy, RankingConfig};
pub use repo::{RepoExplorer, RepoInfo, FileTree, explore};

// QD-optimized loading and searching
pub use load_qd::{LoadGenome, LoadStrategy, Loader, LoadedFile, LOAD_ELITES};
pub use search_qd::{SearchGenome, SearchEngine, SEARCH_ELITES, TrigramIndex, BM25, EmergentSearch};

// BM25QD - Evolutionary BM25 with SIMD
pub use bm25_qd::{FastBM25, BM25Genome, BM25Result, BM25Elite, BM25_ELITES, EmergentBM25, QueryType, DocReorder, ScoringMode, PostingCompression, QueryParallelism};

// HybridSearch - BM25 + Vector fusion
pub use hybrid::{HybridSearch, HybridGenome, HybridResult, HybridElite, HYBRID_ELITES,
                 EmergentHybrid, FusionMethod, VectorSearcher, MockVectorSearcher};

// Storage backends for hosted service
pub use storage::{Storage, LocalStorage, R2Config, RepoManifest, HostedRepoExplorer, HostedIndexBuilder};

use thiserror::Error;

#[derive(Error, Debug)]
pub enum GrepError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Regex error: {0}")]
    Regex(#[from] regex::Error),
    #[error("Path not found: {0}")]
    PathNotFound(String),
    #[error("Index error: {0}")]
    IndexError(String),
}

pub type Result<T> = std::result::Result<T, GrepError>;
