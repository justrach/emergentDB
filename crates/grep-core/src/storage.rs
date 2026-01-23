//! Storage abstraction for local and R2-backed repositories
//!
//! This module provides a unified interface for storing and retrieving
//! repository files and indexes, whether locally or on Cloudflare R2.

use std::path::{Path, PathBuf};
use serde::{Serialize, Deserialize};
use async_trait::async_trait;

use crate::{Result, GrepError};

// ============================================================================
// Storage Traits
// ============================================================================

/// Abstraction over storage backends (local filesystem, R2, S3, etc.)
#[async_trait]
pub trait Storage: Send + Sync {
    /// Store bytes at a path
    async fn put(&self, path: &str, data: Vec<u8>) -> Result<()>;

    /// Retrieve bytes from a path
    async fn get(&self, path: &str) -> Result<Vec<u8>>;

    /// Check if a path exists
    async fn exists(&self, path: &str) -> Result<bool>;

    /// List paths with a prefix
    async fn list(&self, prefix: &str) -> Result<Vec<String>>;

    /// Delete a path
    async fn delete(&self, path: &str) -> Result<()>;
}

// ============================================================================
// R2 Storage Configuration
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct R2Config {
    /// R2 account ID
    pub account_id: String,
    /// R2 bucket name
    pub bucket: String,
    /// Access key ID
    pub access_key_id: String,
    /// Secret access key
    pub secret_access_key: String,
    /// Optional custom endpoint (for S3-compatible stores)
    pub endpoint: Option<String>,
}

impl R2Config {
    /// Create from environment variables
    pub fn from_env() -> Result<Self> {
        Ok(Self {
            account_id: std::env::var("R2_ACCOUNT_ID")
                .map_err(|_| GrepError::IndexError("R2_ACCOUNT_ID not set".into()))?,
            bucket: std::env::var("R2_BUCKET")
                .map_err(|_| GrepError::IndexError("R2_BUCKET not set".into()))?,
            access_key_id: std::env::var("R2_ACCESS_KEY_ID")
                .map_err(|_| GrepError::IndexError("R2_ACCESS_KEY_ID not set".into()))?,
            secret_access_key: std::env::var("R2_SECRET_ACCESS_KEY")
                .map_err(|_| GrepError::IndexError("R2_SECRET_ACCESS_KEY not set".into()))?,
            endpoint: std::env::var("R2_ENDPOINT").ok(),
        })
    }

    /// Get the S3-compatible endpoint URL
    pub fn endpoint_url(&self) -> String {
        self.endpoint.clone().unwrap_or_else(|| {
            format!("https://{}.r2.cloudflarestorage.com", self.account_id)
        })
    }
}

// ============================================================================
// Repository Manifest
// ============================================================================

/// Manifest describing an indexed repository stored in R2
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoManifest {
    /// Repository URL (GitHub, GitLab, etc.)
    pub url: String,
    /// Unique hash identifier for this repo
    pub repo_hash: String,
    /// Commit SHA that was indexed
    pub commit_sha: String,
    /// When the repo was indexed
    pub indexed_at: chrono::DateTime<chrono::Utc>,
    /// Total file count
    pub file_count: usize,
    /// Total size in bytes (uncompressed)
    pub total_size: u64,
    /// List of indexed files with metadata
    pub files: Vec<FileManifestEntry>,
    /// Available indexes
    pub indexes: IndexManifest,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileManifestEntry {
    /// Relative path in repo
    pub path: String,
    /// Hash of path (used as R2 key)
    pub path_hash: String,
    /// File size in bytes
    pub size: u64,
    /// File extension
    pub extension: Option<String>,
    /// Line count
    pub line_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexManifest {
    /// Whether trigram index is available
    pub has_trigram: bool,
    /// Trigram index size in bytes
    pub trigram_size: Option<u64>,
    /// Whether inverted index is available
    pub has_inverted: bool,
    /// Inverted index size in bytes
    pub inverted_size: Option<u64>,
    /// Whether BM25 stats are available
    pub has_bm25: bool,
    /// BM25 stats size in bytes
    pub bm25_size: Option<u64>,
}

impl RepoManifest {
    /// Generate a unique hash for a repository URL
    pub fn hash_url(url: &str) -> String {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let normalized = url
            .trim_end_matches('/')
            .trim_end_matches(".git")
            .to_lowercase();

        let mut hasher = DefaultHasher::new();
        normalized.hash(&mut hasher);
        format!("{:016x}", hasher.finish())
    }

    /// Get the R2 prefix for this repo's files
    pub fn files_prefix(&self) -> String {
        format!("repos/{}/files/", self.repo_hash)
    }

    /// Get the R2 prefix for this repo's indexes
    pub fn indexes_prefix(&self) -> String {
        format!("repos/{}/indexes/", self.repo_hash)
    }

    /// Get the R2 key for the manifest itself
    pub fn manifest_key(repo_hash: &str) -> String {
        format!("repos/{}/manifest.json", repo_hash)
    }
}

// ============================================================================
// Serializable Indexes
// ============================================================================

/// Serializable trigram index for R2 storage
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SerializedTrigramIndex {
    /// Map from trigram bytes to list of file path hashes
    pub index: Vec<(Vec<u8>, Vec<String>)>,
    /// Number of unique trigrams
    pub trigram_count: usize,
}

/// Serializable BM25 statistics for R2 storage
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SerializedBM25 {
    pub k1: f64,
    pub b: f64,
    pub avg_doc_len: f64,
    pub doc_count: usize,
    /// Term -> document frequency
    pub doc_freq: Vec<(String, usize)>,
}

// ============================================================================
// R2 Storage Implementation
// ============================================================================

/// R2-backed storage using the aws-sdk-s3 crate
pub struct R2Storage {
    config: R2Config,
    #[cfg(feature = "r2")]
    client: aws_sdk_s3::Client,
}

impl R2Storage {
    /// Create a new R2 storage client
    #[cfg(feature = "r2")]
    pub async fn new(config: R2Config) -> Result<Self> {
        use aws_sdk_s3::config::{Credentials, Region};

        let credentials = Credentials::new(
            &config.access_key_id,
            &config.secret_access_key,
            None,
            None,
            "r2",
        );

        let s3_config = aws_sdk_s3::Config::builder()
            .credentials_provider(credentials)
            .region(Region::new("auto"))
            .endpoint_url(config.endpoint_url())
            .force_path_style(true)
            .build();

        let client = aws_sdk_s3::Client::from_conf(s3_config);

        Ok(Self { config, client })
    }

    /// Create a new R2 storage client (stub when r2 feature is disabled)
    #[cfg(not(feature = "r2"))]
    pub async fn new(config: R2Config) -> Result<Self> {
        Ok(Self { config })
    }
}

#[cfg(feature = "r2")]
#[async_trait]
impl Storage for R2Storage {
    async fn put(&self, path: &str, data: Vec<u8>) -> Result<()> {
        use aws_sdk_s3::primitives::ByteStream;

        self.client
            .put_object()
            .bucket(&self.config.bucket)
            .key(path)
            .body(ByteStream::from(data))
            .send()
            .await
            .map_err(|e| GrepError::IndexError(format!("R2 put failed: {}", e)))?;

        Ok(())
    }

    async fn get(&self, path: &str) -> Result<Vec<u8>> {
        let response = self.client
            .get_object()
            .bucket(&self.config.bucket)
            .key(path)
            .send()
            .await
            .map_err(|e| GrepError::IndexError(format!("R2 get failed: {}", e)))?;

        let data = response.body
            .collect()
            .await
            .map_err(|e| GrepError::IndexError(format!("R2 read failed: {}", e)))?
            .into_bytes()
            .to_vec();

        Ok(data)
    }

    async fn exists(&self, path: &str) -> Result<bool> {
        match self.client
            .head_object()
            .bucket(&self.config.bucket)
            .key(path)
            .send()
            .await
        {
            Ok(_) => Ok(true),
            Err(_) => Ok(false),
        }
    }

    async fn list(&self, prefix: &str) -> Result<Vec<String>> {
        let response = self.client
            .list_objects_v2()
            .bucket(&self.config.bucket)
            .prefix(prefix)
            .send()
            .await
            .map_err(|e| GrepError::IndexError(format!("R2 list failed: {}", e)))?;

        let keys = response.contents()
            .iter()
            .filter_map(|obj| obj.key().map(String::from))
            .collect();

        Ok(keys)
    }

    async fn delete(&self, path: &str) -> Result<()> {
        self.client
            .delete_object()
            .bucket(&self.config.bucket)
            .key(path)
            .send()
            .await
            .map_err(|e| GrepError::IndexError(format!("R2 delete failed: {}", e)))?;

        Ok(())
    }
}

// ============================================================================
// Local Storage Implementation (for testing/development)
// ============================================================================

/// Local filesystem storage (mirrors R2 API for dev/testing)
pub struct LocalStorage {
    root: PathBuf,
}

impl LocalStorage {
    pub fn new<P: AsRef<Path>>(root: P) -> Self {
        Self {
            root: root.as_ref().to_path_buf(),
        }
    }
}

#[async_trait]
impl Storage for LocalStorage {
    async fn put(&self, path: &str, data: Vec<u8>) -> Result<()> {
        let full_path = self.root.join(path);
        if let Some(parent) = full_path.parent() {
            std::fs::create_dir_all(parent).map_err(GrepError::Io)?;
        }
        std::fs::write(&full_path, data).map_err(GrepError::Io)?;
        Ok(())
    }

    async fn get(&self, path: &str) -> Result<Vec<u8>> {
        let full_path = self.root.join(path);
        std::fs::read(&full_path).map_err(GrepError::Io)
    }

    async fn exists(&self, path: &str) -> Result<bool> {
        Ok(self.root.join(path).exists())
    }

    async fn list(&self, prefix: &str) -> Result<Vec<String>> {
        let prefix_path = self.root.join(prefix);
        let parent = prefix_path.parent().unwrap_or(&self.root);

        let mut results = Vec::new();
        if parent.exists() {
            for entry in walkdir::WalkDir::new(parent)
                .into_iter()
                .filter_map(|e| e.ok())
                .filter(|e| e.path().is_file())
            {
                if let Ok(rel) = entry.path().strip_prefix(&self.root) {
                    let rel_str = rel.to_string_lossy().to_string();
                    if rel_str.starts_with(prefix) {
                        results.push(rel_str);
                    }
                }
            }
        }
        Ok(results)
    }

    async fn delete(&self, path: &str) -> Result<()> {
        let full_path = self.root.join(path);
        if full_path.exists() {
            std::fs::remove_file(&full_path).map_err(GrepError::Io)?;
        }
        Ok(())
    }
}

// ============================================================================
// Hosted Repository Explorer
// ============================================================================

/// Repository explorer backed by R2 storage
pub struct HostedRepoExplorer<S: Storage> {
    storage: S,
    manifest: RepoManifest,
    /// Cached file contents (path_hash -> content)
    file_cache: std::sync::RwLock<std::collections::HashMap<String, Vec<u8>>>,
}

impl<S: Storage> HostedRepoExplorer<S> {
    /// Load an existing indexed repository from storage
    pub async fn load(storage: S, repo_url: &str) -> Result<Self> {
        let repo_hash = RepoManifest::hash_url(repo_url);
        let manifest_key = RepoManifest::manifest_key(&repo_hash);

        let manifest_data = storage.get(&manifest_key).await?;
        let manifest: RepoManifest = serde_json::from_slice(&manifest_data)
            .map_err(|e| GrepError::IndexError(format!("Invalid manifest: {}", e)))?;

        Ok(Self {
            storage,
            manifest,
            file_cache: std::sync::RwLock::new(std::collections::HashMap::new()),
        })
    }

    /// Get repository info
    pub fn info(&self) -> &RepoManifest {
        &self.manifest
    }

    /// Read a file by relative path
    pub async fn read_file(&self, relative_path: &str) -> Result<Vec<u8>> {
        // Find file in manifest
        let entry = self.manifest.files
            .iter()
            .find(|f| f.path == relative_path)
            .ok_or_else(|| GrepError::PathNotFound(relative_path.to_string()))?;

        // Check cache
        {
            let cache = self.file_cache.read().unwrap();
            if let Some(data) = cache.get(&entry.path_hash) {
                return Ok(data.clone());
            }
        }

        // Fetch from storage
        let key = format!("{}{}gz", self.manifest.files_prefix(), entry.path_hash);
        let compressed = self.storage.get(&key).await?;

        // Decompress
        let data = decompress_gzip(&compressed)?;

        // Cache
        {
            let mut cache = self.file_cache.write().unwrap();
            cache.insert(entry.path_hash.clone(), data.clone());
        }

        Ok(data)
    }

    /// Load trigram index from storage
    pub async fn load_trigram_index(&self) -> Result<SerializedTrigramIndex> {
        if !self.manifest.indexes.has_trigram {
            return Err(GrepError::IndexError("Trigram index not available".into()));
        }

        let key = format!("{}trigram.bin", self.manifest.indexes_prefix());
        let data = self.storage.get(&key).await?;
        let decompressed = decompress_gzip(&data)?;

        bincode::deserialize(&decompressed)
            .map_err(|e| GrepError::IndexError(format!("Failed to deserialize trigram index: {}", e)))
    }

    /// Load BM25 stats from storage
    pub async fn load_bm25(&self) -> Result<SerializedBM25> {
        if !self.manifest.indexes.has_bm25 {
            return Err(GrepError::IndexError("BM25 index not available".into()));
        }

        let key = format!("{}bm25.bin", self.manifest.indexes_prefix());
        let data = self.storage.get(&key).await?;
        let decompressed = decompress_gzip(&data)?;

        bincode::deserialize(&decompressed)
            .map_err(|e| GrepError::IndexError(format!("Failed to deserialize BM25: {}", e)))
    }
}

// ============================================================================
// Compression Helpers
// ============================================================================

/// Compress data with gzip
pub fn compress_gzip(data: &[u8]) -> Result<Vec<u8>> {
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(data).map_err(GrepError::Io)?;
    encoder.finish().map_err(GrepError::Io)
}

/// Decompress gzip data
pub fn decompress_gzip(data: &[u8]) -> Result<Vec<u8>> {
    use flate2::read::GzDecoder;
    use std::io::Read;

    let mut decoder = GzDecoder::new(data);
    let mut decompressed = Vec::new();
    decoder.read_to_end(&mut decompressed).map_err(GrepError::Io)?;
    Ok(decompressed)
}

// ============================================================================
// Index Builder (for hosted service)
// ============================================================================

/// Builds indexes and uploads to R2
pub struct HostedIndexBuilder<S: Storage> {
    storage: S,
}

impl<S: Storage> HostedIndexBuilder<S> {
    pub fn new(storage: S) -> Self {
        Self { storage }
    }

    /// Index a repository and upload to R2
    pub async fn index_repo(&self, repo_url: &str) -> Result<RepoManifest> {
        use crate::{CodeIndex, IndexConfig};

        // Clone repo locally first
        let local_explorer = crate::repo::RepoExplorer::from_github(repo_url)?;
        let repo_hash = RepoManifest::hash_url(repo_url);

        // Build local index
        let index = CodeIndex::new(IndexConfig {
            root: local_explorer.local_path.clone(),
            ..Default::default()
        });
        index.build()?;

        // Get commit SHA
        let commit_sha = get_git_head(&local_explorer.local_path)
            .unwrap_or_else(|| "unknown".to_string());

        // Create manifest
        let mut manifest = RepoManifest {
            url: repo_url.to_string(),
            repo_hash: repo_hash.clone(),
            commit_sha,
            indexed_at: chrono::Utc::now(),
            file_count: index.file_count(),
            total_size: 0,
            files: Vec::new(),
            indexes: IndexManifest {
                has_trigram: true,
                trigram_size: None,
                has_inverted: false,
                inverted_size: None,
                has_bm25: true,
                bm25_size: None,
            },
        };

        // Upload files
        for file in index.files() {
            let rel_path = file.path.strip_prefix(&local_explorer.local_path)
                .unwrap_or(&file.path);
            let path_hash = hash_path(&rel_path.to_string_lossy());

            // Read and compress file
            let content = std::fs::read(&file.path).map_err(GrepError::Io)?;
            let compressed = compress_gzip(&content)?;

            // Upload to R2
            let key = format!("repos/{}/files/{}.gz", repo_hash, path_hash);
            self.storage.put(&key, compressed).await?;

            manifest.total_size += file.size;
            manifest.files.push(FileManifestEntry {
                path: rel_path.to_string_lossy().to_string(),
                path_hash,
                size: file.size,
                extension: file.extension.clone(),
                line_count: file.line_count,
            });
        }

        // Build and upload trigram index
        let trigram_data = build_serialized_trigram_index(&index, &local_explorer.local_path)?;
        let trigram_compressed = compress_gzip(&trigram_data)?;
        manifest.indexes.trigram_size = Some(trigram_compressed.len() as u64);

        let trigram_key = format!("repos/{}/indexes/trigram.bin", repo_hash);
        self.storage.put(&trigram_key, trigram_compressed).await?;

        // Build and upload BM25 stats
        let bm25_data = build_serialized_bm25(&index, &local_explorer.local_path)?;
        let bm25_compressed = compress_gzip(&bm25_data)?;
        manifest.indexes.bm25_size = Some(bm25_compressed.len() as u64);

        let bm25_key = format!("repos/{}/indexes/bm25.bin", repo_hash);
        self.storage.put(&bm25_key, bm25_compressed).await?;

        // Upload manifest
        let manifest_json = serde_json::to_vec_pretty(&manifest)
            .map_err(|e| GrepError::IndexError(format!("Failed to serialize manifest: {}", e)))?;
        let manifest_key = RepoManifest::manifest_key(&repo_hash);
        self.storage.put(&manifest_key, manifest_json).await?;

        Ok(manifest)
    }
}

// ============================================================================
// Helper Functions
// ============================================================================

fn hash_path(path: &str) -> String {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let mut hasher = DefaultHasher::new();
    path.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

fn get_git_head(repo_path: &Path) -> Option<String> {
    let output = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(repo_path)
        .output()
        .ok()?;

    if output.status.success() {
        Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
    } else {
        None
    }
}

fn build_serialized_trigram_index(
    index: &crate::CodeIndex,
    root: &Path,
) -> Result<Vec<u8>> {
    use crate::search_qd::TrigramIndex;
    use crate::load_qd::Loader;

    let mut trigram_index = TrigramIndex::new();
    let loader = Loader::auto();

    for file in index.files() {
        if let Ok(loaded) = loader.load(&file.path) {
            let rel_path = file.path.strip_prefix(root).unwrap_or(&file.path);
            let path_hash = hash_path(&rel_path.to_string_lossy());

            // We need to track path_hash instead of full path for R2
            // This is a simplified version - full impl would need adjustment
            let bytes: &[u8] = loaded.as_bytes();
            trigram_index.add_file(PathBuf::from(&path_hash), bytes);
        }
    }

    // Convert to serializable format
    let serialized = SerializedTrigramIndex {
        index: Vec::new(), // Would need to extract from trigram_index
        trigram_count: trigram_index.trigram_count(),
    };

    bincode::serialize(&serialized)
        .map_err(|e| GrepError::IndexError(format!("Failed to serialize trigram index: {}", e)))
}

fn build_serialized_bm25(
    index: &crate::CodeIndex,
    _root: &Path,
) -> Result<Vec<u8>> {
    use crate::search_qd::BM25;
    use crate::load_qd::{Loader, LoadedFile};

    let loader = Loader::auto();

    let docs: Vec<(PathBuf, String)> = index.files()
        .iter()
        .filter_map(|entry| {
            let loaded: LoadedFile = loader.load(&entry.path).ok()?;
            let content: &str = loaded.as_str()?;
            Some((entry.path.clone(), content.to_string()))
        })
        .collect();

    let bm25 = BM25::build(1.2, 0.75, docs.iter().map(|(p, c): &(PathBuf, String)| (p.as_path(), c.as_str())));

    let serialized = SerializedBM25 {
        k1: bm25.k1,
        b: bm25.b,
        avg_doc_len: bm25.avg_doc_len,
        doc_count: bm25.doc_count,
        doc_freq: bm25.doc_freq.into_iter().collect(),
    };

    bincode::serialize(&serialized)
        .map_err(|e| GrepError::IndexError(format!("Failed to serialize BM25: {}", e)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_local_storage() {
        let temp_dir = tempfile::tempdir().unwrap();
        let storage = LocalStorage::new(temp_dir.path());

        // Put and get
        storage.put("test/file.txt", b"hello world".to_vec()).await.unwrap();
        let data = storage.get("test/file.txt").await.unwrap();
        assert_eq!(data, b"hello world");

        // Exists
        assert!(storage.exists("test/file.txt").await.unwrap());
        assert!(!storage.exists("nonexistent").await.unwrap());

        // List
        storage.put("test/a.txt", b"a".to_vec()).await.unwrap();
        storage.put("test/b.txt", b"b".to_vec()).await.unwrap();
        let files = storage.list("test/").await.unwrap();
        assert!(files.len() >= 2);

        // Delete
        storage.delete("test/file.txt").await.unwrap();
        assert!(!storage.exists("test/file.txt").await.unwrap());
    }

    #[test]
    fn test_repo_hash() {
        let hash1 = RepoManifest::hash_url("https://github.com/user/repo");
        let hash2 = RepoManifest::hash_url("https://github.com/user/repo/");
        let hash3 = RepoManifest::hash_url("https://github.com/user/repo.git");

        // All variations should hash the same
        assert_eq!(hash1, hash2);
        assert_eq!(hash2, hash3);
    }

    #[test]
    fn test_compression() {
        let data = b"hello world hello world hello world";
        let compressed = compress_gzip(data).unwrap();
        let decompressed = decompress_gzip(&compressed).unwrap();
        assert_eq!(decompressed, data);
    }
}
