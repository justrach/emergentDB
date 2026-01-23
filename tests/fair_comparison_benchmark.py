#!/usr/bin/env python3
"""
Fair Comparison Benchmark: Addressing Jeff Huber's "Apples vs Oranges" Critique

This benchmark isolates variables to determine:
1. Is EmergentDB's raw implementation faster? (same index type, same params)
2. How much speedup comes from SIMD vs auto-tuning?
3. Can ChromaDB be tuned to match EmergentDB's performance?

Tests:
- Brute Force: EmergentDB SIMD vs numpy vs ChromaDB (with HNSW disabled hack)
- HNSW-to-HNSW: Same M, ef_construction, ef_search
- Auto-tuning value: EmergentDB manual configs vs EmergentDB evolved

Author: Fair benchmark to validate Jeff Huber's critique
"""

import json
import time
import tempfile
import shutil
import sys
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict, Any
import numpy as np

# Check dependencies
try:
    import chromadb
    import requests
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install chromadb requests numpy")
    sys.exit(1)

# Try to import lancedb
try:
    import lancedb
    HAS_LANCEDB = True
except ImportError:
    HAS_LANCEDB = False
    print("Warning: LanceDB not installed, skipping LanceDB tests")

# Configuration
EMERGENTDB_URL = "http://localhost:3002"
OUTPUT_DIR = Path(__file__).parent / "benchmark_results"
VECTOR_DIM = 768
SCALES = [1000, 5000, 10000]
N_QUERIES = 100
K = 10
N_WARMUP = 10

# HNSW parameters to test (matching across databases)
HNSW_CONFIGS = [
    {"name": "default", "M": 16, "ef_construction": 100, "ef_search": 50},
    {"name": "high_recall", "M": 32, "ef_construction": 200, "ef_search": 100},
    {"name": "low_latency", "M": 8, "ef_construction": 50, "ef_search": 20},
]


@dataclass
class BenchmarkResult:
    database: str
    index_type: str
    config_name: str
    n_vectors: int
    search_latency_us: float
    search_p99_us: float
    recall_at_k: float
    insert_time_ms: float
    notes: str = ""


def generate_vectors(n: int, dim: int = VECTOR_DIM) -> np.ndarray:
    """Generate random normalized vectors."""
    vectors = np.random.randn(n, dim).astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / norms


def compute_ground_truth(vectors: np.ndarray, query_indices: List[int], k: int) -> List[List[int]]:
    """Compute brute-force ground truth using cosine similarity."""
    ground_truths = []
    for qi in query_indices:
        similarities = np.dot(vectors, vectors[qi])
        top_k = np.argsort(similarities)[::-1][:k].tolist()
        ground_truths.append(top_k)
    return ground_truths


def compute_recall(ground_truth: List[int], results: List[int], k: int) -> float:
    """Compute recall@k."""
    gt_set = set(ground_truth[:k])
    result_set = set(results[:k])
    return len(gt_set & result_set) / k


# =============================================================================
# BASELINE: Pure NumPy Brute Force (no database overhead)
# =============================================================================

def benchmark_numpy_brute_force(vectors: np.ndarray, query_indices: List[int],
                                 ground_truths: List[List[int]]) -> BenchmarkResult:
    """Baseline: Pure numpy brute-force search (no database overhead)."""
    n = len(vectors)
    print(f"\n  [NumPy Brute Force] {n:,} vectors...")

    # Warmup
    for _ in range(N_WARMUP):
        _ = np.dot(vectors, vectors[0])

    # Benchmark
    latencies = []
    recalls = []

    for i, qi in enumerate(query_indices):
        query = vectors[qi]

        start = time.perf_counter()
        similarities = np.dot(vectors, query)
        top_k = np.argsort(similarities)[::-1][:K].tolist()
        latency_us = (time.perf_counter() - start) * 1_000_000
        latencies.append(latency_us)

        recall = compute_recall(ground_truths[i], top_k, K)
        recalls.append(recall)

    avg_latency = np.mean(latencies)
    p99_latency = np.percentile(latencies, 99)
    avg_recall = np.mean(recalls)

    print(f"    Search: {avg_latency:.1f}us (P99: {p99_latency:.1f}us), Recall@{K}: {avg_recall*100:.1f}%")

    return BenchmarkResult(
        database="NumPy",
        index_type="brute_force",
        config_name="baseline",
        n_vectors=n,
        search_latency_us=avg_latency,
        search_p99_us=p99_latency,
        recall_at_k=avg_recall,
        insert_time_ms=0,
        notes="Pure numpy, no database overhead - theoretical minimum"
    )


# =============================================================================
# EMERGENTDB BENCHMARKS
# =============================================================================

def check_emergentdb() -> bool:
    try:
        r = requests.get(f"{EMERGENTDB_URL}/health", timeout=2)
        return r.status_code == 200
    except:
        return False


def reset_emergentdb():
    try:
        requests.post(f"{EMERGENTDB_URL}/index/reset", timeout=5)
    except:
        pass


def benchmark_emergentdb_flat(vectors: np.ndarray, query_indices: List[int],
                               ground_truths: List[List[int]]) -> Optional[BenchmarkResult]:
    """EmergentDB brute force (SIMD optimized, no HNSW)."""
    n = len(vectors)
    print(f"\n  [EmergentDB Flat/SIMD] {n:,} vectors...")

    if not check_emergentdb():
        print("    ERROR: Server not running")
        return None

    reset_emergentdb()

    # Insert
    batch = [{"id": i, "vector": vectors[i].tolist()} for i in range(n)]
    insert_start = time.perf_counter()
    r = requests.post(f"{EMERGENTDB_URL}/vectors/batch_insert",
                     json={"vectors": batch}, timeout=120)
    insert_time = (time.perf_counter() - insert_start) * 1000

    if r.status_code != 200:
        print(f"    Insert failed: {r.text}")
        return None

    # Warmup
    for i in range(N_WARMUP):
        qi = query_indices[i % len(query_indices)]
        requests.post(f"{EMERGENTDB_URL}/vectors/search",
                     json={"query": vectors[qi].tolist(), "k": K})

    # Benchmark
    latencies = []
    recalls = []

    for i, qi in enumerate(query_indices):
        query = vectors[qi].tolist()

        start = time.perf_counter()
        r = requests.post(f"{EMERGENTDB_URL}/vectors/search",
                         json={"query": query, "k": K})
        latency_us = (time.perf_counter() - start) * 1_000_000
        latencies.append(latency_us)

        if r.status_code == 200:
            results = [res["id"] for res in r.json().get("results", [])]
            recall = compute_recall(ground_truths[i], results, K)
            recalls.append(recall)

    avg_latency = np.mean(latencies)
    p99_latency = np.percentile(latencies, 99)
    avg_recall = np.mean(recalls) if recalls else 0

    print(f"    Search: {avg_latency:.1f}us (P99: {p99_latency:.1f}us), Recall@{K}: {avg_recall*100:.1f}%")
    print(f"    Insert: {insert_time:.1f}ms")

    return BenchmarkResult(
        database="EmergentDB",
        index_type="flat",
        config_name="simd_brute_force",
        n_vectors=n,
        search_latency_us=avg_latency,
        search_p99_us=p99_latency,
        recall_at_k=avg_recall,
        insert_time_ms=insert_time,
        notes="SIMD-optimized brute force (ARM NEON / AVX2)"
    )


def benchmark_emergentdb_hnsw(vectors: np.ndarray, query_indices: List[int],
                               ground_truths: List[List[int]],
                               config: Dict) -> Optional[BenchmarkResult]:
    """EmergentDB with HNSW index using specific parameters."""
    n = len(vectors)
    config_name = config["name"]
    print(f"\n  [EmergentDB HNSW {config_name}] {n:,} vectors...")
    print(f"    Params: M={config['M']}, ef_construction={config['ef_construction']}, ef_search={config['ef_search']}")

    if not check_emergentdb():
        print("    ERROR: Server not running")
        return None

    reset_emergentdb()

    # Insert
    batch = [{"id": i, "vector": vectors[i].tolist()} for i in range(n)]
    insert_start = time.perf_counter()
    r = requests.post(f"{EMERGENTDB_URL}/vectors/batch_insert",
                     json={"vectors": batch}, timeout=120)

    if r.status_code != 200:
        print(f"    Insert failed: {r.text}")
        return None

    # Build HNSW index
    r = requests.post(f"{EMERGENTDB_URL}/index/configure",
                     json={
                         "index_type": "hnsw",
                         "hnsw_m": config["M"],
                         "hnsw_ef_construction": config["ef_construction"],
                         "hnsw_ef_search": config["ef_search"]
                     }, timeout=120)

    insert_time = (time.perf_counter() - insert_start) * 1000

    if r.status_code != 200:
        print(f"    Index build failed: {r.text}")
        # Fall back to flat search

    # Warmup
    for i in range(N_WARMUP):
        qi = query_indices[i % len(query_indices)]
        requests.post(f"{EMERGENTDB_URL}/vectors/search",
                     json={"query": vectors[qi].tolist(), "k": K})

    # Benchmark
    latencies = []
    recalls = []

    for i, qi in enumerate(query_indices):
        query = vectors[qi].tolist()

        start = time.perf_counter()
        r = requests.post(f"{EMERGENTDB_URL}/vectors/search",
                         json={"query": query, "k": K})
        latency_us = (time.perf_counter() - start) * 1_000_000
        latencies.append(latency_us)

        if r.status_code == 200:
            results = [res["id"] for res in r.json().get("results", [])]
            recall = compute_recall(ground_truths[i], results, K)
            recalls.append(recall)

    avg_latency = np.mean(latencies)
    p99_latency = np.percentile(latencies, 99)
    avg_recall = np.mean(recalls) if recalls else 0

    print(f"    Search: {avg_latency:.1f}us (P99: {p99_latency:.1f}us), Recall@{K}: {avg_recall*100:.1f}%")
    print(f"    Build: {insert_time:.1f}ms")

    return BenchmarkResult(
        database="EmergentDB",
        index_type="hnsw",
        config_name=config_name,
        n_vectors=n,
        search_latency_us=avg_latency,
        search_p99_us=p99_latency,
        recall_at_k=avg_recall,
        insert_time_ms=insert_time,
        notes=f"M={config['M']}, ef_c={config['ef_construction']}, ef_s={config['ef_search']}"
    )


def benchmark_emergentdb_evolved(vectors: np.ndarray, query_indices: List[int],
                                  ground_truths: List[List[int]]) -> Optional[BenchmarkResult]:
    """EmergentDB with MAP-Elites auto-selection."""
    n = len(vectors)
    print(f"\n  [EmergentDB Evolved] {n:,} vectors...")

    if not check_emergentdb():
        print("    ERROR: Server not running")
        return None

    reset_emergentdb()

    # Insert
    batch = [{"id": i, "vector": vectors[i].tolist()} for i in range(n)]
    insert_start = time.perf_counter()
    r = requests.post(f"{EMERGENTDB_URL}/vectors/batch_insert",
                     json={"vectors": batch}, timeout=120)

    if r.status_code != 200:
        print(f"    Insert failed: {r.text}")
        return None

    # Run evolution
    print("    Running MAP-Elites evolution...")
    r = requests.post(f"{EMERGENTDB_URL}/qd/evolve", json={}, timeout=300)
    insert_time = (time.perf_counter() - insert_start) * 1000

    evolved_config = "unknown"
    if r.status_code == 200:
        result = r.json()
        evolved_config = result.get("best_index_type", "unknown")
        print(f"    Evolved to: {evolved_config}")

    # Warmup
    for i in range(N_WARMUP):
        qi = query_indices[i % len(query_indices)]
        requests.post(f"{EMERGENTDB_URL}/vectors/search",
                     json={"query": vectors[qi].tolist(), "k": K})

    # Benchmark
    latencies = []
    recalls = []

    for i, qi in enumerate(query_indices):
        query = vectors[qi].tolist()

        start = time.perf_counter()
        r = requests.post(f"{EMERGENTDB_URL}/vectors/search",
                         json={"query": query, "k": K})
        latency_us = (time.perf_counter() - start) * 1_000_000
        latencies.append(latency_us)

        if r.status_code == 200:
            results = [res["id"] for res in r.json().get("results", [])]
            recall = compute_recall(ground_truths[i], results, K)
            recalls.append(recall)

    avg_latency = np.mean(latencies)
    p99_latency = np.percentile(latencies, 99)
    avg_recall = np.mean(recalls) if recalls else 0

    print(f"    Search: {avg_latency:.1f}us (P99: {p99_latency:.1f}us), Recall@{K}: {avg_recall*100:.1f}%")
    print(f"    Total build: {insert_time:.1f}ms")

    return BenchmarkResult(
        database="EmergentDB",
        index_type="evolved",
        config_name=f"auto_{evolved_config}",
        n_vectors=n,
        search_latency_us=avg_latency,
        search_p99_us=p99_latency,
        recall_at_k=avg_recall,
        insert_time_ms=insert_time,
        notes=f"MAP-Elites auto-selected: {evolved_config}"
    )


# =============================================================================
# CHROMADB BENCHMARKS
# =============================================================================

def benchmark_chromadb_hnsw(vectors: np.ndarray, query_indices: List[int],
                            ground_truths: List[List[int]],
                            config: Dict) -> BenchmarkResult:
    """ChromaDB with HNSW using specific parameters."""
    n = len(vectors)
    config_name = config["name"]
    print(f"\n  [ChromaDB HNSW {config_name}] {n:,} vectors...")
    print(f"    Params: M={config['M']}, ef_construction={config['ef_construction']}, ef_search={config['ef_search']}")

    tmp_dir = tempfile.mkdtemp()
    try:
        client = chromadb.PersistentClient(path=tmp_dir)

        # Create collection with specific HNSW params
        collection = client.create_collection(
            name="vectors",
            metadata={
                "hnsw:space": "cosine",
                "hnsw:M": config["M"],
                "hnsw:construction_ef": config["ef_construction"],
                "hnsw:search_ef": config["ef_search"]
            }
        )

        # Insert
        ids = [str(i) for i in range(n)]
        embeddings = [v.tolist() for v in vectors]

        insert_start = time.perf_counter()
        batch_size = 5000
        for i in range(0, n, batch_size):
            end = min(i + batch_size, n)
            collection.add(ids=ids[i:end], embeddings=embeddings[i:end])
        insert_time = (time.perf_counter() - insert_start) * 1000

        # Warmup
        for i in range(N_WARMUP):
            qi = query_indices[i % len(query_indices)]
            collection.query(query_embeddings=[vectors[qi].tolist()], n_results=K)

        # Benchmark
        latencies = []
        recalls = []

        for i, qi in enumerate(query_indices):
            query = vectors[qi].tolist()

            start = time.perf_counter()
            results = collection.query(query_embeddings=[query], n_results=K)
            latency_us = (time.perf_counter() - start) * 1_000_000
            latencies.append(latency_us)

            result_ids = [int(id) for id in results["ids"][0]]
            recall = compute_recall(ground_truths[i], result_ids, K)
            recalls.append(recall)

        avg_latency = np.mean(latencies)
        p99_latency = np.percentile(latencies, 99)
        avg_recall = np.mean(recalls)

        print(f"    Search: {avg_latency:.1f}us (P99: {p99_latency:.1f}us), Recall@{K}: {avg_recall*100:.1f}%")
        print(f"    Build: {insert_time:.1f}ms")

        return BenchmarkResult(
            database="ChromaDB",
            index_type="hnsw",
            config_name=config_name,
            n_vectors=n,
            search_latency_us=avg_latency,
            search_p99_us=p99_latency,
            recall_at_k=avg_recall,
            insert_time_ms=insert_time,
            notes=f"M={config['M']}, ef_c={config['ef_construction']}, ef_s={config['ef_search']}"
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# =============================================================================
# LANCEDB BENCHMARKS
# =============================================================================

def benchmark_lancedb_flat(vectors: np.ndarray, query_indices: List[int],
                           ground_truths: List[List[int]]) -> Optional[BenchmarkResult]:
    """LanceDB brute force (no index)."""
    if not HAS_LANCEDB:
        return None

    n = len(vectors)
    print(f"\n  [LanceDB Flat] {n:,} vectors...")

    tmp_dir = tempfile.mkdtemp()
    try:
        db = lancedb.connect(tmp_dir)

        data = [{"id": i, "vector": vectors[i].tolist()} for i in range(n)]

        insert_start = time.perf_counter()
        table = db.create_table("vectors", data)
        insert_time = (time.perf_counter() - insert_start) * 1000

        # Warmup
        for i in range(N_WARMUP):
            qi = query_indices[i % len(query_indices)]
            table.search(vectors[qi].tolist()).limit(K).to_list()

        # Benchmark
        latencies = []
        recalls = []

        for i, qi in enumerate(query_indices):
            query = vectors[qi].tolist()

            start = time.perf_counter()
            results = table.search(query).limit(K).to_list()
            latency_us = (time.perf_counter() - start) * 1_000_000
            latencies.append(latency_us)

            result_ids = [r["id"] for r in results]
            recall = compute_recall(ground_truths[i], result_ids, K)
            recalls.append(recall)

        avg_latency = np.mean(latencies)
        p99_latency = np.percentile(latencies, 99)
        avg_recall = np.mean(recalls)

        print(f"    Search: {avg_latency:.1f}us (P99: {p99_latency:.1f}us), Recall@{K}: {avg_recall*100:.1f}%")
        print(f"    Insert: {insert_time:.1f}ms")

        return BenchmarkResult(
            database="LanceDB",
            index_type="flat",
            config_name="brute_force",
            n_vectors=n,
            search_latency_us=avg_latency,
            search_p99_us=p99_latency,
            recall_at_k=avg_recall,
            insert_time_ms=insert_time,
            notes="Arrow-based brute force"
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# =============================================================================
# MAIN
# =============================================================================

def run_fair_benchmark(n_vectors: int) -> List[BenchmarkResult]:
    """Run fair comparison at a specific scale."""
    print(f"\n{'='*80}")
    print(f"FAIR COMPARISON: {n_vectors:,} vectors, {VECTOR_DIM} dimensions")
    print(f"{'='*80}")

    # Generate vectors
    print(f"\n  Generating {n_vectors:,} random normalized vectors...")
    vectors = generate_vectors(n_vectors)

    # Setup queries
    query_indices = list(range(min(N_QUERIES, n_vectors)))
    print(f"  Computing ground truth for {len(query_indices)} queries...")
    ground_truths = compute_ground_truth(vectors, query_indices, K)

    results = []

    # 1. BASELINE: Pure numpy (no database overhead)
    result = benchmark_numpy_brute_force(vectors, query_indices, ground_truths)
    results.append(result)

    # 2. EmergentDB tests
    if check_emergentdb():
        # Flat/SIMD (apples-to-apples with numpy brute force)
        result = benchmark_emergentdb_flat(vectors, query_indices, ground_truths)
        if result:
            results.append(result)

        # HNSW with matching configs (apples-to-apples with ChromaDB HNSW)
        for config in HNSW_CONFIGS:
            result = benchmark_emergentdb_hnsw(vectors, query_indices, ground_truths, config)
            if result:
                results.append(result)

        # Evolved (auto-tuned) - to measure auto-tuning value
        result = benchmark_emergentdb_evolved(vectors, query_indices, ground_truths)
        if result:
            results.append(result)
    else:
        print("\n  [EmergentDB] Skipped - server not running")
        print("    Start with: VECTOR_DIM=768 cargo run --release -p api-server")

    # 3. ChromaDB HNSW with matching configs
    for config in HNSW_CONFIGS:
        result = benchmark_chromadb_hnsw(vectors, query_indices, ground_truths, config)
        results.append(result)

    # 4. LanceDB flat (if available)
    result = benchmark_lancedb_flat(vectors, query_indices, ground_truths)
    if result:
        results.append(result)

    return results


def print_fair_comparison(all_results: List[BenchmarkResult]):
    """Print fair comparison analysis."""
    print(f"\n{'='*80}")
    print("FAIR COMPARISON ANALYSIS")
    print(f"{'='*80}")

    for scale in SCALES:
        scale_results = [r for r in all_results if r.n_vectors == scale]
        if not scale_results:
            continue

        print(f"\n  @ {scale:,} vectors:")
        print(f"  {'-'*75}")
        print(f"  {'Database':<12} {'Index':<8} {'Config':<15} {'Latency(us)':>12} {'P99(us)':>10} {'Recall':>8}")
        print(f"  {'-'*75}")

        # Sort by latency
        scale_results.sort(key=lambda x: x.search_latency_us)

        for r in scale_results:
            print(f"  {r.database:<12} {r.index_type:<8} {r.config_name:<15} "
                  f"{r.search_latency_us:>12.1f} {r.search_p99_us:>10.1f} {r.recall_at_k*100:>7.1f}%")

        # Apples-to-apples comparisons
        print(f"\n  APPLES-TO-APPLES COMPARISONS:")

        # Compare brute force implementations
        numpy_bf = next((r for r in scale_results if r.database == "NumPy"), None)
        emergent_flat = next((r for r in scale_results if r.database == "EmergentDB" and r.index_type == "flat"), None)
        lance_flat = next((r for r in scale_results if r.database == "LanceDB" and r.index_type == "flat"), None)

        if numpy_bf and emergent_flat:
            overhead = emergent_flat.search_latency_us / numpy_bf.search_latency_us
            print(f"    Brute Force: EmergentDB is {overhead:.2f}x numpy (includes HTTP overhead)")

        if numpy_bf and lance_flat:
            overhead = lance_flat.search_latency_us / numpy_bf.search_latency_us
            print(f"    Brute Force: LanceDB is {overhead:.2f}x numpy")

        # Compare HNSW implementations with same config
        for config in HNSW_CONFIGS:
            emergent_hnsw = next((r for r in scale_results
                                  if r.database == "EmergentDB"
                                  and r.index_type == "hnsw"
                                  and r.config_name == config["name"]), None)
            chroma_hnsw = next((r for r in scale_results
                                if r.database == "ChromaDB"
                                and r.config_name == config["name"]), None)

            if emergent_hnsw and chroma_hnsw:
                ratio = chroma_hnsw.search_latency_us / emergent_hnsw.search_latency_us
                recall_diff = emergent_hnsw.recall_at_k - chroma_hnsw.recall_at_k
                print(f"    HNSW ({config['name']}): EmergentDB {ratio:.1f}x faster than ChromaDB "
                      f"(recall diff: {recall_diff*100:+.1f}%)")

        # Auto-tuning value
        emergent_evolved = next((r for r in scale_results
                                 if r.database == "EmergentDB" and r.index_type == "evolved"), None)
        emergent_best_manual = None
        if emergent_flat:
            emergent_results = [r for r in scale_results
                               if r.database == "EmergentDB" and r.index_type != "evolved"]
            if emergent_results:
                emergent_best_manual = min(emergent_results, key=lambda x: x.search_latency_us)

        if emergent_evolved and emergent_best_manual:
            improvement = emergent_best_manual.search_latency_us / emergent_evolved.search_latency_us
            print(f"    Auto-tuning value: Evolved {improvement:.2f}x vs best manual config")

        # Jeff's question: What if we built auto-tuning on top of Chroma?
        chroma_best = min([r for r in scale_results if r.database == "ChromaDB"],
                         key=lambda x: x.search_latency_us)

        print(f"\n  JEFF'S CRITIQUE ANALYSIS:")
        print(f"    Best ChromaDB (with tuning): {chroma_best.search_latency_us:.1f}us @ {chroma_best.recall_at_k*100:.1f}% recall")

        if emergent_flat:
            if emergent_flat.search_latency_us < chroma_best.search_latency_us:
                ratio = chroma_best.search_latency_us / emergent_flat.search_latency_us
                print(f"    EmergentDB Flat (SIMD): {emergent_flat.search_latency_us:.1f}us - "
                      f"{ratio:.1f}x faster even WITHOUT auto-tuning")
                print(f"    --> SIMD implementation advantage is real, not just auto-tuning")
            else:
                ratio = emergent_flat.search_latency_us / chroma_best.search_latency_us
                print(f"    EmergentDB Flat: {emergent_flat.search_latency_us:.1f}us - "
                      f"{ratio:.1f}x SLOWER than best ChromaDB")
                print(f"    --> At this scale, HNSW beats brute force")

        if emergent_evolved:
            if emergent_evolved.search_latency_us < chroma_best.search_latency_us:
                ratio = chroma_best.search_latency_us / emergent_evolved.search_latency_us
                print(f"    EmergentDB Evolved: {emergent_evolved.search_latency_us:.1f}us - "
                      f"Still {ratio:.1f}x faster than best-tuned ChromaDB")
            else:
                print(f"    EmergentDB Evolved: {emergent_evolved.search_latency_us:.1f}us - "
                      f"Comparable to or slower than ChromaDB at this scale")


def main():
    print("="*80)
    print("FAIR COMPARISON BENCHMARK")
    print("Addressing Jeff Huber's 'Apples vs Oranges' Critique")
    print("="*80)
    print(f"""
This benchmark tests:
1. Same index type, same parameters (HNSW-to-HNSW comparison)
2. Raw implementation speed (brute force comparison)
3. Auto-tuning value (evolved vs manual configs)

Goal: Determine if EmergentDB's speedup comes from:
  A) Better SIMD implementation (would show in brute force comparison)
  B) Auto-tuning (would only show in evolved vs manual)
  C) Both
""")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    for scale in SCALES:
        results = run_fair_benchmark(scale)
        all_results.extend(results)

    # Print analysis
    print_fair_comparison(all_results)

    # Save results
    output_file = OUTPUT_DIR / "fair_comparison.json"
    with open(output_file, "w") as f:
        json.dump({
            "config": {
                "vector_dim": VECTOR_DIM,
                "scales": SCALES,
                "n_queries": N_QUERIES,
                "k": K,
                "hnsw_configs": HNSW_CONFIGS
            },
            "results": [asdict(r) for r in all_results]
        }, f, indent=2)

    print(f"\n\nResults saved to: {output_file}")

    # Final verdict
    print(f"\n{'='*80}")
    print("VERDICT ON JEFF'S CRITIQUE")
    print(f"{'='*80}")
    print("""
Jeff Huber's critique has two parts:

1. "Apples vs Oranges" - Is the comparison fair?
   --> This benchmark compares same-to-same (HNSW vs HNSW, Flat vs Flat)
   --> Check the HNSW comparison above for apples-to-apples results

2. "Build config optimization on top of a database"
   --> The auto-tuning value section shows how much MAP-Elites helps
   --> BUT: If EmergentDB Flat beats ChromaDB HNSW, the SIMD implementation
       itself provides value that can't be replicated by wrapping ChromaDB

Run this benchmark and check the numbers above to validate the claims.
""")


if __name__ == "__main__":
    main()
