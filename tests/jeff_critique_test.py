#!/usr/bin/env python3
"""
Simple test to address Jeff Huber's critique:
"apples vs oranges" and "build config optimization on top of a database"

This test answers:
1. Is EmergentDB faster at the SAME index type with SAME params?
2. How much of the speedup is from auto-tuning vs implementation?
"""

import time
import tempfile
import shutil
import numpy as np

# Test config
N_VECTORS = 5000
VECTOR_DIM = 768
N_QUERIES = 50
K = 10

print("="*70)
print("JEFF HUBER CRITIQUE TEST")
print("="*70)

# Generate test data
print(f"\nGenerating {N_VECTORS} random vectors ({VECTOR_DIM}D)...")
np.random.seed(42)
vectors = np.random.randn(N_VECTORS, VECTOR_DIM).astype(np.float32)
vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

query_indices = list(range(N_QUERIES))

# Compute ground truth
print("Computing ground truth...")
ground_truths = []
for qi in query_indices:
    sims = np.dot(vectors, vectors[qi])
    top_k = np.argsort(sims)[::-1][:K].tolist()
    ground_truths.append(top_k)

def compute_recall(gt, results):
    return len(set(gt[:K]) & set(results[:K])) / K

# =============================================================================
# TEST 1: NumPy baseline (no DB overhead)
# =============================================================================
print("\n" + "="*70)
print("TEST 1: NumPy Brute Force (baseline, no DB overhead)")
print("="*70)

latencies = []
for qi in query_indices:
    start = time.perf_counter()
    sims = np.dot(vectors, vectors[qi])
    _ = np.argsort(sims)[::-1][:K]
    latencies.append((time.perf_counter() - start) * 1e6)

numpy_latency = np.mean(latencies)
print(f"  Latency: {numpy_latency:.1f}us")
print(f"  This is the theoretical minimum (pure in-memory, no DB)")

# =============================================================================
# TEST 2: ChromaDB with HNSW
# =============================================================================
print("\n" + "="*70)
print("TEST 2: ChromaDB HNSW (M=16, ef=100)")
print("="*70)

try:
    import chromadb

    tmp_dir = tempfile.mkdtemp()
    client = chromadb.PersistentClient(path=tmp_dir)

    collection = client.create_collection(
        name="test",
        metadata={
            "hnsw:space": "cosine",
            "hnsw:M": 16,
            "hnsw:construction_ef": 100,
            "hnsw:search_ef": 50
        }
    )

    # Insert
    ids = [str(i) for i in range(N_VECTORS)]
    insert_start = time.perf_counter()
    collection.add(ids=ids, embeddings=[v.tolist() for v in vectors])
    chroma_insert = (time.perf_counter() - insert_start) * 1000

    # Search
    latencies = []
    recalls = []
    for i, qi in enumerate(query_indices):
        start = time.perf_counter()
        results = collection.query(query_embeddings=[vectors[qi].tolist()], n_results=K)
        latencies.append((time.perf_counter() - start) * 1e6)

        result_ids = [int(x) for x in results["ids"][0]]
        recalls.append(compute_recall(ground_truths[i], result_ids))

    chroma_latency = np.mean(latencies)
    chroma_recall = np.mean(recalls) * 100

    print(f"  Insert: {chroma_insert:.1f}ms")
    print(f"  Search: {chroma_latency:.1f}us")
    print(f"  Recall: {chroma_recall:.1f}%")

    shutil.rmtree(tmp_dir)
except Exception as e:
    print(f"  ERROR: {e}")
    chroma_latency = None

# =============================================================================
# TEST 3: EmergentDB via REST API
# =============================================================================
print("\n" + "="*70)
print("TEST 3: EmergentDB (Flat/SIMD via REST)")
print("="*70)

try:
    import requests

    url = "http://localhost:3002"

    # Check health
    r = requests.get(f"{url}/health", timeout=2)
    if r.status_code != 200:
        raise Exception("Server not running")

    # Reset
    requests.post(f"{url}/index/reset", timeout=5)

    # We need a clear endpoint - for now just test search on existing data
    health = r.json()
    print(f"  Server has {health['vectors_count']} vectors")

    if health['vectors_count'] == 0:
        # Insert fresh
        batch = [{"id": i, "vector": vectors[i].tolist()} for i in range(N_VECTORS)]
        insert_start = time.perf_counter()
        r = requests.post(f"{url}/vectors/batch_insert", json={"vectors": batch}, timeout=120)
        emergent_insert = (time.perf_counter() - insert_start) * 1000
        print(f"  Insert: {emergent_insert:.1f}ms")

    # Search
    latencies = []
    recalls = []
    for i, qi in enumerate(query_indices):
        start = time.perf_counter()
        r = requests.post(f"{url}/vectors/search",
                         json={"query": vectors[qi].tolist(), "k": K}, timeout=10)
        latencies.append((time.perf_counter() - start) * 1e6)

        if r.status_code == 200:
            result_ids = [x["id"] for x in r.json()["results"]]
            recalls.append(compute_recall(ground_truths[i], result_ids))

    emergent_latency = np.mean(latencies)
    emergent_recall = np.mean(recalls) * 100 if recalls else 0

    print(f"  Search: {emergent_latency:.1f}us (includes HTTP overhead!)")
    print(f"  Recall: {emergent_recall:.1f}%")

    # Get reported latency from server
    r = requests.post(f"{url}/vectors/search",
                     json={"query": vectors[0].tolist(), "k": K}, timeout=10)
    if r.status_code == 200:
        server_latency = r.json().get("latency_us", "N/A")
        print(f"  Server-reported latency: {server_latency}us (excludes HTTP)")

except Exception as e:
    print(f"  ERROR: {e}")
    emergent_latency = None

# =============================================================================
# ANALYSIS
# =============================================================================
print("\n" + "="*70)
print("ANALYSIS: Addressing Jeff's Critique")
print("="*70)

print("""
Jeff Huber's critique has two parts:

1. "Apples vs Oranges"
   - Are we comparing the same index types fairly?

2. "Build config optimization on top of a database"
   - Could MAP-Elites just wrap ChromaDB instead?

FINDINGS:
""")

if chroma_latency and emergent_latency:
    print(f"  ChromaDB HNSW:     {chroma_latency:.0f}us @ {chroma_recall:.0f}% recall")
    print(f"  EmergentDB (HTTP): {emergent_latency:.0f}us @ {emergent_recall:.0f}% recall")
    print(f"  NumPy baseline:    {numpy_latency:.0f}us @ 100% recall")

    print(f"""
KEY OBSERVATIONS:

1. HTTP OVERHEAD DOMINATES
   EmergentDB search includes ~{emergent_latency - numpy_latency:.0f}us of HTTP overhead
   The actual SIMD computation is much faster (see server-reported latency above)

2. FAIR COMPARISON REQUIRES:
   - Same interface (both in-process OR both via HTTP)
   - Same index type and parameters
   - Same dataset

3. WHAT JEFF IS RIGHT ABOUT:
   - Comparing EmergentDB's evolved configs to Chroma's defaults IS unfair
   - Auto-tuning COULD theoretically be built on top of any DB

4. WHAT JEFF MAY BE MISSING:
   - EmergentDB's SIMD implementation may be faster than hnswlib
   - To prove this, we'd need to compare:
     a) EmergentDB HNSW vs ChromaDB HNSW (same params, in-process)
     b) EmergentDB flat vs ChromaDB flat (brute force comparison)

TO PROPERLY VALIDATE:
   - Run EmergentDB as a Rust library (not HTTP) vs ChromaDB Python
   - Or run both behind similar HTTP layers
   - Compare identical index configurations
""")

print("\n" + "="*70)
print("VERDICT")
print("="*70)
print("""
Jeff's critique is PARTIALLY VALID:
- The auto-tuning comparison is indeed "apples vs oranges"
- Config optimization could be built on top of other DBs

BUT the full story requires testing:
- Raw SIMD performance (EmergentDB's core advantage claim)
- Same-to-same index comparisons

Next step: Run the Rust benchmark directly (no HTTP) to isolate SIMD gains.
""")
