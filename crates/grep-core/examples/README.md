# grep-core Examples

## Benchmarks

### benchmark_bm25 - Local Code Search

Benchmarks all BM25 elites on the EmergentDB repository itself.

```bash
cargo build --release -p grep-core --example benchmark_bm25
./target/release/examples/benchmark_bm25
```

### benchmark_nq - Natural Questions

Standard IR benchmark on Google's Natural Questions dataset.

```bash
# Download dataset (4.4GB)
wget https://storage.googleapis.com/natural_questions/v1.0-simplified/simplified-nq-train.jsonl.gz
mkdir -p data && mv simplified-nq-train.jsonl.gz data/

# Run
cargo build --release -p grep-core --example benchmark_nq
./target/release/examples/benchmark_nq data/simplified-nq-train.jsonl.gz 5000
```

### benchmark_qd - Search Strategy Comparison

Benchmarks LoadQD and SearchQD strategies on any repository.

```bash
cargo build --release -p grep-core --example benchmark_qd
./target/release/examples/benchmark_qd /path/to/repo "search pattern"
```
