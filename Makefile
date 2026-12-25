PY  ?= .venv/bin/python
PIP ?= .venv/bin/pip

.PHONY: help venv install test test-nokernel cov lint fmt type check bench bench-baseline bench-backend \
        kernel kernel-test serve demo cluster site clean

help:  ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "};{printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

venv:
	python3 -m venv .venv

install: venv  ## Create .venv and install annex[all] in editable mode
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[all]"

test:  ## Run the test suite
	$(PY) -m pytest -q

cov:  ## Run the test suite with a coverage report
	$(PY) -m pytest -q --cov=annex --cov-report=term-missing

lint:  ## ruff check
	$(PY) -m ruff check src tests benchmarks

fmt:  ## ruff format
	$(PY) -m ruff format src tests benchmarks

type:  ## mypy, zero errors required
	$(PY) -m mypy

test-nokernel:  ## The suite as CI's Python 3.10 to 3.12 jobs run it: no native kernel
	$(PY) -c "import sys; sys.modules['annex_kernel'] = None; import pytest; sys.exit(pytest.main(['-q']))"

check: lint type test test-nokernel  ## Everything CI runs, locally

bench:  ## Recall / latency benchmark
	$(PY) -m annex.bench --n 20000 --dim 128 --queries 200

bench-baseline:  ## ANNEX vs hnswlib vs FAISS on SIFT (needs SIFT=path to sift-128-euclidean.hdf5)
	$(PY) benchmarks/baseline_sift.py --data $(SIFT) --n 20000 --queries 1000 --out benchmarks/baseline-sift-n20000.json

bench-backend:  ## NumPy vs Rust, per operation
	$(PY) benchmarks/backend_compare.py

kernel:  ## Build and install the optional Rust extension
	$(PIP) install "maturin>=1.9.4,<2"
	$(PY) -m maturin build --release -m kernel/Cargo.toml -o dist
	$(PIP) install --force-reinstall --no-deps dist/annex_kernel-*.whl
	$(PY) -c "from annex import kernel; print(kernel.info())"

kernel-test:  ## cargo fmt + clippy + test
	cargo fmt --manifest-path kernel/Cargo.toml --check
	cargo clippy --manifest-path kernel/Cargo.toml --all-targets -- -D warnings
	cargo test --manifest-path kernel/Cargo.toml
	cargo clippy --manifest-path kernel/Cargo.toml --all-targets --features s5 -- -D warnings
	cargo test --release --manifest-path kernel/Cargo.toml --features s5

serve:  ## Run the HTTP API on :8080
	$(PY) -m uvicorn annex.server.app:create_default_app --factory --host 0.0.0.0 --port 8080

demo:  ## Run the hybrid retrieval example
	$(PY) examples/rag_pipeline.py

cluster:  ## Run the simulated 5-node cluster example
	$(PY) examples/replicated_cluster.py

site:  ## Serve the website locally on :8000
	$(PY) -m http.server -d site 8000

clean:  ## Remove caches and build artefacts
	rm -rf .pytest_cache .ruff_cache .mypy_cache dist build .coverage coverage.xml htmlcov
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	cargo clean --manifest-path kernel/Cargo.toml 2>/dev/null || true
