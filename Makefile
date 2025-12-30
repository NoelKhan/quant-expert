.PHONY: all setup test clean help

# Quant Expert Makefile - Cross-platform build orchestration

# Detect OS
UNAME := $(shell uname)
ifeq ($(UNAME), Darwin)
    OS := macos
else ifeq ($(UNAME), Linux)
    OS := linux
else
    OS := windows
endif

# Python settings
PYTHON := python3
PIP := pip3
CONDA := conda

# Project directories
PYTHON_CORE := 01-python-quant-core
ALGO_ENGINE := 02-algo-trading-engine
MATH_JULIA := 03-math-foundations
TIME_SERIES := 04-time-series-analysis
ML_FINANCE := 05-ml-finance
OPTIONS := 06-options-derivatives
RISK := 07-risk-management
DATA_PIPE := 08-data-pipeline
VIZ := 09-visualization-dashboard
CPP_HFT := 10-cpp-high-performance
NOTEBOOKS := 11-notebooks
COMMON := 12-common

# Default target
all: help

# ============================================================
# SETUP TARGETS
# ============================================================

setup: setup-python setup-julia setup-r setup-rust setup-node setup-cpp
	@echo "✅ All environments configured!"

setup-python:
	@echo "🐍 Setting up Python environment..."
	cd $(PYTHON_CORE) && $(PIP) install -e .
	cd $(ALGO_ENGINE) && $(PIP) install -e .
	cd $(ML_FINANCE) && $(PIP) install -e .
	cd $(OPTIONS) && $(PIP) install -e .
	cd $(RISK) && $(PIP) install -e .

setup-julia:
	@echo "🔮 Setting up Julia environment..."
	cd $(MATH_JULIA) && julia --project=. -e 'using Pkg; Pkg.instantiate()'

setup-r:
	@echo "📊 Setting up R environment..."
	cd $(TIME_SERIES) && Rscript -e "renv::restore()"

setup-rust:
	@echo "🦀 Setting up Rust environment..."
	cd $(DATA_PIPE) && cargo build --release

setup-node:
	@echo "🌐 Setting up Node.js environment..."
	cd $(VIZ) && npm install

setup-cpp:
	@echo "⚡ Setting up C++ environment..."
	cd $(CPP_HFT) && mkdir -p build && cd build && cmake .. && make

# ============================================================
# TEST TARGETS
# ============================================================

test: test-python test-julia test-rust test-cpp
	@echo "✅ All tests passed!"

test-python:
	@echo "🧪 Testing Python projects..."
	cd $(PYTHON_CORE) && pytest tests/ -v
	cd $(ALGO_ENGINE) && pytest tests/ -v
	cd $(ML_FINANCE) && pytest tests/ -v
	cd $(OPTIONS) && pytest tests/ -v
	cd $(RISK) && pytest tests/ -v

test-julia:
	@echo "🧪 Testing Julia projects..."
	cd $(MATH_JULIA) && julia --project=. -e 'using Pkg; Pkg.test()'

test-rust:
	@echo "🧪 Testing Rust projects..."
	cd $(DATA_PIPE) && cargo test

test-cpp:
	@echo "🧪 Testing C++ projects..."
	cd $(CPP_HFT)/build && ctest --output-on-failure

# ============================================================
# RUN TARGETS
# ============================================================

run-dashboard:
	@echo "🚀 Starting visualization dashboard..."
	cd $(VIZ) && npm run dev

run-notebooks:
	@echo "📓 Starting Jupyter Lab..."
	cd $(NOTEBOOKS) && jupyter lab

run-backtest:
	@echo "📈 Running sample backtest..."
	cd $(ALGO_ENGINE) && $(PYTHON) examples/simple_backtest.py

# ============================================================
# DATA TARGETS
# ============================================================

download-data:
	@echo "📥 Downloading sample market data..."
	cd $(COMMON) && $(PYTHON) scripts/download_sample_data.py

# ============================================================
# CLEAN TARGETS
# ============================================================

clean: clean-python clean-rust clean-cpp clean-node
	@echo "🧹 All cleaned!"

clean-python:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

clean-rust:
	cd $(DATA_PIPE) && cargo clean

clean-cpp:
	rm -rf $(CPP_HFT)/build

clean-node:
	rm -rf $(VIZ)/node_modules

# ============================================================
# DOCUMENTATION
# ============================================================

docs:
	@echo "📚 Building documentation..."
	cd docs && mkdocs build

docs-serve:
	@echo "📚 Serving documentation..."
	cd docs && mkdocs serve

# ============================================================
# HELP
# ============================================================

help:
	@echo ""
	@echo "╔═══════════════════════════════════════════════════════════╗"
	@echo "║            QUANT EXPERT - Build System                    ║"
	@echo "╚═══════════════════════════════════════════════════════════╝"
	@echo ""
	@echo "SETUP:"
	@echo "  make setup          - Setup all environments"
	@echo "  make setup-python   - Setup Python packages"
	@echo "  make setup-julia    - Setup Julia packages"
	@echo "  make setup-r        - Setup R packages"
	@echo "  make setup-rust     - Build Rust projects"
	@echo "  make setup-node     - Install Node.js dependencies"
	@echo "  make setup-cpp      - Build C++ projects"
	@echo ""
	@echo "TEST:"
	@echo "  make test           - Run all tests"
	@echo "  make test-python    - Run Python tests"
	@echo "  make test-julia     - Run Julia tests"
	@echo "  make test-rust      - Run Rust tests"
	@echo "  make test-cpp       - Run C++ tests"
	@echo ""
	@echo "RUN:"
	@echo "  make run-dashboard  - Start visualization dashboard"
	@echo "  make run-notebooks  - Start Jupyter Lab"
	@echo "  make run-backtest   - Run sample backtest"
	@echo ""
	@echo "OTHER:"
	@echo "  make download-data  - Download sample market data"
	@echo "  make clean          - Clean all build artifacts"
	@echo "  make docs           - Build documentation"
	@echo "  make help           - Show this help"
	@echo ""
