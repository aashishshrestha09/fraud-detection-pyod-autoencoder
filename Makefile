# Usage:
#   make venv        # create virtual environment
#   make install     # install dependencies into venv
#   make run         # run the app (python -m src.main)
#   make clean       # remove venv and __pycache__

PYTHON ?= python3
VENV_DIR := venv
PIP := $(VENV_DIR)/bin/pip
PY := $(VENV_DIR)/bin/python

.PHONY: venv install run clean deps help dev-install format lint format-check

# Create virtual environment
venv:
	$(PYTHON) -m venv $(VENV_DIR)
	@echo "[venv] Created virtual environment at $(VENV_DIR)"

# Install runtime dependencies
deps: venv
	@echo "[deps] Installing project dependencies"
	$(PIP) install -r requirements.txt

# Install runtime deps (depends on venv)
install: deps
	@echo "[install] Dependencies installed"

# Run the application
run:
	$(PY) -m src.main

# Clean venv and caches
clean:
	rm -rf $(VENV_DIR)
	find . -type d -name "__pycache__" -exec rm -rf {} +
	@echo "[clean] Removed venv and __pycache__"

# Development dependencies
dev-install: venv
	@echo "[dev] Installing development dependencies"
	$(PIP) install -r dev-requirements.txt

# Formatting and linting
format:
	@echo "[format] Running black on src/"
	$(PY) -m black src

format-check:
	@echo "[format-check] Checking code style with black"
	$(PY) -m black --check src

lint:
	@echo "[lint] Running pyflakes on src/"
	$(PY) -m pyflakes src || true

# Help
help:
	@echo "Available targets:"
	@echo "  make venv              - Create virtual environment at $(VENV_DIR)"
	@echo "  make deps              - Install dependencies into venv"
	@echo "  make install           - Create venv then install deps"
	@echo "  make run               - Run the app via 'python -m src.main'"
	@echo "  make clean             - Remove venv and __pycache__"
	@echo "  make dev-install       - Install dev dependencies (black, pyflakes)"
	@echo "  make format|format-check - Format or check style with black"
	@echo "  make lint              - Lint code with pyflakes"

