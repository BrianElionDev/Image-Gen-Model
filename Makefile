# Makefile for image-gen-model

.PHONY: help install install-dev test lint format clean build

help:  ## Show this help message
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Install the package in development mode
	pip install -e .

install-dev:  ## Install with development dependencies
	pip install -e ".[dev]"

test:  ## Run tests
	pytest tests/ -v

lint:  ## Run linting
	flake8 src/ tests/
	mypy src/

format:  ## Format code
	black src/ tests/ scripts/

clean:  ## Clean build artifacts
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

build:  ## Build the package
	python -m build

run-example:  ## Run example generation script
	python scripts/example_generation.py

run-training:  ## Run example training script
	python scripts/example_training.py

cli-generate:  ## Run CLI generation (interactive)
	python -m image_gen_model.cli generate --interactive

cli-train:  ## Run CLI training
	python -m image_gen_model.cli train --config configs/default.yaml
