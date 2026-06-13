.PHONY: install dev run test pipeline-test clean help

help:              ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:           ## Install runtime dependencies
	pip install -r requirements.txt

dev:               ## Install dev/test dependencies
	pip install -r requirements-dev.txt

run:               ## Launch the dashboard at http://127.0.0.1:8050
	python app.py

test:              ## Run the unit test suite
	pytest

pipeline-test:     ## Run the open-data bridge self-test (no downloads)
	python pipeline/test_dafs_bridge.py

clean:             ## Remove caches and build artifacts
	find . -type d -name __pycache__ -prune -exec rm -rf {} + ; rm -rf .pytest_cache db cache-directory
