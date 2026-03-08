# Makefile - Keeping things simple and organized.
# Just run 'make install' to get started.

.PHONY: install test run clean

install:
	python3 -m pip install --upgrade pip setuptools wheel
	python3 -m pip install setuptools==69.5.1
	python3 -m pip install -r requirements.txt

test:
	python3 -m pytest tests/

run:
	python3 main.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache
	rm -rf data/reports/*
