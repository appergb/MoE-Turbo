PYTHON ?= .venv/bin/python

.PHONY: test lint check

test:
	$(PYTHON) -B -m unittest discover -s tests -v

lint:
	$(PYTHON) tools/lint_repo.py

check: lint test
