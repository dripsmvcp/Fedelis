# Makefile -- thin on purpose. It calls the CLI; it implements nothing.
#
# It is also what CI runs (.github/workflows/ci.yml), so `make determinism` on a
# stranger's laptop and `make determinism` on the runner are the same command
# producing the same bytes. If a target and a CI step ever disagree, the CI step
# is the one that is wrong.
#
# Maintainer-only (.github/CODEOWNERS): CI executes this file, so rewriting a
# target is rewriting the gate.

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

UV      ?= uv
PY      ?= $(UV) run python
# entry point: cli:main (pyproject [project.scripts]). Keep the comment off the
# assignment line -- make would carry the whitespace before it into the value.
FIDELIS ?= $(UV) run fidelis
GUARDS  := .github/scripts/guards.py

OUT     ?= out
CORPUS  ?= $(OUT)/corpus
BUNDLE  ?= $(OUT)/bundle

# An opaque hex string. In production it is an on-chain block hash fixed AFTER
# the miner commits their bundle -- DittoBench's mechanism (SN118), credit it,
# do not claim it. Locally it is just a seed.
SEED    ?= deadbeef

# Three, minimum. WEEK-1.md: one seed is an anecdote.
SEEDS   ?= deadbeef,cafebabe,f1de1157

.PHONY: help install test gen compile score experiment determinism lint clean

help:  ## this
	@grep -hE '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN{FS=":.*?## "}{printf "  %-12s %s\n", $$1, $$2}'

install:  ## sync the venv (project has zero deps; dev == pytest)
	$(UV) sync --extra dev

test:  ## pytest
	$(UV) run pytest

gen:  ## generate the corpus + answer key from SEED
	$(FIDELIS) gen --seed $(SEED) --out $(CORPUS)

compile:  ## THE PRODUCT: compile the corpus into a cited bundle -- needs the local compiler LLM
	$(FIDELIS) compile --corpus $(CORPUS) --out $(OUT)/compiled

score:  ## score a bundle -- needs the local frozen reader running (no hosted model, ever)
	$(FIDELIS) score --bundle $(BUNDLE) --corpus $(CORPUS) --seed $(SEED)

experiment:  ## THE WEEK-1 FALSIFICATION TEST: loss = accuracy(raw corpus) - accuracy(bundle)
	$(FIDELIS) experiment --seeds $(SEEDS) --out $(OUT)/experiment

headtohead:  ## THE KILL-CRITERION: whole-file vs plain grep on accuracy-per-token (add --bundle DIR for the compiler arm)
	$(FIDELIS) headtohead --seed $(SEED) --out $(OUT)/headtohead

determinism:  ## THE CONTRACT: build the corpus twice from one seed; the bytes must be identical
	@rm -rf $(OUT)/det-a $(OUT)/det-b $(OUT)/det-a.sha256 $(OUT)/det-b.sha256
	@$(PY) $(GUARDS) determinism
# Different PYTHONHASHSEED per build, deliberately. str hashing is randomised per
# process, so iterating a set of strings yields a different order every run, and
# rebuilding under the SAME hash seed would hide exactly that bug. Same seed in,
# same bytes out -- under a hostile hash order.
	PYTHONHASHSEED=0     $(FIDELIS) gen --seed $(SEED) --out $(OUT)/det-a
	PYTHONHASHSEED=31337 $(FIDELIS) gen --seed $(SEED) --out $(OUT)/det-b
	@(cd $(OUT)/det-a && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum) > $(OUT)/det-a.sha256
	@(cd $(OUT)/det-b && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum) > $(OUT)/det-b.sha256
	@if ! diff -u $(OUT)/det-a.sha256 $(OUT)/det-b.sha256; then \
		echo ""; \
		echo "DETERMINISM FAILURE: two builds of seed $(SEED) are not the same bytes."; \
		echo "score = f(bundle, corpus, seed, bench_version). SPEC.md §5. This IS the contract,"; \
		echo "and a benchmark that cannot reproduce itself cannot referee anyone else."; \
		echo "Suspects, in order: an unseeded RNG, a clock, iteration over a set of strings"; \
		echo "or a glob (the two builds ran under different PYTHONHASHSEED, so set order shows"; \
		echo "up here), a dict keyed by something built from a set."; \
		exit 1; \
	fi
	@cat $(OUT)/det-a.sha256
	@echo "CORPUS_SHA256=$$(sha256sum < $(OUT)/det-a.sha256 | cut -d' ' -f1)"
	@echo "determinism OK -- byte-identical across two builds of seed $(SEED)"

lint:  ## the house rules, as machine checks (CI runs the same file)
# The guards decide the exit code. They are the gate -- CI runs this same file,
# so a violation cannot be linted away locally and then merged.
	@$(PY) $(GUARDS) all
# ruff, if present, is ADVISORY: style is a suggestion, the house rules are not,
# and a repo whose gate is a style opinion has a gate nobody believes in.
	@if command -v ruff >/dev/null 2>&1; then \
		ruff check . || echo "note: ruff findings above are advisory -- they do not gate a merge"; \
	else \
		echo "note: ruff not installed -- house-rule guards ran, style lint skipped"; \
	fi

clean:  ## remove generated output. NOT bench/results/ -- that is append-only, including the losses.
	rm -rf $(OUT) .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
