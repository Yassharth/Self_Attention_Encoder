# Common commands. Run `make help` for the list.
PY := python3

.PHONY: help verify test baseline train ablations bench hist synthetic gradnorms clean

help:
	@echo "verify     the Phase 4 gate: equivalence + tests + synthetic oracle"
	@echo "test       pytest only"
	@echo "hist       IMDb length histogram and truncation cost"
	@echo "baseline   TF-IDF + logistic regression (calibration)"
	@echo "train      train on IMDb with configs/base.yaml"
	@echo "synthetic  synthetic tasks + their attention heatmaps"
	@echo "ablations  Task 4 grid, 5 seeds per arm"
	@echo "bench      Task 5 benchmark (needs a GPU for VRAM numbers)"
	@echo "gradnorms  Pre-LN vs Post-LN gradient norms at init"

verify:
	$(PY) scripts/verify.py

test:
	$(PY) -m pytest -q

hist:
	$(PY) scripts/plot_length_histogram.py

baseline:
	$(PY) scripts/baseline.py

train:
	$(PY) scripts/train_imdb.py --config configs/base.yaml --save-figures

synthetic:
	$(PY) scripts/synthetic_heatmaps.py

ablations:
	$(PY) scripts/run_ablations.py --arms padding heads pe --seeds 5

bench:
	$(PY) scripts/benchmark.py --seq-lens 128 256 512 1024

gradnorms:
	$(PY) scripts/gradient_norms.py --layers 12

clean:
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache
