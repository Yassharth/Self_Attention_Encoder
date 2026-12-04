# Common commands. Run `make help` for the list.
PY := python3

.PHONY: help verify verify-torch test baseline train ablations bench probe invariance summary hist synthetic gradnorms queue clean

help:
	@echo "verify     the Phase 4 gate: equivalence + tests + synthetic oracle"
	@echo "test       pytest only"
	@echo "hist       IMDb length histogram and truncation cost"
	@echo "baseline   TF-IDF + logistic regression (calibration)"
	@echo "train      train on IMDb with configs/base.yaml"
	@echo "synthetic  synthetic tasks + their attention heatmaps"
	@echo "ablations  Task 4 grid + Task 5 accuracy arm, 5 seeds per arm"
	@echo "bench      Task 5 benchmark (needs a GPU for VRAM numbers)"
	@echo "probe      which attention kernel each benchmark arm launches (GPU)"
	@echo "invariance padding invariance of trained models, arms A-D"
	@echo "summary    regenerate results/summary.md and the figures from results/"
	@echo "gradnorms  Pre-LN vs Post-LN gradient norms at init"
	@echo "verify-torch  check the Task 3 claims against your installed PyTorch"
	@echo "queue      wait for the GPU, then run Tasks 4 and 5 unattended"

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
	$(PY) scripts/run_ablations.py --arms padding heads pe impl --seeds 5 --epochs 3 --resume

bench:
	$(PY) scripts/benchmark.py --seq-lens 128 256 512 1024 --iters 100

probe:
	$(PY) scripts/probe_kernels.py

invariance:
	$(PY) scripts/padding_invariance.py --epochs 3 --seed 0

summary:
	$(PY) scripts/summarize_results.py

gradnorms:
	$(PY) scripts/gradient_norms.py --layers 12

verify-torch:
	$(PY) scripts/verify_pytorch_claims.py

# Override CSV= to point at a local IMDb file, PID= to wait on a process.
queue:
	$(PY) scripts/gpu_queue.py $(if $(CSV),--csv $(CSV),) $(if $(PID),--wait-pid $(PID),)

clean:
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache
