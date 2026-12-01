PYTHON ?= python3
ENV := CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1

.PHONY: check-fast check-pr check-ci check-site sync-docs doctor

check-fast:
	$(ENV) $(PYTHON) -m lmhub check-public
	$(ENV) $(PYTHON) -m lmhub plugins --audit
	$(ENV) $(PYTHON) -m lmhub doctor --preset dense_gqa
	$(ENV) $(PYTHON) -m pytest -q tests/test_runtime.py tests/test_train_runtime.py tests/test_phase1b_checks.py tests/test_cli_and_mup.py

check-pr:
	$(ENV) $(PYTHON) -m lmhub check-public
	$(ENV) $(PYTHON) -m lmhub plugins --audit
	$(ENV) $(PYTHON) -m lmhub export-run --check
	$(PYTHON) docs/scripts/generate.py --check
	$(ENV) $(PYTHON) -m pytest -q -m "not slow"

check-ci:
	$(ENV) $(PYTHON) -m lmhub check-public
	$(ENV) $(PYTHON) -m lmhub plugins --audit
	$(ENV) $(PYTHON) -m lmhub export-run --check
	$(PYTHON) docs/scripts/generate.py --check
	$(ENV) $(PYTHON) -m pytest -q

check-site:
	npm test --prefix website
	npm run typecheck --prefix website
	npm run build --prefix website
	DOCS_BASE=/lm-hub/docs/ OBSERVATORY_URL=/lm-hub/ npm run build --prefix docs

sync-docs:
	$(PYTHON) docs/scripts/generate.py

doctor:
	$(ENV) $(PYTHON) -m lmhub doctor --all
