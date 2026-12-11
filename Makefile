PY=.venv/bin/python

all: run test
run:
	$(PY) run_pipeline.py
reuse:
	$(PY) run_pipeline.py --reuse
fetch:
	$(PY) run_pipeline.py --fetch
test:
	.venv/bin/pytest -q
