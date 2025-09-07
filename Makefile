PY      ?= python
UVICORN ?= uvicorn
APP     ?= app.api.app:app
PORT    ?= 8000

.PHONY: help install train serve health predict lint test clean

help:
	@echo "make install    - install/upgrade Python deps"
	@echo "make train      - train baseline model (saves to models/)"
	@echo "make serve      - run FastAPI server on :$(PORT)"
	@echo "make health     - GET /health"
	@echo "make predict    - POST /predict (set SUBJECT and SNIPPET)"
	@echo "make lint       - lint with ruff (optional)"
	@echo "make test       - run pytest (if tests/ exists)"
	@echo "make clean      - remove build artifacts"

install:
	$(PY) -m pip install --upgrade pip setuptools wheel
	$(PY) -m pip install -r requirements.txt

train:
	$(PY) -m app.ml.train_baseline

serve:
	$(UVICORN) $(APP) --reload --port $(PORT)

health:
	curl -s localhost:$(PORT)/health | $(PY) -m json.tool

# Usage: make predict SUBJECT="URGENT: Need help" SNIPPET="Please reply today"
predict:
	curl -s -X POST localhost:$(PORT)/predict \
	 -H "Content-Type: application/json" \
	 -d '{"subject":"$(SUBJECT)","snippet":"$(SNIPPET)"}' | $(PY) -m json.tool

lint:
	ruff check .

test:
	pytest -q || true

clean:
	rm -rf __pycache__ .pytest_cache .ruff_cache
