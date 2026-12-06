.PHONY: install install-ml lint test run ui seed demo eval answer-eval calibrate dataset synthetic triage-eval release-gate docker

install:
	uv sync

install-ml:
	uv sync --extra ml --extra ui --extra eval --extra synthetic

lint:
	uv run ruff check .

test:
	uv run pytest

release-gate:
	uv run pytest -m release_gate

run:
	uv run uvicorn app.main:app --reload --app-dir src

ui:
	uv run streamlit run ui/streamlit_app.py

seed:
	uv run python -m scripts.seed_demo

# Seed synthetic corpus and index it into a local demo workspace.
demo:
	uv run python -m scripts.generate_synthetic_data
	uv run python -m scripts.seed_demo

synthetic:
	uv run python -m scripts.generate_synthetic_data

dataset:
	uv run python -m evals.dataset_build

eval:
	uv run python -m evals.run_eval --dataset evals/datasets/retrieval_synthetic.jsonl --backend fake

answer-eval:
	uv run python -m evals.answer_eval --dataset evals/datasets/answers_synthetic.jsonl --backend fake

calibrate:
	uv run python -m evals.calibrate --dataset evals/datasets/retrieval_synthetic.jsonl --backend fake

triage-eval:
	uv run python -m evals.triage_eval --output evals/results/triage_eval.json

docker:
	docker compose up --build
