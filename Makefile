.PHONY: install dev lint type-check test data train monitor report run-api run-ui docker-build docker-up docker-down

install:
	pip install -r requirements.txt

dev:
	pip install -r requirements-dev.txt

lint:
	ruff check src/ tests/
	ruff format --check src/ tests/

type-check:
	mypy src/ --ignore-missing-imports

test:
	pytest tests/ -v --tb=short

data:
	python -m src.data.generator

train:
	python -m src.data.model_trainer

monitor:
	python -m src.monitoring.runner

report:
	python -m src.reporting.report_generator

run-api:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

run-ui:
	streamlit run src/dashboard/app.py --server.port 8501

docker-build:
	docker compose build

docker-up:
	docker compose up -d

docker-down:
	docker compose down
