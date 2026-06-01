install:	pip install -r requirements.txt
dev:	uvicorn src.main:app --host 0.0.0.0 --port 8022 --reload
test:	pytest tests/ -v
train:	python -m src.training.trainer
export:	python -m src.export.onnx_export
docker-up:	docker-compose up -d
