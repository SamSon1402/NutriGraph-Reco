.PHONY: install data train app test clean

install:
	pip install -r requirements.txt

data:
	python scripts/generate_data.py

train:
	python scripts/train.py

app:
	streamlit run app/streamlit_app.py

test:
	pytest tests/ -q

clean:
	rm -rf data/raw/*.csv data/raw/_meta.json
	rm -rf artifacts/checkpoints/*.pt artifacts/mlruns
	find . -type d -name "__pycache__" -exec rm -rf {} +
