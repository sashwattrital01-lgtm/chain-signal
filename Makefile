PYTHON ?= python
export PYTHONPATH := src

.PHONY: setup data features train backtest report all app test lint clean

setup:
	$(PYTHON) -m pip install -e ".[dev,report]"

data:
	$(PYTHON) scripts/download_data.py --config configs/base.yaml

features:
	$(PYTHON) scripts/build_features.py --config configs/base.yaml

train:
	$(PYTHON) scripts/train_model.py --config configs/base.yaml

backtest:
	$(PYTHON) scripts/run_backtest.py --config configs/base.yaml

report:
	$(PYTHON) -m chainsignal.reporting --config configs/base.yaml

all: data features train backtest report

app:
	$(PYTHON) -m streamlit run src/chainsignal/app.py

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests

clean:
	rm -rf reports/*.csv reports/*.json reports/*.md reports/*.pdf reports/*.parquet \
		reports/*.joblib reports/figures/*.png reports/figures/pdf
