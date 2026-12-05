param(
    [Parameter(Position = 0)]
    [ValidateSet("data", "features", "train", "backtest", "report", "all", "app", "test", "lint")]
    [string]$Command = "all"
)

$env:PYTHONPATH = "src"

switch ($Command) {
    "data"     { python scripts/download_data.py --config configs/base.yaml }
    "features" { python scripts/build_features.py --config configs/base.yaml }
    "train"    { python scripts/train_model.py --config configs/base.yaml }
    "backtest" { python scripts/run_backtest.py --config configs/base.yaml }
    "report"   { python -m chainsignal.reporting --config configs/base.yaml }
    "all"      {
        python scripts/download_data.py --config configs/base.yaml
        python scripts/build_features.py --config configs/base.yaml
        python scripts/train_model.py --config configs/base.yaml
        python scripts/run_backtest.py --config configs/base.yaml
        python -m chainsignal.reporting --config configs/base.yaml
    }
    "app"      { python -m streamlit run src/chainsignal/app.py }
    "test"     { python -m pytest -q }
    "lint"     { python -m ruff check src tests }
}
