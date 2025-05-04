# Volatility Strategy Backtesting Environment

A Python framework for backtesting absolute return strategies using daily delta-hedged dollar P&L from 3-month 50-delta calls.

## Features

- Signal generation and testing
- Portfolio construction and optimization
- Walk-forward backtesting
- Performance analytics and visualization
- Robust data cleaning and validation

## Project Structure

```
vol_backtest/
├── data/               # Data storage and processing
│   ├── raw/           # Raw input data files
│   ├── cleaned/       # Processed and validated data
│   └── meta/          # Metadata and lookups
├── signals/           # Signal generation modules
├── strategies/        # Strategy implementation
├── outputs/           # Results and visualizations
├── analysis/          # Analytics and diagnostics
├── notebooks/         # Jupyter notebooks
└── tests/            # Unit tests
```

## Installation

1. Clone the repository
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Place raw data files in `data/raw/`
2. Run data cleaning:
   ```python
   from data.data_cleaner import clean_data
   clean_data()
   ```
3. Generate signals and run backtests:
   ```python
   from strategies.strategy_runner import run_strategy
   run_strategy(signal_name='mom_5', **params)
   ```

## Data Format

Required columns in raw data:
- date: YYYY-MM-DD
- ticker: str
- dh_pnl: float (daily delta-hedged P&L)

## Contributing

1. Fork the repository
2. Create a feature branch
3. Submit a pull request

## License

MIT License 