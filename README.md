# PRISM: Prediction Market Signal Discovery Framework

A production-grade framework for discovering and validating trading signals from prediction markets (Kalshi, Polymarket) using Bayesian inference, regime detection, and rigorous walk-forward backtesting.

## Core Architecture

The framework ingests historical sports game states and prediction market prices, computes pricing edges via multiple probabilistic models (Bradley-Terry, Bayesian Online EKF, XGBoost), and validates signals through walk-forward backtesting with proper train/validation/test splits.

## Tier 1 Features

- **Bayesian Online EKF:** Real-time win probability filtering using Extended Kalman Filter with particle filter validation
- **Regime-Aware Bradley-Terry:** Home advantage and recency-weighted team strength estimation
- **XGBoost Inplay Model:** Gradient boosted decision trees predicting moneyline outcomes from game state features, trained strictly on in-sample data to prevent lookahead bias
- **Rigorous Backtesting:** Walk-forward validation, Brier score decomposition, deflated Sharpe ratio accounting for multiple comparisons, block-bootstrap confidence intervals
- **Kalshi Integration:** Live market data ingestion with realistic fee modeling (Kalshi's ceil-based fee schedule)

## Setup & Installation

### Prerequisites
- Python 3.10+
- Kalshi API credentials (optional, for live data)

### Installation

```bash
git clone https://github.com/AnshDani2004/PRISM.git
cd PRISM
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:
KALSHI_API_KEY_ID=your_api_key_id
KALSHI_PRIVATE_KEY_PATH=path/to/your/private/key.pem
PRISM_DB_PATH=data/prism.duckdb
LOG_LEVEL=INFO

**IMPORTANT:** Never commit `.env` to git. The `.gitignore` file prevents this, but always verify before pushing.

## Running the Pipeline

The full pipeline executes in phases:

```bash
# Phase 1 & 2: Ingest historical game states
python scripts/ingest_sports.py

# Phase 3: Ingest market contracts (Kalshi or Polymarket)
python scripts/ingest_markets.py

# Phase 4 & 5: Compute edges and backtest
python scripts/compute_edges.py
python scripts/phase5_checkpoint.py
```

## Testing

Run the full test suite (122 tests, 85% code coverage):

```bash
pytest tests/ -v
```

Run specific test modules:

```bash
pytest tests/test_backtest/ -v
pytest tests/test_models/ -v
```

## Data Infrastructure & Limitations

**Why Backtesting Historical Sports Markets is Difficult (And What This Means)**

PRISM's framework is production-ready for live signal generation. However, backtesting historical strategies on free public prediction market APIs is not feasible due to data architecture constraints:

- **Polymarket:** The CLOB API prunes historical tick data for settled contracts older than ~30 days. No historical time-series are retained.
- **Kalshi:** Did not offer sports markets until recently (2024+). For settled contracts, no historical price data is archived.

These are not limitations of PRISM's code—they reflect how free public APIs operate. To backtest historical edge signals, you would need:

1. A proprietary WebSocket data feed (subscribe to live updates over a season, store locally)
2. A third-party data vendor archiving CLOB orderbook snapshots
3. Forward-testing on fresh, unseen markets as they occur

**Result:** PRISM is architected for live deployment and real-time signal generation, not historical backtesting on free APIs.

## Project Structure

```
PRISM/
├── src/
│   ├── backtest/          # Backtesting engine, metrics, Kelly sizing
│   ├── data/              # Data ingestion, database, market interfaces
│   ├── market/            # Edge computation, adverse selection
│   ├── models/            # Probability models (Bradley-Terry, XGBoost, Bayesian)
│   └── utils/             # Logging, validation, pandas utilities
├── tests/                 # 122 unit tests, 85% coverage
├── scripts/               # Pipeline execution scripts
├── config/                # Settings, experiment logging
├── requirements.txt       # Dependencies
└── README.md              # This file
```

## Key Concepts

- **Walk-Forward Validation:** Train on 2018-2022, validate on 2023. HMM and XGBoost models trained strictly on in-sample data to eliminate lookahead bias.
- **Deflated Sharpe:** Accounts for 70+ hyperparameter trials via random matrix theory.
- **Block Bootstrap:** Confidence intervals clustered by game to respect temporal dependencies.
- **Edge Classification:** Pre-game (stale pregame models), staleness (market hasn't updated), drift (regime change).

## References

- Dixon Coles (2012) — Poisson Regression for Sports Data
- Bradley-Terry (1952) — Paired Comparison Models
- Kalman Filter & Bayesian Inference — Standard Texts
- Arnott (2007) — Deflated Sharpe Ratio

---

**Status:** Framework complete and tested. Ready for live deployment with API credentials.
