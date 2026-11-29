# Value-Momentum Equity Portfolio: Streamlit app

Interactive version of the backtest in the Group Q investor prospectus (2270 Financial Modelling, Nova SBE).
The portfolio holds VLUE (iShares MSCI USA Value Factor ETF) and MTUM (iShares MSCI USA Momentum Factor ETF); the benchmark is SPY.

**Live app:** https://value-momentum-app-byegrd6bw8egnnxvafqbur.streamlit.app

## What the user can change

- the weight in VLUE (the rest goes to MTUM),
- the rebalancing frequency (monthly, quarterly, annual, never),
- the transaction cost per dollar traded,
- the start and end dates.

The app shows the growth of $1 and the drawdown against SPY, and the performance table. A button resets all assumptions to the prospectus defaults.

Data, backtest and formulas are the same as in the notebook `FM_GroupQ_ValueMomentum_Backtest.ipynb`. With the default settings (50/50, quarterly rebalancing, 10 bps, returns from June 2013 to October 2026, 161 months) the table reproduces Table 2 of the prospectus.

## Run locally

Requires Python 3.11 or later and an internet connection.

```bash
git clone https://github.com/LouisBlondeau00/Value-momentum-app.git
cd Value-momentum-app
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

## Files

| File | Content |
|---|---|
| `app.py` | The app: data download, backtest, performance measures and interface |
| `requirements.txt` | Python packages, pinned to the versions used for deployment |
| `.streamlit/config.toml` | Colour theme |

## Data

Monthly total returns from Yahoo Finance via `yfinance` (prices adjusted for splits and dividends). Risk-free rate: 13-week US Treasury-bill yield (`^IRX`), lagged one month. Downloads are cached for 24 hours. If Yahoo Finance limits requests, the app shows a message; reload after a minute.
