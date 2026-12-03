"""Value-Momentum Equity Portfolio - interactive backtest.

Same data, backtest and performance formulas as the group notebook
(FM_GroupQ_ValueMomentum_Backtest.ipynb). With the default settings the
table reproduces Table 2 of the prospectus.
"""
import datetime as dt

import altair as alt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import streamlit as st
import yfinance as yf

ASSETS, BENCHMARK, RF_TICKER = ["VLUE", "MTUM"], "SPY", "^IRX"
FIRST_START = dt.date(2013, 5, 1)   # both ETFs launched 16 April 2013
DEFAULT_END = dt.date(2026, 10, 31)
REBAL_MONTHS = {"Monthly": set(range(1, 13)), "Quarterly": {3, 6, 9, 12},
                "Annual": {12}, "Never (buy and hold)": set()}
DEFAULTS = {"w_vlue": 50, "freq": "Quarterly", "tc_bps": 10,
            "start": FIRST_START, "end": DEFAULT_END}
REPO_URL = "https://github.com/LouisBlondeau00/Value-momentum-app"

# Series colours (validated categorical palette; SPY is the neutral benchmark)
RED = "#e60000"
COLORS = {"Strategy (net)": "#e60000", "SPY": "#8c8c8c", "VLUE": "#24639b", "MTUM": "#9c7a1f"}
WIDTHS = {"Strategy (net)": 2.75, "SPY": 2.0, "VLUE": 1.5, "MTUM": 1.5}

st.set_page_config(page_title="Value-Momentum Equity Portfolio", page_icon="📈", layout="wide")

st.markdown("""
<style>
/* ---- corporate look: white background, black type, red accents ---- */
.block-container {padding-top: 1.4rem; max-width: 1300px;}
[data-testid="stMetricValue"] p, .stDataFrame {font-variant-numeric: tabular-nums;}
.topbar {display: flex; justify-content: space-between; align-items: center; background: #000; color: #fff;
         font-size: 0.8rem; letter-spacing: 0.03em; padding: 0.45rem 0.9rem; margin-bottom: 1.2rem;
         border-left: 6px solid #e60000;}
.topbar span:first-child {font-weight: 700;}
h1 {color: #000 !important; font-weight: 300; letter-spacing: -0.01em; font-size: 2.3rem !important; margin-bottom: 0;}
h4 {color: #000 !important; font-weight: 600; font-size: 1.05rem !important;
    border-bottom: 1px solid #ccc9bc; padding-bottom: 0.4rem;}
.subtitle {color: #5a5a5a; font-size: 0.95rem; margin: 0.3rem 0 0.9rem 0;}
.pill {display: inline-block; padding: 0.15rem 0.6rem; font-size: 0.8rem; font-weight: 600; margin-bottom: 0.6rem;}
.pill-default {background: #e60000; color: #fff;}
.pill-custom {border: 1px solid #8c8c8c; color: #5a5a5a;}
.legend {display: flex; gap: 1.4rem; flex-wrap: wrap; font-size: 0.85rem; margin: 0.4rem 0 0.4rem 0; color: #333;}
.legend span {display: inline-flex; align-items: center; gap: 0.45rem;}
.legend i {display: inline-block; width: 18px;}
div[data-testid="stMetric"] {background: #f5f4f0; border: none !important; border-radius: 0 !important;
                             border-left: 4px solid #e60000 !important;}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {color: #5a5a5a !important; font-size: 0.85rem;}
[data-testid="stMetricValue"] p {font-size: 1.9rem; color: #000; font-weight: 300;}
section[data-testid="stSidebar"] {border-right: 1px solid #ccc9bc;}
section[data-testid="stSidebar"] h2 {color: #000; font-size: 1.15rem; font-weight: 600;}
.side-label {color: #e60000; font-size: 0.8rem; font-weight: 600; border-bottom: 1px solid #ccc9bc;
             padding-bottom: 0.2rem; margin: 0.6rem 0 0.4rem 0;}
div[data-testid="stExpander"] details {border-radius: 0; border-color: #ccc9bc;}
.stButton button {border-radius: 0; border: 1px solid #000; color: #000; background: #fff; font-size: 0.85rem;}
.stButton button:hover {background: #e60000; border-color: #e60000; color: #fff;}
.footer {color: #8c8c8c; font-size: 0.78rem; margin-top: 1.5rem; border-top: 1px solid #ccc9bc; padding-top: 0.7rem;}
.footer a {color: #e60000;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ calculations (as in the notebook)
@st.cache_data(show_spinner="Downloading prices from Yahoo Finance...", ttl=24 * 3600)
def load_data(start: dt.date, end: dt.date):
    """Monthly total returns and lagged monthly risk-free rate (as in the notebook)."""
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(ASSETS + [BENCHMARK], start=str(start), end=end_excl,
                      auto_adjust=True, progress=False)["Close"][ASSETS + [BENCHMARK]]
    rets = raw.resample("ME").last().dropna().pct_change().dropna()
    irx = yf.download(RF_TICKER, start=str(start), end=end_excl,
                      auto_adjust=True, progress=False)["Close"]
    irx = irx.squeeze().resample("ME").last().ffill()
    rf = (irx / 100 / 12).shift(1).reindex(rets.index).ffill()
    if rets.empty or rf.isna().all():
        raise ValueError("Yahoo Finance returned no data")
    return rets, rf


def backtest(returns, target, freq, tc_bps):
    """Weights drift between rebalancing dates; costs = tc x turnover."""
    tc, months = tc_bps / 10_000, REBAL_MONTHS[freq]
    w = target.astype(float).copy()
    rows = []
    for date, r in returns.iterrows():
        r = r.values
        gross = float(w @ r)
        w_drift = w * (1 + r) / (1 + gross)
        if date.month in months:
            turnover = float(np.abs(target - w_drift).sum())
            w = target.astype(float).copy()
        else:
            turnover, w = 0.0, w_drift
        rows.append((date, (1 + gross) * (1 - tc * turnover) - 1, turnover))
    return pd.DataFrame(rows, columns=["date", "net", "turnover"]).set_index("date")


def perf_stats(r, rf, bench):
    ex, ex_b = r - rf, bench - rf
    model = sm.OLS(ex, sm.add_constant(ex_b)).fit()
    active = r - bench
    te = active.std() * np.sqrt(12)
    same = te < 1e-10
    wealth = (1 + r).cumprod()
    return {
        "Annualized average return": r.mean() * 12,
        "Compound annual growth rate": wealth.iloc[-1] ** (12 / len(r)) - 1,
        "Annualized volatility": r.std() * np.sqrt(12),
        "Sharpe ratio": ex.mean() / ex.std() * np.sqrt(12),
        "Beta vs SPY": model.params.iloc[1],
        "Alpha vs SPY (annualized)": np.nan if same else model.params.iloc[0] * 12,
        "Alpha t-statistic": np.nan if same else model.tvalues.iloc[0],
        "Tracking error vs SPY": np.nan if same else te,
        "Information ratio vs SPY": np.nan if same else active.mean() * 12 / te,
        "Maximum drawdown": (wealth / wealth.cummax() - 1).min(),
        "Final value of $1": wealth.iloc[-1],
    }


PCT = {"Annualized average return", "Compound annual growth rate", "Annualized volatility",
       "Alpha vs SPY (annualized)", "Tracking error vs SPY", "Maximum drawdown"}


def fmt(metric, x):
    if pd.isna(x):
        return "-"
    if metric in PCT:
        return f"{x:.2%}"
    if metric in {"Alpha t-statistic", "Final value of $1"}:
        return f"{x:.2f}"
    return f"{x:.3f}"


# ------------------------------------------------------------------ chart helpers (display only)
def line_chart(wide: pd.DataFrame, series: list, y_title: str, y_format: str, height: int = 430):
    """Multi-line Altair chart with a hover crosshair and one tooltip for all series."""
    long = wide[series].reset_index(names="Date").melt("Date", var_name="Series", value_name="Value")
    color = alt.Color("Series:N", scale=alt.Scale(domain=series, range=[COLORS[s] for s in series]),
                      legend=None)
    width = alt.StrokeWidth("Series:N", scale=alt.Scale(domain=series, range=[WIDTHS[s] for s in series]),
                            legend=None)
    base = alt.Chart(long).encode(x=alt.X("Date:T", title=None, axis=alt.Axis(format="%Y", tickCount="year",
                                                                               grid=False)))
    enc = dict(y=alt.Y("Value:Q", title=y_title, axis=alt.Axis(format=y_format, gridColor="#e4e2da",
                                                                gridDash=[2, 3])),
               color=color, strokeWidth=width)
    lines = base.mark_line(strokeCap="round").encode(**enc)
    # strategy drawn last so it sits on top of the other lines
    others = lines.transform_filter(alt.datum.Series != "Strategy (net)")
    strategy = lines.transform_filter(alt.datum.Series == "Strategy (net)")

    hover = alt.selection_point(fields=["Date"], nearest=True, on="pointerover", empty=False, clear="pointerout")
    tip = [alt.Tooltip("Date:T", title="Month", format="%b %Y")] + [
        alt.Tooltip(f"{s}:Q", title=s, format=y_format) for s in series]
    rule = alt.Chart(wide[series].reset_index(names="Date")).mark_rule(color="#000", strokeWidth=1).encode(
        x="Date:T", opacity=alt.condition(hover, alt.value(0.8), alt.value(0)), tooltip=tip
    ).add_params(hover)
    points = lines.mark_point(filled=True, size=55, stroke="#fff", strokeWidth=1.5).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)))
    font = "Source Sans Pro, Source Sans 3, Helvetica Neue, Arial, sans-serif"
    return ((others + strategy + points + rule).properties(height=height, background="#fff")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor="#5a5a5a", titleColor="#5a5a5a", domainColor="#8c8c8c", tickColor="#8c8c8c",
                            labelFont=font, titleFont=font, labelFontSize=12, titleFontWeight="normal"))


def legend_html(series: list) -> str:
    items = "".join(f'<span><i style="background:{COLORS[s]};height:{max(3, WIDTHS[s] + 0.5)}px"></i>{s}</span>'
                    for s in series)
    return f'<div class="legend">{items}</div>'


def calendar_chart(returns: pd.DataFrame, series: list, height: int = 380):
    """Grouped bars of calendar-year returns; partial first/last years are marked with *."""
    yearly = (1 + returns[series]).groupby(returns.index.year).prod() - 1
    months = returns.groupby(returns.index.year).size()
    yearly.index = [f"{y}*" if months[y] < 12 else str(y) for y in yearly.index]
    long = yearly.reset_index(names="Year").melt("Year", var_name="Series", value_name="Return")
    bars = alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Year:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Series:N", sort=series),
        y=alt.Y("Return:Q", title="Return in the year", axis=alt.Axis(format=".0%", gridColor="#e4e2da",
                                                                        gridDash=[2, 3])),
        color=alt.Color("Series:N", scale=alt.Scale(domain=series, range=[COLORS[s] for s in series]),
                        legend=None),
        tooltip=[alt.Tooltip("Year:N"), alt.Tooltip("Series:N"), alt.Tooltip("Return:Q", format=".2%")])
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#8c8c8c").encode(y="y:Q")
    font = "Source Sans Pro, Source Sans 3, Helvetica Neue, Arial, sans-serif"
    return ((bars + zero).properties(height=height, background="#fff")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor="#5a5a5a", titleColor="#5a5a5a", domainColor="#8c8c8c",
                            tickColor="#8c8c8c", labelFont=font, titleFont=font, labelFontSize=12,
                            titleFontWeight="normal"))


# ------------------------------------------------------------------ sidebar
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def reset_defaults():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


with st.sidebar:
    st.header("Assumptions")
    st.caption("Change an assumption to see how the result moves.")
    st.markdown('<div class="side-label">Portfolio</div>', unsafe_allow_html=True)
    w_vlue = st.slider("Weight in VLUE (%)", 0, 100, step=5, key="w_vlue",
                       help="The rest is invested in MTUM.") / 100
    st.caption(f"VLUE {w_vlue:.0%} · MTUM {1 - w_vlue:.0%}")
    freq = st.selectbox("Rebalancing", list(REBAL_MONTHS), key="freq")
    tc_bps = st.slider("Transaction cost (bps per dollar traded)", 0, 100, step=5, key="tc_bps")
    st.markdown('<div class="side-label">Sample period</div>', unsafe_allow_html=True)
    start = st.date_input("Start date", min_value=FIRST_START, max_value=DEFAULT_END, key="start")
    end = st.date_input("End date", min_value=FIRST_START, key="end")
    st.button("Reset to prospectus defaults", on_click=reset_defaults, width="stretch")
    st.caption("Prospectus defaults: 50% VLUE, quarterly, 10 bps, returns June 2013 to October 2026.")

is_default = all(st.session_state[k] == v for k, v in DEFAULTS.items())

# ------------------------------------------------------------------ header
st.markdown('<div class="topbar"><span>VLUE US · MTUM US · SPY US &lt;EQUITY&gt; BACKTEST</span>'
            '<span>MONTHLY · USD · TOTAL RETURN</span></div>', unsafe_allow_html=True)
st.title("Value-Momentum Equity Portfolio")
st.markdown('<p class="subtitle">VLUE (iShares MSCI USA Value Factor ETF) and MTUM (iShares MSCI USA Momentum '
            'Factor ETF) against the S&amp;P 500 (SPY). Monthly total returns from Yahoo Finance.</p>',
            unsafe_allow_html=True)
if is_default:
    st.markdown('<span class="pill pill-default">✓ Prospectus defaults · reproduces Table 2</span>',
                unsafe_allow_html=True)
else:
    st.markdown('<span class="pill pill-custom">Custom assumptions · differs from the prospectus</span>',
                unsafe_allow_html=True)

if (pd.Timestamp(end) - pd.Timestamp(start)).days < 400:
    st.error("Choose a period of at least 13 months.")
    st.stop()

try:
    rets, rf = load_data(start, end)
except Exception:
    st.error("Yahoo Finance did not return data. This happens when it limits requests; "
             "please wait a minute and reload the page.")
    if st.button("Retry"):
        load_data.clear()
        st.rerun()
    st.stop()

target = np.array([w_vlue, 1 - w_vlue])
bt = backtest(rets[ASSETS], target, freq, tc_bps)

series = {"Strategy (net)": bt["net"], "VLUE": rets["VLUE"], "MTUM": rets["MTUM"], "SPY": rets[BENCHMARK]}
cum = (1 + pd.DataFrame(series)).cumprod()
cum = pd.concat([pd.DataFrame(1.0, index=[rets.index[0] - pd.offsets.MonthEnd(1)], columns=cum.columns), cum])
drawdown = cum / cum.cummax() - 1

stats = {k: perf_stats(v, rf, rets[BENCHMARK]) for k, v in series.items()}
s, b = stats["Strategy (net)"], stats["SPY"]

# ------------------------------------------------------------------ headline figures
st.markdown(f"#### Strategy vs SPY, {rets.index[0]:%b %Y} – {rets.index[-1]:%b %Y}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Final value of $1", f"${s['Final value of $1']:.2f}",
          f"{s['Final value of $1'] - b['Final value of $1']:+.2f} vs SPY", border=True)
c2.metric("CAGR", f"{s['Compound annual growth rate']:.2%}",
          f"{(s['Compound annual growth rate'] - b['Compound annual growth rate']) * 100:+.2f} pp vs SPY",
          border=True)
c3.metric("Sharpe ratio", f"{s['Sharpe ratio']:.3f}", f"{s['Sharpe ratio'] - b['Sharpe ratio']:+.3f} vs SPY",
          border=True)
c4.metric("Maximum drawdown", f"{s['Maximum drawdown']:.2%}",
          f"{(s['Maximum drawdown'] - b['Maximum drawdown']) * 100:+.2f} pp vs SPY", border=True)

# ------------------------------------------------------------------ charts
st.write("")
show_funds = st.toggle("Show the single funds (VLUE, MTUM)", value=True)
shown = ["Strategy (net)", "SPY"] + (["VLUE", "MTUM"] if show_funds else [])

tab_growth, tab_dd, tab_years = st.tabs(["Growth of $1", "Drawdown", "Calendar years"])
with tab_growth:
    st.markdown(legend_html(shown), unsafe_allow_html=True)
    st.altair_chart(line_chart(cum, shown, "Value of $1", "$.2f"), width="stretch")
    st.caption("All series start at 1. Strategy net of transaction costs; fund fees are in the prices.")
with tab_dd:
    st.markdown(legend_html(shown), unsafe_allow_html=True)
    st.altair_chart(line_chart(drawdown, shown, "Fall from previous peak", ".0%"), width="stretch")
    st.caption("Drawdown from the previous peak, month-end values.")
with tab_years:
    st.markdown(legend_html(["Strategy (net)", "SPY"]), unsafe_allow_html=True)
    st.altair_chart(calendar_chart(pd.DataFrame(series), ["Strategy (net)", "SPY"]), width="stretch")
    st.caption("Total return in each calendar year. * Partial year (the sample starts or ends during that year).")

# ------------------------------------------------------------------ table
st.markdown("#### Performance measures")
table = pd.DataFrame({k: {m: fmt(m, v) for m, v in d.items()} for k, d in stats.items()})
styled = (table.style
          .set_properties(subset=["Strategy (net)"], **{"font-weight": "700", "color": "#e60000",
                                                        "background-color": "rgba(230,0,0,0.05)"})
          .set_properties(**{"text-align": "right"}))
st.dataframe(styled, width="stretch", height=(len(table) + 1) * 35 + 3)

turn = bt["turnover"].sum() / (len(bt) / 12)
with st.expander("Calculation assumptions"):
    st.markdown(
        f"Monthly returns from {rets.index[0]:%B %Y} to {rets.index[-1]:%B %Y} ({len(rets)} months). "
        "Fund fees are already deducted from the prices. The weights for each month are fixed at the end "
        "of the previous month, and transaction costs are charged on the strategy only "
        f"(average turnover over the period: {turn:.2%} a year).")
    st.markdown(r"""
| Measure | Definition |
|---|---|
| Risk-free rate | $R_f$ = 13-week T-bill yield (^IRX) / 12, previous month-end |
| Annualized average return | $12 \times \overline{R}$ |
| Annualized volatility | $\sqrt{12} \times \sigma(R)$ |
| Sharpe ratio | $\sqrt{12} \times \overline{R - R_f} \, / \, \sigma(R - R_f)$ |
| Alpha and beta | OLS of $R - R_f = \alpha + \beta \, (R_{SPY} - R_f) + \varepsilon$; alpha $\times\,12$, beta not annualized |
| Tracking error | $\sqrt{12} \times \sigma(R - R_{SPY})$ |
| Information ratio | $12 \times \overline{R - R_{SPY}} \, / \, \text{tracking error}$ |
| Maximum drawdown | Largest fall from a previous peak, month-end values |
""")

st.markdown(f'<div class="footer">Group Q · 2270 Financial Modelling, Nova SBE · '
            f'<a href="{REPO_URL}" target="_blank">Source code on GitHub</a> · '
            'Data: Yahoo Finance via yfinance. Not investment advice.</div>', unsafe_allow_html=True)
