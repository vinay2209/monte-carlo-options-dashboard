import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from scipy.stats import norm
from math import log, sqrt, exp
import plotly.graph_objects as go
import seaborn as sns

# ====================================
# PAGE SETTINGS
# ====================================

st.set_page_config(
    page_title="Monte Carlo Fan Chart",
    layout="wide"
)

hide_streamlit_style = """
<style>

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header {
    visibility: hidden;
}

</style>
"""

st.markdown(
    hide_streamlit_style,
    unsafe_allow_html=True
)

ticker = st.text_input(
    "Enter Stock Ticker",
    "AAPL"
)

st.markdown("""
<style>

.metric-container {
    background-color: #111827;
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #1F2937;
    box-shadow: 0px 0px 12px rgba(59,130,246,0.15);
}

</style>
""", unsafe_allow_html=True)


st.markdown("""
<h1 style='font-size:52px;
font-weight:800;
color:white;
margin-bottom:0px;'>

📈 QuantLab Terminal

</h1>

<p style='font-size:20px;
color:#94A3B8;
margin-top:0px;'>

Institutional Monte Carlo & Options Analytics Dashboard

</p>

""", unsafe_allow_html=True)

# ====================================
# SIMULATION SETTINGS
# ====================================
# ====================================
# BLACK-SCHOLES MODEL
# ====================================

# ====================================
# BLACK-SCHOLES MODEL
# ====================================

def black_scholes(S, K, T, r, sigma, option_type):

    d1 = (
        np.log(S / K)
        + (r + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    # CALL OPTION
    if option_type == "CALL":

        price = (
            S * norm.cdf(d1)
            - K * np.exp(-r * T) * norm.cdf(d2)
        )

    # PUT OPTION
    else:

        price = (
            K * np.exp(-r * T) * norm.cdf(-d2)
            - S * norm.cdf(-d1)
        )

    return price



# ====================================
# SIDEBAR CONTROLS
# ====================================

st.sidebar.title("⚙️ Simulation Controls")
st.sidebar.markdown("---")

st.sidebar.markdown(

    "### 📊 Quant Controls"

)

st.sidebar.caption(

    "Institutional Monte Carlo Dashboard"

)

# ====================================
# LIVE MARKET DATA
# ====================================

stock = yf.download(ticker, period="1y")

# Historical closing prices
historical_prices = stock["Close"]

S0 = stock["Close"].iloc[-1].item()

# ====================================
# STARTING STOCK PRICE DISPLAY
# ====================================

st.sidebar.metric(
    "Live Stock Price",
    f"${S0:.2f}"
)

# Volatility
sigma = st.sidebar.slider(
    "Volatility",
    0.05,
    1.0,
    0.22
)

# Interest rate
r = st.sidebar.slider(
    "Risk-Free Rate",
    0.00,
    0.15,
    0.05
)

# Trading days
days = st.sidebar.slider(
    "Trading Days",
    30,
    500,
    252
)

# Number of simulations
simulations = st.sidebar.slider(
    "Simulations",
    100,
    5000,
    1000
)

# Time period
T = days / 252
# Strike price
strike_price = st.sidebar.slider(
    "Strike Price",
    50,
    1000,
    320
)

# Option type
option_type = st.sidebar.selectbox(
    "Option Type",
    ["CALL", "PUT"]
)

dt = T / days

# ====================================
# STORE PATHS
# ====================================

all_paths = []

# ====================================
# MODERN DARK STYLE
# ====================================

plt.style.use("dark_background")

fig, ax = plt.subplots(figsize=(16,9))

# Background colors
fig.patch.set_facecolor("#020617")
ax.set_facecolor("#0F172A")

# ====================================
# MONTE CARLO SIMULATION
# ====================================

for sim in range(simulations):

    prices = [S0]

    for day in range(days):

        # Random market shock
        Z = np.random.randn()

        # Geometric Brownian Motion
        next_price = prices[-1] * np.exp(
            (r - 0.5 * sigma**2) * dt
            + sigma * np.sqrt(dt) * Z
        )

        prices.append(next_price)

    # Store simulation path
    all_paths.append(prices)

# ====================================
# CONVERT TO NUMPY
# ====================================

all_paths = np.array(all_paths)

# Final simulated prices
final_prices = all_paths[:, -1]

# ====================================
# STATISTICS
# ====================================

# Mean expected path
mean_path = np.mean(all_paths, axis=0)

# Final simulated prices
final_prices = all_paths[:, -1]

# Outer probability cone
upper_band = np.percentile(all_paths, 95, axis=0)
lower_band = np.percentile(all_paths, 5, axis=0)

# Inner probability cone
middle_upper = np.percentile(all_paths, 75, axis=0)
middle_lower = np.percentile(all_paths, 25, axis=0)

# ====================================
# OUTER FAN CHART
# ====================================

ax.fill_between(
    range(days + 1),
    lower_band,
    upper_band,
    color="#2563EB",
    alpha=0.85
)

# ====================================
# INNER FAN CHART
# ====================================

ax.fill_between(
    range(days + 1),
    middle_lower,
    middle_upper,
    color="#60A5FA",
    alpha=0.95
)

# ====================================
# GLOW EFFECT
# ====================================

ax.plot(
    mean_path,
    color="#38BDF8",
    linewidth=18,
    alpha=0.12
)

# ====================================
# MAIN EXPECTED PATH
# ====================================

ax.plot(
    mean_path,
    color="#FFFFFF",
    linewidth=6
)

# ====================================
# CHART STYLING
# ====================================

ax.set_title(
    "Monte Carlo Probability Distribution",
    fontsize=28,
    fontweight="bold",
    color="white",
    pad=25
)

ax.set_xlabel(
    "Trading Days",
    fontsize=16,
    color="white"
)

ax.set_ylabel(
    "Stock Price ($)",
    fontsize=16,
    color="white"
)

# Grid
ax.grid(True, alpha=0.08)

# Tick colors
ax.tick_params(colors="white", labelsize=12)

# Remove unnecessary borders
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Border colors
ax.spines['left'].set_color("#334155")
ax.spines['bottom'].set_color("#334155")
# ====================================
# OPTION PRICING
# ====================================

if option_type == "CALL":

    payoffs = np.maximum(
        final_prices - strike_price,
        0
    )

else:

    payoffs = np.maximum(
        strike_price - final_prices,
        0
    )

# Discounted option price
option_price = np.exp(-r * T) * np.mean(payoffs)
# ====================================
# BLACK-SCHOLES PRICE
# ====================================

bs_price = black_scholes(
    S0,
    strike_price,
    T,
    r,
    sigma,
    option_type
)


# ====================================
# OPTION GREEKS
# ====================================

def option_greeks(S, K, T, r, sigma):

    d1 = (

        np.log(S / K)

        + (r + 0.5 * sigma**2) * T

    ) / (sigma * np.sqrt(T))

    delta = norm.cdf(d1)

    gamma = (

        norm.pdf(d1)

        / (S * sigma * np.sqrt(T))

    )

    theta = (

        -(S * norm.pdf(d1) * sigma)

        / (2 * np.sqrt(T))

    )

    vega = (

        S * norm.pdf(d1)

        * np.sqrt(T)

    ) / 100

    return delta, gamma, theta, vega

# Greeks

delta, gamma, theta, vega = option_greeks(
    S0,
    strike_price,
    T,
    r,
    sigma
)

# ====================================
# PROFIT PROBABILITY
# ====================================

# Probability in profit
if option_type == "CALL":

    probability_profit = np.mean(
        final_prices > strike_price
    ) * 100

else:

    probability_profit = np.mean(
        final_prices < strike_price
    ) * 100

# Expected future stock price
expected_price = np.mean(final_prices)



# ====================================
# SHARPE RATIO
# ====================================

returns = np.diff(mean_path) / mean_path[:-1]

sharpe_ratio = (
    np.mean(returns)
    / np.std(returns)
) * np.sqrt(252)

# ====================================
# MAX DRAWDOWN
# ====================================

running_max = np.maximum.accumulate(mean_path)

drawdown = (
    mean_path - running_max
) / running_max

max_drawdown = np.min(drawdown) * 100

# ====================================
# AI FORECAST COMMENTARY
# ====================================

price_change = (
    (expected_price - S0) / S0
) * 100

if price_change > 10:

    market_view = "Strong Bullish"

elif price_change > 3:

    market_view = "Bullish"

elif price_change < -10:

    market_view = "Strong Bearish"

elif price_change < -3:

    market_view = "Bearish"

else:

    market_view = "Neutral"

# AI Commentary Text
ai_commentary = f"""

AI Market Forecast:

• Current Price: ${S0:.2f}

• Expected Price: ${expected_price:.2f}

• Forecast Bias: {market_view}

• Expected Return: {price_change:.2f}%

• Probability of Profit: {probability_profit:.2f}%

• Sharpe Ratio: {sharpe_ratio:.2f}

• Max Drawdown: {max_drawdown:.2f}%

The Monte Carlo simulation suggests a
{market_view.lower()} outlook over the selected timeframe.
"""

# ====================================
# RISK STATISTICS
# ====================================

# Probability statistics
p5 = np.percentile(final_prices, 5)
p95 = np.percentile(final_prices, 95)

p25 = np.percentile(final_prices, 25)
p75 = np.percentile(final_prices, 75)

# Value at Risk (95%)
var_95 = np.percentile(final_prices, 5)

# ====================================
# METRICS PANEL
# ====================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Analytics",
    "📑 Options Chain",
    "🔥 Heatmap",
    "📊 Market Data"
])
st.subheader("📊 Quant Metrics")

col1, col2, col3, col4, col5, col6, col7 = st.columns(7)

with col1:

    st.metric(
        "Monte Carlo Price",
        f"${option_price:.2f}"
    )

with col2:
    st.metric(
        "Black-Scholes Price",
        f"${bs_price:.2f}"
    )

with col3:

    st.metric(
        "Expected Final Price",
        f"${expected_price:.2f}"
    )

with col4:

    st.metric(
        "Probability of Profit",
        f"{probability_profit:.2f}%"
    )

with col5:
    st.metric(
        "95% VaR",
        f"${var_95:.2f}"
    )

with col6:
    st.metric(
        "Sharpe Ratio",
        f"{sharpe_ratio:.2f}"
    )    

with col7:
    st.metric(
        "Max Drawdown",
        f"{max_drawdown:.2f}%"
    )
# ====================================
# GREEKS PANEL
# ====================================

st.subheader("⚡ Option Greeks")

g1, g2, g3, g4 = st.columns(4)

with g1:
    st.metric(
        "Delta",
        f"{delta:.3f}"
    )

with g2:
    st.metric(
        "Gamma",
        f"{gamma:.4f}"
    )

with g3:
    st.metric(
        "Theta",
        f"{theta:.2f}"
    )

with g4:
    st.metric(
        "Vega",
        f"{vega:.2f}"
    )
# ====================================
# DISPLAY CHART
# ====================================

st.pyplot(fig)
# ====================================
# AI FORECAST PANEL
# ====================================

st.subheader("🤖 AI Forecast Commentary")

st.markdown(
    f"""
<div style="
background-color:#13293D;
padding:20px;
border-radius:12px;
color:white;
line-height:1.8;
">

<h4>🤖 AI Market Forecast</h4>

<p><b>Current Price:</b> ${S0:.2f}</p>

<p><b>Expected Price:</b> ${expected_price:.2f}</p>

<p><b>Forecast Bias:</b> {market_view}</p>

<p><b>Expected Return:</b> {price_change:.2f}%</p>

<p><b>Probability of Profit:</b> {probability_profit:.2f}%</p>

<p><b>Sharpe Ratio:</b> {sharpe_ratio:.2f}</p>

<p><b>Max Drawdown:</b> {max_drawdown:.2f}%</p>

<p>
The Monte Carlo simulation suggests a
<b>{market_view.lower()}</b> outlook over the selected timeframe.
</p>

</div>
""",
    unsafe_allow_html=True
)
# ====================================
# HISTOGRAM DISTRIBUTION CHART
# ====================================

st.subheader("📊 Final Price Distribution")

fig2, ax2 = plt.subplots(figsize=(12,5))

# Dark background
fig2.patch.set_facecolor("#020617")
ax2.set_facecolor("#0F172A")

# Histogram
ax2.hist(
    final_prices,
    bins=40,
    color="#3B82F6",
    alpha=0.85,
    edgecolor="white"
)



# 95% probability zone
ax2.axvspan(
    p5,
    p95,
    color="#1D4ED8",
    alpha=0.18,
    label="95% Range"
)

# 50% probability zone
ax2.axvspan(
    p25,
    p75,
    color="#60A5FA",
    alpha=0.25,
    label="50% Range"
)
# Mean price line
ax2.axvline(
    np.mean(final_prices),
    color="white",
    linestyle="dashed",
    linewidth=3,
    label="Expected Price"
)

# Labels
ax2.set_title(
    "Distribution of Final Simulated Prices",
    fontsize=20,
    color="white",
    pad=20,
    fontweight="bold"
)

ax2.set_xlabel(
    "Final Stock Price",
    fontsize=14,
    color="white"
)

ax2.set_ylabel(
    "Frequency",
    fontsize=14,
    color="white"
)

# Grid
ax2.grid(True, alpha=0.08)

# Remove borders
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

# Tick colors
ax2.tick_params(colors="white")

# Legend
ax2.legend()

# Display
st.pyplot(fig2)

# ====================================
# REAL CANDLESTICK CHART
# ====================================

st.subheader("📈 Live Candlestick Chart")

fig4 = go.Figure(
    data=[
        go.Candlestick(
    x=stock.index,

    open=stock["Open"].values.flatten(),

    high=stock["High"].values.flatten(),

    low=stock["Low"].values.flatten(),

    close=stock["Close"].values.flatten(),

    increasing_line_color="#22C55E",

    decreasing_line_color="#EF4444"
)
    ]
)

# Dark theme
fig4.update_layout(

    template="plotly_dark",

    paper_bgcolor="#020617",

    plot_bgcolor="#0F172A",

    title=f"{ticker} Candlestick Chart",

    height=600,

    xaxis_title="Date",

    yaxis_title="Price ($)",

    font=dict(
        color="white"
    )
)

st.plotly_chart(
    fig4,
    use_container_width=True
)
# ====================================
# HEATMAP SENSITIVITY ANALYSIS
# ====================================

st.subheader("🔥 Option Sensitivity Heatmap")

# Strike price range
strike_range = np.arange(
    strike_price - 50,
    strike_price + 55,
    10
)

# Volatility range
vol_range = np.arange(
    0.10,
    0.55,
    0.05
)

heatmap_data = []

# Generate option prices
for vol in vol_range:

    row = []

    for strike in strike_range:

        price = black_scholes(
            S0,
            strike,
            T,
            r,
            vol,
            option_type
        )

        row.append(price)

    heatmap_data.append(row)

# Convert to numpy array
heatmap_data = np.array(heatmap_data)

# ====================================
# PLOT HEATMAP
# ====================================

fig5, ax5 = plt.subplots(figsize=(12,6))

fig5.patch.set_facecolor("#020617")
ax5.set_facecolor("#0F172A")

sns.heatmap(
    heatmap_data,
    xticklabels=strike_range,
    yticklabels=np.round(vol_range, 2),
    cmap="Blues",
    annot=True,
    fmt=".1f",
    linewidths=0.5,
    ax=ax5
)

ax5.set_title(
    "Black-Scholes Option Price Sensitivity",
    fontsize=20,
    color="white",
    pad=20,
    fontweight="bold"
)

ax5.set_xlabel(
    "Strike Price",
    color="white"
)

ax5.set_ylabel(
    "Volatility",
    color="white"
)

ax5.tick_params(colors="white")

st.pyplot(fig5)

# ====================================
# LIVE OPTIONS CHAIN
# ====================================

st.subheader("📑 Live Options Chain")

# Get ticker object
ticker_data = yf.Ticker(ticker)

# Available expiry dates
expirations = ticker_data.options

# Expiry selector
selected_expiry = st.selectbox(
    "Select Expiration Date",
    expirations
)

# Load option chain
option_chain = ticker_data.option_chain(
    selected_expiry
)

calls = option_chain.calls
puts = option_chain.puts

# ====================================
# CALL OPTIONS
# ====================================

st.markdown("## 📈 Call Options")

st.dataframe(
    calls[
        [
            "strike",
            "lastPrice",
            "bid",
            "ask",
            "volume",
            "openInterest",
            "impliedVolatility"
        ]
    ],
    use_container_width=True
)

# ====================================
# PUT OPTIONS
# ====================================

st.markdown("## 📉 Put Options")

st.dataframe(
    puts[
        [
            "strike",
            "lastPrice",
            "bid",
            "ask",
            "volume",
            "openInterest",
            "impliedVolatility"
        ]
    ],
    use_container_width=True
)