import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt

# =========================
# CHOOSE STOCK
# =========================

ticker = "AAPL"

# =========================
# DOWNLOAD MARKET DATA
# =========================

stock = yf.download(ticker, period="1y")

# =========================
# CURRENT STOCK PRICE
# =========================

S0 = stock["Close"].iloc[-1].item()

# =========================
# CALCULATE RETURNS
# =========================

stock["Returns"] = stock["Close"].pct_change()

# =========================
# CALCULATE VOLATILITY
# =========================

daily_volatility = stock["Returns"].std().item()

sigma = daily_volatility * np.sqrt(252)

# =========================
# OPTION SETTINGS
# =========================

K = 310              # Strike price
T = 1                # 1 year expiry
r = 0.05             # Interest rate

simulations = 1000
days = 252

option_type = "call"

# =========================
# TIME STEP
# =========================

dt = T / days

# =========================
# STORE PAYOFFS
# =========================

payoffs = []

# =========================
# CREATE GRAPH
# =========================

plt.figure(figsize=(10,6))

# =========================
# MONTE CARLO SIMULATION
# =========================

for sim in range(simulations):

    prices = [S0]

    for day in range(days):

        Z = np.random.randn()

        next_price = prices[-1] * np.exp(
            (r - 0.5 * sigma**2) * dt
            + sigma * np.sqrt(dt) * Z
        )

        prices.append(next_price)

    ST = prices[-1]

    # =========================
    # OPTION PAYOFF
    # =========================

    if option_type == "call":
        payoff = max(ST - K, 0)

    elif option_type == "put":
        payoff = max(K - ST, 0)

    payoffs.append(payoff)

    # Plot first 50 paths
    if sim < 50:
        plt.plot(prices)

# =========================
# OPTION PRICE
# =========================

option_price = np.exp(-r * T) * np.mean(payoffs)

# =========================
# PRINT RESULTS
# =========================

print("\n========== LIVE OPTION PRICER ==========")

print(f"Ticker: {ticker}")

print(f"Current Stock Price: ${S0:.2f}")

print(f"Annual Volatility: {sigma:.2%}")

print(f"Option Type: {option_type.upper()}")

print(f"Strike Price: ${K}")

print(f"Estimated Option Price: ${option_price:.2f}")

print("========================================\n")

# =========================
# GRAPH SETTINGS
# =========================

plt.title(f"{ticker} Monte Carlo Simulation")

plt.xlabel("Days")

plt.ylabel("Stock Price")

plt.show()
