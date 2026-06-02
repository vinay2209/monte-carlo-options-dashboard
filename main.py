import numpy as np
import matplotlib.pyplot as plt

# =========================
# OPTION SETTINGS
# =========================

S0 = 100          # Current stock price
K = 110           # Strike price
T = 1             # Time to expiry (1 year)
r = 0.05          # Risk-free interest rate
sigma = 0.20      # Volatility

simulations = 1000
days = 252

# =========================
# OPTION TYPE
# =========================

option_type = "call"
# Change to "put" for PUT option pricing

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

        # Random probability shock
        Z = np.random.randn()

        # Geometric Brownian Motion
        next_price = prices[-1] * np.exp(
            (r - 0.5 * sigma**2) * dt
            + sigma * np.sqrt(dt) * Z
        )

        prices.append(next_price)

    # Final stock price
    ST = prices[-1]

    # =========================
    # OPTION PAYOFF
    # =========================

    if option_type == "call":
        payoff = max(ST - K, 0)

    elif option_type == "put":
        payoff = max(K - ST, 0)

    else:
        raise ValueError("option_type must be 'call' or 'put'")

    payoffs.append(payoff)

    # Plot only first 50 paths
    if sim < 50:
        plt.plot(prices)

# =========================
# OPTION PRICE
# =========================

option_price = np.exp(-r * T) * np.mean(payoffs)

# =========================
# PRINT RESULT
# =========================

print("\n========== RESULT ==========")

print(f"Estimated {option_type.upper()} Option Price: ${option_price:.2f}")

print("============================\n")

# =========================
# GRAPH SETTINGS
# =========================

plt.title(f"Monte Carlo Simulation - {option_type.upper()} Option")

plt.xlabel("Days")

plt.ylabel("Stock Price")

plt.show()