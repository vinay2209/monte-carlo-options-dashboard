import yfinance as yf
import numpy as np

# =========================
# CHOOSE STOCK
# =========================

ticker = "AAPL"

# =========================
# DOWNLOAD DATA
# =========================

stock = yf.download(ticker, period="1y")

# =========================
# DAILY RETURNS
# =========================

stock["Returns"] = stock["Close"].pct_change()

# =========================
# VOLATILITY
# =========================

daily_volatility = stock["Returns"].std()

annual_volatility = daily_volatility * np.sqrt(252)

# =========================
# CURRENT STOCK PRICE
# =========================

current_price = stock["Close"].iloc[-1].item()

# =========================
# PRINT RESULTS
# =========================

print("\n========== MARKET DATA ==========")

print(f"Ticker: {ticker}")

print(f"Current Stock Price: ${current_price:.2f}")

print(f"Annual Volatility: {annual_volatility:.2%}")

print("=================================\n")