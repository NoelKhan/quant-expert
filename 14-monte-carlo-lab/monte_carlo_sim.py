import random
import math
import statistics

def monte_carlo_option_pricing(S, K, T, r, sigma, num_simulations):
    """
    S: Current Stock Price
    K: Strike Price
    T: Time to Maturity (years)
    r: Risk-free interest rate
    sigma: Volatility
    """
    payoffs = []
    
    print(f"[*] Simulating {num_simulations} paths...")
    
    for _ in range(num_simulations):
        # Geometric Brownian Motion
        # S_T = S * exp((r - 0.5*sigma^2)*T + sigma*sqrt(T)*Z)
        Z = random.gauss(0, 1)
        ST = S * math.exp((r - 0.5 * sigma**2) * T + sigma * math.sqrt(T) * Z)
        
        # Call Option Payoff: max(ST - K, 0)
        payoff = max(ST - K, 0)
        payoffs.append(payoff)
        
    # Discount back to present value
    mean_payoff = statistics.mean(payoffs)
    price = math.exp(-r * T) * mean_payoff
    
    return price

def main():
    print("--- Quantitative Finance Monte Carlo Simulation ---")
    
    # Parameters (Apple-like stock)
    S = 150.0   # Current Price
    K = 155.0   # Strike Price (Out of the money)
    T = 1.0     # 1 Year
    r = 0.05    # 5% Risk-free rate
    sigma = 0.2 # 20% Volatility
    
    N = 10000   # Simulations
    
    print(f"Asset: ${S} | Strike: ${K} | Vol: {sigma*100}% | Time: {T}y")
    
    price = monte_carlo_option_pricing(S, K, T, r, sigma, N)
    
    print(f"\nEstimated Call Option Price: ${price:.2f}")
    
    # Black-Scholes Analytical Solution (for verification)
    # d1 = (ln(S/K) + (r + v^2/2)T) / (v*sqrt(T))
    # d2 = d1 - v*sqrt(T)
    # C = S*N(d1) - K*e^(-rT)*N(d2)
    # (Skipping full implementation, but roughly check range)
    
    if 5.0 < price < 20.0:
        print("✅ Price is within reasonable bounds.")
    else:
        print("⚠️ Price seems unusual. Check parameters.")

if __name__ == "__main__":
    main()
