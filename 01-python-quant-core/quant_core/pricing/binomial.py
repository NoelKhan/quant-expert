"""
Binomial Tree Option Pricing
============================

Implementation of the Cox-Ross-Rubinstein (CRR) binomial tree model
for pricing American and European options.

The binomial model approximates the continuous GBM process with a
discrete-time binomial lattice:

    At each step, the stock can move:
    - Up by factor u = e^(σ√Δt)
    - Down by factor d = 1/u = e^(-σ√Δt)

    Risk-neutral probability: p = (e^(rΔt) - d) / (u - d)

As n → ∞, the binomial model converges to Black-Scholes.
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional, List
from enum import Enum


class ExerciseStyle(Enum):
    """Option exercise style."""
    EUROPEAN = "european"
    AMERICAN = "american"


@dataclass
class BinomialTree:
    """
    Cox-Ross-Rubinstein Binomial Tree Model.
    
    Parameters
    ----------
    S : float
        Current stock price
    K : float
        Strike price
    T : float
        Time to expiration in years
    r : float
        Risk-free interest rate
    sigma : float
        Volatility
    n_steps : int
        Number of time steps in the tree
    q : float
        Continuous dividend yield
    
    Examples
    --------
    >>> tree = BinomialTree(S=100, K=105, T=1.0, r=0.05, sigma=0.2, n_steps=500)
    >>> call_price = tree.price_call()
    >>> print(f"European Call: ${call_price:.2f}")
    
    >>> american_put = tree.price_put(exercise='american')
    >>> print(f"American Put: ${american_put:.2f}")
    """
    
    S: float
    K: float
    T: float
    r: float
    sigma: float
    n_steps: int = 500
    q: float = 0.0
    
    def __post_init__(self):
        """Calculate tree parameters."""
        self.dt = self.T / self.n_steps
        self.u = np.exp(self.sigma * np.sqrt(self.dt))
        self.d = 1 / self.u
        self.p = (np.exp((self.r - self.q) * self.dt) - self.d) / (self.u - self.d)
        self.discount = np.exp(-self.r * self.dt)
    
    def _build_stock_tree(self) -> np.ndarray:
        """
        Build the stock price tree.
        
        Returns upper triangular matrix where tree[i, j] is the stock price
        at time step i, state j (j up-moves from the bottom).
        """
        tree = np.zeros((self.n_steps + 1, self.n_steps + 1))
        
        for i in range(self.n_steps + 1):
            for j in range(i + 1):
                tree[i, j] = self.S * (self.u ** j) * (self.d ** (i - j))
        
        return tree
    
    def _price_option(
        self,
        is_call: bool,
        exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    ) -> float:
        """
        Core pricing algorithm using backward induction.
        
        Parameters
        ----------
        is_call : bool
            True for call, False for put
        exercise : ExerciseStyle
            European or American exercise
        
        Returns
        -------
        float
            Option price
        """
        # Build stock tree
        stock_tree = self._build_stock_tree()
        
        # Initialize option values at maturity
        option_tree = np.zeros_like(stock_tree)
        
        if is_call:
            option_tree[self.n_steps, :] = np.maximum(
                stock_tree[self.n_steps, :] - self.K, 0
            )
        else:
            option_tree[self.n_steps, :] = np.maximum(
                self.K - stock_tree[self.n_steps, :], 0
            )
        
        # Backward induction
        for i in range(self.n_steps - 1, -1, -1):
            for j in range(i + 1):
                # Expected value under risk-neutral measure
                hold_value = self.discount * (
                    self.p * option_tree[i + 1, j + 1] +
                    (1 - self.p) * option_tree[i + 1, j]
                )
                
                if exercise == ExerciseStyle.AMERICAN:
                    # Compare with immediate exercise value
                    if is_call:
                        exercise_value = max(stock_tree[i, j] - self.K, 0)
                    else:
                        exercise_value = max(self.K - stock_tree[i, j], 0)
                    
                    option_tree[i, j] = max(hold_value, exercise_value)
                else:
                    option_tree[i, j] = hold_value
        
        return option_tree[0, 0]
    
    def price_call(self, exercise: str = 'european') -> float:
        """
        Price a call option.
        
        Parameters
        ----------
        exercise : str
            'european' or 'american'
        
        Returns
        -------
        float
            Call option price
        """
        style = ExerciseStyle.AMERICAN if exercise.lower() == 'american' else ExerciseStyle.EUROPEAN
        return self._price_option(is_call=True, exercise=style)
    
    def price_put(self, exercise: str = 'european') -> float:
        """
        Price a put option.
        
        Parameters
        ----------
        exercise : str
            'european' or 'american'
        
        Returns
        -------
        float
            Put option price
        """
        style = ExerciseStyle.AMERICAN if exercise.lower() == 'american' else ExerciseStyle.EUROPEAN
        return self._price_option(is_call=False, exercise=style)
    
    def early_exercise_boundary(self, is_call: bool = False) -> List[Tuple[float, float]]:
        """
        Calculate the early exercise boundary for American options.
        
        Returns the critical stock price at each time step below (for puts)
        or above (for calls) which early exercise is optimal.
        
        Parameters
        ----------
        is_call : bool
            True for call, False for put
        
        Returns
        -------
        List[Tuple[float, float]]
            List of (time, critical_price) tuples
        """
        stock_tree = self._build_stock_tree()
        option_tree = np.zeros_like(stock_tree)
        
        # Terminal values
        if is_call:
            option_tree[self.n_steps, :] = np.maximum(
                stock_tree[self.n_steps, :] - self.K, 0
            )
        else:
            option_tree[self.n_steps, :] = np.maximum(
                self.K - stock_tree[self.n_steps, :], 0
            )
        
        boundary = []
        
        # Backward induction
        for i in range(self.n_steps - 1, -1, -1):
            critical_price = None
            
            for j in range(i + 1):
                hold_value = self.discount * (
                    self.p * option_tree[i + 1, j + 1] +
                    (1 - self.p) * option_tree[i + 1, j]
                )
                
                if is_call:
                    exercise_value = max(stock_tree[i, j] - self.K, 0)
                else:
                    exercise_value = max(self.K - stock_tree[i, j], 0)
                
                option_tree[i, j] = max(hold_value, exercise_value)
                
                # Check if this is the boundary
                if exercise_value > hold_value:
                    if is_call and (critical_price is None or stock_tree[i, j] < critical_price):
                        critical_price = stock_tree[i, j]
                    elif not is_call and (critical_price is None or stock_tree[i, j] > critical_price):
                        critical_price = stock_tree[i, j]
            
            if critical_price is not None:
                time = i * self.dt
                boundary.append((time, critical_price))
        
        return boundary
    
    def delta(self, is_call: bool = True) -> float:
        """
        Calculate Delta using the tree.
        
        Δ = (C_u - C_d) / (S_u - S_d)
        """
        stock_tree = self._build_stock_tree()
        
        # Get option prices at time step 1
        if is_call:
            style = ExerciseStyle.EUROPEAN
            tree_up = BinomialTree(
                stock_tree[1, 1], self.K, self.T - self.dt,
                self.r, self.sigma, self.n_steps - 1, self.q
            )
            tree_down = BinomialTree(
                stock_tree[1, 0], self.K, self.T - self.dt,
                self.r, self.sigma, self.n_steps - 1, self.q
            )
            C_u = tree_up.price_call()
            C_d = tree_down.price_call()
        else:
            tree_up = BinomialTree(
                stock_tree[1, 1], self.K, self.T - self.dt,
                self.r, self.sigma, self.n_steps - 1, self.q
            )
            tree_down = BinomialTree(
                stock_tree[1, 0], self.K, self.T - self.dt,
                self.r, self.sigma, self.n_steps - 1, self.q
            )
            C_u = tree_up.price_put()
            C_d = tree_down.price_put()
        
        return (C_u - C_d) / (stock_tree[1, 1] - stock_tree[1, 0])
    
    def gamma(self, is_call: bool = True) -> float:
        """
        Calculate Gamma using the tree.
        
        Γ = [(C_uu - C_ud)/(S_uu - S_ud) - (C_ud - C_dd)/(S_ud - S_dd)] / 
            [(S_uu - S_dd) / 2]
        """
        stock_tree = self._build_stock_tree()
        
        # Prices at time step 2
        S_uu = stock_tree[2, 2]
        S_ud = stock_tree[2, 1]
        S_dd = stock_tree[2, 0]
        
        # Option values at those nodes (simplified approximation)
        if is_call:
            C_uu = max(S_uu - self.K, 0)
            C_ud = max(S_ud - self.K, 0)
            C_dd = max(S_dd - self.K, 0)
        else:
            C_uu = max(self.K - S_uu, 0)
            C_ud = max(self.K - S_ud, 0)
            C_dd = max(self.K - S_dd, 0)
        
        delta_up = (C_uu - C_ud) / (S_uu - S_ud)
        delta_down = (C_ud - C_dd) / (S_ud - S_dd)
        
        return (delta_up - delta_down) / ((S_uu - S_dd) / 2)


class TrinomialTree:
    """
    Trinomial Tree Model.
    
    More accurate than binomial for the same number of steps,
    as it adds a "middle" state where the stock price stays unchanged.
    
    Parameters
    ----------
    S, K, T, r, sigma : float
        Standard option parameters
    n_steps : int
        Number of time steps
    """
    
    def __init__(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        n_steps: int = 200,
        q: float = 0.0
    ):
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.n_steps = n_steps
        self.q = q
        
        # Calculate trinomial parameters
        self.dt = T / n_steps
        self.u = np.exp(sigma * np.sqrt(2 * self.dt))
        self.d = 1 / self.u
        self.m = 1  # Middle factor
        
        # Risk-neutral probabilities
        temp = np.exp((r - q) * self.dt / 2)
        temp2 = np.exp(sigma * np.sqrt(self.dt / 2))
        
        self.p_u = ((temp - 1/temp2) / (temp2 - 1/temp2)) ** 2
        self.p_d = ((temp2 - temp) / (temp2 - 1/temp2)) ** 2
        self.p_m = 1 - self.p_u - self.p_d
        
        self.discount = np.exp(-r * self.dt)
    
    def price_option(self, is_call: bool = True, american: bool = False) -> float:
        """
        Price an option using the trinomial tree.
        
        Parameters
        ----------
        is_call : bool
            True for call, False for put
        american : bool
            True for American exercise
        
        Returns
        -------
        float
            Option price
        """
        # Number of nodes at final step
        n_nodes = 2 * self.n_steps + 1
        
        # Stock prices at maturity
        j_values = np.arange(-self.n_steps, self.n_steps + 1)
        S_T = self.S * (self.u ** j_values)
        
        # Option values at maturity
        if is_call:
            option_values = np.maximum(S_T - self.K, 0)
        else:
            option_values = np.maximum(self.K - S_T, 0)
        
        # Backward induction
        for i in range(self.n_steps - 1, -1, -1):
            n_nodes_i = 2 * i + 1
            new_values = np.zeros(n_nodes_i)
            
            for j in range(n_nodes_i):
                # Expected value
                hold = self.discount * (
                    self.p_u * option_values[j + 2] +
                    self.p_m * option_values[j + 1] +
                    self.p_d * option_values[j]
                )
                
                if american:
                    j_adj = j - i
                    S_ij = self.S * (self.u ** j_adj)
                    if is_call:
                        exercise = max(S_ij - self.K, 0)
                    else:
                        exercise = max(self.K - S_ij, 0)
                    new_values[j] = max(hold, exercise)
                else:
                    new_values[j] = hold
            
            option_values = new_values
        
        return option_values[0]
