"""
Black-Litterman Model
====================

The Black-Litterman model combines equilibrium market returns with
investor views to produce more stable optimal portfolio weights.

Key advantages over Markowitz:
1. More intuitive inputs (views instead of expected returns)
2. More stable optimization results
3. Better diversification

The model starts with equilibrium returns derived from market cap weights,
then adjusts them based on investor views.

Mathematical Framework:
    E[R] = [(τΣ)^(-1) + P'Ω^(-1)P]^(-1) × [(τΣ)^(-1)π + P'Ω^(-1)Q]

Where:
    π = equilibrium returns (from CAPM)
    P = pick matrix (views on assets)
    Q = view returns
    Ω = uncertainty of views
    τ = scalar (uncertainty in equilibrium)
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple
from scipy.optimize import minimize


@dataclass
class View:
    """
    Represents an investor view.
    
    Parameters
    ----------
    assets : List[str] or str
        Asset(s) involved in the view
    weights : List[float] or float
        Weights for each asset (long positive, short negative)
    expected_return : float
        Expected return for this view
    confidence : float
        Confidence in the view (0 to 1)
    
    Examples
    --------
    >>> # Absolute view: AAPL will return 15%
    >>> view1 = View('AAPL', 1.0, 0.15, confidence=0.8)
    
    >>> # Relative view: AAPL will outperform MSFT by 5%
    >>> view2 = View(['AAPL', 'MSFT'], [1.0, -1.0], 0.05, confidence=0.6)
    """
    
    assets: List[str]
    weights: List[float]
    expected_return: float
    confidence: float = 0.5
    
    def __post_init__(self):
        # Convert single asset to list
        if isinstance(self.assets, str):
            self.assets = [self.assets]
        if isinstance(self.weights, (int, float)):
            self.weights = [float(self.weights)]
        
        # Validate
        if len(self.assets) != len(self.weights):
            raise ValueError("assets and weights must have same length")
        if not 0 < self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")


@dataclass
class BlackLittermanOptimizer:
    """
    Black-Litterman Portfolio Optimizer.
    
    Parameters
    ----------
    returns : pd.DataFrame
        Historical returns
    market_caps : Optional[Dict[str, float]]
        Market capitalizations for each asset
    risk_free_rate : float
        Risk-free rate
    tau : float
        Scalar indicating uncertainty in equilibrium (typically 0.025 to 0.05)
    
    Examples
    --------
    >>> optimizer = BlackLittermanOptimizer(returns, market_caps)
    >>> 
    >>> # Add views
    >>> optimizer.add_view('AAPL', 1.0, 0.15, confidence=0.8)
    >>> optimizer.add_view(['GOOGL', 'MSFT'], [1, -1], 0.03, confidence=0.6)
    >>> 
    >>> # Optimize
    >>> result = optimizer.optimize()
    """
    
    returns: pd.DataFrame
    market_caps: Optional[Dict[str, float]] = None
    risk_free_rate: float = 0.02
    tau: float = 0.05
    risk_aversion: float = 2.5
    
    # Computed
    asset_names: List[str] = field(init=False)
    n_assets: int = field(init=False)
    cov_matrix: np.ndarray = field(init=False)
    equilibrium_returns: np.ndarray = field(init=False)
    market_weights: np.ndarray = field(init=False)
    views: List[View] = field(default_factory=list, init=False)
    
    def __post_init__(self):
        self.asset_names = list(self.returns.columns)
        self.n_assets = len(self.asset_names)
        
        # Annualized covariance matrix
        self.cov_matrix = self.returns.cov().values * 252
        
        # Market cap weights (equal weight if not provided)
        if self.market_caps is not None:
            total_cap = sum(self.market_caps.values())
            self.market_weights = np.array([
                self.market_caps.get(name, 0) / total_cap 
                for name in self.asset_names
            ])
        else:
            self.market_weights = np.ones(self.n_assets) / self.n_assets
        
        # Equilibrium returns from reverse optimization
        self.equilibrium_returns = self._calculate_equilibrium_returns()
    
    def _calculate_equilibrium_returns(self) -> np.ndarray:
        """
        Calculate equilibrium returns using reverse optimization.
        
        π = δ × Σ × w_mkt
        
        Where δ is the risk aversion coefficient.
        """
        return self.risk_aversion * self.cov_matrix @ self.market_weights
    
    def add_view(
        self,
        assets: List[str],
        weights: List[float],
        expected_return: float,
        confidence: float = 0.5
    ) -> None:
        """
        Add an investor view.
        
        Parameters
        ----------
        assets : str or List[str]
            Asset(s) in the view
        weights : float or List[float]
            Weights (positive=long, negative=short)
        expected_return : float
            Expected return from this view
        confidence : float
            Confidence level (0 to 1)
        """
        view = View(assets, weights, expected_return, confidence)
        self.views.append(view)
    
    def clear_views(self) -> None:
        """Remove all views."""
        self.views = []
    
    def _build_view_matrices(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Build P (pick matrix), Q (view returns), and Ω (uncertainty) matrices.
        
        Returns
        -------
        Tuple[np.ndarray, np.ndarray, np.ndarray]
            (P, Q, Omega)
        """
        n_views = len(self.views)
        
        if n_views == 0:
            return None, None, None
        
        P = np.zeros((n_views, self.n_assets))
        Q = np.zeros(n_views)
        omega_diag = np.zeros(n_views)
        
        for i, view in enumerate(self.views):
            Q[i] = view.expected_return
            
            for asset, weight in zip(view.assets, view.weights):
                if asset in self.asset_names:
                    j = self.asset_names.index(asset)
                    P[i, j] = weight
            
            # Omega diagonal: uncertainty based on confidence
            # Higher confidence = lower variance
            view_var = P[i] @ self.cov_matrix @ P[i].T
            omega_diag[i] = (1 / view.confidence - 1) * view_var
        
        Omega = np.diag(omega_diag)
        
        return P, Q, Omega
    
    def posterior_returns(self) -> np.ndarray:
        """
        Calculate posterior expected returns incorporating views.
        
        E[R] = [(τΣ)^(-1) + P'Ω^(-1)P]^(-1) × [(τΣ)^(-1)π + P'Ω^(-1)Q]
        
        Returns
        -------
        np.ndarray
            Posterior expected returns
        """
        P, Q, Omega = self._build_view_matrices()
        
        if P is None:
            # No views - return equilibrium
            return self.equilibrium_returns
        
        tau_sigma = self.tau * self.cov_matrix
        tau_sigma_inv = np.linalg.inv(tau_sigma)
        omega_inv = np.linalg.inv(Omega)
        
        # Posterior precision and mean
        posterior_precision = tau_sigma_inv + P.T @ omega_inv @ P
        posterior_cov = np.linalg.inv(posterior_precision)
        
        posterior_mean = posterior_cov @ (
            tau_sigma_inv @ self.equilibrium_returns + P.T @ omega_inv @ Q
        )
        
        return posterior_mean
    
    def posterior_covariance(self) -> np.ndarray:
        """
        Calculate posterior covariance matrix.
        
        Σ_posterior = Σ + [(τΣ)^(-1) + P'Ω^(-1)P]^(-1)
        
        Returns
        -------
        np.ndarray
            Posterior covariance matrix
        """
        P, Q, Omega = self._build_view_matrices()
        
        if P is None:
            return self.cov_matrix + self.tau * self.cov_matrix
        
        tau_sigma = self.tau * self.cov_matrix
        tau_sigma_inv = np.linalg.inv(tau_sigma)
        omega_inv = np.linalg.inv(Omega)
        
        M = np.linalg.inv(tau_sigma_inv + P.T @ omega_inv @ P)
        
        return self.cov_matrix + M
    
    def optimize(
        self, 
        allow_short: bool = False,
        max_weight: float = 1.0
    ) -> Dict:
        """
        Optimize portfolio using Black-Litterman posterior.
        
        Parameters
        ----------
        allow_short : bool
            Allow short selling
        max_weight : float
            Maximum weight per asset
        
        Returns
        -------
        Dict
            Optimization results
        """
        posterior_ret = self.posterior_returns()
        posterior_cov = self.posterior_covariance()
        
        def neg_utility(w):
            ret = w @ posterior_ret
            risk = w @ posterior_cov @ w
            return -(ret - 0.5 * self.risk_aversion * risk)
        
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        
        if allow_short:
            bounds = [(-max_weight, max_weight) for _ in range(self.n_assets)]
        else:
            bounds = [(0, max_weight) for _ in range(self.n_assets)]
        
        w0 = self.market_weights.copy()
        
        result = minimize(
            neg_utility,
            w0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        weights = result.x
        
        return {
            'weights': {name: w for name, w in zip(self.asset_names, weights)},
            'expected_return': float(weights @ posterior_ret),
            'volatility': float(np.sqrt(weights @ posterior_cov @ weights)),
            'equilibrium_returns': dict(zip(self.asset_names, self.equilibrium_returns)),
            'posterior_returns': dict(zip(self.asset_names, posterior_ret)),
        }
