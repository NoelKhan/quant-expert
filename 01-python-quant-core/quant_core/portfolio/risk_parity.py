"""
Risk Parity Portfolio Optimization
==================================

Risk Parity (also known as Equal Risk Contribution) allocates portfolio
weights such that each asset contributes equally to total portfolio risk.

Unlike Markowitz which often concentrates in few assets, Risk Parity
ensures true diversification of risk sources.

The optimization problem:
    min  Σᵢ (RCᵢ - RC_target)²
    s.t. w'1 = 1
         w ≥ 0

Where:
    RCᵢ = wᵢ × (Σw)ᵢ / √(w'Σw)  (Risk Contribution of asset i)
    RC_target = 1/N             (Equal contribution)
"""

import numpy as np
from scipy.optimize import minimize
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple


@dataclass
class RiskParityOptimizer:
    """
    Risk Parity Portfolio Optimizer.
    
    Parameters
    ----------
    cov_matrix : np.ndarray
        Covariance matrix (annualized)
    asset_names : List[str], optional
        Names of assets
    target_volatility : float, optional
        Target portfolio volatility for levered version
    
    Examples
    --------
    >>> import numpy as np
    >>> cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    >>> optimizer = RiskParityOptimizer(cov, ['Stocks', 'Bonds'])
    >>> result = optimizer.optimize()
    >>> print(result['weights'])
    {'Stocks': 0.43, 'Bonds': 0.57}
    """
    
    cov_matrix: np.ndarray
    asset_names: Optional[List[str]] = None
    target_volatility: Optional[float] = None
    
    n_assets: int = field(init=False)
    
    def __post_init__(self):
        self.n_assets = self.cov_matrix.shape[0]
        if self.asset_names is None:
            self.asset_names = [f"Asset_{i}" for i in range(self.n_assets)]
    
    def _portfolio_volatility(self, weights: np.ndarray) -> float:
        """Calculate portfolio volatility."""
        return np.sqrt(weights.T @ self.cov_matrix @ weights)
    
    def _risk_contributions(self, weights: np.ndarray) -> np.ndarray:
        """
        Calculate the risk contribution of each asset.
        
        RCᵢ = wᵢ × ∂σ/∂wᵢ = wᵢ × (Σw)ᵢ / σ
        """
        sigma = self._portfolio_volatility(weights)
        if sigma < 1e-10:
            return np.zeros(self.n_assets)
        
        marginal_contrib = self.cov_matrix @ weights / sigma
        risk_contrib = weights * marginal_contrib
        
        return risk_contrib
    
    def _risk_contribution_error(self, weights: np.ndarray) -> float:
        """
        Calculate the sum of squared deviations from equal risk contribution.
        
        This is the objective function to minimize.
        """
        rc = self._risk_contributions(weights)
        
        # Target: equal contribution (1/N of total risk each)
        target_rc = self._portfolio_volatility(weights) / self.n_assets
        
        return np.sum((rc - target_rc) ** 2)
    
    def _risk_budgeting_error(
        self, 
        weights: np.ndarray, 
        risk_budgets: np.ndarray
    ) -> float:
        """
        Calculate error for arbitrary risk budgets.
        
        Parameters
        ----------
        risk_budgets : np.ndarray
            Target risk contribution for each asset (should sum to 1)
        """
        rc = self._risk_contributions(weights)
        sigma = self._portfolio_volatility(weights)
        target_rc = risk_budgets * sigma
        
        return np.sum((rc - target_rc) ** 2)
    
    def optimize(self) -> Dict:
        """
        Find the Risk Parity portfolio.
        
        Returns
        -------
        Dict
            Dictionary with weights, risk contributions, and metrics
        """
        # Initial guess: inverse volatility weighting
        vols = np.sqrt(np.diag(self.cov_matrix))
        w0 = (1 / vols) / np.sum(1 / vols)
        
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        ]
        bounds = [(0.001, 1) for _ in range(self.n_assets)]
        
        result = minimize(
            self._risk_contribution_error,
            w0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'ftol': 1e-12, 'maxiter': 1000}
        )
        
        weights = result.x
        rc = self._risk_contributions(weights)
        sigma = self._portfolio_volatility(weights)
        
        # Apply leverage if target volatility specified
        if self.target_volatility is not None:
            leverage = self.target_volatility / sigma
            weights = weights * leverage
            sigma = self.target_volatility
        
        return {
            'weights': {name: w for name, w in zip(self.asset_names, weights)},
            'risk_contributions': {name: r for name, r in zip(self.asset_names, rc)},
            'volatility': sigma,
            'rc_percentage': {
                name: r/sigma for name, r in zip(self.asset_names, rc)
            },
            'optimization_success': result.success,
        }
    
    def risk_budgeting(self, risk_budgets: Dict[str, float]) -> Dict:
        """
        Optimize with custom risk budgets.
        
        Parameters
        ----------
        risk_budgets : Dict[str, float]
            Target risk contribution for each asset (should sum to 1)
        
        Returns
        -------
        Dict
            Optimization results
        
        Example
        -------
        >>> budgets = {'Stocks': 0.6, 'Bonds': 0.2, 'Gold': 0.2}
        >>> result = optimizer.risk_budgeting(budgets)
        """
        budgets_arr = np.array([risk_budgets.get(name, 1/self.n_assets) 
                                for name in self.asset_names])
        budgets_arr = budgets_arr / budgets_arr.sum()  # Normalize
        
        # Initial guess
        vols = np.sqrt(np.diag(self.cov_matrix))
        w0 = (budgets_arr / vols) / np.sum(budgets_arr / vols)
        
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        ]
        bounds = [(0.001, 1) for _ in range(self.n_assets)]
        
        result = minimize(
            lambda w: self._risk_budgeting_error(w, budgets_arr),
            w0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        weights = result.x
        rc = self._risk_contributions(weights)
        sigma = self._portfolio_volatility(weights)
        
        return {
            'weights': {name: w for name, w in zip(self.asset_names, weights)},
            'risk_contributions': {name: r for name, r in zip(self.asset_names, rc)},
            'target_budgets': risk_budgets,
            'actual_rc_percentage': {name: r/sigma for name, r in zip(self.asset_names, rc)},
            'volatility': sigma,
        }
    
    def hierarchical_risk_parity(self) -> Dict:
        """
        Hierarchical Risk Parity (HRP) by Marcos López de Prado.
        
        Uses hierarchical clustering to build a tree structure,
        then allocates risk top-down.
        
        Returns
        -------
        Dict
            HRP portfolio weights
        """
        from scipy.cluster.hierarchy import linkage, leaves_list
        from scipy.spatial.distance import squareform
        
        # Correlation matrix
        std = np.sqrt(np.diag(self.cov_matrix))
        corr = self.cov_matrix / np.outer(std, std)
        
        # Distance matrix
        dist = np.sqrt((1 - corr) / 2)
        np.fill_diagonal(dist, 0)
        
        # Hierarchical clustering
        dist_condensed = squareform(dist)
        link = linkage(dist_condensed, method='single')
        sort_idx = leaves_list(link)
        
        # Recursive bisection
        weights = self._recursive_bisection(sort_idx, self.cov_matrix)
        
        return {
            'weights': {name: w for name, w in zip(self.asset_names, weights)},
            'cluster_order': [self.asset_names[i] for i in sort_idx],
        }
    
    def _recursive_bisection(
        self, 
        sort_idx: np.ndarray, 
        cov: np.ndarray
    ) -> np.ndarray:
        """Recursive bisection for HRP."""
        weights = np.ones(len(sort_idx))
        items = [sort_idx]
        
        while len(items) > 0:
            items = [
                i[j:k] for i in items 
                for j, k in ((0, len(i)//2), (len(i)//2, len(i))) 
                if len(i) > 1
            ]
            
            for i in range(0, len(items), 2):
                if i + 1 >= len(items):
                    break
                    
                left_cluster = items[i]
                right_cluster = items[i + 1]
                
                # Cluster variances
                left_var = self._cluster_variance(left_cluster, cov)
                right_var = self._cluster_variance(right_cluster, cov)
                
                # Allocation factor
                alpha = 1 - left_var / (left_var + right_var)
                
                weights[left_cluster] *= alpha
                weights[right_cluster] *= 1 - alpha
        
        return weights
    
    def _cluster_variance(self, cluster: np.ndarray, cov: np.ndarray) -> float:
        """Calculate inverse-variance portfolio variance for a cluster."""
        cov_cluster = cov[np.ix_(cluster, cluster)]
        inv_diag = 1 / np.diag(cov_cluster)
        weights = inv_diag / np.sum(inv_diag)
        return weights @ cov_cluster @ weights
