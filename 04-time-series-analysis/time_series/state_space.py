"""
State Space Models and Kalman Filter

Implements dynamic linear models for financial applications.
"""

import numpy as np
from typing import Optional, Tuple
from numpy.linalg import inv


class KalmanFilter:
    """
    Linear Kalman Filter for State Space Models
    
    State equation:    xₜ = F xₜ₋₁ + B uₜ + wₜ,  wₜ ~ N(0, Q)
    Observation eq:    yₜ = H xₜ + vₜ,           vₜ ~ N(0, R)
    
    Parameters
    ----------
    dim_x : int
        Dimension of state vector
    dim_z : int
        Dimension of observation vector
    dim_u : int
        Dimension of control input (default 0)
    
    Attributes
    ----------
    x : np.ndarray
        Current state estimate
    P : np.ndarray
        State covariance matrix
    F : np.ndarray
        State transition matrix
    H : np.ndarray
        Observation matrix
    Q : np.ndarray
        Process noise covariance
    R : np.ndarray
        Observation noise covariance
    
    Examples
    --------
    >>> # Track local level (random walk with noise)
    >>> kf = KalmanFilter(dim_x=1, dim_z=1)
    >>> kf.F = np.array([[1.0]])  # Random walk
    >>> kf.H = np.array([[1.0]])  # Direct observation
    >>> kf.Q = np.array([[0.1]])  # Process noise
    >>> kf.R = np.array([[1.0]])  # Observation noise
    >>> 
    >>> for observation in data:
    ...     kf.predict()
    ...     kf.update(observation)
    ...     print(f"Filtered state: {kf.x}")
    """
    
    def __init__(self, dim_x: int, dim_z: int, dim_u: int = 0):
        self.dim_x = dim_x
        self.dim_z = dim_z
        self.dim_u = dim_u
        
        # State estimate
        self.x = np.zeros((dim_x, 1))
        self.P = np.eye(dim_x)
        
        # Predicted state (prior)
        self.x_prior = np.zeros((dim_x, 1))
        self.P_prior = np.eye(dim_x)
        
        # System matrices
        self.F = np.eye(dim_x)           # State transition
        self.H = np.zeros((dim_z, dim_x))  # Observation
        self.Q = np.eye(dim_x)           # Process noise
        self.R = np.eye(dim_z)           # Observation noise
        self.B = np.zeros((dim_x, dim_u)) if dim_u > 0 else None
        
        # Kalman gain
        self.K = np.zeros((dim_x, dim_z))
        
        # Innovation
        self.y = np.zeros((dim_z, 1))  # Innovation (residual)
        self.S = np.zeros((dim_z, dim_z))  # Innovation covariance
        
        # Log-likelihood
        self.log_likelihood = 0.0
        
    def predict(self, u: Optional[np.ndarray] = None):
        """
        Predict step: propagate state forward.
        
        xₜ|ₜ₋₁ = F xₜ₋₁|ₜ₋₁ + B uₜ
        Pₜ|ₜ₋₁ = F Pₜ₋₁|ₜ₋₁ F' + Q
        
        Parameters
        ----------
        u : np.ndarray, optional
            Control input
        """
        # State prediction
        self.x = self.F @ self.x
        if self.B is not None and u is not None:
            self.x += self.B @ u.reshape(-1, 1)
        
        # Covariance prediction
        self.P = self.F @ self.P @ self.F.T + self.Q
        
        # Store prior
        self.x_prior = self.x.copy()
        self.P_prior = self.P.copy()
        
    def update(self, z: np.ndarray):
        """
        Update step: incorporate observation.
        
        yₜ = zₜ - H xₜ|ₜ₋₁  (innovation)
        Sₜ = H Pₜ|ₜ₋₁ H' + R  (innovation covariance)
        Kₜ = Pₜ|ₜ₋₁ H' Sₜ⁻¹   (Kalman gain)
        xₜ|ₜ = xₜ|ₜ₋₁ + Kₜ yₜ
        Pₜ|ₜ = (I - Kₜ H) Pₜ|ₜ₋₁
        
        Parameters
        ----------
        z : np.ndarray
            Observation vector
        """
        z = np.asarray(z).reshape(-1, 1)
        
        # Innovation
        self.y = z - self.H @ self.x
        
        # Innovation covariance
        self.S = self.H @ self.P @ self.H.T + self.R
        
        # Kalman gain
        try:
            S_inv = inv(self.S)
        except np.linalg.LinAlgError:
            S_inv = np.linalg.pinv(self.S)
        
        self.K = self.P @ self.H.T @ S_inv
        
        # State update
        self.x = self.x + self.K @ self.y
        
        # Covariance update (Joseph form for numerical stability)
        I_KH = np.eye(self.dim_x) - self.K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + self.K @ self.R @ self.K.T
        
        # Update log-likelihood
        n = len(z)
        self.log_likelihood += -0.5 * (
            n * np.log(2 * np.pi) +
            np.log(np.linalg.det(self.S)) +
            self.y.T @ S_inv @ self.y
        ).item()
    
    def filter(self, observations: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run filter over all observations.
        
        Parameters
        ----------
        observations : np.ndarray
            Observation sequence (n_obs, dim_z)
            
        Returns
        -------
        filtered_states : np.ndarray
            Filtered state estimates (n_obs, dim_x)
        filtered_covs : np.ndarray
            Filtered covariances (n_obs, dim_x, dim_x)
        """
        observations = np.asarray(observations)
        if observations.ndim == 1:
            observations = observations.reshape(-1, 1)
        
        n = len(observations)
        
        filtered_states = np.zeros((n, self.dim_x))
        filtered_covs = np.zeros((n, self.dim_x, self.dim_x))
        
        self.log_likelihood = 0.0
        
        for t in range(n):
            self.predict()
            self.update(observations[t])
            
            filtered_states[t] = self.x.flatten()
            filtered_covs[t] = self.P
        
        return filtered_states, filtered_covs
    
    def smooth(self, observations: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        RTS (Rauch-Tung-Striebel) smoother.
        
        Runs forward filter then backward smoother for optimal
        estimates given all observations.
        
        Parameters
        ----------
        observations : np.ndarray
            Observation sequence
            
        Returns
        -------
        smoothed_states : np.ndarray
        smoothed_covs : np.ndarray
        """
        observations = np.asarray(observations)
        if observations.ndim == 1:
            observations = observations.reshape(-1, 1)
        
        n = len(observations)
        
        # Forward pass: store filtered and predicted values
        filtered_states = np.zeros((n, self.dim_x))
        filtered_covs = np.zeros((n, self.dim_x, self.dim_x))
        predicted_states = np.zeros((n, self.dim_x))
        predicted_covs = np.zeros((n, self.dim_x, self.dim_x))
        
        for t in range(n):
            self.predict()
            predicted_states[t] = self.x.flatten()
            predicted_covs[t] = self.P.copy()
            
            self.update(observations[t])
            filtered_states[t] = self.x.flatten()
            filtered_covs[t] = self.P.copy()
        
        # Backward pass
        smoothed_states = np.zeros((n, self.dim_x))
        smoothed_covs = np.zeros((n, self.dim_x, self.dim_x))
        
        smoothed_states[-1] = filtered_states[-1]
        smoothed_covs[-1] = filtered_covs[-1]
        
        for t in range(n - 2, -1, -1):
            # Smoother gain
            try:
                J = filtered_covs[t] @ self.F.T @ inv(predicted_covs[t + 1])
            except np.linalg.LinAlgError:
                J = filtered_covs[t] @ self.F.T @ np.linalg.pinv(predicted_covs[t + 1])
            
            smoothed_states[t] = (
                filtered_states[t] + 
                J @ (smoothed_states[t + 1] - predicted_states[t + 1])
            )
            
            smoothed_covs[t] = (
                filtered_covs[t] + 
                J @ (smoothed_covs[t + 1] - predicted_covs[t + 1]) @ J.T
            )
        
        return smoothed_states, smoothed_covs


class DynamicLinearModel:
    """
    Dynamic Linear Model for Financial Time Series
    
    Supports various specifications:
    - Local level (random walk plus noise)
    - Local linear trend
    - Regression with time-varying coefficients
    - CAPM with dynamic beta
    
    Examples
    --------
    >>> # Dynamic beta estimation
    >>> dlm = DynamicLinearModel(model_type='regression', dim_x=2)
    >>> dlm.fit(returns, market_returns)
    >>> dynamic_beta = dlm.get_states()[:, 1]  # Second state is beta
    """
    
    def __init__(self, model_type: str = 'local_level', dim_x: int = 1):
        """
        Initialize DLM.
        
        Parameters
        ----------
        model_type : str
            'local_level': Random walk + noise
            'local_trend': Local linear trend
            'regression': Time-varying regression
        dim_x : int
            State dimension (for regression: number of coefficients)
        """
        self.model_type = model_type
        self.dim_x = dim_x
        
        self._kf: Optional[KalmanFilter] = None
        self._filtered_states: Optional[np.ndarray] = None
        self._filtered_covs: Optional[np.ndarray] = None
        self._smoothed_states: Optional[np.ndarray] = None
        self._smoothed_covs: Optional[np.ndarray] = None
        
    def _setup_local_level(self, sigma_level: float, sigma_obs: float):
        """Setup local level model."""
        self._kf = KalmanFilter(dim_x=1, dim_z=1)
        self._kf.F = np.array([[1.0]])
        self._kf.H = np.array([[1.0]])
        self._kf.Q = np.array([[sigma_level**2]])
        self._kf.R = np.array([[sigma_obs**2]])
    
    def _setup_local_trend(self, sigma_level: float, sigma_trend: float, 
                           sigma_obs: float):
        """Setup local linear trend model."""
        self._kf = KalmanFilter(dim_x=2, dim_z=1)
        self._kf.F = np.array([[1.0, 1.0],
                               [0.0, 1.0]])
        self._kf.H = np.array([[1.0, 0.0]])
        self._kf.Q = np.diag([sigma_level**2, sigma_trend**2])
        self._kf.R = np.array([[sigma_obs**2]])
    
    def _setup_regression(self, sigma_coef: float, sigma_obs: float):
        """Setup time-varying regression model."""
        self._kf = KalmanFilter(dim_x=self.dim_x, dim_z=1)
        self._kf.F = np.eye(self.dim_x)  # Random walk for coefficients
        self._kf.Q = np.eye(self.dim_x) * sigma_coef**2
        self._kf.R = np.array([[sigma_obs**2]])
        # H will be set dynamically based on regressors
    
    def fit(self, y: np.ndarray, X: Optional[np.ndarray] = None,
            sigma_state: float = 0.01, sigma_obs: float = 0.1) -> 'DynamicLinearModel':
        """
        Fit the DLM to data.
        
        Parameters
        ----------
        y : np.ndarray
            Observations (dependent variable)
        X : np.ndarray, optional
            Regressors (for regression model)
        sigma_state : float
            State noise standard deviation
        sigma_obs : float
            Observation noise standard deviation
            
        Returns
        -------
        self
        """
        y = np.asarray(y).flatten()
        n = len(y)
        
        if self.model_type == 'local_level':
            self._setup_local_level(sigma_state, sigma_obs)
            self._filtered_states, self._filtered_covs = self._kf.filter(y)
            
        elif self.model_type == 'local_trend':
            self._setup_local_trend(sigma_state, sigma_state * 0.1, sigma_obs)
            self._filtered_states, self._filtered_covs = self._kf.filter(y)
            
        elif self.model_type == 'regression':
            if X is None:
                raise ValueError("Regressors X required for regression model")
            
            X = np.asarray(X)
            if X.ndim == 1:
                X = X.reshape(-1, 1)
            
            # Add constant
            X = np.column_stack([np.ones(n), X])
            self.dim_x = X.shape[1]
            
            self._setup_regression(sigma_state, sigma_obs)
            
            # Initialize state
            self._kf.x = np.zeros((self.dim_x, 1))
            self._kf.P = np.eye(self.dim_x) * 10
            
            self._filtered_states = np.zeros((n, self.dim_x))
            self._filtered_covs = np.zeros((n, self.dim_x, self.dim_x))
            
            for t in range(n):
                self._kf.H = X[t:t+1, :]  # Update observation matrix
                self._kf.predict()
                self._kf.update(y[t])
                
                self._filtered_states[t] = self._kf.x.flatten()
                self._filtered_covs[t] = self._kf.P
        
        return self
    
    def smooth(self, y: np.ndarray, X: Optional[np.ndarray] = None) -> 'DynamicLinearModel':
        """Run RTS smoother after filtering."""
        if self._kf is None:
            self.fit(y, X)
        
        y = np.asarray(y).flatten()
        
        if self.model_type in ['local_level', 'local_trend']:
            self._smoothed_states, self._smoothed_covs = self._kf.smooth(y)
        else:
            # For regression, smoothing is more complex due to time-varying H
            self._smoothed_states = self._filtered_states  # Simplified
            self._smoothed_covs = self._filtered_covs
        
        return self
    
    def get_states(self, smoothed: bool = False) -> np.ndarray:
        """Get filtered or smoothed state estimates."""
        if smoothed and self._smoothed_states is not None:
            return self._smoothed_states
        return self._filtered_states
    
    def forecast(self, steps: int = 1, 
                X_future: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Forecast future observations.
        
        Parameters
        ----------
        steps : int
            Number of steps to forecast
        X_future : np.ndarray, optional
            Future regressor values
            
        Returns
        -------
        np.ndarray
            Point forecasts
        """
        if self._kf is None:
            raise ValueError("Model must be fitted first")
        
        forecasts = np.zeros(steps)
        
        x = self._kf.x.copy()
        P = self._kf.P.copy()
        
        for h in range(steps):
            # Predict state
            x = self._kf.F @ x
            P = self._kf.F @ P @ self._kf.F.T + self._kf.Q
            
            # Observation
            if self.model_type == 'regression' and X_future is not None:
                X_h = np.atleast_2d(X_future[h])
                if X_h.shape[1] == self.dim_x - 1:
                    X_h = np.column_stack([1, X_h])
                H = X_h
            else:
                H = self._kf.H
            
            forecasts[h] = (H @ x).item()
        
        return forecasts


def dynamic_beta_estimation(returns: np.ndarray, 
                           market_returns: np.ndarray,
                           sigma_beta: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate dynamic CAPM beta using Kalman filter.
    
    Model:
        rₜ = αₜ + βₜ rₘₜ + εₜ
        [αₜ]   [1 0] [αₜ₋₁]   [wₐ]
        [βₜ] = [0 1] [βₜ₋₁] + [wᵦ]
    
    Parameters
    ----------
    returns : np.ndarray
        Asset returns
    market_returns : np.ndarray
        Market returns
    sigma_beta : float
        Standard deviation of beta innovations
        
    Returns
    -------
    alpha : np.ndarray
        Time-varying alpha estimates
    beta : np.ndarray
        Time-varying beta estimates
    """
    dlm = DynamicLinearModel(model_type='regression', dim_x=2)
    dlm.fit(returns, market_returns, sigma_state=sigma_beta)
    
    states = dlm.get_states()
    alpha = states[:, 0]
    beta = states[:, 1]
    
    return alpha, beta
