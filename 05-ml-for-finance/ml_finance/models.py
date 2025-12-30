"""
Machine Learning Models for Finance

Implementations optimized for financial prediction tasks.
"""

import numpy as np
from typing import Optional, List, Dict, Union, Tuple
from abc import ABC, abstractmethod


class BaseModel(ABC):
    """Abstract base class for ML models."""
    
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'BaseModel':
        """Fit model to training data."""
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        pass
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Compute R² score."""
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - ss_res / ss_tot if ss_tot > 0 else 0


class RidgeRegressor(BaseModel):
    """
    Ridge Regression (L2 regularization)
    
    Minimizes: ||y - Xβ||² + λ||β||²
    
    Solution: β = (X'X + λI)⁻¹X'y
    
    Parameters
    ----------
    alpha : float
        Regularization strength
    fit_intercept : bool
        Whether to fit intercept
    
    Examples
    --------
    >>> model = RidgeRegressor(alpha=1.0)
    >>> model.fit(X_train, y_train)
    >>> predictions = model.predict(X_test)
    """
    
    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True):
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'RidgeRegressor':
        X = np.asarray(X)
        y = np.asarray(y).flatten()
        
        if self.fit_intercept:
            X_mean = np.mean(X, axis=0)
            y_mean = np.mean(y)
            X = X - X_mean
            y = y - y_mean
        
        n, p = X.shape
        
        # (X'X + λI)⁻¹ X'y
        XtX = X.T @ X
        Xty = X.T @ y
        
        I = np.eye(p)
        self.coef_ = np.linalg.solve(XtX + self.alpha * I, Xty)
        
        if self.fit_intercept:
            self.intercept_ = y_mean - X_mean @ self.coef_
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        return X @ self.coef_ + self.intercept_


class LassoRegressor(BaseModel):
    """
    Lasso Regression (L1 regularization)
    
    Minimizes: (1/2n)||y - Xβ||² + λ||β||₁
    
    Uses coordinate descent algorithm.
    
    Parameters
    ----------
    alpha : float
        Regularization strength
    max_iter : int
        Maximum iterations for coordinate descent
    tol : float
        Convergence tolerance
    """
    
    def __init__(self, alpha: float = 1.0, max_iter: int = 1000, 
                 tol: float = 1e-4, fit_intercept: bool = True):
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.fit_intercept = fit_intercept
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        
    def _soft_threshold(self, x: float, lambda_: float) -> float:
        """Soft thresholding operator."""
        if x > lambda_:
            return x - lambda_
        elif x < -lambda_:
            return x + lambda_
        else:
            return 0.0
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LassoRegressor':
        X = np.asarray(X)
        y = np.asarray(y).flatten()
        
        if self.fit_intercept:
            X_mean = np.mean(X, axis=0)
            y_mean = np.mean(y)
            X = X - X_mean
            y = y - y_mean
        
        n, p = X.shape
        
        # Initialize
        beta = np.zeros(p)
        
        # Precompute X'X diagonal
        X_col_sq = np.sum(X ** 2, axis=0)
        
        # Coordinate descent
        for iteration in range(self.max_iter):
            beta_old = beta.copy()
            
            for j in range(p):
                # Compute partial residual
                r_j = y - X @ beta + X[:, j] * beta[j]
                
                # Update
                rho_j = X[:, j] @ r_j
                
                if X_col_sq[j] > 0:
                    beta[j] = self._soft_threshold(rho_j, n * self.alpha) / X_col_sq[j]
                else:
                    beta[j] = 0.0
            
            # Check convergence
            if np.max(np.abs(beta - beta_old)) < self.tol:
                break
        
        self.coef_ = beta
        
        if self.fit_intercept:
            self.intercept_ = y_mean - X_mean @ self.coef_
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        return X @ self.coef_ + self.intercept_


class ElasticNetRegressor(BaseModel):
    """
    Elastic Net (L1 + L2 regularization)
    
    Minimizes: (1/2n)||y - Xβ||² + λ₁||β||₁ + λ₂||β||²
    
    Parameters
    ----------
    alpha : float
        Overall regularization strength
    l1_ratio : float
        Mix between L1 and L2 (0 = Ridge, 1 = Lasso)
    """
    
    def __init__(self, alpha: float = 1.0, l1_ratio: float = 0.5,
                 max_iter: int = 1000, tol: float = 1e-4):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.tol = tol
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'ElasticNetRegressor':
        X = np.asarray(X)
        y = np.asarray(y).flatten()
        
        X_mean = np.mean(X, axis=0)
        y_mean = np.mean(y)
        X = X - X_mean
        y = y - y_mean
        
        n, p = X.shape
        
        l1_penalty = self.alpha * self.l1_ratio
        l2_penalty = self.alpha * (1 - self.l1_ratio)
        
        beta = np.zeros(p)
        X_col_sq = np.sum(X ** 2, axis=0) + n * l2_penalty
        
        for iteration in range(self.max_iter):
            beta_old = beta.copy()
            
            for j in range(p):
                r_j = y - X @ beta + X[:, j] * beta[j]
                rho_j = X[:, j] @ r_j
                
                # Soft threshold with L2 adjustment
                if X_col_sq[j] > 0:
                    threshold = n * l1_penalty
                    if rho_j > threshold:
                        beta[j] = (rho_j - threshold) / X_col_sq[j]
                    elif rho_j < -threshold:
                        beta[j] = (rho_j + threshold) / X_col_sq[j]
                    else:
                        beta[j] = 0.0
            
            if np.max(np.abs(beta - beta_old)) < self.tol:
                break
        
        self.coef_ = beta
        self.intercept_ = y_mean - X_mean @ self.coef_
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        return X @ self.coef_ + self.intercept_


class DecisionTree:
    """
    Simple Decision Tree for regression.
    
    Used as base learner for Random Forest and Gradient Boosting.
    """
    
    def __init__(self, max_depth: int = 5, min_samples_split: int = 10,
                 min_samples_leaf: int = 5):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.tree_ = None
        
    def _mse(self, y: np.ndarray) -> float:
        """Mean squared error (variance)."""
        return np.var(y) if len(y) > 0 else 0
    
    def _find_best_split(self, X: np.ndarray, y: np.ndarray) -> Tuple[int, float, float]:
        """Find best split for a node."""
        n, p = X.shape
        best_mse = float('inf')
        best_feature = 0
        best_threshold = 0.0
        
        for feature in range(p):
            thresholds = np.unique(X[:, feature])
            
            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask
                
                n_left = np.sum(left_mask)
                n_right = np.sum(right_mask)
                
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                
                mse = (n_left * self._mse(y[left_mask]) + 
                       n_right * self._mse(y[right_mask])) / n
                
                if mse < best_mse:
                    best_mse = mse
                    best_feature = feature
                    best_threshold = threshold
        
        return best_feature, best_threshold, best_mse
    
    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> dict:
        """Recursively build tree."""
        n = len(y)
        
        # Leaf conditions
        if depth >= self.max_depth or n < self.min_samples_split:
            return {'value': np.mean(y)}
        
        feature, threshold, mse = self._find_best_split(X, y)
        
        # No valid split found
        if mse == float('inf'):
            return {'value': np.mean(y)}
        
        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask
        
        return {
            'feature': feature,
            'threshold': threshold,
            'left': self._build_tree(X[left_mask], y[left_mask], depth + 1),
            'right': self._build_tree(X[right_mask], y[right_mask], depth + 1)
        }
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'DecisionTree':
        X = np.asarray(X)
        y = np.asarray(y).flatten()
        self.tree_ = self._build_tree(X, y, 0)
        return self
    
    def _predict_one(self, x: np.ndarray, node: dict) -> float:
        """Predict for single sample."""
        if 'value' in node:
            return node['value']
        
        if x[node['feature']] <= node['threshold']:
            return self._predict_one(x, node['left'])
        else:
            return self._predict_one(x, node['right'])
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        return np.array([self._predict_one(x, self.tree_) for x in X])


class RandomForestPredictor(BaseModel):
    """
    Random Forest for regression.
    
    Ensemble of decision trees with:
    - Bootstrap sampling
    - Random feature selection at each split
    
    Parameters
    ----------
    n_estimators : int
        Number of trees
    max_depth : int
        Maximum tree depth
    max_features : float or int
        Features to consider at each split
    """
    
    def __init__(self, n_estimators: int = 100, max_depth: int = 10,
                 max_features: Union[int, float, str] = 'sqrt',
                 min_samples_split: int = 10, min_samples_leaf: int = 5,
                 random_state: Optional[int] = None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        
        self.trees_: List[DecisionTree] = []
        self.feature_importances_: Optional[np.ndarray] = None
        
    def _get_n_features(self, p: int) -> int:
        """Determine number of features to sample."""
        if isinstance(self.max_features, int):
            return min(self.max_features, p)
        elif isinstance(self.max_features, float):
            return max(1, int(self.max_features * p))
        elif self.max_features == 'sqrt':
            return max(1, int(np.sqrt(p)))
        elif self.max_features == 'log2':
            return max(1, int(np.log2(p)))
        else:
            return p
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'RandomForestPredictor':
        X = np.asarray(X)
        y = np.asarray(y).flatten()
        n, p = X.shape
        
        rng = np.random.RandomState(self.random_state)
        n_features_sample = self._get_n_features(p)
        
        self.trees_ = []
        
        for i in range(self.n_estimators):
            # Bootstrap sample
            indices = rng.choice(n, n, replace=True)
            X_boot = X[indices]
            y_boot = y[indices]
            
            # Random feature subset
            features = rng.choice(p, n_features_sample, replace=False)
            X_boot = X_boot[:, features]
            
            # Train tree
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf
            )
            tree.fit(X_boot, y_boot)
            tree.features_ = features  # Store feature indices
            
            self.trees_.append(tree)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        
        predictions = np.zeros((len(X), len(self.trees_)))
        
        for i, tree in enumerate(self.trees_):
            X_subset = X[:, tree.features_]
            predictions[:, i] = tree.predict(X_subset)
        
        return np.mean(predictions, axis=1)


class GradientBoostingPredictor(BaseModel):
    """
    Gradient Boosting for regression.
    
    Sequentially fits trees to residuals:
    F_m(x) = F_{m-1}(x) + η * h_m(x)
    
    Parameters
    ----------
    n_estimators : int
        Number of boosting stages
    learning_rate : float
        Shrinkage parameter η
    max_depth : int
        Maximum tree depth
    """
    
    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1,
                 max_depth: int = 3, min_samples_split: int = 10,
                 subsample: float = 1.0, random_state: Optional[int] = None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.subsample = subsample
        self.random_state = random_state
        
        self.trees_: List[DecisionTree] = []
        self.init_prediction_: float = 0.0
        self.feature_importances_: Optional[np.ndarray] = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'GradientBoostingPredictor':
        X = np.asarray(X)
        y = np.asarray(y).flatten()
        n = len(y)
        
        rng = np.random.RandomState(self.random_state)
        
        # Initialize with mean
        self.init_prediction_ = np.mean(y)
        F = np.full(n, self.init_prediction_)
        
        self.trees_ = []
        
        for m in range(self.n_estimators):
            # Negative gradient (residuals for MSE loss)
            residuals = y - F
            
            # Subsample
            if self.subsample < 1.0:
                n_sample = int(n * self.subsample)
                indices = rng.choice(n, n_sample, replace=False)
                X_sample = X[indices]
                r_sample = residuals[indices]
            else:
                X_sample = X
                r_sample = residuals
            
            # Fit tree to residuals
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split
            )
            tree.fit(X_sample, r_sample)
            
            # Update predictions
            F += self.learning_rate * tree.predict(X)
            
            self.trees_.append(tree)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        
        F = np.full(len(X), self.init_prediction_)
        
        for tree in self.trees_:
            F += self.learning_rate * tree.predict(X)
        
        return F
    
    def staged_predict(self, X: np.ndarray) -> np.ndarray:
        """Predictions at each stage (for learning curves)."""
        X = np.asarray(X)
        n = len(X)
        
        staged_preds = np.zeros((len(self.trees_) + 1, n))
        staged_preds[0] = self.init_prediction_
        
        F = np.full(n, self.init_prediction_)
        
        for i, tree in enumerate(self.trees_):
            F += self.learning_rate * tree.predict(X)
            staged_preds[i + 1] = F.copy()
        
        return staged_preds
