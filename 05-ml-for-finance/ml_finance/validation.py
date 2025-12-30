"""
Cross-Validation Methods for Financial Machine Learning

Implements proper validation techniques that prevent lookahead bias.
"""

import numpy as np
from typing import Generator, Tuple, Optional, List


def time_series_split(n_samples: int, n_splits: int = 5,
                     train_size: Optional[int] = None) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
    """
    Time series cross-validation split.
    
    Creates expanding training sets:
    Split 1: Train [0:k], Test [k:k+h]
    Split 2: Train [0:k+h], Test [k+h:k+2h]
    ...
    
    Parameters
    ----------
    n_samples : int
        Total number of samples
    n_splits : int
        Number of splits
    train_size : int, optional
        Minimum training size (default: n_samples / (n_splits + 1))
    
    Yields
    ------
    train_indices : np.ndarray
    test_indices : np.ndarray
    
    Examples
    --------
    >>> for train_idx, test_idx in time_series_split(1000, n_splits=5):
    ...     X_train, y_train = X[train_idx], y[train_idx]
    ...     X_test, y_test = X[test_idx], y[test_idx]
    """
    if train_size is None:
        train_size = n_samples // (n_splits + 1)
    
    test_size = (n_samples - train_size) // n_splits
    
    for i in range(n_splits):
        train_end = train_size + i * test_size
        test_start = train_end
        test_end = min(test_start + test_size, n_samples)
        
        train_indices = np.arange(train_end)
        test_indices = np.arange(test_start, test_end)
        
        yield train_indices, test_indices


def walk_forward_validation(n_samples: int, train_window: int, test_window: int,
                            step_size: Optional[int] = None) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
    """
    Walk-forward (rolling window) validation.
    
    Uses fixed-size training window that rolls forward:
    Split 1: Train [0:w], Test [w:w+h]
    Split 2: Train [s:w+s], Test [w+s:w+s+h]
    ...
    
    Parameters
    ----------
    n_samples : int
        Total number of samples
    train_window : int
        Size of training window
    test_window : int
        Size of test window
    step_size : int, optional
        Step size between windows (default: test_window)
    
    Yields
    ------
    train_indices : np.ndarray
    test_indices : np.ndarray
    
    Examples
    --------
    >>> # 252 day training, 21 day test, step by 21 days
    >>> for train_idx, test_idx in walk_forward_validation(
    ...     n_samples=1000, train_window=252, test_window=21):
    ...     model.fit(X[train_idx], y[train_idx])
    ...     preds = model.predict(X[test_idx])
    """
    if step_size is None:
        step_size = test_window
    
    start = 0
    while start + train_window + test_window <= n_samples:
        train_start = start
        train_end = start + train_window
        test_start = train_end
        test_end = min(test_start + test_window, n_samples)
        
        train_indices = np.arange(train_start, train_end)
        test_indices = np.arange(test_start, test_end)
        
        yield train_indices, test_indices
        
        start += step_size


def purged_kfold(n_samples: int, n_splits: int = 5, 
                 embargo: int = 0) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
    """
    Purged K-Fold cross-validation.
    
    Standard K-Fold with embargo period to prevent leakage.
    Removes training samples too close to test period.
    
    Parameters
    ----------
    n_samples : int
        Total samples
    n_splits : int
        Number of folds
    embargo : int
        Number of samples to remove before/after test set
    
    Yields
    ------
    train_indices : np.ndarray
    test_indices : np.ndarray
    
    Notes
    -----
    Use embargo when features use overlapping information
    (e.g., 20-day returns computed daily overlap for 19 days).
    """
    fold_size = n_samples // n_splits
    
    for i in range(n_splits):
        test_start = i * fold_size
        test_end = (i + 1) * fold_size if i < n_splits - 1 else n_samples
        
        test_indices = np.arange(test_start, test_end)
        
        # Training indices with embargo
        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[test_start:test_end] = False
        
        # Embargo before test
        embargo_start = max(0, test_start - embargo)
        train_mask[embargo_start:test_start] = False
        
        # Embargo after test
        embargo_end = min(n_samples, test_end + embargo)
        train_mask[test_end:embargo_end] = False
        
        train_indices = np.where(train_mask)[0]
        
        yield train_indices, test_indices


def combinatorial_purged_cv(n_samples: int, n_splits: int = 5,
                            n_test_splits: int = 2,
                            embargo: int = 0) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
    """
    Combinatorial Purged Cross-Validation (CPCV).
    
    More thorough than standard K-Fold:
    - Creates C(n_splits, n_test_splits) combinations
    - Each combination uses multiple test folds
    - All with proper purging
    
    Reference: de Prado, "Advances in Financial Machine Learning"
    
    Parameters
    ----------
    n_samples : int
    n_splits : int
        Number of total folds
    n_test_splits : int
        Number of folds to use as test in each combination
    embargo : int
        Embargo period
    """
    from itertools import combinations
    
    fold_size = n_samples // n_splits
    
    # Generate all combinations of test folds
    for test_folds in combinations(range(n_splits), n_test_splits):
        # Test indices
        test_indices_list = []
        for fold in test_folds:
            start = fold * fold_size
            end = (fold + 1) * fold_size if fold < n_splits - 1 else n_samples
            test_indices_list.append(np.arange(start, end))
        
        test_indices = np.concatenate(test_indices_list)
        
        # Training indices with embargo around each test fold
        train_mask = np.ones(n_samples, dtype=bool)
        
        for fold in test_folds:
            start = fold * fold_size
            end = (fold + 1) * fold_size if fold < n_splits - 1 else n_samples
            
            # Remove test period
            train_mask[start:end] = False
            
            # Embargo
            embargo_start = max(0, start - embargo)
            embargo_end = min(n_samples, end + embargo)
            train_mask[embargo_start:start] = False
            train_mask[end:embargo_end] = False
        
        train_indices = np.where(train_mask)[0]
        
        yield train_indices, test_indices


def cross_val_score(model, X: np.ndarray, y: np.ndarray,
                    cv_method: str = 'time_series',
                    n_splits: int = 5,
                    scoring: str = 'r2',
                    **cv_kwargs) -> List[float]:
    """
    Evaluate model using cross-validation.
    
    Parameters
    ----------
    model : object
        Model with fit and predict methods
    X : np.ndarray
        Features
    y : np.ndarray
        Target
    cv_method : str
        'time_series', 'walk_forward', 'purged_kfold', 'cpcv'
    n_splits : int
        Number of splits
    scoring : str
        'r2', 'mse', 'mae', 'sharpe'
    **cv_kwargs
        Additional arguments for CV method
    
    Returns
    -------
    scores : List[float]
        Score for each fold
    """
    n = len(y)
    
    # Select CV method
    if cv_method == 'time_series':
        cv = time_series_split(n, n_splits, **cv_kwargs)
    elif cv_method == 'walk_forward':
        cv = walk_forward_validation(n, **cv_kwargs)
    elif cv_method == 'purged_kfold':
        cv = purged_kfold(n, n_splits, **cv_kwargs)
    elif cv_method == 'cpcv':
        cv = combinatorial_purged_cv(n, n_splits, **cv_kwargs)
    else:
        raise ValueError(f"Unknown CV method: {cv_method}")
    
    scores = []
    
    for train_idx, test_idx in cv:
        # Fit model
        model.fit(X[train_idx], y[train_idx])
        
        # Predict
        y_pred = model.predict(X[test_idx])
        y_test = y[test_idx]
        
        # Score
        if scoring == 'r2':
            ss_res = np.sum((y_test - y_pred) ** 2)
            ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
            score = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        elif scoring == 'mse':
            score = -np.mean((y_test - y_pred) ** 2)  # Negative for consistency
        elif scoring == 'mae':
            score = -np.mean(np.abs(y_test - y_pred))
        elif scoring == 'sharpe':
            # Assume y is returns, compute Sharpe of predictions
            score = np.mean(y_pred * y_test) / (np.std(y_pred * y_test) + 1e-10)
        else:
            raise ValueError(f"Unknown scoring: {scoring}")
        
        scores.append(score)
    
    return scores


def nested_cross_validation(model_class, param_grid: dict,
                            X: np.ndarray, y: np.ndarray,
                            outer_cv: int = 5, inner_cv: int = 3) -> dict:
    """
    Nested cross-validation for hyperparameter tuning.
    
    Outer loop: Model evaluation
    Inner loop: Hyperparameter selection
    
    Prevents overfitting to validation set.
    
    Parameters
    ----------
    model_class : class
        Model class to instantiate
    param_grid : dict
        Hyperparameter grid
    X, y : np.ndarray
        Data
    outer_cv, inner_cv : int
        Number of outer and inner folds
    
    Returns
    -------
    dict
        'scores': Test scores
        'best_params': Best parameters for each outer fold
    """
    from itertools import product
    
    n = len(y)
    
    # Generate parameter combinations
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    param_combinations = list(product(*param_values))
    
    outer_scores = []
    best_params_list = []
    
    for train_idx, test_idx in time_series_split(n, outer_cv):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        
        # Inner CV for hyperparameter selection
        best_inner_score = -np.inf
        best_params = None
        
        for params in param_combinations:
            param_dict = dict(zip(param_names, params))
            
            inner_scores = []
            for inner_train, inner_val in time_series_split(len(y_train), inner_cv):
                model = model_class(**param_dict)
                model.fit(X_train[inner_train], y_train[inner_train])
                
                y_pred = model.predict(X_train[inner_val])
                y_val = y_train[inner_val]
                
                ss_res = np.sum((y_val - y_pred) ** 2)
                ss_tot = np.sum((y_val - np.mean(y_val)) ** 2)
                score = 1 - ss_res / ss_tot if ss_tot > 0 else 0
                inner_scores.append(score)
            
            avg_score = np.mean(inner_scores)
            if avg_score > best_inner_score:
                best_inner_score = avg_score
                best_params = param_dict
        
        # Fit with best params on full training set
        model = model_class(**best_params)
        model.fit(X_train, y_train)
        
        # Evaluate on test set
        y_pred = model.predict(X_test)
        ss_res = np.sum((y_test - y_pred) ** 2)
        ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
        test_score = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        
        outer_scores.append(test_score)
        best_params_list.append(best_params)
    
    return {
        'scores': outer_scores,
        'mean_score': np.mean(outer_scores),
        'std_score': np.std(outer_scores),
        'best_params': best_params_list
    }
