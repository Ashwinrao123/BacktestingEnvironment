import pandas as pd
import numpy as np
from typing import Optional, Union

def zscore(data: Union[pd.Series, pd.DataFrame],
           window: Optional[int] = None,
           min_periods: Optional[int] = None) -> Union[pd.Series, pd.DataFrame]:
    """
    Compute rolling z-score of data.
    
    Parameters
    ----------
    data : Union[pd.Series, pd.DataFrame]
        Input data
    window : Optional[int]
        Rolling window for z-score calculation
        If None, compute full-sample z-score
    min_periods : Optional[int]
        Minimum periods required for calculation
        
    Returns
    -------
    Union[pd.Series, pd.DataFrame]
        Z-scored data
    """
    if window is None:
        # Full sample z-score
        return (data - data.mean()) / (data.std() + 1e-8)
    
    if min_periods is None:
        min_periods = window // 2
        
    # Compute rolling mean and std
    rolling_mean = data.rolling(window=window, min_periods=min_periods).mean()
    rolling_std = data.rolling(window=window, min_periods=min_periods).std()
    
    # Compute z-score
    return (data - rolling_mean) / (rolling_std + 1e-8)

def rank_normalize(data: Union[pd.Series, pd.DataFrame],
                  pct: bool = True) -> Union[pd.Series, pd.DataFrame]:
    """
    Convert data to cross-sectional ranks.
    
    Parameters
    ----------
    data : Union[pd.Series, pd.DataFrame]
        Input data
    pct : bool
        If True, return percentile ranks in [0, 1]
        If False, return integer ranks
        
    Returns
    -------
    Union[pd.Series, pd.DataFrame]
        Ranked data
    """
    if isinstance(data, pd.Series):
        return data.rank(pct=pct)
    
    # For DataFrame, rank within each row
    return data.rank(axis=1, pct=pct)

def neutralize(data: pd.DataFrame,
               factors: pd.DataFrame,
               groupby: Optional[pd.Series] = None) -> pd.DataFrame:
    """
    Neutralize data against factors, optionally within groups.
    
    Parameters
    ----------
    data : pd.DataFrame
        Data to neutralize
    factors : pd.DataFrame
        Factors to neutralize against
    groupby : Optional[pd.Series]
        Optional grouping variable for within-group neutralization
        
    Returns
    -------
    pd.DataFrame
        Neutralized data
    """
    if groupby is None:
        # Full sample neutralization
        return _neutralize_single(data, factors)
    
    # Within-group neutralization
    groups = data.groupby(groupby)
    factor_groups = factors.groupby(groupby)
    
    results = []
    for name in groups.groups:
        group_data = groups.get_group(name)
        group_factors = factor_groups.get_group(name)
        results.append(_neutralize_single(group_data, group_factors))
    
    return pd.concat(results)

def _neutralize_single(data: pd.DataFrame,
                      factors: pd.DataFrame) -> pd.DataFrame:
    """Helper function for single-group neutralization."""
    # Add constant
    X = pd.concat([pd.Series(1, index=factors.index), factors], axis=1)
    
    # Fit regression
    beta = np.linalg.pinv(X.T @ X) @ X.T @ data
    
    # Return residuals
    return data - X @ beta

def winsorize(data: Union[pd.Series, pd.DataFrame],
              limits: tuple = (0.01, 0.01),
              axis: int = 0) -> Union[pd.Series, pd.DataFrame]:
    """
    Winsorize data at specified quantiles.
    
    Parameters
    ----------
    data : Union[pd.Series, pd.DataFrame]
        Input data
    limits : tuple
        (lower, upper) percentiles to winsorize at
    axis : int
        Axis along which to winsorize (0=rows, 1=columns)
        
    Returns
    -------
    Union[pd.Series, pd.DataFrame]
        Winsorized data
    """
    if isinstance(data, pd.Series):
        return _winsorize_single(data, limits)
    
    # For DataFrame, apply along specified axis
    if axis == 0:
        return data.apply(_winsorize_single, args=(limits,))
    return data.T.apply(_winsorize_single, args=(limits,)).T

def _winsorize_single(series: pd.Series,
                     limits: tuple) -> pd.Series:
    """Helper function for single-series winsorization."""
    lower = series.quantile(limits[0])
    upper = series.quantile(1 - limits[1])
    return series.clip(lower=lower, upper=upper) 