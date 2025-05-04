import pandas as pd
import numpy as np
from typing import Optional, Union, Dict
from .utils import zscore, rank_normalize

def compute_momentum(df: pd.DataFrame,
                    window: int = 5,
                    vol_adjust: bool = True,
                    zscore_window: Optional[int] = 252,
                    min_periods: Optional[int] = None) -> pd.Series:
    """
    Compute momentum signal based on rolling returns.
    
    Parameters
    ----------
    df : pd.DataFrame
        MultiIndex DataFrame with ['date', 'ticker'] and 'dh_pnl' column
    window : int
        Lookback window for momentum calculation
    vol_adjust : bool
        Whether to volatility-adjust the returns
    zscore_window : Optional[int]
        Window for z-scoring the signal, None for cross-sectional only
    min_periods : Optional[int]
        Minimum number of observations required for calculation
        
    Returns
    -------
    pd.Series
        Momentum signal indexed by ['date', 'ticker']
    """
    if min_periods is None:
        min_periods = window // 2
        
    # Unstack to get ticker columns
    returns = df['dh_pnl'].unstack()
    
    # Compute rolling returns
    rolling_rets = returns.rolling(window=window, min_periods=min_periods).sum()
    
    if vol_adjust:
        # Compute rolling volatility
        rolling_vol = returns.rolling(window=window, min_periods=min_periods).std()
        # Volatility adjust the returns (avoid div by zero)
        rolling_rets = rolling_rets / (rolling_vol + 1e-8)
    
    # Z-score if window provided
    if zscore_window:
        rolling_rets = zscore(rolling_rets, window=zscore_window)
    else:
        # Cross-sectional normalization
        rolling_rets = rank_normalize(rolling_rets)
        
    # Stack back to MultiIndex
    return rolling_rets.stack()

def compute_momentum_reversal(df: pd.DataFrame,
                            fast_window: int = 5,
                            slow_window: int = 20,
                            vol_adjust: bool = True) -> pd.Series:
    """
    Compute momentum-reversal signal combining fast and slow momentum.
    
    Parameters
    ----------
    df : pd.DataFrame
        MultiIndex DataFrame with ['date', 'ticker'] and 'dh_pnl' column
    fast_window : int
        Lookback window for fast momentum (reversal)
    slow_window : int
        Lookback window for slow momentum (trend)
    vol_adjust : bool
        Whether to volatility-adjust the returns
        
    Returns
    -------
    pd.Series
        Combined momentum signal indexed by ['date', 'ticker']
    """
    # Compute fast and slow momentum
    fast_mom = compute_momentum(df, window=fast_window, vol_adjust=vol_adjust)
    slow_mom = compute_momentum(df, window=slow_window, vol_adjust=vol_adjust)
    
    # Combine signals (reverse the fast momentum)
    combined = -1 * fast_mom + slow_mom
    
    # Normalize the combined signal
    return rank_normalize(combined.unstack()).stack()

def compute_momentum_portfolio(df: pd.DataFrame,
                             signal_params: Dict[str, Union[int, bool]],
                             long_pct: float = 0.3,
                             short_pct: float = 0.3) -> pd.DataFrame:
    """
    Compute momentum portfolio weights.
    
    Parameters
    ----------
    df : pd.DataFrame
        MultiIndex DataFrame with ['date', 'ticker'] and 'dh_pnl' column
    signal_params : Dict
        Parameters for momentum signal computation
    long_pct : float
        Percentage of tickers to go long
    short_pct : float
        Percentage of tickers to go short
        
    Returns
    -------
    pd.DataFrame
        Portfolio weights indexed by ['date', 'ticker']
    """
    # Compute momentum signal
    signal = compute_momentum(df, **signal_params)
    
    # Convert to weights
    weights = signal.unstack()
    
    # For each date, zero out middle securities
    def get_portfolio_weights(row):
        n_assets = len(row.dropna())
        n_long = int(n_assets * long_pct)
        n_short = int(n_assets * short_pct)
        
        # Sort and rank
        ranked = row.sort_values(ascending=False)
        weights = pd.Series(0, index=ranked.index)
        
        # Assign equal weights to top/bottom percentiles
        weights.iloc[:n_long] = 1 / n_long
        weights.iloc[-n_short:] = -1 / n_short
        
        return weights
    
    portfolio_weights = weights.apply(get_portfolio_weights, axis=1)
    
    return portfolio_weights.stack() 