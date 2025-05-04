import pandas as pd
import numpy as np
from typing import Optional, Union, Dict
from .utils import zscore, rank_normalize

def compute_vrp(df: pd.DataFrame,
                rv_window: int = 10,
                iv_window: int = 30,
                zscore_window: Optional[int] = 252,
                min_periods: Optional[int] = None) -> pd.Series:
    """
    Compute volatility risk premium signal.
    
    Parameters
    ----------
    df : pd.DataFrame
        MultiIndex DataFrame with ['date', 'ticker'] and columns:
        - 'dh_pnl': delta-hedged P&L
        - 'iv': implied volatility
    rv_window : int
        Window for realized volatility calculation
    iv_window : int
        Window for smoothing implied volatility
    zscore_window : Optional[int]
        Window for z-scoring the signal
    min_periods : Optional[int]
        Minimum number of observations required
        
    Returns
    -------
    pd.Series
        VRP signal indexed by ['date', 'ticker']
    """
    if min_periods is None:
        min_periods = min(rv_window, iv_window) // 2
    
    # Unstack for calculations
    returns = df['dh_pnl'].unstack()
    iv = df['iv'].unstack()
    
    # Compute realized volatility
    rv = returns.rolling(window=rv_window, min_periods=min_periods).std() * np.sqrt(252)
    
    # Smooth implied volatility
    iv_smooth = iv.rolling(window=iv_window, min_periods=min_periods).mean()
    
    # Compute VRP
    vrp = iv_smooth - rv
    
    # Z-score if window provided
    if zscore_window:
        vrp = zscore(vrp, window=zscore_window)
    else:
        vrp = rank_normalize(vrp)
    
    return vrp.stack()

def compute_term_structure(df: pd.DataFrame,
                         short_window: int = 10,
                         long_window: int = 30,
                         zscore_window: Optional[int] = 252,
                         min_periods: Optional[int] = None) -> pd.Series:
    """
    Compute term structure signal based on IV curve slope.
    
    Parameters
    ----------
    df : pd.DataFrame
        MultiIndex DataFrame with ['date', 'ticker'] and columns:
        - 'iv_short': short-term implied volatility
        - 'iv_long': long-term implied volatility
    short_window : int
        Window for smoothing short-term IV
    long_window : int
        Window for smoothing long-term IV
    zscore_window : Optional[int]
        Window for z-scoring the signal
    min_periods : Optional[int]
        Minimum number of observations required
        
    Returns
    -------
    pd.Series
        Term structure signal indexed by ['date', 'ticker']
    """
    if min_periods is None:
        min_periods = min(short_window, long_window) // 2
    
    # Unstack for calculations
    iv_short = df['iv_short'].unstack()
    iv_long = df['iv_long'].unstack()
    
    # Smooth IVs
    iv_short_smooth = iv_short.rolling(window=short_window, min_periods=min_periods).mean()
    iv_long_smooth = iv_long.rolling(window=long_window, min_periods=min_periods).mean()
    
    # Compute term structure slope
    slope = np.log(iv_long_smooth / iv_short_smooth)
    
    # Z-score if window provided
    if zscore_window:
        slope = zscore(slope, window=zscore_window)
    else:
        slope = rank_normalize(slope)
    
    return slope.stack()

def compute_structure_portfolio(df: pd.DataFrame,
                              signal_type: str = 'vrp',
                              signal_params: Dict[str, Union[int, bool]] = None,
                              long_pct: float = 0.3,
                              short_pct: float = 0.3) -> pd.DataFrame:
    """
    Compute portfolio weights based on volatility structure signals.
    
    Parameters
    ----------
    df : pd.DataFrame
        MultiIndex DataFrame with required columns
    signal_type : str
        Type of structure signal ('vrp' or 'term')
    signal_params : Dict[str, Union[int, bool]]
        Parameters for signal computation
    long_pct : float
        Percentage of tickers to go long
    short_pct : float
        Percentage of tickers to go short
        
    Returns
    -------
    pd.DataFrame
        Portfolio weights indexed by ['date', 'ticker']
    """
    if signal_params is None:
        signal_params = {}
    
    # Compute signal
    if signal_type == 'vrp':
        signal = compute_vrp(df, **signal_params)
    elif signal_type == 'term':
        signal = compute_term_structure(df, **signal_params)
    else:
        raise ValueError(f"Unknown signal type: {signal_type}")
    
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

def compute_delta_signal(df: pd.DataFrame,
                        window: int = 10,
                        zscore_window: Optional[int] = 252,
                        min_periods: Optional[int] = None) -> pd.Series:
    """
    Compute signal based on delta sensitivity and P&L.
    
    Parameters
    ----------
    df : pd.DataFrame
        MultiIndex DataFrame with ['first_pnl_date', 'Symbol'] and columns:
        - 'option.delta$': option delta sensitivity
        - 'total_pnl': total P&L
        - 'hedge_pnl': hedge P&L
    window : int
        Window for signal calculation
    zscore_window : Optional[int]
        Window for z-scoring the signal
    min_periods : Optional[int]
        Minimum number of observations required
        
    Returns
    -------
    pd.Series
        Delta signal indexed by ['first_pnl_date', 'Symbol']
    """
    if min_periods is None:
        min_periods = window // 2
    
    # Unstack for calculations
    delta = df['option.delta$'].unstack()
    total_pnl = df['total_pnl'].unstack()
    hedge_pnl = df['hedge_pnl'].unstack()
    
    # Compute delta-adjusted P&L ratio
    pnl_ratio = (total_pnl / np.abs(delta)).rolling(
        window=window, 
        min_periods=min_periods
    ).mean()
    
    # Compute hedge efficiency
    hedge_efficiency = (hedge_pnl / total_pnl).rolling(
        window=window,
        min_periods=min_periods
    ).mean()
    
    # Combine signals
    signal = pnl_ratio * hedge_efficiency
    
    # Z-score if window provided
    if zscore_window:
        signal = zscore(signal, window=zscore_window)
    else:
        signal = rank_normalize(signal)
    
    return signal.stack()

def compute_gamma_signal(df: pd.DataFrame,
                        window: int = 10,
                        zscore_window: Optional[int] = 252,
                        min_periods: Optional[int] = None) -> pd.Series:
    """
    Compute signal based on gamma exposure and option P&L.
    
    Parameters
    ----------
    df : pd.DataFrame
        MultiIndex DataFrame with ['first_pnl_date', 'Symbol'] and columns:
        - 'option.gamma$': option gamma sensitivity
        - 'option_pnl': option P&L
    window : int
        Window for signal calculation
    zscore_window : Optional[int]
        Window for z-scoring the signal
    min_periods : Optional[int]
        Minimum number of observations required
        
    Returns
    -------
    pd.Series
        Gamma signal indexed by ['first_pnl_date', 'Symbol']
    """
    if min_periods is None:
        min_periods = window // 2
    
    # Unstack for calculations
    gamma = df['option.gamma$'].unstack()
    option_pnl = df['option_pnl'].unstack()
    
    # Compute gamma-adjusted P&L
    gamma_pnl = (option_pnl / np.abs(gamma)).rolling(
        window=window,
        min_periods=min_periods
    ).mean()
    
    # Z-score if window provided
    if zscore_window:
        gamma_pnl = zscore(gamma_pnl, window=zscore_window)
    else:
        gamma_pnl = rank_normalize(gamma_pnl)
    
    return gamma_pnl.stack()

def compute_options_portfolio(df: pd.DataFrame,
                            signal_type: str = 'delta',
                            signal_params: Dict[str, Union[int, bool]] = None,
                            long_pct: float = 0.3,
                            short_pct: float = 0.3) -> pd.DataFrame:
    """
    Compute portfolio weights based on options signals.
    
    Parameters
    ----------
    df : pd.DataFrame
        MultiIndex DataFrame with required columns
    signal_type : str
        Type of signal ('delta' or 'gamma')
    signal_params : Dict[str, Union[int, bool]]
        Parameters for signal computation
    long_pct : float
        Percentage of symbols to go long
    short_pct : float
        Percentage of symbols to go short
        
    Returns
    -------
    pd.DataFrame
        Portfolio weights indexed by ['first_pnl_date', 'Symbol']
    """
    if signal_params is None:
        signal_params = {}
    
    # Compute signal
    if signal_type == 'delta':
        signal = compute_delta_signal(df, **signal_params)
    elif signal_type == 'gamma':
        signal = compute_gamma_signal(df, **signal_params)
    else:
        raise ValueError(f"Unknown signal type: {signal_type}")
    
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