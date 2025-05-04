import pandas as pd
import numpy as np
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

@dataclass
class BacktestConfig:
    """Backtest configuration parameters."""
    start_date: Optional[str] = None  # Start date for backtest
    end_date: Optional[str] = None  # End date for backtest
    delay: int = 1  # Implementation delay (days)
    commission: float = 0.0001  # Transaction cost (bps)
    market_impact: float = 0.0001  # Market impact cost (bps)
    min_liquidity: float = 0.1  # Minimum liquidity ratio
    rebalance_freq: str = 'D'  # Rebalancing frequency (D=daily, W=weekly, M=monthly)

class Backtester:
    """Strategy backtesting engine."""
    
    def __init__(self, config: Optional[BacktestConfig] = None):
        """
        Initialize backtester.
        
        Parameters
        ----------
        config : Optional[BacktestConfig]
            Backtest configuration parameters
        """
        self.config = config or BacktestConfig()
    
    def run_backtest(self,
                    weights: pd.DataFrame,
                    returns: pd.DataFrame,
                    volumes: Optional[pd.DataFrame] = None) -> Dict[str, pd.Series]:
        """
        Run backtest with given weights and returns.
        
        Parameters
        ----------
        weights : pd.DataFrame
            Portfolio weights indexed by date
        returns : pd.DataFrame
            Asset returns indexed by date
        volumes : Optional[pd.DataFrame]
            Asset volumes for liquidity checks
            
        Returns
        -------
        Dict[str, pd.Series]
            Dictionary containing:
            - 'nav': Portfolio NAV series
            - 'returns': Portfolio returns
            - 'positions': Position values
            - 'turnover': Portfolio turnover
            - 'costs': Transaction costs
        """
        # Align dates and assets
        weights, returns = self._align_data(weights, returns)
        
        # Apply implementation delay
        if self.config.delay > 0:
            weights = weights.shift(self.config.delay)
        
        # Resample weights to rebalancing frequency
        weights = self._resample_weights(weights)
        
        # Check liquidity constraints if volumes provided
        if volumes is not None:
            weights = self._apply_liquidity_constraints(weights, volumes)
        
        # Calculate position changes and costs
        position_changes = weights.diff().fillna(0)
        costs = self._calculate_costs(position_changes)
        
        # Calculate portfolio returns
        port_rets = (weights * returns).sum(axis=1) - costs
        
        # Calculate NAV series
        nav = (1 + port_rets).cumprod()
        
        # Calculate positions and turnover
        positions = weights * nav.values.reshape(-1, 1)
        turnover = position_changes.abs().sum(axis=1)
        
        return {
            'nav': nav,
            'returns': port_rets,
            'positions': positions,
            'turnover': turnover,
            'costs': costs
        }
    
    def _align_data(self,
                    weights: pd.DataFrame,
                    returns: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Align weights and returns data."""
        # Get common dates and assets
        common_dates = weights.index.intersection(returns.index)
        common_assets = weights.columns.intersection(returns.columns)
        
        # Apply date range if specified
        if self.config.start_date:
            common_dates = common_dates[common_dates >= self.config.start_date]
        if self.config.end_date:
            common_dates = common_dates[common_dates <= self.config.end_date]
        
        # Subset and align
        weights = weights.loc[common_dates, common_assets]
        returns = returns.loc[common_dates, common_assets]
        
        return weights, returns
    
    def _resample_weights(self, weights: pd.DataFrame) -> pd.DataFrame:
        """Resample weights to specified frequency."""
        if self.config.rebalance_freq == 'D':
            return weights
        
        # Forward fill weights between rebalance dates
        resampled = weights.resample(self.config.rebalance_freq).first()
        return resampled.reindex(weights.index).fillna(method='ffill')
    
    def _apply_liquidity_constraints(self,
                                   weights: pd.DataFrame,
                                   volumes: pd.DataFrame) -> pd.DataFrame:
        """Apply liquidity constraints to weights."""
        # Calculate position sizes relative to volume
        position_ratios = weights.abs() / volumes
        
        # Identify illiquid positions
        illiquid_mask = position_ratios > self.config.min_liquidity
        
        # Scale down illiquid positions
        scale_factors = self.config.min_liquidity / position_ratios
        scale_factors = scale_factors.where(illiquid_mask, 1)
        
        return weights * scale_factors
    
    def _calculate_costs(self, position_changes: pd.DataFrame) -> pd.Series:
        """Calculate transaction costs."""
        # Base commission costs
        commission_costs = position_changes.abs() * self.config.commission
        
        # Market impact costs
        impact_costs = position_changes.abs() * self.config.market_impact
        
        # Total costs
        total_costs = (commission_costs + impact_costs).sum(axis=1)
        
        return total_costs
    
    def get_performance_stats(self, results: Dict[str, pd.Series]) -> Dict[str, float]:
        """
        Calculate performance statistics.
        
        Parameters
        ----------
        results : Dict[str, pd.Series]
            Results from run_backtest
            
        Returns
        -------
        Dict[str, float]
            Performance statistics
        """
        returns = results['returns']
        nav = results['nav']
        turnover = results['turnover']
        
        stats = {}
        
        # Return stats
        stats['total_return'] = nav.iloc[-1] / nav.iloc[0] - 1
        stats['cagr'] = (nav.iloc[-1] / nav.iloc[0]) ** (252/len(nav)) - 1
        stats['volatility'] = returns.std() * np.sqrt(252)
        stats['sharpe'] = stats['cagr'] / stats['volatility']
        
        # Drawdown stats
        rolling_max = nav.expanding().max()
        drawdowns = nav / rolling_max - 1
        stats['max_drawdown'] = drawdowns.min()
        stats['avg_drawdown'] = drawdowns.mean()
        
        # Trading stats
        stats['avg_turnover'] = turnover.mean()
        stats['avg_costs'] = results['costs'].mean()
        
        # Risk stats
        stats['skew'] = returns.skew()
        stats['kurtosis'] = returns.kurtosis()
        stats['var_95'] = returns.quantile(0.05)
        stats['cvar_95'] = returns[returns <= stats['var_95']].mean()
        
        return stats 