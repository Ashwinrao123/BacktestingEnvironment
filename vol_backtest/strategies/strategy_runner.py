import pandas as pd
import numpy as np
from typing import Dict, Optional, Any
from pathlib import Path
import json
import logging
from datetime import datetime

from ..signals.registry import signal_registry
from .portfolio import PortfolioConstructor, PortfolioConstraints
from .backtester import Backtester, BacktestConfig

logger = logging.getLogger(__name__)

class StrategyRunner:
    """Orchestrates the strategy backtesting process."""
    
    def __init__(self,
                 data_dir: str = 'data/cleaned',
                 output_dir: str = 'outputs/results'):
        """
        Initialize strategy runner.
        
        Parameters
        ----------
        data_dir : str
            Directory containing cleaned data
        output_dir : str
            Directory for saving results
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        
        # Create output directory if it doesn't exist
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def run_strategy(self,
                    signal_name: str,
                    signal_params: Optional[Dict[str, Any]] = None,
                    portfolio_constraints: Optional[PortfolioConstraints] = None,
                    backtest_config: Optional[BacktestConfig] = None,
                    strategy_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Run complete strategy backtest.
        
        Parameters
        ----------
        signal_name : str
            Name of signal from registry
        signal_params : Optional[Dict[str, Any]]
            Parameters for signal computation
        portfolio_constraints : Optional[PortfolioConstraints]
            Portfolio construction constraints
        backtest_config : Optional[BacktestConfig]
            Backtest configuration
        strategy_id : Optional[str]
            Unique identifier for the strategy run
            
        Returns
        -------
        Dict[str, Any]
            Strategy results and metadata
        """
        # Generate strategy ID if not provided
        if strategy_id is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            strategy_id = f"{signal_name}_{timestamp}"
        
        # Load data
        data = self._load_data()
        
        # Get signal configuration
        signal_config = signal_registry.get_signal(signal_name)
        if signal_params:
            signal_config['params'].update(signal_params)
        
        # Compute signal
        logger.info(f"Computing signal: {signal_name}")
        signal = signal_config['func'](data, **signal_config['params'])
        
        # Construct portfolio
        logger.info("Constructing portfolio")
        portfolio = PortfolioConstructor(constraints=portfolio_constraints)
        weights = portfolio.construct_weights(signal)
        
        # Run backtest
        logger.info("Running backtest")
        backtester = Backtester(config=backtest_config)
        backtest_results = backtester.run_backtest(
            weights=weights.unstack(),
            returns=data['dh_pnl'].unstack()
        )
        
        # Compute statistics
        portfolio_stats = portfolio.get_portfolio_stats(weights.unstack())
        performance_stats = backtester.get_performance_stats(backtest_results)
        
        # Prepare results
        results = {
            'strategy_id': strategy_id,
            'signal_name': signal_name,
            'signal_params': signal_config['params'],
            'portfolio_constraints': portfolio_constraints.__dict__ if portfolio_constraints else None,
            'backtest_config': backtest_config.__dict__ if backtest_config else None,
            'portfolio_stats': portfolio_stats,
            'performance_stats': performance_stats,
            'timestamp': datetime.now().isoformat()
        }
        
        # Save results
        self._save_results(strategy_id, results, backtest_results)
        
        return results
    
    def _load_data(self) -> pd.DataFrame:
        """Load cleaned data."""
        # Load main data file
        data_file = self.data_dir / 'cleaned_data.parquet'
        if not data_file.exists():
            raise FileNotFoundError(f"Data file not found: {data_file}")
        
        return pd.read_parquet(data_file)
    
    def _save_results(self,
                     strategy_id: str,
                     results: Dict[str, Any],
                     backtest_results: Dict[str, pd.Series]):
        """Save strategy results and metadata."""
        # Create strategy directory
        strategy_dir = self.output_dir / strategy_id
        strategy_dir.mkdir(parents=True, exist_ok=True)
        
        # Save metadata
        with open(strategy_dir / 'metadata.json', 'w') as f:
            json.dump(results, f, indent=4, default=str)
        
        # Save time series data
        for name, series in backtest_results.items():
            if isinstance(series, pd.Series):
                series.to_csv(strategy_dir / f'{name}.csv')
            elif isinstance(series, pd.DataFrame):
                series.to_parquet(strategy_dir / f'{name}.parquet')
        
        logger.info(f"Results saved to {strategy_dir}")
    
    def load_results(self, strategy_id: str) -> Dict[str, Any]:
        """
        Load saved strategy results.
        
        Parameters
        ----------
        strategy_id : str
            Strategy identifier
            
        Returns
        -------
        Dict[str, Any]
            Strategy results and time series data
        """
        strategy_dir = self.output_dir / strategy_id
        if not strategy_dir.exists():
            raise FileNotFoundError(f"Strategy results not found: {strategy_id}")
        
        # Load metadata
        with open(strategy_dir / 'metadata.json', 'r') as f:
            results = json.load(f)
        
        # Load time series data
        for file in strategy_dir.glob('*.csv'):
            name = file.stem
            results[name] = pd.read_csv(file, index_col=0, parse_dates=True)
        
        for file in strategy_dir.glob('*.parquet'):
            name = file.stem
            results[name] = pd.read_parquet(file)
        
        return results
    
    def compare_strategies(self,
                         strategy_ids: list,
                         metrics: Optional[list] = None) -> pd.DataFrame:
        """
        Compare multiple strategy results.
        
        Parameters
        ----------
        strategy_ids : list
            List of strategy identifiers to compare
        metrics : Optional[list]
            List of metrics to compare, if None use all
            
        Returns
        -------
        pd.DataFrame
            Comparison of strategy metrics
        """
        results = []
        for strategy_id in strategy_ids:
            strategy_results = self.load_results(strategy_id)
            
            # Extract relevant metrics
            metrics_dict = {
                **strategy_results['performance_stats'],
                **strategy_results['portfolio_stats']
            }
            
            # Filter metrics if specified
            if metrics:
                metrics_dict = {k: v for k, v in metrics_dict.items() if k in metrics}
            
            metrics_dict['strategy_id'] = strategy_id
            results.append(metrics_dict)
        
        return pd.DataFrame(results).set_index('strategy_id') 