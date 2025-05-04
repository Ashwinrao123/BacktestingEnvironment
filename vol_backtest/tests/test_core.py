import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from ..signals.momentum import compute_momentum
from ..signals.structure import compute_vrp, compute_term_structure
from ..strategies.portfolio import PortfolioConstructor, PortfolioConstraints
from ..strategies.backtester import Backtester, BacktestConfig

@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    dates = pd.date_range(start='2020-01-01', end='2020-12-31', freq='B')
    tickers = ['A', 'B', 'C', 'D', 'E']
    
    # Create MultiIndex
    index = pd.MultiIndex.from_product([dates, tickers], names=['date', 'ticker'])
    
    # Generate random returns
    np.random.seed(42)
    returns = pd.Series(np.random.normal(0, 0.02, len(index)), index=index)
    
    # Create DataFrame with required columns
    df = pd.DataFrame({
        'dh_pnl': returns,
        'iv': np.random.uniform(0.2, 0.4, len(index)),
        'iv_short': np.random.uniform(0.2, 0.3, len(index)),
        'iv_long': np.random.uniform(0.3, 0.4, len(index))
    })
    
    return df

def test_momentum_signal(sample_data):
    """Test momentum signal computation."""
    signal = compute_momentum(sample_data, window=5, vol_adjust=True)
    
    assert isinstance(signal, pd.Series)
    assert signal.index.names == ['date', 'ticker']
    assert not signal.isna().all()
    assert len(signal.unique()) > 1

def test_vrp_signal(sample_data):
    """Test VRP signal computation."""
    signal = compute_vrp(sample_data, rv_window=10, iv_window=30)
    
    assert isinstance(signal, pd.Series)
    assert signal.index.names == ['date', 'ticker']
    assert not signal.isna().all()
    assert len(signal.unique()) > 1

def test_term_structure_signal(sample_data):
    """Test term structure signal computation."""
    signal = compute_term_structure(sample_data, short_window=10, long_window=30)
    
    assert isinstance(signal, pd.Series)
    assert signal.index.names == ['date', 'ticker']
    assert not signal.isna().all()
    assert len(signal.unique()) > 1

def test_portfolio_construction():
    """Test portfolio construction."""
    # Create sample signal
    dates = pd.date_range(start='2020-01-01', end='2020-01-10', freq='B')
    tickers = ['A', 'B', 'C', 'D', 'E']
    index = pd.MultiIndex.from_product([dates, tickers], names=['date', 'ticker'])
    signal = pd.Series(np.random.randn(len(index)), index=index)
    
    # Create portfolio constructor
    constraints = PortfolioConstraints(
        long_pct=0.4,
        short_pct=0.4,
        max_weight=0.5
    )
    constructor = PortfolioConstructor(constraints=constraints)
    
    # Generate weights
    weights = constructor.construct_weights(signal)
    
    # Test constraints
    assert isinstance(weights, pd.Series)
    assert weights.index.names == ['date', 'ticker']
    assert weights.abs().max() <= constraints.max_weight
    assert np.isclose(weights.groupby('date').sum(), constraints.net_exposure).all()

def test_backtest():
    """Test backtesting engine."""
    # Create sample data
    dates = pd.date_range(start='2020-01-01', end='2020-12-31', freq='B')
    tickers = ['A', 'B', 'C']
    
    # Create weights and returns
    weights = pd.DataFrame(np.random.uniform(-0.5, 0.5, (len(dates), len(tickers))),
                         index=dates, columns=tickers)
    returns = pd.DataFrame(np.random.normal(0, 0.02, (len(dates), len(tickers))),
                         index=dates, columns=tickers)
    
    # Configure backtester
    config = BacktestConfig(
        delay=1,
        commission=0.0001,
        market_impact=0.0001
    )
    backtester = Backtester(config=config)
    
    # Run backtest
    results = backtester.run_backtest(weights, returns)
    
    # Test results
    assert isinstance(results, dict)
    assert 'nav' in results
    assert 'returns' in results
    assert 'positions' in results
    assert 'turnover' in results
    assert 'costs' in results
    assert len(results['nav']) == len(dates) - config.delay
    
    # Test performance stats
    stats = backtester.get_performance_stats(results)
    assert isinstance(stats, dict)
    assert 'sharpe' in stats
    assert 'max_drawdown' in stats

def test_portfolio_constraints():
    """Test portfolio constraints enforcement."""
    constraints = PortfolioConstraints(
        long_pct=0.3,
        short_pct=0.3,
        max_weight=0.02,
        min_weight=0.005,
        net_exposure=0.0,
        gross_exposure=1.0
    )
    
    # Create sample signal
    dates = pd.date_range(start='2020-01-01', end='2020-01-10', freq='B')
    tickers = list('ABCDEFGHIJ')  # 10 tickers
    index = pd.MultiIndex.from_product([dates, tickers], names=['date', 'ticker'])
    signal = pd.Series(np.random.randn(len(index)), index=index)
    
    # Generate weights
    constructor = PortfolioConstructor(constraints=constraints)
    weights = constructor.construct_weights(signal)
    weights_df = weights.unstack()
    
    # Test constraints
    for date in weights_df.index:
        row = weights_df.loc[date]
        
        # Test max weight constraint
        assert row.abs().max() <= constraints.max_weight
        
        # Test min weight constraint
        assert row[row != 0].abs().min() >= constraints.min_weight
        
        # Test exposure constraints
        assert np.isclose(row.sum(), constraints.net_exposure, atol=1e-10)
        assert np.isclose(row.abs().sum(), constraints.gross_exposure, atol=1e-10)
        
        # Test position count constraints
        n_assets = len(row)
        expected_long = int(n_assets * constraints.long_pct)
        expected_short = int(n_assets * constraints.short_pct)
        assert (row > 0).sum() <= expected_long
        assert (row < 0).sum() <= expected_short

if __name__ == '__main__':
    pytest.main([__file__]) 