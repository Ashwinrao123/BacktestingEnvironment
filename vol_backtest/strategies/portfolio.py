import pandas as pd
import numpy as np
from typing import Optional, Dict, Union, List
from dataclasses import dataclass

@dataclass
class PortfolioConstraints:
    """Portfolio construction constraints."""
    long_pct: float = 0.3  # Percentage of assets to long
    short_pct: float = 0.3  # Percentage of assets to short
    max_weight: float = 0.02  # Maximum absolute weight per asset
    min_weight: float = 0.0  # Minimum absolute weight for non-zero positions
    net_exposure: float = 0.0  # Target net exposure (-1 to 1)
    gross_exposure: float = 1.0  # Target gross exposure (> 0)
    sector_neutral: bool = False  # Whether to enforce sector neutrality
    min_holdings: int = 10  # Minimum number of holdings

class PortfolioConstructor:
    """Portfolio construction and weight generation."""
    
    def __init__(self, constraints: Optional[PortfolioConstraints] = None):
        """
        Initialize portfolio constructor.
        
        Parameters
        ----------
        constraints : Optional[PortfolioConstraints]
            Portfolio construction constraints
        """
        self.constraints = constraints or PortfolioConstraints()
    
    def construct_weights(self,
                         signal: pd.Series,
                         sector_map: Optional[pd.Series] = None) -> pd.DataFrame:
        """
        Construct portfolio weights from signal.
        
        Parameters
        ----------
        signal : pd.Series
            Signal values indexed by ['date', 'ticker']
        sector_map : Optional[pd.Series]
            Sector mapping for each ticker
            
        Returns
        -------
        pd.DataFrame
            Portfolio weights indexed by ['date', 'ticker']
        """
        # Convert signal to wide format
        signal_wide = signal.unstack()
        
        # Generate raw weights
        if self.constraints.sector_neutral and sector_map is not None:
            weights = self._construct_sector_neutral_weights(signal_wide, sector_map)
        else:
            weights = self._construct_raw_weights(signal_wide)
        
        # Apply weight constraints
        weights = self._apply_weight_constraints(weights)
        
        # Apply exposure constraints
        weights = self._apply_exposure_constraints(weights)
        
        return weights.stack()
    
    def _construct_raw_weights(self, signal: pd.DataFrame) -> pd.DataFrame:
        """Construct raw weights without sector neutrality."""
        weights = pd.DataFrame(0, index=signal.index, columns=signal.columns)
        
        for date in weights.index:
            row = signal.loc[date].dropna()
            if len(row) < self.constraints.min_holdings:
                continue
                
            # Sort signals and determine cutoffs
            n_assets = len(row)
            n_long = int(n_assets * self.constraints.long_pct)
            n_short = int(n_assets * self.constraints.short_pct)
            
            if n_long + n_short == 0:
                continue
                
            # Sort and assign weights
            ranked = row.sort_values(ascending=False)
            long_weights = pd.Series(1/n_long, index=ranked.index[:n_long])
            short_weights = pd.Series(-1/n_short, index=ranked.index[-n_short:])
            
            # Combine weights
            weights.loc[date, long_weights.index] = long_weights
            weights.loc[date, short_weights.index] = short_weights
        
        return weights
    
    def _construct_sector_neutral_weights(self,
                                        signal: pd.DataFrame,
                                        sector_map: pd.Series) -> pd.DataFrame:
        """Construct sector-neutral weights."""
        weights = pd.DataFrame(0, index=signal.index, columns=signal.columns)
        
        for date in weights.index:
            row = signal.loc[date].dropna()
            if len(row) < self.constraints.min_holdings:
                continue
            
            # Group by sector
            sectors = sector_map[row.index]
            grouped = pd.DataFrame({'signal': row, 'sector': sectors}).groupby('sector')
            
            sector_weights = {}
            for sector, group in grouped:
                n_sector = len(group)
                if n_sector < 2:  # Skip sectors with too few stocks
                    continue
                
                # Determine number of positions
                n_long = int(n_sector * self.constraints.long_pct)
                n_short = int(n_sector * self.constraints.short_pct)
                
                if n_long + n_short == 0:
                    continue
                
                # Sort and assign weights
                ranked = group['signal'].sort_values(ascending=False)
                sector_weights[sector] = pd.Series(0, index=ranked.index)
                sector_weights[sector].iloc[:n_long] = 1/n_long
                sector_weights[sector].iloc[-n_short:] = -1/n_short
            
            # Combine sector weights
            if sector_weights:
                combined = pd.concat(sector_weights.values())
                weights.loc[date, combined.index] = combined
        
        return weights
    
    def _apply_weight_constraints(self, weights: pd.DataFrame) -> pd.DataFrame:
        """Apply individual weight constraints."""
        # Apply max weight constraint
        weights = weights.clip(lower=-self.constraints.max_weight,
                             upper=self.constraints.max_weight)
        
        # Apply min weight constraint
        small_mask = weights.abs() < self.constraints.min_weight
        weights[small_mask] = 0
        
        return weights
    
    def _apply_exposure_constraints(self, weights: pd.DataFrame) -> pd.DataFrame:
        """Apply portfolio-level exposure constraints."""
        for date in weights.index:
            row = weights.loc[date]
            if row.abs().sum() == 0:
                continue
            
            # Adjust net exposure
            current_net = row.sum()
            target_net = self.constraints.net_exposure
            if not np.isclose(current_net, target_net):
                row = row - (current_net - target_net) / len(row)
            
            # Adjust gross exposure
            current_gross = row.abs().sum()
            target_gross = self.constraints.gross_exposure
            if not np.isclose(current_gross, target_gross):
                row = row * (target_gross / current_gross)
            
            weights.loc[date] = row
        
        return weights
    
    def get_portfolio_stats(self, weights: pd.DataFrame) -> Dict[str, float]:
        """
        Compute portfolio statistics.
        
        Parameters
        ----------
        weights : pd.DataFrame
            Portfolio weights
            
        Returns
        -------
        Dict[str, float]
            Dictionary of portfolio statistics
        """
        stats = {}
        
        # Basic stats
        stats['n_holdings'] = (weights != 0).sum(axis=1).mean()
        stats['turnover'] = weights.diff().abs().sum(axis=1).mean()
        
        # Exposure stats
        stats['gross_exposure'] = weights.abs().sum(axis=1).mean()
        stats['net_exposure'] = weights.sum(axis=1).mean()
        stats['long_exposure'] = weights[weights > 0].sum(axis=1).mean()
        stats['short_exposure'] = weights[weights < 0].sum(axis=1).mean()
        
        # Weight stats
        stats['max_weight'] = weights.abs().max().max()
        stats['min_weight'] = weights[weights != 0].abs().min().min()
        
        return stats 