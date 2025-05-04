import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Union
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataCleaner:
    def __init__(self, 
                 raw_dir: str = 'data/raw',
                 cleaned_dir: str = 'data/cleaned',
                 meta_dir: str = 'data/meta'):
        """Initialize data cleaner with directory paths."""
        self.raw_dir = Path(raw_dir)
        self.cleaned_dir = Path(cleaned_dir)
        self.meta_dir = Path(meta_dir)
        
        # Create directories if they don't exist
        for dir_path in [self.raw_dir, self.cleaned_dir, self.meta_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

    def load_raw_data(self, filename: str) -> pd.DataFrame:
        """Load raw data file."""
        file_path = self.raw_dir / filename
        if file_path.suffix == '.parquet':
            df = pd.read_parquet(file_path)
        else:
            df = pd.read_csv(file_path)
        
        # Convert date columns to datetime
        date_columns = ['first_pnl_date', 'last_onl_date', 'strike_date', 'option_expiry']
        for col in date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col])
        
        return df

    def validate_data(self, df: pd.DataFrame) -> bool:
        """Validate data format and contents."""
        required_cols = [
            'Symbol', 'hedge_pnl', 'option_pnl', 'total_pnl',
            'first_pnl_date', 'option_expiry', 'strike_date',
            'delta_strike', 'option.delta$'
        ]
        
        # Check required columns
        if not all(col in df.columns for col in required_cols):
            missing = set(required_cols) - set(df.columns)
            logger.error(f"Missing required columns: {missing}")
            return False
        
        # Check data types
        date_cols = ['first_pnl_date', 'last_onl_date', 'strike_date', 'option_expiry']
        for col in date_cols:
            if col in df.columns and not pd.api.types.is_datetime64_any_dtype(df[col]):
                logger.error(f"{col} column must be datetime")
                return False
            
        numeric_cols = ['hedge_pnl', 'option_pnl', 'total_pnl', 'delta_strike', 
                       'option.delta$', 'option.gamma$', 'option.vega$']
        for col in numeric_cols:
            if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
                logger.error(f"{col} column must be numeric")
                return False
        
        return True

    def clean_data(self, 
                  df: pd.DataFrame,
                  winsorize_pct: float = 0.01,
                  min_days: int = 20) -> pd.DataFrame:
        """Clean and process the data."""
        # Create a copy to avoid modifying original
        df = df.copy()
        
        # Set index
        df = df.set_index(['first_pnl_date', 'Symbol'])
        
        # Winsorize PnL columns
        pnl_cols = ['hedge_pnl', 'option_pnl', 'total_pnl']
        for col in pnl_cols:
            if col in df.columns:
                df[col] = self._winsorize_series(df[col], winsorize_pct)
        
        # Filter symbols with sufficient history
        symbol_counts = df.groupby('Symbol').size()
        valid_symbols = symbol_counts[symbol_counts >= min_days].index
        df = df[df.index.get_level_values('Symbol').isin(valid_symbols)]
        
        # Calculate time-based features
        df['dte'] = (df['option_expiry'] - df['strike_date']).dt.days
        df['time_to_expiry'] = (df['option_expiry'] - df['first_pnl_date']).dt.days
        
        # Forward fill missing values (up to 5 days)
        df = df.unstack().fillna(method='ffill', limit=5).stack()
        
        return df

    @staticmethod
    def _winsorize_series(series: pd.Series, winsorize_pct: float) -> pd.Series:
        """Winsorize a series at the specified percentile."""
        lower = series.quantile(winsorize_pct)
        upper = series.quantile(1 - winsorize_pct)
        return series.clip(lower=lower, upper=upper)

    def save_cleaned_data(self, 
                         df: pd.DataFrame,
                         filename: str,
                         format: str = 'parquet') -> None:
        """Save cleaned data to file."""
        file_path = self.cleaned_dir / filename
        
        if format == 'parquet':
            df.to_parquet(file_path.with_suffix('.parquet'))
        else:
            df.to_csv(file_path.with_suffix('.csv'))
        
        logger.info(f"Saved cleaned data to {file_path}")

    def compute_coverage_stats(self, df: pd.DataFrame) -> Dict[str, float]:
        """Compute data coverage statistics."""
        stats = {
            'n_symbols': df.index.get_level_values('Symbol').nunique(),
            'start_date': df.index.get_level_values('first_pnl_date').min(),
            'end_date': df.index.get_level_values('first_pnl_date').max(),
            'avg_dte': df['dte'].mean(),
            'avg_delta_strike': df['delta_strike'].mean(),
            'total_observations': len(df),
            'missing_pnl_pct': df['total_pnl'].isna().mean() * 100
        }
        return stats

def clean_data(input_file: str,
               output_file: Optional[str] = None,
               **kwargs) -> Union[pd.DataFrame, None]:
    """Main function to clean data."""
    cleaner = DataCleaner()
    
    # Load data
    df = cleaner.load_raw_data(input_file)
    
    # Validate
    if not cleaner.validate_data(df):
        logger.error("Data validation failed")
        return None
    
    # Clean
    cleaned_df = cleaner.clean_data(df, **kwargs)
    
    # Save if output file specified
    if output_file:
        cleaner.save_cleaned_data(cleaned_df, output_file)
        
    # Log coverage stats
    stats = cleaner.compute_coverage_stats(cleaned_df)
    logger.info(f"Data coverage stats: {stats}")
    
    return cleaned_df 