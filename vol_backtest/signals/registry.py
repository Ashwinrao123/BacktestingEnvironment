from typing import Dict, Any, Callable
from .momentum import compute_momentum, compute_momentum_reversal
from .structure import compute_vrp, compute_term_structure  # These will be implemented later

class SignalRegistry:
    """Registry for signal computation functions and their configurations."""
    
    def __init__(self):
        self._signals: Dict[str, Dict[str, Any]] = {}
        self._register_default_signals()
    
    def _register_default_signals(self):
        """Register default signal configurations."""
        self.register_signal(
            name='mom_5',
            func=compute_momentum,
            params={'window': 5, 'vol_adjust': True},
            description='5-day momentum signal',
            category='momentum',
            version='1.0'
        )
        
        self.register_signal(
            name='mom_20',
            func=compute_momentum,
            params={'window': 20, 'vol_adjust': True},
            description='20-day momentum signal',
            category='momentum',
            version='1.0'
        )
        
        self.register_signal(
            name='mom_reversal',
            func=compute_momentum_reversal,
            params={'fast_window': 5, 'slow_window': 20},
            description='Momentum-reversal combination signal',
            category='momentum',
            version='1.0'
        )
        
        # Structure signals will be added when implemented
        self.register_signal(
            name='vrp',
            func=compute_vrp,
            params={'rv_window': 10, 'iv_window': 30},
            description='Volatility risk premium signal',
            category='structure',
            version='1.0'
        )
        
        self.register_signal(
            name='term',
            func=compute_term_structure,
            params={'short_window': 10, 'long_window': 30},
            description='Term structure signal',
            category='structure',
            version='1.0'
        )
    
    def register_signal(self,
                       name: str,
                       func: Callable,
                       params: Dict[str, Any],
                       description: str,
                       category: str,
                       version: str = '1.0'):
        """
        Register a new signal configuration.
        
        Parameters
        ----------
        name : str
            Unique identifier for the signal
        func : Callable
            Function that computes the signal
        params : Dict[str, Any]
            Parameters for the signal computation
        description : str
            Description of the signal
        category : str
            Signal category (e.g., 'momentum', 'structure')
        version : str
            Signal version
        """
        if name in self._signals:
            raise ValueError(f"Signal {name} already registered")
            
        self._signals[name] = {
            'func': func,
            'params': params,
            'description': description,
            'category': category,
            'version': version
        }
    
    def get_signal(self, name: str) -> Dict[str, Any]:
        """
        Get signal configuration by name.
        
        Parameters
        ----------
        name : str
            Signal identifier
            
        Returns
        -------
        Dict[str, Any]
            Signal configuration
        """
        if name not in self._signals:
            raise KeyError(f"Signal {name} not found in registry")
        return self._signals[name]
    
    def list_signals(self, category: str = None) -> Dict[str, Dict[str, Any]]:
        """
        List all registered signals, optionally filtered by category.
        
        Parameters
        ----------
        category : str, optional
            Filter signals by category
            
        Returns
        -------
        Dict[str, Dict[str, Any]]
            Dictionary of signal configurations
        """
        if category is None:
            return self._signals
        
        return {
            name: config for name, config in self._signals.items()
            if config['category'] == category
        }
    
    def get_categories(self) -> set:
        """Get unique signal categories."""
        return {config['category'] for config in self._signals.values()}

# Create global registry instance
signal_registry = SignalRegistry() 