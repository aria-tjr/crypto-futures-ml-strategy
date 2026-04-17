"""Configuration management."""

import yaml  # type: ignore[import]
from pathlib import Path
from typing import Any, Dict, Optional


class Config:
    """Configuration manager for the trading strategy."""
    
    _instance: Optional["Config"] = None
    _config: Dict[str, Any] = {}
    
    def __new__(cls, config_path: Optional[str] = None) -> "Config":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, config_path: Optional[str] = None):
        if config_path and not self._config:
            self.load(config_path)
    
    def load(self, config_path: str) -> None:
        """Load configuration from YAML file."""
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(path, "r") as f:
            self._config = yaml.safe_load(f)  # type: ignore[assignment]
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value using dot notation."""
        keys = key.split(".")
        value = self._config
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                return default
            if value is None:
                return default
        
        return value
    
    def __getitem__(self, key: str) -> Any:
        """Get configuration value."""
        return self.get(key)
    
    @property
    def universe(self) -> Dict[str, Any]:
        return self._config.get("universe", {})
    
    @property
    def data(self) -> Dict[str, Any]:
        return self._config.get("data", {})
    
    @property
    def signals(self) -> Dict[str, Any]:
        return self._config.get("signals", {})
    
    @property
    def regime(self) -> Dict[str, Any]:
        return self._config.get("regime", {})
    
    @property
    def portfolio(self) -> Dict[str, Any]:
        return self._config.get("portfolio", {})
    
    @property
    def risk(self) -> Dict[str, Any]:
        return self._config.get("risk", {})
    
    @property
    def backtest(self) -> Dict[str, Any]:
        return self._config.get("backtest", {})
    
    @property
    def training(self) -> Dict[str, Any]:
        return self._config.get("training", {})
