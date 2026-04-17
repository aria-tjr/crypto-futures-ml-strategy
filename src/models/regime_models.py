"""
Regime-Specific Models for Adaptive Trading.

Trains separate models for each market regime:
- Trending Bull: Momentum-focused
- Trending Bear: Mean-reversion focused
- High Volatility: Conservative predictions
- Ranging: Mean-reversion focused

Uses regime detection to route predictions to appropriate model.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import joblib
from pathlib import Path
from loguru import logger
from enum import Enum

import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


class MarketRegime(Enum):
    """Market regime types."""
    TRENDING_BULL = "trending_bull"
    TRENDING_BEAR = "trending_bear"
    HIGH_VOLATILITY = "high_volatility"
    RANGING = "ranging"


@dataclass 
class RegimeModelConfig:
    """Configuration for regime-specific models."""
    # Regime detection
    volatility_lookback: int = 20
    trend_lookback: int = 50
    volatility_threshold: float = 2.0  # Std devs above mean
    trend_threshold: float = 0.02  # 2% for trend detection
    
    # Model parameters per regime
    model_params: Dict[str, Dict] = field(default_factory=lambda: {
        MarketRegime.TRENDING_BULL.value: {
            'n_estimators': 200,
            'max_depth': 8,
            'learning_rate': 0.1,  # More aggressive
            'momentum_weight': 0.7
        },
        MarketRegime.TRENDING_BEAR.value: {
            'n_estimators': 200,
            'max_depth': 6,
            'learning_rate': 0.05,
            'momentum_weight': 0.5
        },
        MarketRegime.HIGH_VOLATILITY.value: {
            'n_estimators': 150,
            'max_depth': 4,  # Simpler model
            'learning_rate': 0.03,  # More conservative
            'momentum_weight': 0.3
        },
        MarketRegime.RANGING.value: {
            'n_estimators': 200,
            'max_depth': 6,
            'learning_rate': 0.05,
            'momentum_weight': 0.4
        }
    })


class RegimeDetector:
    """
    Detect current market regime from price data.
    
    Regimes:
    - Trending Bull: Positive returns + low/medium volatility
    - Trending Bear: Negative returns + low/medium volatility
    - High Volatility: Volatility > threshold (any direction)
    - Ranging: Low volatility + no clear trend
    """
    
    def __init__(self, config: Optional[RegimeModelConfig] = None):
        self.config = config or RegimeModelConfig()
        self._historical_volatility: Optional[float] = None
    
    def detect_regime(self, df: pd.DataFrame) -> MarketRegime:
        """
        Detect current market regime.
        
        Args:
            df: OHLCV DataFrame
            
        Returns:
            MarketRegime enum value
        """
        if len(df) < self.config.trend_lookback:
            return MarketRegime.RANGING
        
        returns = df['close'].pct_change()
        
        # Calculate metrics
        current_vol = returns.iloc[-self.config.volatility_lookback:].std()
        historical_vol = returns.iloc[:-self.config.volatility_lookback].std()
        
        # Store for reference
        self._historical_volatility = historical_vol
        
        vol_ratio = current_vol / (historical_vol + 1e-10)
        
        # Trend strength
        trend_return = (
            df['close'].iloc[-1] / df['close'].iloc[-self.config.trend_lookback] - 1
        )
        
        # Classify regime
        if vol_ratio > self.config.volatility_threshold:
            return MarketRegime.HIGH_VOLATILITY
        
        if trend_return > self.config.trend_threshold:
            return MarketRegime.TRENDING_BULL
        elif trend_return < -self.config.trend_threshold:
            return MarketRegime.TRENDING_BEAR
        else:
            return MarketRegime.RANGING
    
    def get_regime_probabilities(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Get soft probabilities for each regime.
        
        Returns dict mapping regime name to probability.
        """
        if len(df) < self.config.trend_lookback:
            return {r.value: 0.25 for r in MarketRegime}
        
        returns = df['close'].pct_change()
        
        current_vol = returns.iloc[-self.config.volatility_lookback:].std()
        historical_vol = returns.iloc[:-self.config.volatility_lookback].std()
        vol_ratio = current_vol / (historical_vol + 1e-10)
        
        trend_return = (
            df['close'].iloc[-1] / df['close'].iloc[-self.config.trend_lookback] - 1
        )
        
        probs = {}
        
        # Volatility component
        if vol_ratio > self.config.volatility_threshold:
            probs[MarketRegime.HIGH_VOLATILITY.value] = min(0.8, vol_ratio / 3)
        else:
            probs[MarketRegime.HIGH_VOLATILITY.value] = max(0, vol_ratio - 1) / 2
        
        # Trend components
        trend_strength = abs(trend_return) / self.config.trend_threshold
        trend_strength = min(1.0, trend_strength)
        
        if trend_return > 0:
            probs[MarketRegime.TRENDING_BULL.value] = trend_strength * (1 - probs[MarketRegime.HIGH_VOLATILITY.value])
            probs[MarketRegime.TRENDING_BEAR.value] = 0.1 * (1 - probs[MarketRegime.HIGH_VOLATILITY.value])
        else:
            probs[MarketRegime.TRENDING_BEAR.value] = trend_strength * (1 - probs[MarketRegime.HIGH_VOLATILITY.value])
            probs[MarketRegime.TRENDING_BULL.value] = 0.1 * (1 - probs[MarketRegime.HIGH_VOLATILITY.value])
        
        # Ranging is the residual
        probs[MarketRegime.RANGING.value] = max(0, 1 - sum(probs.values()))
        
        # Normalize
        total = sum(probs.values())
        if total > 0:
            probs = {k: v / total for k, v in probs.items()}
        
        return probs


class RegimeSpecificModels:
    """
    Collection of regime-specific models.
    
    Each regime has its own trained model with hyperparameters
    tuned for that market condition.
    """
    
    def __init__(self, config: Optional[RegimeModelConfig] = None):
        self.config = config or RegimeModelConfig()
        self.regime_detector = RegimeDetector(config)
        
        self.models: Dict[str, Any] = {}
        self.is_fitted = False
    
    def _create_model(self, regime: MarketRegime) -> Any:
        """Create model for specific regime."""
        params = self.config.model_params.get(regime.value, {})
        
        return xgb.XGBClassifier(
            n_estimators=params.get('n_estimators', 200),
            max_depth=params.get('max_depth', 6),
            learning_rate=params.get('learning_rate', 0.05),
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=42
        )
    
    def _label_regimes(self, df: pd.DataFrame) -> pd.Series:
        """Label each row with its regime."""
        regimes = []
        
        for i in range(len(df)):
            if i < self.config.trend_lookback:
                regimes.append(MarketRegime.RANGING.value)
            else:
                window = df.iloc[:i+1]
                regime = self.regime_detector.detect_regime(window)
                regimes.append(regime.value)
        
        return pd.Series(regimes, index=df.index)
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        df: pd.DataFrame,
        verbose: bool = True
    ) -> "RegimeSpecificModels":
        """
        Train regime-specific models.
        
        Args:
            X: Feature matrix
            y: Target vector
            df: Original OHLCV data for regime detection
            verbose: Print progress
            
        Returns:
            Self
        """
        if verbose:
            logger.info("Training regime-specific models...")
        
        # Label regimes for each sample
        regimes = self._label_regimes(df)
        
        # Align with features
        if len(regimes) > len(X):
            regimes = regimes.iloc[-len(X):].values
        else:
            regimes = regimes.values
        
        # Count samples per regime
        regime_counts = pd.Series(regimes).value_counts()
        if verbose:
            logger.info(f"Regime distribution:\n{regime_counts}")
        
        # Train model for each regime
        for regime in MarketRegime:
            regime_mask = regimes == regime.value
            n_samples = regime_mask.sum()
            
            if n_samples < 100:
                if verbose:
                    logger.warning(f"Skipping {regime.value}: only {n_samples} samples")
                continue
            
            X_regime = X[regime_mask]
            y_regime = y[regime_mask]
            
            if verbose:
                logger.info(f"Training {regime.value} model ({n_samples} samples)...")
            
            model = self._create_model(regime)
            model.fit(X_regime, y_regime)
            
            self.models[regime.value] = model
            
            # Log accuracy
            train_acc = (model.predict(X_regime) == y_regime).mean()
            if verbose:
                logger.info(f"  {regime.value} train accuracy: {train_acc:.4f}")
        
        # Create fallback model trained on all data
        if verbose:
            logger.info("Training fallback model on all data...")
        
        fallback = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=42
        )
        fallback.fit(X, y)
        self.models['fallback'] = fallback
        
        self.is_fitted = True
        
        return self
    
    def predict(
        self,
        X: np.ndarray,
        df: pd.DataFrame
    ) -> np.ndarray:
        """
        Predict using regime-appropriate model.
        
        Args:
            X: Feature matrix
            df: OHLCV data for regime detection
            
        Returns:
            Predictions
        """
        if not self.is_fitted:
            raise ValueError("Models not fitted")
        
        regime = self.regime_detector.detect_regime(df)
        model = self.models.get(regime.value, self.models['fallback'])
        
        return model.predict(X)
    
    def predict_proba(
        self,
        X: np.ndarray,
        df: pd.DataFrame
    ) -> np.ndarray:
        """Predict probabilities using regime-appropriate model."""
        if not self.is_fitted:
            raise ValueError("Models not fitted")
        
        regime = self.regime_detector.detect_regime(df)
        model = self.models.get(regime.value, self.models['fallback'])
        
        return model.predict_proba(X)
    
    def predict_ensemble(
        self,
        X: np.ndarray,
        df: pd.DataFrame
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Predict using weighted ensemble of regime models.
        
        Weights are based on regime probabilities.
        
        Returns:
            Tuple of (predictions, regime_weights)
        """
        if not self.is_fitted:
            raise ValueError("Models not fitted")
        
        regime_probs = self.regime_detector.get_regime_probabilities(df)
        
        # Get predictions from each model
        weighted_preds = np.zeros((len(X), 2))
        
        for regime_name, prob in regime_probs.items():
            if regime_name in self.models and prob > 0.05:
                model = self.models[regime_name]
                preds = model.predict_proba(X)
                weighted_preds += prob * preds
        
        # Normalize
        weighted_preds = weighted_preds / weighted_preds.sum(axis=1, keepdims=True)
        
        return weighted_preds, regime_probs
    
    def get_current_regime(self, df: pd.DataFrame) -> str:
        """Get current detected regime."""
        return self.regime_detector.detect_regime(df).value
    
    def save(self, path: str) -> None:
        """Save models to disk."""
        save_dict = {
            'config': self.config,
            'models': self.models,
            'is_fitted': self.is_fitted
        }
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(save_dict, path)
        logger.info(f"Regime models saved to {path}")
    
    def load(self, path: str) -> None:
        """Load models from disk."""
        save_dict = joblib.load(path)
        
        self.config = save_dict['config']
        self.models = save_dict['models']
        self.is_fitted = save_dict['is_fitted']
        self.regime_detector = RegimeDetector(self.config)
        
        logger.info(f"Regime models loaded from {path}")
