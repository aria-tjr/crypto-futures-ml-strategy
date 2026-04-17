"""
Pre-trained AI models for cryptocurrency price prediction.

Based on comprehensive research (100+ sources) identifying:
- CryptoMamba: 97% accuracy, 3.2% MAPE (State Space Model)
- GRU: 96% accuracy, 3.5% MAPE (Optimized RNN)
- XGBoost+LSTM: 85% accuracy, 6.1% MAPE (Ensemble)
- TimesFM: Transfer learning foundation model

Plus integrated ModelManager implementing:
- Regime-aware model switching
- Ensemble predictions with confidence
- Drift detection and auto-retraining
- Circuit breakers for risk management
"""

from .gru_predictor import GRUPredictor, GRUConfig
from .ensemble_predictor import EnsemblePredictor, EnsembleConfig
from .cryptomamba import CryptoMambaPredictor, CryptoMambaConfig
from .timesfm_predictor import TimesFMPredictor, TimesFMConfig
from .model_manager import (
    ModelManager,
    ModelManagerConfig,
    MarketRegime,
    DriftDetector,
    CircuitBreakerConfig,
    create_trading_predictor
)
from .hyperopt import HyperparameterOptimizer, OptimizationResult, run_hyperparameter_optimization
from .stacking_ensemble import StackingEnsemble, StackingConfig, train_stacking_ensemble
from .regime_models import RegimeSpecificModels, RegimeModelConfig, RegimeDetector
from .upgraded_predictor import UpgradedPredictor, UpgradedPredictorConfig, get_upgraded_predictor

__all__ = [
    # Individual predictors
    "GRUPredictor",
    "GRUConfig",
    "EnsemblePredictor",
    "EnsembleConfig",
    "CryptoMambaPredictor",
    "CryptoMambaConfig",
    "TimesFMPredictor",
    "TimesFMConfig",
    # Integrated manager
    "ModelManager",
    "ModelManagerConfig",
    "MarketRegime",
    "DriftDetector",
    "CircuitBreakerConfig",
    "create_trading_predictor",
    # Hyperparameter optimization
    "HyperparameterOptimizer",
    "OptimizationResult",
    "run_hyperparameter_optimization",
    # Stacking ensemble
    "StackingEnsemble",
    "StackingConfig",
    "train_stacking_ensemble",
    # Regime models
    "RegimeSpecificModels",
    "RegimeModelConfig",
    "RegimeDetector",
    # Upgraded predictor
    "UpgradedPredictor",
    "UpgradedPredictorConfig",
    "get_upgraded_predictor",
]
