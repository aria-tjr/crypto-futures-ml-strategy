"""
Hyperparameter Optimization using Optuna.

Automated tuning for:
- XGBoost
- LightGBM
- CatBoost
- RandomForest
- GradientBoosting

Target: Maximize directional accuracy while preventing overfitting.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass
from datetime import datetime
import warnings
from loguru import logger

try:
    import optuna
    from optuna.samplers import TPESampler
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    logger.warning("Optuna not installed. Run: pip install optuna")

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, f1_score, log_loss
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

warnings.filterwarnings('ignore')


@dataclass
class OptimizationResult:
    """Result of hyperparameter optimization."""
    model_name: str
    best_params: Dict[str, Any]
    best_score: float
    n_trials: int
    optimization_time: float
    cv_scores: List[float]


class HyperparameterOptimizer:
    """
    Automated hyperparameter optimization for trading models.
    
    Features:
    - Time-series aware cross-validation
    - Multiple model support
    - Early stopping for efficiency
    - Overfitting prevention via purging
    """
    
    def __init__(
        self,
        n_trials: int = 100,
        n_cv_splits: int = 5,
        metric: str = "accuracy",
        random_state: int = 42,
        early_stopping_rounds: int = 20
    ):
        if not OPTUNA_AVAILABLE:
            raise ImportError("Optuna is required. Install with: pip install optuna")
        
        self.n_trials = n_trials
        self.n_cv_splits = n_cv_splits
        self.metric = metric
        self.random_state = random_state
        self.early_stopping_rounds = early_stopping_rounds
        
        self.results: Dict[str, OptimizationResult] = {}
        self.best_models: Dict[str, Any] = {}
    
    def _get_xgboost_params(self, trial: optuna.Trial) -> Dict:
        """Define XGBoost search space."""
        return {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'gamma': trial.suggest_float('gamma', 0, 0.5),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'use_label_encoder': False,
            'eval_metric': 'logloss',
            'random_state': self.random_state
        }
    
    def _get_lightgbm_params(self, trial: optuna.Trial) -> Dict:
        """Define LightGBM search space."""
        return {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 20, 150),
            'random_state': self.random_state,
            'verbose': -1
        }
    
    def _get_catboost_params(self, trial: optuna.Trial) -> Dict:
        """Define CatBoost search space."""
        return {
            'iterations': trial.suggest_int('iterations', 100, 500),
            'depth': trial.suggest_int('depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-8, 10.0, log=True),
            'bagging_temperature': trial.suggest_float('bagging_temperature', 0, 1),
            'random_strength': trial.suggest_float('random_strength', 0, 10),
            'border_count': trial.suggest_int('border_count', 32, 255),
            'random_state': self.random_state,
            'verbose': False
        }
    
    def _get_rf_params(self, trial: optuna.Trial) -> Dict:
        """Define RandomForest search space."""
        return {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 5, 20),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
            'bootstrap': trial.suggest_categorical('bootstrap', [True, False]),
            'random_state': self.random_state,
            'n_jobs': -1
        }
    
    def _get_gb_params(self, trial: optuna.Trial) -> Dict:
        """Define GradientBoosting search space."""
        return {
            'n_estimators': trial.suggest_int('n_estimators', 100, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 8),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
            'random_state': self.random_state
        }
    
    def _create_model(self, model_name: str, params: Dict) -> Any:
        """Create model instance with given parameters."""
        if model_name == 'xgboost':
            return xgb.XGBClassifier(**params)
        elif model_name == 'lightgbm':
            if not LIGHTGBM_AVAILABLE:
                raise ImportError("LightGBM not installed")
            return lgb.LGBMClassifier(**params)
        elif model_name == 'catboost':
            if not CATBOOST_AVAILABLE:
                raise ImportError("CatBoost not installed")
            return CatBoostClassifier(**params)
        elif model_name == 'random_forest':
            return RandomForestClassifier(**params)
        elif model_name == 'gradient_boosting':
            return GradientBoostingClassifier(**params)
        else:
            raise ValueError(f"Unknown model: {model_name}")
    
    def _get_params_func(self, model_name: str) -> Callable:
        """Get parameter generation function for model."""
        funcs = {
            'xgboost': self._get_xgboost_params,
            'lightgbm': self._get_lightgbm_params,
            'catboost': self._get_catboost_params,
            'random_forest': self._get_rf_params,
            'gradient_boosting': self._get_gb_params
        }
        return funcs[model_name]
    
    def _cross_validate(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray
    ) -> Tuple[float, List[float]]:
        """
        Time-series cross-validation with purging.
        
        Uses embargo period between train/test to prevent lookahead bias.
        """
        tscv = TimeSeriesSplit(n_splits=self.n_cv_splits)
        scores = []
        
        for train_idx, test_idx in tscv.split(X):
            # Add embargo (skip some samples between train and test)
            embargo = max(1, len(train_idx) // 50)  # 2% embargo
            train_idx = train_idx[:-embargo] if embargo > 0 else train_idx
            
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            try:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                if self.metric == 'accuracy':
                    score = accuracy_score(y_test, y_pred)
                elif self.metric == 'f1':
                    score = f1_score(y_test, y_pred, average='binary')
                else:
                    score = accuracy_score(y_test, y_pred)
                
                scores.append(score)
            except Exception as e:
                scores.append(0.5)  # Default to random
        
        return np.mean(scores), scores
    
    def optimize(
        self,
        model_name: str,
        X: np.ndarray,
        y: np.ndarray,
        timeout: Optional[int] = None
    ) -> OptimizationResult:
        """
        Optimize hyperparameters for a single model.
        
        Args:
            model_name: Name of model to optimize
            X: Feature matrix
            y: Target vector
            timeout: Maximum optimization time in seconds
            
        Returns:
            OptimizationResult with best parameters
        """
        logger.info(f"Optimizing {model_name}...")
        start_time = datetime.now()
        
        params_func = self._get_params_func(model_name)
        
        def objective(trial: optuna.Trial) -> float:
            params = params_func(trial)
            model = self._create_model(model_name, params)
            mean_score, _ = self._cross_validate(model, X, y)
            return mean_score
        
        # Create study with TPE sampler
        sampler = TPESampler(seed=self.random_state)
        study = optuna.create_study(
            direction='maximize',
            sampler=sampler
        )
        
        # Optimize
        study.optimize(
            objective,
            n_trials=self.n_trials,
            timeout=timeout,
            show_progress_bar=True,
            callbacks=[self._early_stopping_callback(self.early_stopping_rounds)]
        )
        
        # Get best parameters
        best_params = study.best_params
        
        # Retrain with best params and get CV scores
        final_model = self._create_model(model_name, best_params)
        best_score, cv_scores = self._cross_validate(final_model, X, y)
        
        duration = (datetime.now() - start_time).total_seconds()
        
        result = OptimizationResult(
            model_name=model_name,
            best_params=best_params,
            best_score=best_score,
            n_trials=len(study.trials),
            optimization_time=duration,
            cv_scores=cv_scores
        )
        
        self.results[model_name] = result
        self.best_models[model_name] = final_model
        
        logger.info(f"{model_name} optimization complete:")
        logger.info(f"  Best score: {best_score:.4f}")
        logger.info(f"  Trials: {len(study.trials)}")
        logger.info(f"  Time: {duration:.1f}s")
        
        return result
    
    def _early_stopping_callback(self, patience: int):
        """Create early stopping callback."""
        def callback(study: optuna.Study, trial: optuna.Trial):
            if len(study.trials) < patience:
                return
            
            recent_values = [t.value for t in study.trials[-patience:] if t.value is not None]
            if len(recent_values) < patience:
                return
            
            # Stop if no improvement
            best_recent = max(recent_values)
            if best_recent <= study.best_value - 0.001:
                study.stop()
        
        return callback
    
    def optimize_all(
        self,
        X: np.ndarray,
        y: np.ndarray,
        models: Optional[List[str]] = None,
        timeout_per_model: int = 300
    ) -> Dict[str, OptimizationResult]:
        """
        Optimize all models.
        
        Args:
            X: Feature matrix
            y: Target vector
            models: List of model names (default: all available)
            timeout_per_model: Timeout in seconds per model
            
        Returns:
            Dict of optimization results
        """
        if models is None:
            models = ['xgboost', 'random_forest', 'gradient_boosting']
            if LIGHTGBM_AVAILABLE:
                models.append('lightgbm')
            if CATBOOST_AVAILABLE:
                models.append('catboost')
        
        for model_name in models:
            try:
                self.optimize(model_name, X, y, timeout=timeout_per_model)
            except Exception as e:
                logger.error(f"Failed to optimize {model_name}: {e}")
        
        return self.results
    
    def get_best_model(self) -> Tuple[str, Any, float]:
        """Get the best performing model."""
        if not self.results:
            raise ValueError("No optimization results. Run optimize() first.")
        
        best_name = max(self.results, key=lambda x: self.results[x].best_score)
        best_result = self.results[best_name]
        best_model = self.best_models[best_name]
        
        return best_name, best_model, best_result.best_score
    
    def get_summary(self) -> pd.DataFrame:
        """Get summary of all optimization results."""
        if not self.results:
            return pd.DataFrame()
        
        data = []
        for name, result in self.results.items():
            data.append({
                'model': name,
                'best_score': result.best_score,
                'cv_std': np.std(result.cv_scores),
                'n_trials': result.n_trials,
                'time_seconds': result.optimization_time
            })
        
        return pd.DataFrame(data).sort_values('best_score', ascending=False)


def run_hyperparameter_optimization(
    X: np.ndarray,
    y: np.ndarray,
    n_trials: int = 50,
    timeout_per_model: int = 180
) -> Dict[str, Any]:
    """
    Convenience function to run full hyperparameter optimization.
    
    Args:
        X: Feature matrix
        y: Target vector
        n_trials: Number of trials per model
        timeout_per_model: Timeout in seconds
        
    Returns:
        Dict with results and best models
    """
    optimizer = HyperparameterOptimizer(
        n_trials=n_trials,
        n_cv_splits=5,
        metric='accuracy'
    )
    
    results = optimizer.optimize_all(X, y, timeout_per_model=timeout_per_model)
    
    best_name, best_model, best_score = optimizer.get_best_model()
    
    summary = optimizer.get_summary()
    logger.info("\nOptimization Summary:")
    logger.info(f"\n{summary.to_string()}")
    logger.info(f"\nBest model: {best_name} with score {best_score:.4f}")
    
    return {
        'results': results,
        'best_models': optimizer.best_models,
        'best_name': best_name,
        'best_score': best_score,
        'summary': summary
    }
