"""
Stacking Ensemble with Meta-Learner.

Two-layer ensemble architecture:
- Layer 1: XGBoost, LightGBM, RandomForest, GradientBoosting, (CatBoost)
- Layer 2: Logistic Regression or Ridge meta-learner

Uses out-of-fold predictions to prevent data leakage.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import joblib
from pathlib import Path
from loguru import logger

from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.calibration import CalibratedClassifierCV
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


@dataclass
class StackingConfig:
    """Configuration for stacking ensemble."""
    # Base models to use
    use_xgboost: bool = True
    use_lightgbm: bool = True
    use_catboost: bool = False
    use_random_forest: bool = True
    use_gradient_boosting: bool = True
    
    # Cross-validation
    n_folds: int = 5
    
    # Meta-learner
    meta_learner: str = "logistic"  # "logistic" or "ridge"
    
    # Calibration
    calibrate: bool = True
    
    # Default hyperparameters (can be replaced with optimized)
    xgb_params: Dict = field(default_factory=lambda: {
        'n_estimators': 200,
        'max_depth': 6,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'use_label_encoder': False,
        'eval_metric': 'logloss',
        'random_state': 42
    })
    
    lgb_params: Dict = field(default_factory=lambda: {
        'n_estimators': 200,
        'max_depth': 8,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42,
        'verbose': -1
    })
    
    rf_params: Dict = field(default_factory=lambda: {
        'n_estimators': 200,
        'max_depth': 10,
        'min_samples_leaf': 10,
        'random_state': 42,
        'n_jobs': -1
    })
    
    gb_params: Dict = field(default_factory=lambda: {
        'n_estimators': 150,
        'max_depth': 5,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'random_state': 42
    })
    
    catboost_params: Dict = field(default_factory=lambda: {
        'iterations': 200,
        'depth': 6,
        'learning_rate': 0.05,
        'random_state': 42,
        'verbose': False
    })


class StackingEnsemble:
    """
    Two-layer stacking ensemble for binary classification.
    
    Layer 1 (Base Models):
    - XGBoost
    - LightGBM (optional)
    - CatBoost (optional)
    - RandomForest
    - GradientBoosting
    
    Layer 2 (Meta-Learner):
    - Logistic Regression or Ridge
    - Trained on out-of-fold predictions
    """
    
    def __init__(self, config: Optional[StackingConfig] = None):
        self.config = config or StackingConfig()
        
        self.base_models: Dict[str, Any] = {}
        self.meta_learner: Optional[Any] = None
        self.base_model_names: List[str] = []
        
        self.is_fitted = False
        self.feature_importances_: Optional[Dict[str, np.ndarray]] = None
    
    def _create_base_models(self) -> Dict[str, Any]:
        """Create base model instances."""
        models = {}
        
        if self.config.use_xgboost:
            models['xgboost'] = xgb.XGBClassifier(**self.config.xgb_params)
        
        if self.config.use_lightgbm and LIGHTGBM_AVAILABLE:
            models['lightgbm'] = lgb.LGBMClassifier(**self.config.lgb_params)
        
        if self.config.use_catboost and CATBOOST_AVAILABLE:
            models['catboost'] = CatBoostClassifier(**self.config.catboost_params)
        
        if self.config.use_random_forest:
            models['random_forest'] = RandomForestClassifier(**self.config.rf_params)
        
        if self.config.use_gradient_boosting:
            models['gradient_boosting'] = GradientBoostingClassifier(**self.config.gb_params)
        
        return models
    
    def _create_meta_learner(self) -> Any:
        """Create meta-learner instance."""
        if self.config.meta_learner == "logistic":
            return LogisticRegression(
                C=1.0,
                solver='lbfgs',
                max_iter=1000,
                random_state=42
            )
        elif self.config.meta_learner == "ridge":
            return RidgeClassifier(alpha=1.0, random_state=42)
        else:
            raise ValueError(f"Unknown meta-learner: {self.config.meta_learner}")
    
    def _get_oof_predictions(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Generate out-of-fold predictions for meta-learner training.
        
        Uses time-series cross-validation with embargo to prevent leakage.
        """
        n_samples = len(X)
        n_models = len(self.base_models)
        
        # Out-of-fold prediction matrix
        oof_preds = np.zeros((n_samples, n_models))
        
        # Store trained models for each fold
        trained_models = {name: [] for name in self.base_models}
        
        # Time series CV
        tscv = TimeSeriesSplit(n_splits=self.config.n_folds)
        
        for fold_idx, (train_idx, val_idx) in enumerate(tscv.split(X)):
            # Add embargo
            embargo = max(1, len(train_idx) // 50)
            train_idx = train_idx[:-embargo] if embargo > 0 else train_idx
            
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            logger.debug(f"Fold {fold_idx + 1}/{self.config.n_folds}")
            
            for model_idx, (name, model) in enumerate(self.base_models.items()):
                # Clone model for this fold
                model_clone = self._clone_model(name)
                
                # Train
                model_clone.fit(X_train, y_train)
                trained_models[name].append(model_clone)
                
                # Predict probabilities
                if hasattr(model_clone, 'predict_proba'):
                    oof_preds[val_idx, model_idx] = model_clone.predict_proba(X_val)[:, 1]
                else:
                    oof_preds[val_idx, model_idx] = model_clone.predict(X_val)
        
        return oof_preds, trained_models
    
    def _clone_model(self, name: str) -> Any:
        """Clone a model with the same parameters."""
        if name == 'xgboost':
            return xgb.XGBClassifier(**self.config.xgb_params)
        elif name == 'lightgbm':
            return lgb.LGBMClassifier(**self.config.lgb_params)
        elif name == 'catboost':
            return CatBoostClassifier(**self.config.catboost_params)
        elif name == 'random_forest':
            return RandomForestClassifier(**self.config.rf_params)
        elif name == 'gradient_boosting':
            return GradientBoostingClassifier(**self.config.gb_params)
        else:
            raise ValueError(f"Unknown model: {name}")
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        verbose: bool = True
    ) -> "StackingEnsemble":
        """
        Fit the stacking ensemble.
        
        Args:
            X: Feature matrix
            y: Target vector
            verbose: Print progress
            
        Returns:
            Self
        """
        if verbose:
            logger.info("Training stacking ensemble...")
        
        # Create base models
        self.base_models = self._create_base_models()
        self.base_model_names = list(self.base_models.keys())
        
        if verbose:
            logger.info(f"Base models: {self.base_model_names}")
        
        # Get out-of-fold predictions
        if verbose:
            logger.info("Generating out-of-fold predictions...")
        
        oof_preds, trained_models = self._get_oof_predictions(X, y)
        
        # Train final base models on full data
        if verbose:
            logger.info("Training final base models on full data...")
        
        for name, model in self.base_models.items():
            model.fit(X, y)
            
            # Store feature importances
            if hasattr(model, 'feature_importances_'):
                if self.feature_importances_ is None:
                    self.feature_importances_ = {}
                self.feature_importances_[name] = model.feature_importances_
        
        # Train meta-learner
        if verbose:
            logger.info("Training meta-learner...")
        
        # Remove rows with no OOF predictions (from first fold)
        valid_mask = np.any(oof_preds != 0, axis=1)
        oof_valid = oof_preds[valid_mask]
        y_valid = y[valid_mask]
        
        self.meta_learner = self._create_meta_learner()
        self.meta_learner.fit(oof_valid, y_valid)
        
        # Calibrate if requested
        if self.config.calibrate:
            if verbose:
                logger.info("Calibrating meta-learner...")
            
            self.meta_learner = CalibratedClassifierCV(
                self.meta_learner,
                method='isotonic',
                cv='prefit'
            )
            self.meta_learner.fit(oof_valid, y_valid)
        
        self.is_fitted = True
        
        # Calculate and log accuracies
        if verbose:
            logger.info("\nBase model accuracies (OOF):")
            for i, name in enumerate(self.base_model_names):
                preds = (oof_valid[:, i] > 0.5).astype(int)
                acc = accuracy_score(y_valid, preds)
                logger.info(f"  {name}: {acc:.4f}")
            
            # Meta-learner accuracy
            meta_preds = self.meta_learner.predict(oof_valid)
            meta_acc = accuracy_score(y_valid, meta_preds)
            logger.info(f"  Meta-learner: {meta_acc:.4f}")
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        meta_features = self._get_base_predictions(X)
        return self.meta_learner.predict(meta_features)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        meta_features = self._get_base_predictions(X)
        
        if hasattr(self.meta_learner, 'predict_proba'):
            return self.meta_learner.predict_proba(meta_features)
        else:
            # For RidgeClassifier
            preds = self.meta_learner.predict(meta_features)
            return np.column_stack([1 - preds, preds])
    
    def _get_base_predictions(self, X: np.ndarray) -> np.ndarray:
        """Get predictions from all base models."""
        n_samples = len(X)
        n_models = len(self.base_models)
        
        preds = np.zeros((n_samples, n_models))
        
        for i, (name, model) in enumerate(self.base_models.items()):
            if hasattr(model, 'predict_proba'):
                preds[:, i] = model.predict_proba(X)[:, 1]
            else:
                preds[:, i] = model.predict(X)
        
        return preds
    
    def get_base_model_weights(self) -> Dict[str, float]:
        """Get weights assigned to each base model by meta-learner."""
        if not self.is_fitted:
            return {}
        
        if hasattr(self.meta_learner, 'coef_'):
            coef = self.meta_learner.coef_.flatten()
        elif hasattr(self.meta_learner, 'estimator') and hasattr(self.meta_learner.estimator, 'coef_'):
            coef = self.meta_learner.estimator.coef_.flatten()
        else:
            return {name: 1.0 / len(self.base_model_names) for name in self.base_model_names}
        
        # Normalize to positive weights
        coef = np.abs(coef)
        coef = coef / coef.sum()
        
        return dict(zip(self.base_model_names, coef))
    
    def get_feature_importance(self, n_top: int = 20) -> pd.DataFrame:
        """Get aggregated feature importance from base models."""
        if self.feature_importances_ is None:
            return pd.DataFrame()
        
        # Average importances across models
        all_importances = np.stack(list(self.feature_importances_.values()))
        avg_importance = np.mean(all_importances, axis=0)
        
        df = pd.DataFrame({
            'feature_idx': range(len(avg_importance)),
            'importance': avg_importance
        })
        
        return df.nlargest(n_top, 'importance')
    
    def save(self, path: str) -> None:
        """Save the ensemble to disk."""
        save_dict = {
            'config': self.config,
            'base_models': self.base_models,
            'base_model_names': self.base_model_names,
            'meta_learner': self.meta_learner,
            'is_fitted': self.is_fitted,
            'feature_importances': self.feature_importances_
        }
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(save_dict, path)
        logger.info(f"Stacking ensemble saved to {path}")
    
    def load(self, path: str) -> None:
        """Load the ensemble from disk."""
        save_dict = joblib.load(path)
        
        self.config = save_dict['config']
        self.base_models = save_dict['base_models']
        self.base_model_names = save_dict['base_model_names']
        self.meta_learner = save_dict['meta_learner']
        self.is_fitted = save_dict['is_fitted']
        self.feature_importances_ = save_dict['feature_importances']
        
        logger.info(f"Stacking ensemble loaded from {path}")


def train_stacking_ensemble(
    X: np.ndarray,
    y: np.ndarray,
    optimized_params: Optional[Dict[str, Dict]] = None
) -> StackingEnsemble:
    """
    Train a stacking ensemble with optional optimized parameters.
    
    Args:
        X: Feature matrix
        y: Target vector
        optimized_params: Dict of model_name -> optimized params
        
    Returns:
        Trained StackingEnsemble
    """
    config = StackingConfig()
    
    # Apply optimized parameters if provided
    if optimized_params:
        if 'xgboost' in optimized_params:
            config.xgb_params.update(optimized_params['xgboost'])
        if 'lightgbm' in optimized_params:
            config.lgb_params.update(optimized_params['lightgbm'])
        if 'random_forest' in optimized_params:
            config.rf_params.update(optimized_params['random_forest'])
        if 'gradient_boosting' in optimized_params:
            config.gb_params.update(optimized_params['gradient_boosting'])
    
    ensemble = StackingEnsemble(config)
    ensemble.fit(X, y)
    
    return ensemble
