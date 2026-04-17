"""
Upgraded Training Pipeline with All Enhancements.

Integrates:
- Advanced features (cross-asset, time, microstructure)
- Sentiment data
- Order flow features
- Hyperparameter optimization
- Stacking ensemble
- Regime-specific models
- Walk-forward validation
"""

import asyncio
import sys
import os
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import yaml
import joblib
from loguru import logger

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Import modules
from data.data_loader import DataLoader
from data.preprocessor import DataPreprocessor
from data.sentiment import SentimentAggregator, get_sentiment_features
from data.order_flow import OrderFlowFeatureGenerator, get_order_flow_features

from features.advanced_features import AdvancedFeatureGenerator, FeatureConfig

from models.hyperopt import HyperparameterOptimizer, run_hyperparameter_optimization
from models.stacking_ensemble import StackingEnsemble, StackingConfig, train_stacking_ensemble
from models.regime_models import RegimeSpecificModels, RegimeModelConfig


# Configuration
TRAIN_CONFIG = {
    'data': {
        'symbols': ['BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'XRP/USDT', 'DOGE/USDT'],
        'timeframe': '1h',
        'lookback_days': 365,
        'data_dir': 'data/raw'
    },
    'features': {
        'use_cross_asset': True,
        'use_time_features': True,
        'use_microstructure': True,
        'use_sentiment': True,
        'use_order_flow': True
    },
    'training': {
        'hyperopt_trials': 30,
        'hyperopt_timeout': 180,
        'test_size': 0.2,
        'val_size': 0.1
    },
    'output': {
        'model_dir': 'models/upgraded',
        'report_dir': 'reports'
    }
}


def load_existing_data() -> Dict[str, pd.DataFrame]:
    """Load existing OHLCV data from parquet files."""
    data_dir = Path(TRAIN_CONFIG['data']['data_dir'])
    symbol_data = {}
    
    # Find all parquet files
    for file_path in data_dir.glob("ohlcv_*.parquet"):
        try:
            df = pd.read_parquet(file_path)
            
            # Parse symbol from filename
            parts = file_path.stem.split('_')
            if len(parts) >= 3:
                symbol_key = "_".join(parts[2:])
                symbol_data[symbol_key] = df
                logger.info(f"Loaded {len(df)} rows for {symbol_key}")
        except Exception as e:
            logger.warning(f"Error loading {file_path}: {e}")
    
    return symbol_data


def generate_all_features(symbol_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Generate all features for training."""
    logger.info("Generating all features...")
    
    all_features = []
    
    # Get BTC and ETH for cross-asset features
    btc_df = symbol_data.get('BTC_USDT_USDT')
    eth_df = symbol_data.get('ETH_USDT_USDT')
    
    for symbol, df in symbol_data.items():
        logger.info(f"Processing {symbol}...")
        
        features = pd.DataFrame(index=df.index)
        
        # Basic price features
        features['symbol'] = symbol
        features['close'] = df['close']
        features['returns'] = df['close'].pct_change()
        
        # Target: Direction (1 = up, 0 = down/flat)
        features['target'] = (df['close'].shift(-1) > df['close']).astype(int)
        
        # Technical features from existing columns
        tech_cols = ['rsi_14', 'macd_diff', 'bb_position', 'atr_pct', 
                     'volume_ratio', 'adx', 'obv_change']
        for col in tech_cols:
            if col in df.columns:
                features[col] = df[col]
        
        # Advanced features
        try:
            config = FeatureConfig(
                btc_symbol='BTC_USDT_USDT',
                eth_symbol='ETH_USDT_USDT'
            )
            generator = AdvancedFeatureGenerator(config)
            advanced = generator.generate_all_features(df, btc_df, eth_df)
            features = pd.concat([features, advanced], axis=1)
        except Exception as e:
            logger.warning(f"Error generating advanced features for {symbol}: {e}")
        
        # Order flow features
        try:
            order_flow = get_order_flow_features(df)
            features = pd.concat([features, order_flow], axis=1)
        except Exception as e:
            logger.warning(f"Error generating order flow features for {symbol}: {e}")
        
        all_features.append(features)
    
    # Combine all symbols
    combined = pd.concat(all_features, axis=0)
    
    # Add sentiment features (same for all symbols)
    try:
        if btc_df is not None:
            sentiment = get_sentiment_features(btc_df)
            # Merge on index (will broadcast to all symbols)
            combined = combined.join(sentiment, rsuffix='_sent')
    except Exception as e:
        logger.warning(f"Error fetching sentiment data: {e}")
    
    # Clean up
    combined = combined.replace([np.inf, -np.inf], np.nan)
    combined = combined.dropna(subset=['target'])
    combined = combined.ffill().fillna(0)
    
    logger.info(f"Generated {len(combined.columns)} features for {len(combined)} samples")
    
    return combined


def prepare_training_data(features: pd.DataFrame):
    """Prepare features and target for training."""
    # Separate target
    target = features['target'].values
    
    # Remove non-feature columns
    exclude_cols = ['symbol', 'target', 'close', 'returns']
    feature_cols = [c for c in features.columns if c not in exclude_cols]
    
    X = features[feature_cols].values
    
    logger.info(f"Prepared {X.shape[0]} samples with {X.shape[1]} features")
    
    return X, target, feature_cols


def run_hyperparameter_optimization_step(X: np.ndarray, y: np.ndarray):
    """Run hyperparameter optimization."""
    logger.info("=" * 50)
    logger.info("Running Hyperparameter Optimization")
    logger.info("=" * 50)
    
    try:
        results = run_hyperparameter_optimization(
            X, y,
            n_trials=TRAIN_CONFIG['training']['hyperopt_trials'],
            timeout_per_model=TRAIN_CONFIG['training']['hyperopt_timeout']
        )
        
        logger.info(f"\nBest model: {results['best_name']} with accuracy {results['best_score']:.4f}")
        
        return results
    except Exception as e:
        logger.error(f"Hyperparameter optimization failed: {e}")
        return None


def train_stacking_ensemble_step(X: np.ndarray, y: np.ndarray, optimized_params: dict = None):
    """Train stacking ensemble."""
    logger.info("=" * 50)
    logger.info("Training Stacking Ensemble")
    logger.info("=" * 50)
    
    try:
        ensemble = train_stacking_ensemble(X, y, optimized_params)
        
        # Get weights
        weights = ensemble.get_base_model_weights()
        logger.info(f"Base model weights: {weights}")
        
        return ensemble
    except Exception as e:
        logger.error(f"Stacking ensemble training failed: {e}")
        return None


def train_regime_models_step(X: np.ndarray, y: np.ndarray, df: pd.DataFrame):
    """Train regime-specific models."""
    logger.info("=" * 50)
    logger.info("Training Regime-Specific Models")
    logger.info("=" * 50)
    
    try:
        config = RegimeModelConfig()
        regime_models = RegimeSpecificModels(config)
        regime_models.fit(X, y, df)
        
        return regime_models
    except Exception as e:
        logger.error(f"Regime model training failed: {e}")
        return None


def walk_forward_validation(features: pd.DataFrame, n_splits: int = 5):
    """Perform walk-forward validation."""
    logger.info("=" * 50)
    logger.info("Walk-Forward Validation")
    logger.info("=" * 50)
    
    results = []
    
    # Sort by index for time series split
    features = features.sort_index()
    
    split_size = len(features) // (n_splits + 1)
    
    for i in range(n_splits):
        train_end = (i + 1) * split_size
        test_start = train_end
        test_end = test_start + split_size
        
        if test_end > len(features):
            break
        
        train_data = features.iloc[:train_end]
        test_data = features.iloc[test_start:test_end]
        
        logger.info(f"\nFold {i+1}/{n_splits}")
        logger.info(f"Train: {len(train_data)} samples")
        logger.info(f"Test: {len(test_data)} samples")
        
        # Prepare data
        X_train, y_train, _ = prepare_training_data(train_data)
        X_test, y_test, _ = prepare_training_data(test_data)
        
        # Train stacking ensemble
        try:
            ensemble = train_stacking_ensemble(X_train, y_train)
            
            # Predict
            y_pred = ensemble.predict(X_test)
            accuracy = (y_pred == y_test).mean()
            
            # Predict probabilities for confidence
            y_proba = ensemble.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
            
            fold_result = {
                'fold': i + 1,
                'train_size': len(train_data),
                'test_size': len(test_data),
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall': recall_score(y_test, y_pred, zero_division=0),
                'f1': f1_score(y_test, y_pred, zero_division=0),
                'avg_confidence': y_proba.mean()
            }
            
            results.append(fold_result)
            
            logger.info(f"Accuracy: {fold_result['accuracy']:.4f}")
            logger.info(f"F1 Score: {fold_result['f1']:.4f}")
            
        except Exception as e:
            logger.error(f"Fold {i+1} failed: {e}")
    
    # Summary
    if results:
        results_df = pd.DataFrame(results)
        
        logger.info("\n" + "=" * 50)
        logger.info("Walk-Forward Validation Summary")
        logger.info("=" * 50)
        logger.info(f"Average Accuracy: {results_df['accuracy'].mean():.4f} (+/- {results_df['accuracy'].std():.4f})")
        logger.info(f"Average F1 Score: {results_df['f1'].mean():.4f} (+/- {results_df['f1'].std():.4f})")
        logger.info(f"Average Precision: {results_df['precision'].mean():.4f}")
        logger.info(f"Average Recall: {results_df['recall'].mean():.4f}")
        
        return results_df
    
    return None


def save_models(ensemble, regime_models, hyperopt_results, output_dir: str):
    """Save all trained models."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save stacking ensemble
    if ensemble:
        ensemble.save(output_path / "stacking_ensemble.joblib")
    
    # Save regime models
    if regime_models:
        regime_models.save(output_path / "regime_models.joblib")
    
    # Save hyperopt results
    if hyperopt_results:
        joblib.dump(hyperopt_results, output_path / "hyperopt_results.joblib")
    
    logger.info(f"Models saved to {output_path}")


def generate_report(validation_results, hyperopt_results, output_dir: str):
    """Generate training report."""
    report_path = Path(output_dir)
    report_path.mkdir(parents=True, exist_ok=True)
    
    report = []
    report.append("# Upgraded Model Training Report")
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    report.append("\n## Configuration")
    report.append(f"```yaml\n{yaml.dump(TRAIN_CONFIG, default_flow_style=False)}```")
    
    if hyperopt_results:
        report.append("\n## Hyperparameter Optimization")
        report.append(f"Best Model: {hyperopt_results['best_name']}")
        report.append(f"Best Score: {hyperopt_results['best_score']:.4f}")
        
        if 'summary' in hyperopt_results:
            report.append("\n### Model Comparison")
            report.append(hyperopt_results['summary'].to_markdown())
    
    if validation_results is not None:
        report.append("\n## Walk-Forward Validation")
        report.append(validation_results.to_markdown())
        
        report.append("\n### Summary Statistics")
        report.append(f"- Mean Accuracy: {validation_results['accuracy'].mean():.4f}")
        report.append(f"- Std Accuracy: {validation_results['accuracy'].std():.4f}")
        report.append(f"- Mean F1: {validation_results['f1'].mean():.4f}")
    
    report.append("\n## Next Steps")
    report.append("1. Review model performance across different market regimes")
    report.append("2. Test on live demo account before production")
    report.append("3. Monitor for concept drift and retrain as needed")
    
    with open(report_path / "training_report.md", 'w') as f:
        f.write("\n".join(report))
    
    logger.info(f"Report saved to {report_path / 'training_report.md'}")


def main():
    """Main training pipeline."""
    logger.info("=" * 60)
    logger.info("UPGRADED TRAINING PIPELINE")
    logger.info("=" * 60)
    
    # 1. Load data
    logger.info("\n[1/6] Loading existing data...")
    symbol_data = load_existing_data()
    
    if not symbol_data:
        logger.error("No data found. Run data download first.")
        return
    
    # 2. Generate features
    logger.info("\n[2/6] Generating features...")
    features = generate_all_features(symbol_data)
    
    # 3. Prepare training data
    logger.info("\n[3/6] Preparing training data...")
    X, y, feature_cols = prepare_training_data(features)
    
    # Save feature names
    output_dir = Path(TRAIN_CONFIG['output']['model_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(feature_cols, output_dir / "feature_names.joblib")
    
    # 4. Hyperparameter optimization
    logger.info("\n[4/6] Running hyperparameter optimization...")
    hyperopt_results = run_hyperparameter_optimization_step(X, y)
    
    # Extract optimized params
    optimized_params = None
    if hyperopt_results and 'results' in hyperopt_results:
        optimized_params = {
            name: result.best_params 
            for name, result in hyperopt_results['results'].items()
        }
    
    # 5. Train final models
    logger.info("\n[5/6] Training final models...")
    
    # Train stacking ensemble with optimized params
    ensemble = train_stacking_ensemble_step(X, y, optimized_params)
    
    # Train regime-specific models (need original DataFrame)
    # Use first symbol's data as reference
    first_symbol = list(symbol_data.keys())[0]
    regime_models = train_regime_models_step(X, y, symbol_data[first_symbol])
    
    # 6. Walk-forward validation
    logger.info("\n[6/6] Running walk-forward validation...")
    validation_results = walk_forward_validation(features, n_splits=5)
    
    # Save everything
    save_models(ensemble, regime_models, hyperopt_results, TRAIN_CONFIG['output']['model_dir'])
    generate_report(validation_results, hyperopt_results, TRAIN_CONFIG['output']['report_dir'])
    
    # Final summary
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)
    
    if validation_results is not None:
        logger.info(f"Final Accuracy: {validation_results['accuracy'].mean():.4f}")
        logger.info(f"Models saved to: {TRAIN_CONFIG['output']['model_dir']}")
        logger.info(f"Report saved to: {TRAIN_CONFIG['output']['report_dir']}")


if __name__ == "__main__":
    main()
