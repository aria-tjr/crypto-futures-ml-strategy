"""
Training Pipeline WITHOUT Cross-Asset Features.

This version trains models using only features that are available
at prediction time for single-symbol trading.

Key difference: Excludes BTC beta, BTC correlation, ETH/BTC ratio
and other cross-asset features that require multi-symbol data.
"""

import asyncio
import sys
import os
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import yaml
import joblib
from loguru import logger
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Import modules
from data.data_loader import DataLoader
from data.preprocessor import DataPreprocessor
from data.order_flow import OrderFlowFeatureGenerator, get_order_flow_features

from models.hyperopt import run_hyperparameter_optimization
from models.stacking_ensemble import train_stacking_ensemble


# Cross-asset features to EXCLUDE (these are filled with zeros at prediction time)
CROSS_ASSET_FEATURES = [
    'btc_beta_20', 'btc_beta_50',
    'btc_corr_10', 'btc_corr_20', 'btc_corr_50',
    'residual_momentum_5', 'residual_momentum_10',
    'btc_momentum_5', 'btc_momentum_20',
    'vol_ratio_to_btc',
    'eth_btc_ratio', 'eth_btc_ratio_change', 'eth_btc_ratio_zscore',
    'btc_lead_1', 'btc_lead_2'
]


# Configuration
TRAIN_CONFIG = {
    'data': {
        'symbols': ['BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'XRP/USDT', 'DOGE/USDT'],
        'timeframe': '1h',
        'lookback_days': 365,
        'data_dir': 'data/raw'
    },
    'features': {
        'use_cross_asset': False,  # DISABLED
        'use_time_features': True,
        'use_microstructure': True,
        'use_order_flow': True
    },
    'training': {
        'hyperopt_trials': 50,  # More trials for better optimization
        'hyperopt_timeout': 300,  # More time per model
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


def generate_single_symbol_features(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Generate features for a single symbol WITHOUT cross-asset dependencies.
    
    These features can be computed at prediction time with only
    the target symbol's OHLCV data.
    """
    features = pd.DataFrame(index=df.index)
    
    # Metadata
    features['symbol'] = symbol
    features['close'] = df['close']
    
    # Target: Direction (1 = up, 0 = down/flat)
    features['target'] = (df['close'].shift(-1) > df['close']).astype(int)
    
    # =============================================
    # PRICE FEATURES
    # =============================================
    
    # Returns at different horizons
    for period in [1, 2, 3, 5, 10, 20]:
        features[f'return_{period}'] = df['close'].pct_change(period)
    
    # Log returns
    features['log_return'] = np.log(df['close'] / df['close'].shift(1))
    
    # Price range
    features['price_range'] = (df['high'] - df['low']) / df['close']
    features['body_size'] = abs(df['close'] - df['open']) / df['close']
    features['upper_shadow'] = (df['high'] - df[['open', 'close']].max(axis=1)) / df['close']
    features['lower_shadow'] = (df[['open', 'close']].min(axis=1) - df['low']) / df['close']
    
    # =============================================
    # MOVING AVERAGES
    # =============================================
    
    for period in [5, 10, 20, 50, 100]:
        ma = df['close'].rolling(period).mean()
        features[f'ma_{period}_ratio'] = df['close'] / ma - 1
        features[f'ma_{period}_slope'] = ma.diff(5) / ma  # MA slope
    
    # EMA ratios
    for period in [9, 21, 50]:
        ema = df['close'].ewm(span=period).mean()
        features[f'ema_{period}_ratio'] = df['close'] / ema - 1
    
    # MA crossovers
    features['ma_5_20_cross'] = (df['close'].rolling(5).mean() / df['close'].rolling(20).mean() - 1)
    features['ma_10_50_cross'] = (df['close'].rolling(10).mean() / df['close'].rolling(50).mean() - 1)
    
    # =============================================
    # MOMENTUM INDICATORS
    # =============================================
    
    # RSI
    delta = df['close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    features['rsi'] = 100 - (100 / (1 + rs))
    features['rsi_ma'] = features['rsi'].rolling(5).mean()
    features['rsi_divergence'] = features['rsi'] - features['rsi'].shift(5)
    
    # Stochastic RSI
    rsi = features['rsi']
    rsi_min = rsi.rolling(14).min()
    rsi_max = rsi.rolling(14).max()
    features['stoch_rsi'] = (rsi - rsi_min) / (rsi_max - rsi_min + 1e-10)
    
    # MACD
    ema12 = df['close'].ewm(span=12).mean()
    ema26 = df['close'].ewm(span=26).mean()
    features['macd'] = ema12 - ema26
    features['macd_signal'] = features['macd'].ewm(span=9).mean()
    features['macd_hist'] = features['macd'] - features['macd_signal']
    features['macd_hist_change'] = features['macd_hist'].diff()
    
    # Rate of Change
    for period in [5, 10, 20]:
        features[f'roc_{period}'] = df['close'].pct_change(period) * 100
    
    # =============================================
    # VOLATILITY INDICATORS
    # =============================================
    
    # Bollinger Bands
    bb_ma = df['close'].rolling(20).mean()
    bb_std = df['close'].rolling(20).std()
    features['bb_upper'] = (df['close'] - (bb_ma + 2 * bb_std)) / df['close']
    features['bb_lower'] = (df['close'] - (bb_ma - 2 * bb_std)) / df['close']
    features['bb_width'] = (4 * bb_std) / bb_ma
    features['bb_position'] = (df['close'] - bb_ma) / (2 * bb_std + 1e-10)
    
    # ATR
    tr1 = df['high'] - df['low']
    tr2 = abs(df['high'] - df['close'].shift())
    tr3 = abs(df['low'] - df['close'].shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    features['atr'] = tr.rolling(14).mean()
    features['atr_pct'] = features['atr'] / df['close']
    
    # Historical Volatility
    for period in [10, 20, 50]:
        features[f'volatility_{period}'] = df['close'].pct_change().rolling(period).std() * np.sqrt(252)
    
    # Volatility ratio (short/long)
    features['vol_ratio'] = features['volatility_10'] / (features['volatility_50'] + 1e-10)
    
    # =============================================
    # VOLUME INDICATORS
    # =============================================
    
    if 'volume' in df.columns:
        # Volume ratios
        for period in [5, 10, 20]:
            vol_ma = df['volume'].rolling(period).mean()
            features[f'volume_ratio_{period}'] = df['volume'] / (vol_ma + 1e-10)
        
        # OBV
        obv = (np.sign(df['close'].diff()) * df['volume']).cumsum()
        features['obv_change'] = obv.pct_change(5)
        features['obv_ma_ratio'] = obv / obv.rolling(20).mean() - 1
        
        # Money Flow
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        money_flow = typical_price * df['volume']
        features['mf_ratio'] = money_flow / money_flow.rolling(20).mean() - 1
        
        # Volume-Price Trend
        features['vpt'] = ((df['close'].diff() / df['close'].shift()) * df['volume']).cumsum()
        features['vpt_change'] = features['vpt'].pct_change(5)
    
    # =============================================
    # TIME FEATURES (Cyclical encoding)
    # =============================================
    
    if hasattr(df.index, 'hour'):
        # Hour of day (cyclical)
        features['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
        features['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
        
        # Day of week (cyclical)
        features['dow_sin'] = np.sin(2 * np.pi * df.index.dayofweek / 7)
        features['dow_cos'] = np.cos(2 * np.pi * df.index.dayofweek / 7)
        
        # Day of month (cyclical)
        features['dom_sin'] = np.sin(2 * np.pi * df.index.day / 31)
        features['dom_cos'] = np.cos(2 * np.pi * df.index.day / 31)
        
        # Session indicators
        features['is_asia'] = ((df.index.hour >= 0) & (df.index.hour < 8)).astype(int)
        features['is_europe'] = ((df.index.hour >= 8) & (df.index.hour < 16)).astype(int)
        features['is_us'] = ((df.index.hour >= 16) & (df.index.hour < 24)).astype(int)
    
    # =============================================
    # STATISTICAL FEATURES
    # =============================================
    
    returns = df['close'].pct_change()
    
    # Skewness and Kurtosis
    for period in [20, 50]:
        features[f'skewness_{period}'] = returns.rolling(period).skew()
        features[f'kurtosis_{period}'] = returns.rolling(period).kurt()
    
    # Z-score
    features['price_zscore'] = (df['close'] - df['close'].rolling(50).mean()) / (df['close'].rolling(50).std() + 1e-10)
    
    # =============================================
    # TREND STRENGTH
    # =============================================
    
    # ADX (simplified)
    plus_dm = df['high'].diff()
    minus_dm = -df['low'].diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
    
    atr14 = features['atr']
    plus_di = 100 * (plus_dm.rolling(14).mean() / (atr14 + 1e-10))
    minus_di = 100 * (minus_dm.rolling(14).mean() / (atr14 + 1e-10))
    
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
    features['adx'] = dx.rolling(14).mean()
    features['plus_di'] = plus_di
    features['minus_di'] = minus_di
    
    # Trend strength indicator
    features['trend_strength'] = abs(features['ma_20_ratio']) * features['adx'] / 100
    
    # =============================================
    # PATTERN DETECTION
    # =============================================
    
    # Higher highs / lower lows
    features['higher_high'] = (df['high'] > df['high'].shift(1)).astype(int).rolling(5).sum()
    features['lower_low'] = (df['low'] < df['low'].shift(1)).astype(int).rolling(5).sum()
    
    # Consecutive up/down bars
    features['consecutive_up'] = (df['close'] > df['close'].shift(1)).astype(int)
    features['consecutive_up'] = features['consecutive_up'].groupby(
        (features['consecutive_up'] != features['consecutive_up'].shift()).cumsum()
    ).cumsum() * features['consecutive_up']
    
    features['consecutive_down'] = (df['close'] < df['close'].shift(1)).astype(int)
    features['consecutive_down'] = features['consecutive_down'].groupby(
        (features['consecutive_down'] != features['consecutive_down'].shift()).cumsum()
    ).cumsum() * features['consecutive_down']
    
    return features


def generate_all_features(symbol_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Generate features for all symbols without cross-asset dependencies."""
    logger.info("Generating single-symbol features (NO cross-asset)...")
    
    all_features = []
    
    for symbol, df in symbol_data.items():
        logger.info(f"Processing {symbol}...")
        
        # Generate single-symbol features
        features = generate_single_symbol_features(df, symbol)
        
        # Add order flow features if possible
        try:
            order_flow = get_order_flow_features(df)
            features = pd.concat([features, order_flow], axis=1)
            logger.info(f"  Added {len(order_flow.columns)} order flow features")
        except Exception as e:
            logger.warning(f"  Order flow features unavailable: {e}")
        
        all_features.append(features)
    
    # Combine all symbols
    combined = pd.concat(all_features, axis=0)
    
    # Clean up
    combined = combined.replace([np.inf, -np.inf], np.nan)
    combined = combined.dropna(subset=['target'])
    combined = combined.ffill().fillna(0)
    
    # Clip extreme values
    feature_cols = [c for c in combined.columns if c not in ['symbol', 'target', 'close']]
    for col in feature_cols:
        if combined[col].dtype in [np.float64, np.float32]:
            combined[col] = combined[col].clip(-10, 10)
    
    logger.info(f"Generated {len(feature_cols)} features for {len(combined)} samples")
    
    return combined


def prepare_training_data(features: pd.DataFrame):
    """Prepare features and target for training."""
    # Separate target
    target = features['target'].values
    
    # Remove non-feature columns and any cross-asset features that might have slipped in
    exclude_cols = ['symbol', 'target', 'close', 'returns'] + CROSS_ASSET_FEATURES
    feature_cols = [c for c in features.columns if c not in exclude_cols]
    
    # Double-check no cross-asset features
    for col in feature_cols:
        for cross in CROSS_ASSET_FEATURES:
            if cross in col:
                feature_cols.remove(col)
                logger.warning(f"Removed cross-asset feature: {col}")
                break
    
    X = features[feature_cols].values
    
    logger.info(f"Prepared {X.shape[0]} samples with {X.shape[1]} features")
    logger.info(f"Features: {feature_cols[:10]}... (showing first 10)")
    
    return X, target, feature_cols


def train_and_evaluate(X: np.ndarray, y: np.ndarray, feature_cols: List[str]):
    """Train models and evaluate performance."""
    
    # Split data (time-series aware - don't shuffle)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    
    # =============================================
    # HYPERPARAMETER OPTIMIZATION
    # =============================================
    logger.info("\n" + "=" * 50)
    logger.info("Running Hyperparameter Optimization")
    logger.info("=" * 50)
    
    hyperopt_results = run_hyperparameter_optimization(
        X_train, y_train,
        n_trials=TRAIN_CONFIG['training']['hyperopt_trials'],
        timeout_per_model=TRAIN_CONFIG['training']['hyperopt_timeout']
    )
    
    logger.info(f"\nBest model: {hyperopt_results['best_name']} with accuracy {hyperopt_results['best_score']:.4f}")
    
    # =============================================
    # TRAIN STACKING ENSEMBLE
    # =============================================
    logger.info("\n" + "=" * 50)
    logger.info("Training Stacking Ensemble")
    logger.info("=" * 50)
    
    # Extract optimized params
    optimized_params = None
    if 'results' in hyperopt_results:
        optimized_params = {
            name: result.best_params 
            for name, result in hyperopt_results['results'].items()
            if hasattr(result, 'best_params')
        }
    
    ensemble = train_stacking_ensemble(X_train, y_train, optimized_params)
    
    # =============================================
    # EVALUATE ON TEST SET
    # =============================================
    logger.info("\n" + "=" * 50)
    logger.info("Evaluating on Test Set")
    logger.info("=" * 50)
    
    y_pred = ensemble.predict(X_test)
    y_proba = ensemble.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    logger.info(f"\nTest Results:")
    logger.info(f"  Accuracy:  {accuracy:.4f}")
    logger.info(f"  Precision: {precision:.4f}")
    logger.info(f"  Recall:    {recall:.4f}")
    logger.info(f"  F1 Score:  {f1:.4f}")
    
    logger.info("\nClassification Report:")
    logger.info("\n" + classification_report(y_test, y_pred, target_names=['Down', 'Up']))
    
    # Confidence calibration
    logger.info("\nConfidence Analysis:")
    for threshold in [0.55, 0.60, 0.65, 0.70, 0.75]:
        high_conf_mask = (y_proba > threshold) | (y_proba < (1 - threshold))
        if high_conf_mask.sum() > 0:
            high_conf_acc = accuracy_score(y_test[high_conf_mask], y_pred[high_conf_mask])
            logger.info(f"  Conf > {threshold:.0%}: {high_conf_mask.sum()} samples, Accuracy: {high_conf_acc:.4f}")
    
    return ensemble, hyperopt_results, {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def save_models(ensemble, hyperopt_results, feature_cols, metrics):
    """Save all trained models."""
    output_dir = Path(TRAIN_CONFIG['output']['model_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save stacking ensemble
    if ensemble:
        ensemble.save(output_dir / "stacking_ensemble.joblib")
        logger.info(f"Saved stacking ensemble")
    
    # Save hyperopt results
    if hyperopt_results:
        joblib.dump(hyperopt_results, output_dir / "hyperopt_results.joblib")
        logger.info(f"Saved hyperopt results")
    
    # Save feature names (IMPORTANT for prediction)
    joblib.dump(feature_cols, output_dir / "feature_names.joblib")
    logger.info(f"Saved {len(feature_cols)} feature names")
    
    # Save training metadata
    metadata = {
        'training_date': datetime.now().isoformat(),
        'n_features': len(feature_cols),
        'cross_asset_features_excluded': CROSS_ASSET_FEATURES,
        'metrics': metrics,
        'config': TRAIN_CONFIG
    }
    joblib.dump(metadata, output_dir / "training_metadata.joblib")
    
    logger.info(f"\nAll models saved to {output_dir}")


def main():
    """Main training pipeline."""
    logger.info("=" * 60)
    logger.info("TRAINING WITHOUT CROSS-ASSET FEATURES")
    logger.info("=" * 60)
    logger.info("\nThis training run excludes features that require")
    logger.info("cross-asset data (BTC/ETH) which aren't available")
    logger.info("at prediction time for single-symbol trading.")
    logger.info("")
    logger.info("Excluded features:")
    for feat in CROSS_ASSET_FEATURES:
        logger.info(f"  - {feat}")
    logger.info("")
    
    # 1. Load data
    logger.info("\n[1/4] Loading existing data...")
    symbol_data = load_existing_data()
    
    if not symbol_data:
        logger.error("No data found. Run data download first.")
        return
    
    # 2. Generate features (without cross-asset)
    logger.info("\n[2/4] Generating features...")
    features = generate_all_features(symbol_data)
    
    # 3. Prepare training data
    logger.info("\n[3/4] Preparing training data...")
    X, y, feature_cols = prepare_training_data(features)
    
    # Verify no cross-asset features
    for col in feature_cols:
        if any(cross in col for cross in CROSS_ASSET_FEATURES):
            logger.error(f"Cross-asset feature found: {col}")
            return
    
    logger.info(f"\n✓ Verified: No cross-asset features in training data")
    logger.info(f"  Total features: {len(feature_cols)}")
    
    # 4. Train and evaluate
    logger.info("\n[4/4] Training and evaluating...")
    ensemble, hyperopt_results, metrics = train_and_evaluate(X, y, feature_cols)
    
    # Save everything
    save_models(ensemble, hyperopt_results, feature_cols, metrics)
    
    # Final summary
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Final Test Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"Final Test F1 Score: {metrics['f1']:.4f}")
    logger.info(f"\nModels saved to: {TRAIN_CONFIG['output']['model_dir']}")
    logger.info("\nNext steps:")
    logger.info("1. Run backtest to validate on historical data")
    logger.info("2. Test on demo account")
    logger.info("3. Monitor for drift and retrain periodically")


if __name__ == "__main__":
    main()
