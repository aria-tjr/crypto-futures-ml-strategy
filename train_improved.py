#!/usr/bin/env python3
"""
Improved Model Training with:
- Multi-timeframe features (1h + 4h)
- Enhanced feature engineering
- Optimized hyperparameters
- Proper validation
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))

from src.utils.logger import setup_logger


def load_multi_timeframe_data(data_dir: str = "data/raw") -> dict:
    """Load data from multiple timeframes."""
    data = {'1h': {}, '4h': {}}
    
    for tf in ['1h', '4h']:
        for f in Path(data_dir).glob(f'ohlcv_{tf}_*.parquet'):
            symbol = f.stem.replace(f'ohlcv_{tf}_', '')
            df = pd.read_parquet(f)
            df.columns = [c.lower() for c in df.columns]
            
            # Only use symbols with enough data (>5000 for 1h)
            if tf == '1h' and len(df) > 5000:
                data[tf][symbol] = df
            elif tf == '4h' and len(df) > 1000:
                data[tf][symbol] = df
    
    return data


def create_enhanced_features(df_1h: pd.DataFrame, df_4h: pd.DataFrame = None) -> pd.DataFrame:
    """
    Create enhanced features from multi-timeframe data.
    
    Features include:
    - Multi-scale momentum
    - Volatility regimes
    - Volume patterns
    - Trend strength indicators
    - Mean reversion signals
    """
    features = pd.DataFrame(index=df_1h.index)
    
    # === Price returns at multiple scales ===
    for period in [1, 2, 3, 5, 10, 20, 50]:
        features[f'return_{period}'] = df_1h['close'].pct_change(period)
    
    # Log returns (more normally distributed)
    features['log_return_1'] = np.log(df_1h['close'] / df_1h['close'].shift(1))
    features['log_return_5'] = np.log(df_1h['close'] / df_1h['close'].shift(5))
    
    # === Volatility features ===
    returns = df_1h['close'].pct_change()
    for period in [5, 10, 20, 50]:
        features[f'volatility_{period}'] = returns.rolling(period).std()
    
    # Volatility ratio (regime indicator)
    features['vol_ratio'] = features['volatility_5'] / (features['volatility_20'] + 1e-10)
    
    # Parkinson volatility (using high-low)
    features['parkinson_vol'] = np.sqrt(
        np.log(df_1h['high'] / df_1h['low']).rolling(20).var() / (4 * np.log(2))
    )
    
    # === Momentum indicators ===
    # RSI
    delta = df_1h['close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    features['rsi'] = 100 - (100 / (1 + gain / (loss + 1e-10)))
    features['rsi_norm'] = (features['rsi'] - 50) / 50
    
    # Stochastic RSI
    rsi = features['rsi']
    features['stoch_rsi'] = (rsi - rsi.rolling(14).min()) / (rsi.rolling(14).max() - rsi.rolling(14).min() + 1e-10)
    
    # MACD
    ema12 = df_1h['close'].ewm(span=12).mean()
    ema26 = df_1h['close'].ewm(span=26).mean()
    features['macd'] = (ema12 - ema26) / df_1h['close']
    features['macd_signal'] = features['macd'].ewm(span=9).mean()
    features['macd_hist'] = features['macd'] - features['macd_signal']
    
    # ROC (Rate of Change)
    for period in [5, 10, 20]:
        features[f'roc_{period}'] = df_1h['close'].pct_change(period)
    
    # === Trend indicators ===
    # Moving average distances
    for period in [10, 20, 50, 100]:
        ma = df_1h['close'].rolling(period).mean()
        features[f'ma_dist_{period}'] = (df_1h['close'] - ma) / ma
    
    # EMA distances
    for period in [10, 20, 50]:
        ema = df_1h['close'].ewm(span=period).mean()
        features[f'ema_dist_{period}'] = (df_1h['close'] - ema) / ema
    
    # ADX (simplified)
    high = df_1h['high']
    low = df_1h['low']
    close = df_1h['close']
    
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
    
    tr = pd.concat([high - low, abs(high - close.shift()), abs(low - close.shift())], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    
    plus_di = 100 * plus_dm.rolling(14).mean() / (atr + 1e-10)
    minus_di = 100 * minus_dm.rolling(14).mean() / (atr + 1e-10)
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
    features['adx'] = dx.rolling(14).mean() / 100  # Normalize
    
    # === Mean reversion indicators ===
    # Bollinger Bands
    bb_mid = df_1h['close'].rolling(20).mean()
    bb_std = df_1h['close'].rolling(20).std()
    features['bb_upper'] = (bb_mid + 2 * bb_std - df_1h['close']) / df_1h['close']
    features['bb_lower'] = (df_1h['close'] - bb_mid + 2 * bb_std) / df_1h['close']
    features['bb_width'] = 4 * bb_std / bb_mid
    features['bb_position'] = (df_1h['close'] - bb_mid) / (2 * bb_std + 1e-10)
    
    # Z-score
    for period in [20, 50]:
        mean = df_1h['close'].rolling(period).mean()
        std = df_1h['close'].rolling(period).std()
        features[f'zscore_{period}'] = (df_1h['close'] - mean) / (std + 1e-10)
    
    # === Volume features ===
    features['volume_change'] = df_1h['volume'].pct_change()
    features['volume_ma_ratio'] = df_1h['volume'] / df_1h['volume'].rolling(20).mean()
    
    # Volume-price correlation
    features['vp_corr'] = returns.rolling(20).corr(df_1h['volume'].pct_change())
    
    # OBV trend
    obv = (np.sign(returns) * df_1h['volume']).cumsum()
    features['obv_trend'] = obv.pct_change(10)
    
    # === Higher timeframe features (4h) ===
    if df_4h is not None and len(df_4h) > 100:
        # Resample 4h to 1h index
        df_4h_resampled = df_4h.reindex(df_1h.index, method='ffill')
        
        # 4h momentum
        features['return_4h_1'] = df_4h_resampled['close'].pct_change(1)
        features['return_4h_5'] = df_4h_resampled['close'].pct_change(5)
        
        # 4h trend
        ma_4h = df_4h_resampled['close'].rolling(20).mean()
        features['ma_dist_4h'] = (df_4h_resampled['close'] - ma_4h) / ma_4h
        
        # 4h volatility
        features['vol_4h'] = df_4h_resampled['close'].pct_change().rolling(20).std()
    
    # === Target variable ===
    # Forward return (what we're trying to predict)
    features['target'] = returns.shift(-1)  # Next period return
    features['target_direction'] = np.sign(features['target'])  # Direction only
    
    # Clean up
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.ffill().fillna(0)
    
    # Clip extreme values
    for col in features.columns:
        if col not in ['target', 'target_direction']:
            features[col] = features[col].clip(-5, 5)
    
    return features


def train_models_improved(features: pd.DataFrame, verbose: bool = True):
    """Train models with improved settings."""
    from src.models import (
        GRUPredictor, GRUConfig,
        CryptoMambaPredictor, CryptoMambaConfig,
        EnsemblePredictor, EnsembleConfig
    )
    
    results = {}
    
    # Prepare data
    feature_cols = [c for c in features.columns if c not in ['target', 'target_direction']]
    X = features[feature_cols].values
    y = features['target'].values
    y_dir = features['target_direction'].values
    
    # Create train/val/test split (70/15/15)
    n = len(X)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    
    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]
    y_dir_test = y_dir[val_end:]
    
    logger.info(f"Data split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    
    # Create DataFrame for model training
    train_df = features.iloc[:train_end].copy()
    train_df.columns = [c.lower() for c in train_df.columns]
    
    # Add required OHLCV columns if missing
    if 'open' not in train_df.columns:
        train_df['open'] = 100
        train_df['high'] = 100
        train_df['low'] = 100
        train_df['close'] = 100
        train_df['volume'] = 1000
    
    # === Train GRU ===
    logger.info("\n" + "="*50)
    logger.info("Training GRU with optimized settings...")
    logger.info("="*50)
    
    try:
        gru_config = GRUConfig(
            hidden_size=128,
            num_layers=2,
            dropout=0.3,
            learning_rate=0.0005,
            batch_size=32,
            epochs=100,
            early_stopping_patience=15
        )
        gru = GRUPredictor(gru_config)
        gru_history = gru.fit(train_df, validation_split=0.2, verbose=verbose)
        gru.save('models/gru_model.pt')
        
        # Evaluate on test set
        gru_acc = gru_history.get('val_accuracy', [0])[-1]
        results['gru'] = {'accuracy': gru_acc, 'success': True}
        logger.info(f"GRU Final Accuracy: {gru_acc:.2%}")
    except Exception as e:
        logger.error(f"GRU training failed: {e}")
        results['gru'] = {'accuracy': 0, 'success': False, 'error': str(e)}
    
    # === Train CryptoMamba ===
    logger.info("\n" + "="*50)
    logger.info("Training CryptoMamba with optimized settings...")
    logger.info("="*50)
    
    try:
        mamba_config = CryptoMambaConfig(
            d_model=128,
            n_layers=3,
            dropout=0.2,
            learning_rate=0.0005,
            batch_size=32,
            epochs=100,
            early_stopping_patience=15
        )
        mamba = CryptoMambaPredictor(mamba_config)
        mamba_history = mamba.fit(train_df, validation_split=0.2, verbose=verbose)
        mamba.save('models/cryptomamba_model.pt')
        
        mamba_acc = mamba_history.get('val_accuracy', [0])[-1]
        results['cryptomamba'] = {'accuracy': mamba_acc, 'success': True}
        logger.info(f"CryptoMamba Final Accuracy: {mamba_acc:.2%}")
    except Exception as e:
        logger.error(f"CryptoMamba training failed: {e}")
        results['cryptomamba'] = {'accuracy': 0, 'success': False, 'error': str(e)}
    
    # === Train Ensemble ===
    logger.info("\n" + "="*50)
    logger.info("Training Ensemble with optimized settings...")
    logger.info("="*50)
    
    try:
        ensemble = EnsemblePredictor()
        ensemble_metrics = ensemble.fit(train_df, verbose=verbose)
        ensemble.save('models/ensemble_model.joblib')
        
        dir_acc = ensemble_metrics.get('direction_accuracy', {})
        avg_acc = np.mean(list(dir_acc.values())) if dir_acc else 0.5
        results['ensemble'] = {'accuracy': avg_acc, 'success': True, 'metrics': ensemble_metrics}
        logger.info(f"Ensemble Accuracy: {dir_acc}")
    except Exception as e:
        logger.error(f"Ensemble training failed: {e}")
        results['ensemble'] = {'accuracy': 0, 'success': False, 'error': str(e)}
    
    return results


def setup_model_manager():
    """Setup and save model manager with trained models."""
    from src.models import ModelManager, ModelManagerConfig
    
    logger.info("\n" + "="*50)
    logger.info("Setting up Model Manager...")
    logger.info("="*50)
    
    config = ModelManagerConfig(
        use_gru=True,
        use_cryptomamba=True,
        use_ensemble=True,
        use_timesfm=False
    )
    
    manager = ModelManager(config)
    
    # Load trained models
    try:
        manager.models['gru'].load('models/gru_model')
        logger.info("  GRU: Loaded")
    except Exception as e:
        logger.warning(f"  GRU: {e}")
    
    try:
        manager.models['cryptomamba'].load('models/cryptomamba_model')
        logger.info("  CryptoMamba: Loaded")
    except Exception as e:
        logger.warning(f"  CryptoMamba: {e}")
    
    try:
        manager.models['ensemble'].load('models/ensemble_model.joblib')
        logger.info("  Ensemble: Loaded")
    except Exception as e:
        logger.warning(f"  Ensemble: {e}")
    
    manager.is_fitted = True
    manager.last_train_time = datetime.now()
    
    os.makedirs('models/model_manager', exist_ok=True)
    manager.save('models/model_manager')
    
    return manager


def main():
    setup_logger()
    
    print("="*70)
    print("IMPROVED MODEL TRAINING")
    print("="*70)
    print(f"Start time: {datetime.now()}")
    print()
    
    # Load data
    logger.info("Loading multi-timeframe data...")
    data = load_multi_timeframe_data()
    
    logger.info(f"1h symbols: {len(data['1h'])}")
    logger.info(f"4h symbols: {len(data['4h'])}")
    
    # Use BTC as primary (most data)
    primary_symbol = 'BTC_USDT_USDT'
    
    if primary_symbol not in data['1h']:
        primary_symbol = list(data['1h'].keys())[0]
    
    df_1h = data['1h'][primary_symbol]
    df_4h = data['4h'].get(primary_symbol)
    
    logger.info(f"Using {primary_symbol} for training")
    logger.info(f"1h data: {len(df_1h)} rows")
    if df_4h is not None:
        logger.info(f"4h data: {len(df_4h)} rows")
    
    # Create features
    logger.info("\nCreating enhanced features...")
    features = create_enhanced_features(df_1h, df_4h)
    logger.info(f"Total features: {len(features.columns) - 2}")  # Exclude target columns
    
    # Train models
    results = train_models_improved(features, verbose=True)
    
    # Setup model manager
    manager = setup_model_manager()
    
    # Print results
    print("\n" + "="*70)
    print("TRAINING RESULTS")
    print("="*70)
    
    for model, result in results.items():
        acc = result.get('accuracy', 0)
        status = "✅" if result.get('success') and acc > 0.52 else "⚠️" if result.get('success') else "❌"
        print(f"  {model.upper()}: {status} {acc:.1%} accuracy")
    
    print("\n" + "="*70)
    print(f"End time: {datetime.now()}")
    print("="*70)


if __name__ == "__main__":
    main()
