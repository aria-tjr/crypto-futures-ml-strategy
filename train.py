#!/usr/bin/env python3
"""
Main training script for Crypto Futures Trading Strategy.

This script orchestrates:
1. Data download and preprocessing
2. Feature engineering
3. Regime model training
4. Signal calibration
5. Walk-forward backtesting
6. Performance evaluation

Usage:
    python train.py --config config/config.yaml
    python train.py --download-only
    python train.py --backtest-only
"""

import argparse
import asyncio
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import yaml
from loguru import logger

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data.data_loader import DataLoader, download_historical_data
from src.data.preprocessor import DataPreprocessor, preprocess_all_data
from src.data.features import FeatureEngineer, create_feature_matrix
from src.signals.aggregator import SignalAggregator, calculate_all_alphas
from src.regime.detector import RegimeDetector
from src.portfolio.optimizer import PortfolioOptimizer, estimate_covariance
from src.portfolio.risk_manager import RiskManager
from src.backtest.engine import BacktestEngine, run_walk_forward_backtest
from src.backtest.metrics import PerformanceMetrics
from src.utils.logger import setup_logger


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def download_data(config: Dict) -> None:
    """Download historical data from exchange."""
    logger.info("=" * 60)
    logger.info("STEP 1: Downloading Historical Data")
    logger.info("=" * 60)
    
    data_config = config.get("data", {})
    universe_config = config.get("universe", {})
    
    exchange = data_config.get("exchange", "binance")
    timeframes = data_config.get("timeframes", ["5m", "15m", "1h", "4h"])
    lookback_days = data_config.get("lookback_days", 365)
    top_n = universe_config.get("top_n", 50)
    
    data_dir = Path("data/raw")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Exchange: {exchange}")
    logger.info(f"Timeframes: {timeframes}")
    logger.info(f"Lookback: {lookback_days} days")
    logger.info(f"Universe: Top {top_n} by volume")
    
    # Run async download
    asyncio.run(download_historical_data(
        symbols=None,  # Auto-detect top N
        exchange=exchange,
        timeframes=timeframes,
        days=lookback_days,
        data_dir=str(data_dir),
        top_n=top_n
    ))
    
    logger.info("Data download complete!")


def load_and_preprocess_data(config: Dict) -> Dict[str, Dict[str, pd.DataFrame]]:
    """Load and preprocess downloaded data."""
    logger.info("=" * 60)
    logger.info("STEP 2: Loading and Preprocessing Data")
    logger.info("=" * 60)
    
    data_dir = Path("data/raw")
    timeframes = config.get("data", {}).get("timeframes", ["5m"])
    
    loader = DataLoader(data_dir=str(data_dir))
    preprocessor = DataPreprocessor()
    
    all_data = {}
    
    for tf in timeframes:
        logger.info(f"Loading {tf} data...")
        
        # Load raw data
        raw_data = loader.load_data(prefix=f"ohlcv_{tf}")
        
        if not raw_data:
            logger.warning(f"No data found for timeframe {tf}")
            continue
        
        # Preprocess
        cleaned, returns, volatility = preprocess_all_data(raw_data, preprocessor)
        
        all_data[tf] = {
            "ohlcv": cleaned,
            "returns": returns,
            "volatility": volatility
        }
        
        logger.info(f"Loaded {len(cleaned)} symbols for {tf}")
    
    # Load funding data
    funding_data = loader.load_data(prefix="funding")
    if funding_data:
        all_data["funding"] = funding_data
        logger.info(f"Loaded funding data for {len(funding_data)} symbols")
    
    return all_data


def train_regime_model(
    data: Dict[str, Dict[str, pd.DataFrame]],
    config: Dict
) -> RegimeDetector:
    """Train the regime detection model."""
    logger.info("=" * 60)
    logger.info("STEP 3: Training Regime Detection Model")
    logger.info("=" * 60)
    
    regime_config = config.get("regime", {})
    
    # Use primary timeframe for regime detection
    primary_tf = config.get("data", {}).get("timeframes", ["5m"])[0]
    
    if primary_tf not in data:
        logger.error(f"No data for primary timeframe {primary_tf}")
        return RegimeDetector()
    
    ohlcv_data = data[primary_tf]["ohlcv"]
    
    # Initialize and fit detector
    detector = RegimeDetector(
        n_states=regime_config.get("n_states", 4),
        lookback_days=regime_config.get("lookback_days", 90)
    )
    
    detector.fit(ohlcv_data)
    
    # Get regime statistics
    stats = detector.get_regime_statistics(ohlcv_data)
    
    logger.info("Regime Statistics:")
    for regime, s in stats.items():
        logger.info(f"  {regime}: {s['frequency']:.1%} of time, "
                   f"avg momentum={s['avg_momentum']:.2f}, "
                   f"avg volatility={s['avg_volatility']:.2f}")
    
    # Save model
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    detector.save(str(model_dir / "regime_model.joblib"))
    
    return detector


def calibrate_signals(
    data: Dict[str, Dict[str, pd.DataFrame]],
    config: Dict
) -> Dict:
    """Calibrate signal weights based on historical IC."""
    logger.info("=" * 60)
    logger.info("STEP 4: Calibrating Signal Weights")
    logger.info("=" * 60)
    
    signal_config = config.get("signals", {})
    primary_tf = config.get("data", {}).get("timeframes", ["5m"])[0]
    
    if primary_tf not in data:
        return {}
    
    ohlcv_data = data[primary_tf]["ohlcv"]
    funding_data = data.get("funding", {})
    
    aggregator = SignalAggregator(signal_config)
    
    # Calculate signals for each symbol
    all_ics = {}
    
    for symbol, ohlcv in ohlcv_data.items():
        funding = funding_data.get(symbol)
        
        try:
            signals = aggregator.calculate_all_signals(ohlcv, funding=funding)
            returns = ohlcv["close"].pct_change().shift(-1)  # Forward returns
            
            # Calculate IC for each signal category
            for category, sig_df in signals.items():
                for col in sig_df.columns:
                    if "composite" in col:
                        signal = sig_df[col]
                        ic = signal.corr(returns)
                        
                        key = f"{category}_{col}"
                        if key not in all_ics:
                            all_ics[key] = []
                        all_ics[key].append(ic)
                        
        except Exception as e:
            logger.warning(f"Error processing {symbol}: {e}")
            continue
    
    # Average ICs across symbols
    avg_ics = {k: np.mean(v) for k, v in all_ics.items() if v}
    
    logger.info("Average Information Coefficients:")
    for signal, ic in sorted(avg_ics.items(), key=lambda x: abs(x[1]), reverse=True):
        logger.info(f"  {signal}: {ic:.4f}")
    
    return avg_ics


def run_backtest(
    data: Dict[str, Dict[str, pd.DataFrame]],
    config: Dict,
    walk_forward: bool = True
) -> Dict:
    """Run backtesting."""
    logger.info("=" * 60)
    logger.info("STEP 5: Running Backtest")
    logger.info("=" * 60)
    
    backtest_config = config.get("backtest", {})
    primary_tf = config.get("data", {}).get("timeframes", ["5m"])[0]
    
    if primary_tf not in data:
        logger.error(f"No data for primary timeframe {primary_tf}")
        return {}
    
    ohlcv_data = data[primary_tf]["ohlcv"]
    funding_data = data.get("funding", {})
    
    initial_capital = backtest_config.get("initial_capital", 100000)
    
    if walk_forward:
        # Walk-forward backtest
        train_days = backtest_config.get("train_days", 180)
        test_days = backtest_config.get("test_days", 30)
        
        logger.info(f"Running walk-forward backtest...")
        logger.info(f"Training window: {train_days} days")
        logger.info(f"Test window: {test_days} days")
        
        results = run_walk_forward_backtest(
            ohlcv_data,
            funding_data,
            train_days=train_days,
            test_days=test_days,
            initial_capital=initial_capital,
            config=config
        )
        
        # Aggregate results
        if results:
            all_returns = [r.get("total_return", 0) for r in results]
            all_sharpes = [r.get("sharpe_ratio", 0) for r in results]
            all_mdd = [r.get("max_drawdown", 0) for r in results]
            
            logger.info("\nWalk-Forward Results Summary:")
            logger.info(f"  Number of folds: {len(results)}")
            logger.info(f"  Avg Return: {np.mean(all_returns):.2%}")
            logger.info(f"  Avg Sharpe: {np.mean(all_sharpes):.2f}")
            logger.info(f"  Avg Max DD: {np.mean(all_mdd):.2%}")
            logger.info(f"  Win Rate (positive folds): {sum(1 for r in all_returns if r > 0)/len(all_returns):.1%}")
            
            return {"walk_forward": results}
    else:
        # Single backtest
        engine = BacktestEngine(initial_capital=initial_capital, config=config)
        
        results = engine.run(ohlcv_data, funding_data)
        
        if results:
            metrics = PerformanceMetrics(results["equity_curve"]["equity"])
            metrics.print_summary(results.get("trades", []))
        
        return {"single": results}
    
    return {}


def save_results(results: Dict, output_dir: str = "results", generate_plots: bool = True) -> None:
    """Save backtest results and generate reports."""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Extract key metrics for summary
    summary_metrics = {}
    if 'walk_forward' in results and results['walk_forward']:
        folds = results['walk_forward']
        summary_metrics = {
            'n_folds': len(folds),
            'avg_return': np.mean([f.get('total_return', 0) for f in folds]),
            'avg_sharpe': np.mean([f.get('sharpe_ratio', 0) for f in folds]),
            'avg_max_dd': np.mean([f.get('max_drawdown', 0) for f in folds]),
            'total_trades': sum([f.get('total_trades', 0) for f in folds]),
            'best_fold_return': max([f.get('total_return', 0) for f in folds]),
            'worst_fold_return': min([f.get('total_return', 0) for f in folds]),
        }
    
    # Save summary YAML (just metrics, not full data)
    summary = {
        "timestamp": timestamp,
        "metrics": summary_metrics
    }
    
    with open(output_path / f"summary_{timestamp}.yaml", "w") as f:
        yaml.dump(summary, f)
    
    # Generate visualization reports if requested
    if generate_plots:
        try:
            from src.backtest.visualization import PerformanceVisualizer
            
            visualizer = PerformanceVisualizer(str(output_path))
            
            # Get equity curve from first fold if available
            if 'walk_forward' in results and results['walk_forward']:
                for fold in results['walk_forward']:
                    if 'equity_curve' in fold and fold['equity_curve'] is not None:
                        equity_df = fold['equity_curve']
                        trades = fold.get('trades', [])
                        
                        # Generate report
                        report_dir = visualizer.generate_report(
                            fold, equity_df, trades, timestamp
                        )
                        logger.info(f"Generated visual report in {report_dir}")
                        break
        except Exception as e:
            logger.warning(f"Could not generate visual reports: {e}")
    
    logger.info(f"Results saved to {output_path}")


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description="Train Crypto Futures Strategy")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("--download-only", action="store_true", help="Only download data")
    parser.add_argument("--backtest-only", action="store_true", help="Only run backtest")
    parser.add_argument("--no-walk-forward", action="store_true", help="Single backtest instead of walk-forward")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logger(level=args.log_level)
    
    logger.info("=" * 60)
    logger.info("CRYPTO FUTURES TRADING STRATEGY - TRAINING PIPELINE")
    logger.info("=" * 60)
    
    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)
    
    config = load_config(str(config_path))
    logger.info(f"Loaded config from {config_path}")
    
    # Step 1: Download data (if needed)
    if args.download_only or not args.backtest_only:
        data_dir = Path("data/raw")
        if not list(data_dir.glob("*.parquet")) or args.download_only:
            download_data(config)
            if args.download_only:
                logger.info("Download complete. Exiting.")
                return
    
    # Step 2: Load and preprocess
    data = load_and_preprocess_data(config)
    
    if not data:
        logger.error("No data loaded. Run with --download-only first.")
        sys.exit(1)
    
    # Step 3: Train regime model
    if not args.backtest_only:
        detector = train_regime_model(data, config)
    
    # Step 4: Calibrate signals
    if not args.backtest_only:
        signal_ics = calibrate_signals(data, config)
    
    # Step 5: Run backtest
    results = run_backtest(
        data, 
        config, 
        walk_forward=not args.no_walk_forward
    )
    
    # Save results
    save_results(results)
    
    logger.info("=" * 60)
    logger.info("TRAINING PIPELINE COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
