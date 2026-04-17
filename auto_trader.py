#!/usr/bin/env python3
"""
Bybit Auto Trader - Cryptocurrency Futures Trading Bot

For Bybit Demo Account (real market data, virtual funds)

Usage:
    1. Set your API credentials in config/trading_config.yaml
    2. Run: python auto_trader.py
    3. Press Ctrl+C to stop

Features:
    - ML model integration (GRU, CryptoMamba, Ensemble)
    - Real-time data via WebSocket
    - Automatic order execution
    - Position and risk management
    - Circuit breakers for safety
"""

import os
import sys
import asyncio
import argparse
from pathlib import Path

import yaml
from loguru import logger

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.trading.trading_bot import TradingBot, TradingBotConfig, run_trading_bot
from src.utils.logger import setup_logger


def load_config(config_path: str) -> TradingBotConfig:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    api_config = config.get('api', {})
    risk_config = config.get('risk', {})
    stops_config = config.get('stops', {})
    strategy_config = config.get('strategy', {})
    state_config = config.get('state', {})
    
    return TradingBotConfig(
        # API
        api_key=api_config.get('api_key', ''),
        api_secret=api_config.get('api_secret', ''),
        demo=api_config.get('demo', True),
        
        # Symbols
        symbols=config.get('symbols', ['BTCUSDT', 'ETHUSDT']),
        
        # Timeframes
        timeframes=config.get('timeframes', ['5', '15']),
        signal_timeframe=config.get('signal_timeframe', '5'),
        
        # Strategy
        strategy_interval_seconds=strategy_config.get('interval_seconds', 60),
        min_confidence=strategy_config.get('min_confidence', 0.60),
        min_data_points=strategy_config.get('min_data_points', 100),
        
        # Risk
        risk_per_trade=risk_config.get('risk_per_trade', 0.01),
        max_position_pct=risk_config.get('max_position_pct', 0.15),
        max_drawdown=risk_config.get('max_drawdown', 0.10),
        leverage=risk_config.get('leverage', 10),
        
        # Stops
        stop_loss_pct=stops_config.get('stop_loss_pct', 0.02),
        take_profit_pct=stops_config.get('take_profit_pct', 0.04),
        trailing_stop=stops_config.get('trailing_stop', True),
        
        # State
        state_file=state_config.get('save_file', 'bot_state.json')
    )


def validate_config(config: TradingBotConfig) -> bool:
    """Validate configuration."""
    errors = []
    
    if not config.api_key:
        errors.append("API key is required")
    
    if not config.api_secret:
        errors.append("API secret is required")
    
    if not config.symbols:
        errors.append("At least one trading symbol is required")
    
    if config.risk_per_trade > 0.05:
        errors.append("Risk per trade should not exceed 5%")
    
    if config.max_drawdown > 0.20:
        errors.append("Max drawdown should not exceed 20%")
    
    if errors:
        logger.error("Configuration errors:")
        for error in errors:
            logger.error(f"  - {error}")
        return False
    
    return True


def print_banner():
    """Print startup banner."""
    banner = """
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║     ██████╗ ██╗   ██╗██████╗ ██╗████████╗                    ║
║     ██╔══██╗╚██╗ ██╔╝██╔══██╗██║╚══██╔══╝                    ║
║     ██████╔╝ ╚████╔╝ ██████╔╝██║   ██║                       ║
║     ██╔══██╗  ╚██╔╝  ██╔══██╗██║   ██║                       ║
║     ██████╔╝   ██║   ██████╔╝██║   ██║                       ║
║     ╚═════╝    ╚═╝   ╚═════╝ ╚═╝   ╚═╝                       ║
║                                                              ║
║          AUTO TRADER - CRYPTO FUTURES                        ║
║                                                              ║
║    ML-Powered Trading Bot for Bybit Demo Account             ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""
    print(banner)


def print_config_summary(config: TradingBotConfig):
    """Print configuration summary."""
    logger.info("="*60)
    logger.info("CONFIGURATION SUMMARY")
    logger.info("="*60)
    logger.info(f"Mode: {'DEMO' if config.demo else '⚠️  LIVE TRADING ⚠️'}")
    logger.info(f"Symbols: {', '.join(config.symbols)}")
    logger.info(f"Timeframes: {', '.join(config.timeframes)} (signal: {config.signal_timeframe}m)")
    logger.info(f"Strategy interval: {config.strategy_interval_seconds}s")
    logger.info(f"Min confidence: {config.min_confidence:.0%}")
    logger.info(f"Leverage: {config.leverage}x")
    logger.info("")
    logger.info("Risk Settings:")
    logger.info(f"  Risk per trade: {config.risk_per_trade:.1%}")
    logger.info(f"  Max position: {config.max_position_pct:.0%}")
    logger.info(f"  Max drawdown: {config.max_drawdown:.0%}")
    logger.info(f"  Stop loss: {config.stop_loss_pct:.1%}")
    logger.info(f"  Take profit: {config.take_profit_pct:.1%}")
    logger.info("="*60)


async def main_async(config: TradingBotConfig):
    """Main async entry point."""
    await run_trading_bot(config)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Bybit Auto Trader - Cryptocurrency Futures Trading Bot"
    )
    parser.add_argument(
        "--config",
        default="config/trading_config.yaml",
        help="Path to trading configuration file"
    )
    parser.add_argument(
        "--api-key",
        help="Bybit API key (overrides config file)"
    )
    parser.add_argument(
        "--api-secret",
        help="Bybit API secret (overrides config file)"
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use live trading (default is demo)"
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        help="Trading symbols (overrides config file)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print configuration and exit without trading"
    )
    
    args = parser.parse_args()
    
    # Print banner
    print_banner()
    
    # Setup logging
    setup_logger()
    
    # Load configuration
    if not os.path.exists(args.config):
        logger.error(f"Configuration file not found: {args.config}")
        logger.info("Create config/trading_config.yaml with your API credentials")
        return 1
    
    config = load_config(args.config)
    
    # Override with command line arguments
    if args.api_key:
        config.api_key = args.api_key
    if args.api_secret:
        config.api_secret = args.api_secret
    if args.live:
        config.demo = False
    if args.symbols:
        config.symbols = args.symbols
    
    # Allow environment variables
    if not config.api_key:
        config.api_key = os.environ.get('BYBIT_API_KEY', '')
    if not config.api_secret:
        config.api_secret = os.environ.get('BYBIT_API_SECRET', '')
    
    # Validate configuration
    if not validate_config(config):
        logger.error("Invalid configuration. Please fix the errors above.")
        return 1
    
    # Print configuration summary
    print_config_summary(config)
    
    # Dry run - just print config and exit
    if args.dry_run:
        logger.info("Dry run mode - exiting without trading")
        return 0
    
    # Safety warning for live trading
    if not config.demo:
        logger.warning("="*60)
        logger.warning("⚠️  WARNING: LIVE TRADING MODE ⚠️")
        logger.warning("You are about to trade with REAL money!")
        logger.warning("="*60)
        
        confirm = input("Type 'CONFIRM' to proceed with live trading: ")
        if confirm != "CONFIRM":
            logger.info("Cancelled by user")
            return 0
    
    # Run the bot
    try:
        asyncio.run(main_async(config))
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
