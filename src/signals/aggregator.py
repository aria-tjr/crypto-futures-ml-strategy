"""Signal aggregation and weighting."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from .momentum import MomentumSignals
from .mean_reversion import MeanReversionSignals
from .volatility import VolatilitySignals
from .order_flow import OrderFlowSignals
from .funding import FundingSignals
from .cross_asset import CrossAssetSignals


class SignalAggregator:
    """
    Aggregates signals from all categories into final alpha scores.
    
    Supports:
    - IC-weighted aggregation
    - Regime-adaptive weighting
    - Signal decay and smoothing
    - Cross-sectional normalization
    """
    
    # Default category weights
    DEFAULT_WEIGHTS = {
        "momentum": 0.20,
        "mean_reversion": 0.15,
        "volatility": 0.15,
        "order_flow": 0.15,
        "funding": 0.15,
        "cross_asset": 0.20
    }
    
    # Regime-specific weight adjustments
    REGIME_WEIGHTS = {
        "trending": {
            "momentum": 0.35,
            "mean_reversion": 0.05,
            "volatility": 0.10,
            "order_flow": 0.15,
            "funding": 0.10,
            "cross_asset": 0.25
        },
        "trending_bullish": {
            "momentum": 0.35,
            "mean_reversion": 0.05,
            "volatility": 0.10,
            "order_flow": 0.15,
            "funding": 0.10,
            "cross_asset": 0.25
        },
        "trending_bearish": {
            "momentum": 0.30,
            "mean_reversion": 0.10,
            "volatility": 0.15,
            "order_flow": 0.15,
            "funding": 0.10,
            "cross_asset": 0.20
        },
        "mean_reverting": {
            "momentum": 0.05,
            "mean_reversion": 0.40,
            "volatility": 0.10,
            "order_flow": 0.15,
            "funding": 0.20,
            "cross_asset": 0.10
        },
        "high_volatility": {
            "momentum": 0.10,
            "mean_reversion": 0.15,
            "volatility": 0.35,
            "order_flow": 0.20,
            "funding": 0.10,
            "cross_asset": 0.10
        },
        "low_volatility": {
            "momentum": 0.15,
            "mean_reversion": 0.25,
            "volatility": 0.05,
            "order_flow": 0.10,
            "funding": 0.25,
            "cross_asset": 0.20
        }
    }
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize signal aggregator.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Initialize signal generators
        self.momentum = MomentumSignals(config.get("momentum", {}))
        self.mean_reversion = MeanReversionSignals(config.get("mean_reversion", {}))
        self.volatility = VolatilitySignals(config.get("volatility", {}))
        self.order_flow = OrderFlowSignals(config.get("order_flow", {}))
        self.funding = FundingSignals(config.get("funding", {}))
        self.cross_asset = CrossAssetSignals(**config.get("cross_asset", {}))
        
        # IC tracking for adaptive weighting
        self.signal_ics: Dict[str, pd.Series] = {}
        self.ic_window = config.get("ic_window", 60)
        
        # Signal decay
        self.decay_lambdas = config.get("decay_lambdas", {
            "momentum": 0.7,
            "mean_reversion": 0.8,
            "volatility": 0.9,
            "order_flow": 0.9,
            "funding": 0.5
        })
    
    def calculate_all_signals(
        self,
        ohlcv: pd.DataFrame,
        funding: Optional[pd.DataFrame] = None,
        liquidations: Optional[pd.DataFrame] = None,
        open_interest: Optional[pd.DataFrame] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Calculate all signals for a single asset.
        
        Args:
            ohlcv: OHLCV DataFrame
            funding: Funding rate DataFrame
            liquidations: Liquidation data DataFrame
            open_interest: Open interest DataFrame
            
        Returns:
            Dictionary of category -> signals DataFrame
        """
        all_signals = {}
        
        # Momentum signals
        all_signals["momentum"] = self.momentum.calculate(ohlcv)
        
        # Mean reversion signals
        all_signals["mean_reversion"] = self.mean_reversion.calculate(ohlcv)
        
        # Volatility signals
        all_signals["volatility"] = self.volatility.calculate(ohlcv)
        
        # Order flow signals
        all_signals["order_flow"] = self.order_flow.calculate(
            ohlcv,
            liquidations=liquidations,
            open_interest=open_interest
        )
        
        # Funding signals
        all_signals["funding"] = self.funding.calculate(ohlcv, funding=funding)
        
        return all_signals
    
    def aggregate_signals(
        self,
        signals: Dict[str, pd.DataFrame],
        regime: Optional[str] = None,
        use_ic_weights: bool = True,
        returns: Optional[pd.Series] = None
    ) -> pd.Series:
        """
        Aggregate all signals into final alpha score.
        
        Args:
            signals: Dictionary of category -> signals DataFrame
            regime: Current market regime (optional)
            use_ic_weights: Whether to use IC-based weighting
            returns: Historical returns for IC calculation
            
        Returns:
            Alpha score series
        """
        # Get category composites
        composites = {}
        for category, sig_df in signals.items():
            composite_col = f"{category.split('_')[0]}_composite"
            if composite_col in sig_df.columns:
                composites[category] = sig_df[composite_col]
            elif f"{category}_composite" in sig_df.columns:
                composites[category] = sig_df[f"{category}_composite"]
            else:
                # Average all signals in category
                composites[category] = sig_df.mean(axis=1)
        
        # Get category weights
        if regime and regime in self.REGIME_WEIGHTS:
            weights = self.REGIME_WEIGHTS[regime]
        else:
            weights = self.DEFAULT_WEIGHTS
        
        # Optionally adjust by IC
        if use_ic_weights and returns is not None:
            weights = self._adjust_weights_by_ic(composites, returns, weights)
        
        # Combine with weights
        index = list(composites.values())[0].index if composites else pd.DatetimeIndex([])
        alpha = pd.Series(0, index=index, dtype=float)
        
        for category, composite in composites.items():
            weight = weights.get(category, 0)
            alpha += weight * composite.fillna(0)
        
        return alpha
    
    def _adjust_weights_by_ic(
        self,
        composites: Dict[str, pd.Series],
        returns: pd.Series,
        base_weights: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Adjust weights based on recent Information Coefficient.
        """
        ics = {}
        
        for category, signal in composites.items():
            # Align signal with forward returns
            aligned_signal = signal.shift(1)  # Signal from previous period
            
            # Calculate rolling IC
            ic = aligned_signal.rolling(self.ic_window).corr(returns)
            avg_ic = ic.iloc[-1] if not ic.empty else 0
            
            # Store IC
            ics[category] = max(avg_ic, 0)  # Only use positive ICs
        
        # Normalize ICs to weights
        total_ic = sum(ics.values())
        
        if total_ic > 0:
            ic_weights = {k: v / total_ic for k, v in ics.items()}
            
            # Blend IC weights with base weights (50/50)
            adjusted = {}
            for category in base_weights:
                base = base_weights.get(category, 0)
                ic_w = ic_weights.get(category, 0)
                adjusted[category] = 0.5 * base + 0.5 * ic_w
            
            return adjusted
        
        return base_weights
    
    def apply_signal_decay(
        self,
        signals: Dict[str, pd.DataFrame],
        previous_signals: Optional[Dict[str, pd.DataFrame]] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Apply exponential decay to signals for smoothing.
        
        Args:
            signals: Current signals
            previous_signals: Previous period signals
            
        Returns:
            Decayed signals
        """
        if previous_signals is None:
            return signals
        
        decayed = {}
        
        for category, sig_df in signals.items():
            decay = self.decay_lambdas.get(category, 0.8)
            
            if category in previous_signals:
                prev_df = previous_signals[category]
                # Align columns
                common_cols = sig_df.columns.intersection(prev_df.columns)
                
                decayed_df = pd.DataFrame(index=sig_df.index)
                for col in sig_df.columns:
                    if col in common_cols:
                        decayed_df[col] = decay * sig_df[col] + (1 - decay) * prev_df[col].reindex(sig_df.index, method="ffill")
                    else:
                        decayed_df[col] = sig_df[col]
                
                decayed[category] = decayed_df
            else:
                decayed[category] = sig_df
        
        return decayed
    
    def cross_sectional_normalize(
        self,
        all_alphas: Dict[str, pd.Series]
    ) -> Dict[str, pd.Series]:
        """
        Cross-sectionally normalize alpha scores.
        
        Args:
            all_alphas: Dictionary of symbol -> alpha series
            
        Returns:
            Normalized alpha dictionary
        """
        if not all_alphas:
            return {}
        
        # Stack into DataFrame
        combined = pd.DataFrame(all_alphas)
        
        # Z-score normalization
        cs_mean = combined.mean(axis=1)
        cs_std = combined.std(axis=1)
        
        normalized = {}
        for symbol in all_alphas:
            normalized[symbol] = (combined[symbol] - cs_mean) / (cs_std + 1e-10)
        
        return normalized
    
    def calculate_confidence(
        self,
        ohlcv: pd.DataFrame,
        signals: Dict[str, pd.DataFrame]
    ) -> pd.Series:
        """
        Calculate signal confidence multiplier.
        
        Based on volume, spread quality, and signal agreement.
        
        Args:
            ohlcv: OHLCV DataFrame
            signals: All signals DataFrame dict
            
        Returns:
            Confidence series [0, 1]
        """
        confidence = pd.Series(1.0, index=ohlcv.index)
        
        # Volume confidence
        volume_ma = ohlcv["volume"].rolling(30).mean()
        volume_ratio = ohlcv["volume"] / (volume_ma + 1e-10)
        volume_conf = np.minimum(volume_ratio, 1)
        
        confidence *= volume_conf
        
        # Signal agreement confidence
        composites = []
        for category, sig_df in signals.items():
            for col in sig_df.columns:
                if "composite" in col:
                    composites.append(sig_df[col])
        
        if composites:
            composite_df = pd.concat(composites, axis=1)
            # Agreement = all signals pointing same direction
            agreement = np.abs(composite_df.mean(axis=1)) / (composite_df.abs().mean(axis=1) + 1e-10)
            confidence *= agreement
        
        return confidence.clip(0, 1)
    
    def get_alpha_for_symbol(
        self,
        ohlcv: pd.DataFrame,
        funding: Optional[pd.DataFrame] = None,
        regime: Optional[str] = None,
        returns: Optional[pd.Series] = None
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Get final alpha and confidence for a single symbol.
        
        Args:
            ohlcv: OHLCV DataFrame
            funding: Funding rate DataFrame
            regime: Current market regime
            returns: Historical returns for IC calculation
            
        Returns:
            Tuple of (alpha, confidence)
        """
        # Calculate all signals
        signals = self.calculate_all_signals(ohlcv, funding=funding)
        
        # Aggregate into alpha
        alpha = self.aggregate_signals(signals, regime=regime, returns=returns)
        
        # Calculate confidence
        confidence = self.calculate_confidence(ohlcv, signals)
        
        # Final alpha scaled by confidence
        return alpha, confidence


def calculate_all_alphas(
    ohlcv_data: Dict[str, pd.DataFrame],
    funding_data: Optional[Dict[str, pd.DataFrame]] = None,
    regime: Optional[str] = None,
    config: Optional[Dict] = None
) -> Tuple[Dict[str, pd.Series], Dict[str, pd.Series]]:
    """
    Calculate alpha scores for all symbols including cross-asset signals.
    
    Args:
        ohlcv_data: Dictionary of symbol -> OHLCV DataFrame
        funding_data: Dictionary of symbol -> funding DataFrame
        regime: Current market regime
        config: Configuration dictionary
        
    Returns:
        Tuple of (alphas dict, confidences dict)
    """
    aggregator = SignalAggregator(config or {})
    
    # Pre-compute cross-asset signals for all symbols
    try:
        cross_asset_signals = aggregator.cross_asset.get_all_signals(
            ohlcv_data, funding_data
        )
    except Exception as e:
        logger.warning(f"Error calculating cross-asset signals: {e}")
        cross_asset_signals = {}
    
    alphas = {}
    confidences = {}
    
    for symbol, ohlcv in ohlcv_data.items():
        funding = funding_data.get(symbol) if funding_data else None
        returns = ohlcv["close"].pct_change()
        
        try:
            # Get base alpha
            alpha, conf = aggregator.get_alpha_for_symbol(
                ohlcv, funding=funding, regime=regime, returns=returns
            )
            
            # Add cross-asset signal contribution
            if symbol in cross_asset_signals:
                ca_signals = cross_asset_signals[symbol]
                ca_composite = ca_signals.mean(axis=1)
                
                # Get cross-asset weight based on regime
                if regime and regime in aggregator.REGIME_WEIGHTS:
                    ca_weight = aggregator.REGIME_WEIGHTS[regime].get("cross_asset", 0.2)
                else:
                    ca_weight = aggregator.DEFAULT_WEIGHTS.get("cross_asset", 0.2)
                
                # Blend cross-asset signals
                alpha = (1 - ca_weight) * alpha + ca_weight * ca_composite.reindex(alpha.index).fillna(0)
            
            alphas[symbol] = alpha
            confidences[symbol] = conf
        except Exception as e:
            logger.warning(f"Error calculating alpha for {symbol}: {e}")
            continue
    
    # Cross-sectional normalization
    alphas = aggregator.cross_sectional_normalize(alphas)
    
    logger.info(f"Calculated alphas for {len(alphas)} symbols")
    return alphas, confidences
