"""
Advanced Feature Engineering for Crypto Trading.

Includes:
- Cross-asset features (BTC dominance, ETH/BTC ratio, correlations)
- Time-based features (cyclical encoding, seasonality)
- Microstructure features (VWAP, price impact, order flow)
- Statistical features (entropy, higher moments)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from loguru import logger


@dataclass
class FeatureConfig:
    """Configuration for feature generation."""
    # Lookback periods
    short_period: int = 5
    medium_period: int = 20
    long_period: int = 50
    
    # Cross-asset
    use_cross_asset: bool = True
    btc_symbol: str = "BTC_USDT_USDT"
    eth_symbol: str = "ETH_USDT_USDT"
    
    # Time features
    use_time_features: bool = True
    
    # Microstructure
    use_microstructure: bool = True
    
    # Statistical
    use_statistical: bool = True


class AdvancedFeatureGenerator:
    """
    Generate advanced features for crypto trading models.
    
    Features:
    1. Cross-Asset: BTC dominance, ETH/BTC ratio, correlations
    2. Time-Based: Hour, day of week, month effects (cyclical)
    3. Microstructure: VWAP, realized volatility, price impact
    4. Statistical: Skewness, kurtosis, entropy
    """
    
    def __init__(self, config: Optional[FeatureConfig] = None):
        self.config = config or FeatureConfig()
    
    def generate_all_features(
        self,
        df: pd.DataFrame,
        btc_df: Optional[pd.DataFrame] = None,
        eth_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Generate all advanced features.
        
        Args:
            df: OHLCV DataFrame for target symbol
            btc_df: BTC OHLCV DataFrame for cross-asset features
            eth_df: ETH OHLCV DataFrame for cross-asset features
            
        Returns:
            DataFrame with all features
        """
        features = pd.DataFrame(index=df.index)
        
        # Cross-asset features
        if self.config.use_cross_asset and btc_df is not None:
            cross_features = self._generate_cross_asset_features(df, btc_df, eth_df)
            features = pd.concat([features, cross_features], axis=1)
        
        # Time-based features
        if self.config.use_time_features:
            time_features = self._generate_time_features(df)
            features = pd.concat([features, time_features], axis=1)
        
        # Microstructure features
        if self.config.use_microstructure:
            micro_features = self._generate_microstructure_features(df)
            features = pd.concat([features, micro_features], axis=1)
        
        # Statistical features
        if self.config.use_statistical:
            stat_features = self._generate_statistical_features(df)
            features = pd.concat([features, stat_features], axis=1)
        
        # Clean up
        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.ffill().fillna(0)
        
        # Clip extreme values
        for col in features.columns:
            features[col] = features[col].clip(-10, 10)
        
        logger.info(f"Generated {len(features.columns)} advanced features")
        return features
    
    def _generate_cross_asset_features(
        self,
        df: pd.DataFrame,
        btc_df: pd.DataFrame,
        eth_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """Generate cross-asset features."""
        features = pd.DataFrame(index=df.index)
        
        # Align BTC data to target index
        btc_aligned = btc_df.reindex(df.index, method='ffill')
        
        # BTC returns
        btc_returns = btc_aligned['close'].pct_change()
        target_returns = df['close'].pct_change()
        
        # Beta to BTC (rolling)
        for period in [20, 50]:
            cov = target_returns.rolling(period).cov(btc_returns)
            var = btc_returns.rolling(period).var()
            features[f'btc_beta_{period}'] = cov / (var + 1e-10)
        
        # Correlation to BTC
        for period in [10, 20, 50]:
            features[f'btc_corr_{period}'] = target_returns.rolling(period).corr(btc_returns)
        
        # Residual momentum (alpha after BTC exposure)
        beta = features['btc_beta_20'].fillna(1)
        residual = target_returns - beta * btc_returns
        features['residual_momentum_5'] = residual.rolling(5).sum()
        features['residual_momentum_10'] = residual.rolling(10).sum()
        
        # BTC momentum as signal
        features['btc_momentum_5'] = btc_returns.rolling(5).sum()
        features['btc_momentum_20'] = btc_returns.rolling(20).sum()
        
        # BTC volatility ratio
        btc_vol = btc_returns.rolling(20).std()
        target_vol = target_returns.rolling(20).std()
        features['vol_ratio_to_btc'] = target_vol / (btc_vol + 1e-10)
        
        # ETH/BTC ratio features
        if eth_df is not None:
            eth_aligned = eth_df.reindex(df.index, method='ffill')
            eth_btc_ratio = eth_aligned['close'] / btc_aligned['close']
            
            features['eth_btc_ratio'] = eth_btc_ratio
            features['eth_btc_ratio_change'] = eth_btc_ratio.pct_change(5)
            features['eth_btc_ratio_zscore'] = (
                eth_btc_ratio - eth_btc_ratio.rolling(20).mean()
            ) / (eth_btc_ratio.rolling(20).std() + 1e-10)
        
        # Lead-lag relationship
        features['btc_lead_1'] = btc_returns.shift(1)
        features['btc_lead_2'] = btc_returns.shift(2)
        
        return features
    
    def _generate_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate time-based features with cyclical encoding."""
        features = pd.DataFrame(index=df.index)
        
        if not isinstance(df.index, pd.DatetimeIndex):
            return features
        
        # Hour of day (cyclical)
        hour = df.index.hour
        features['hour_sin'] = np.sin(2 * np.pi * hour / 24)
        features['hour_cos'] = np.cos(2 * np.pi * hour / 24)
        
        # Day of week (cyclical)
        dow = df.index.dayofweek
        features['dow_sin'] = np.sin(2 * np.pi * dow / 7)
        features['dow_cos'] = np.cos(2 * np.pi * dow / 7)
        
        # Day of month (cyclical)
        dom = df.index.day
        features['dom_sin'] = np.sin(2 * np.pi * dom / 31)
        features['dom_cos'] = np.cos(2 * np.pi * dom / 31)
        
        # Month (cyclical)
        month = df.index.month
        features['month_sin'] = np.sin(2 * np.pi * month / 12)
        features['month_cos'] = np.cos(2 * np.pi * month / 12)
        
        # Weekend effect
        features['is_weekend'] = (dow >= 5).astype(float)
        
        # Trading session (assuming UTC)
        # Asia: 0-8, Europe: 8-16, US: 16-24
        features['asia_session'] = ((hour >= 0) & (hour < 8)).astype(float)
        features['europe_session'] = ((hour >= 8) & (hour < 16)).astype(float)
        features['us_session'] = ((hour >= 16) & (hour < 24)).astype(float)
        
        # Time since last significant move
        returns = df['close'].pct_change()
        significant_move = (abs(returns) > returns.rolling(100).std() * 2)
        features['bars_since_big_move'] = significant_move.groupby(
            significant_move.cumsum()
        ).cumcount()
        features['bars_since_big_move'] = features['bars_since_big_move'].clip(0, 100) / 100
        
        return features
    
    def _generate_microstructure_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate market microstructure features."""
        features = pd.DataFrame(index=df.index)
        
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['volume']
        
        # VWAP approximation (typical price * volume)
        typical_price = (high + low + close) / 3
        vwap = (typical_price * volume).rolling(20).sum() / volume.rolling(20).sum()
        features['vwap_distance'] = (close - vwap) / vwap
        
        # Realized volatility (Parkinson)
        log_hl = np.log(high / low)
        features['parkinson_vol'] = np.sqrt(log_hl ** 2 / (4 * np.log(2))).rolling(20).mean()
        
        # Garman-Klass volatility
        log_co = np.log(close / df['open'])
        features['gk_vol'] = np.sqrt(
            0.5 * log_hl ** 2 - (2 * np.log(2) - 1) * log_co ** 2
        ).rolling(20).mean()
        
        # Price impact proxy (Kyle's Lambda approximation)
        returns = close.pct_change()
        signed_volume = np.sign(returns) * volume
        features['kyle_lambda'] = abs(returns) / (volume + 1e-10)
        features['kyle_lambda_smooth'] = features['kyle_lambda'].rolling(20).mean()
        
        # Amihud illiquidity
        features['amihud'] = (abs(returns) / (volume * close + 1e-10)).rolling(20).mean()
        
        # Volume patterns
        features['volume_ma_ratio'] = volume / volume.rolling(20).mean()
        features['volume_trend'] = volume.rolling(5).mean() / volume.rolling(20).mean()
        
        # Price efficiency (autocorrelation)
        for lag in [1, 2, 5]:
            features[f'return_autocorr_{lag}'] = returns.rolling(50).apply(
                lambda x: x.autocorr(lag) if len(x) > lag else 0,
                raw=False
            )
        
        # Spread proxy (high-low range)
        features['hl_spread'] = (high - low) / close
        features['hl_spread_ma'] = features['hl_spread'].rolling(20).mean()
        
        # True range
        tr = pd.concat([
            high - low,
            abs(high - close.shift()),
            abs(low - close.shift())
        ], axis=1).max(axis=1)
        features['atr'] = tr.rolling(14).mean() / close
        features['atr_ratio'] = tr / tr.rolling(20).mean()
        
        return features
    
    def _generate_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate statistical features."""
        features = pd.DataFrame(index=df.index)
        
        returns = df['close'].pct_change()
        
        # Higher moments
        for period in [20, 50]:
            features[f'skewness_{period}'] = returns.rolling(period).skew()
            features[f'kurtosis_{period}'] = returns.rolling(period).kurt()
        
        # Entropy (measure of uncertainty)
        def rolling_entropy(x):
            if len(x) < 10:
                return 0
            hist, _ = np.histogram(x, bins=10, density=True)
            hist = hist[hist > 0]
            return -np.sum(hist * np.log(hist + 1e-10))
        
        features['return_entropy'] = returns.rolling(50).apply(rolling_entropy, raw=True)
        
        # Hurst exponent approximation (trend persistence)
        def hurst_rs(x):
            if len(x) < 20:
                return 0.5
            mean = np.mean(x)
            cumdev = np.cumsum(x - mean)
            r = np.max(cumdev) - np.min(cumdev)
            s = np.std(x)
            if s == 0:
                return 0.5
            return np.log(r / s + 1e-10) / np.log(len(x))
        
        features['hurst'] = returns.rolling(100).apply(hurst_rs, raw=True)
        
        # Distribution tail risk
        features['var_95'] = returns.rolling(50).quantile(0.05)
        features['var_99'] = returns.rolling(50).quantile(0.01)
        features['cvar_95'] = returns.rolling(50).apply(
            lambda x: x[x <= np.percentile(x, 5)].mean() if len(x) > 10 else 0,
            raw=True
        )
        
        # Trend strength (R-squared of linear regression)
        def trend_strength(x):
            if len(x) < 5:
                return 0
            y = np.arange(len(x))
            corr = np.corrcoef(x, y)[0, 1]
            return corr ** 2 if not np.isnan(corr) else 0
        
        features['trend_strength_20'] = returns.rolling(20).apply(trend_strength, raw=True)
        features['trend_strength_50'] = returns.rolling(50).apply(trend_strength, raw=True)
        
        # Mean reversion indicator
        ma_20 = df['close'].rolling(20).mean()
        ma_50 = df['close'].rolling(50).mean()
        features['mean_reversion_score'] = (df['close'] - ma_20) / (ma_50 - ma_20 + 1e-10)
        
        return features
    
    def get_feature_names(self) -> List[str]:
        """Get list of all feature names that will be generated."""
        names = []
        
        if self.config.use_cross_asset:
            names.extend([
                'btc_beta_20', 'btc_beta_50',
                'btc_corr_10', 'btc_corr_20', 'btc_corr_50',
                'residual_momentum_5', 'residual_momentum_10',
                'btc_momentum_5', 'btc_momentum_20',
                'vol_ratio_to_btc',
                'eth_btc_ratio', 'eth_btc_ratio_change', 'eth_btc_ratio_zscore',
                'btc_lead_1', 'btc_lead_2'
            ])
        
        if self.config.use_time_features:
            names.extend([
                'hour_sin', 'hour_cos',
                'dow_sin', 'dow_cos',
                'dom_sin', 'dom_cos',
                'month_sin', 'month_cos',
                'is_weekend',
                'asia_session', 'europe_session', 'us_session',
                'bars_since_big_move'
            ])
        
        if self.config.use_microstructure:
            names.extend([
                'vwap_distance', 'parkinson_vol', 'gk_vol',
                'kyle_lambda', 'kyle_lambda_smooth', 'amihud',
                'volume_ma_ratio', 'volume_trend',
                'return_autocorr_1', 'return_autocorr_2', 'return_autocorr_5',
                'hl_spread', 'hl_spread_ma', 'atr', 'atr_ratio'
            ])
        
        if self.config.use_statistical:
            names.extend([
                'skewness_20', 'skewness_50',
                'kurtosis_20', 'kurtosis_50',
                'return_entropy', 'hurst',
                'var_95', 'var_99', 'cvar_95',
                'trend_strength_20', 'trend_strength_50',
                'mean_reversion_score'
            ])
        
        return names


def create_full_feature_set(
    symbol_data: Dict[str, pd.DataFrame],
    target_symbol: str
) -> pd.DataFrame:
    """
    Create full feature set for a target symbol.
    
    Args:
        symbol_data: Dict mapping symbol names to OHLCV DataFrames
        target_symbol: Symbol to generate features for
        
    Returns:
        DataFrame with all features
    """
    if target_symbol not in symbol_data:
        raise ValueError(f"Target symbol {target_symbol} not in data")
    
    df = symbol_data[target_symbol]
    btc_df = symbol_data.get('BTC_USDT_USDT')
    eth_df = symbol_data.get('ETH_USDT_USDT')
    
    generator = AdvancedFeatureGenerator()
    return generator.generate_all_features(df, btc_df, eth_df)
