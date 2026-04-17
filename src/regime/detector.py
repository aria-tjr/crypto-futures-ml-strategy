"""Market regime detection using HMM and other methods."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

try:
    from hmmlearn.hmm import GaussianHMM
    HMM_AVAILABLE = True
except ImportError:
    HMM_AVAILABLE = False
    logger.warning("hmmlearn not available, using GMM for regime detection")


class RegimeDetector:
    """
    Detects market regimes using Hidden Markov Models or Gaussian Mixture Models.
    
    Regimes:
    - Trending: Strong momentum, rising volatility
    - Mean-Reverting: Low momentum, stable volatility
    - High Volatility: Elevated volatility, erratic moves
    - Low Volatility: Compressed volatility, range-bound
    """
    
    REGIME_NAMES = {
        0: "trending",
        1: "mean_reverting",
        2: "high_volatility",
        3: "low_volatility"
    }
    
    def __init__(
        self,
        n_states: int = 4,
        lookback_days: int = 90,
        use_hmm: bool = True,
        random_state: int = 42,
        **kwargs  # Accept extra config params like update_frequency, states
    ):
        """
        Initialize regime detector.
        
        Args:
            n_states: Number of hidden states/regimes
            lookback_days: Days of history for fitting
            use_hmm: Use HMM if available, else GMM
            random_state: Random seed for reproducibility
            **kwargs: Additional config parameters (ignored)
        """
        self.n_states = n_states
        self.lookback_days = lookback_days
        self.use_hmm = use_hmm and HMM_AVAILABLE
        self.random_state = random_state
        
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
        
        # Feature names
        self.feature_names = [
            "momentum_strength",
            "volatility_level",
            "volatility_trend",
            "correlation_regime",
            "volume_trend",
            "trend_strength"
        ]
    
    def _prepare_features(
        self,
        ohlcv_data: Dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        """
        Prepare regime detection features from market data.
        
        Args:
            ohlcv_data: Dictionary of symbol -> OHLCV DataFrame
            
        Returns:
            DataFrame with regime features
        """
        # Use BTC as primary reference, supplement with market averages
        btc_symbols = [s for s in ohlcv_data.keys() if "BTC" in s.upper()]
        
        if btc_symbols:
            btc_df = ohlcv_data[btc_symbols[0]]
        else:
            # Use first available symbol
            btc_df = list(ohlcv_data.values())[0]
        
        features = pd.DataFrame(index=btc_df.index)
        
        # 1. Momentum Strength
        returns = btc_df["close"].pct_change()
        features["momentum_strength"] = returns.rolling(20).mean() / (returns.rolling(20).std() + 1e-10)
        
        # 2. Volatility Level (relative to long-term)
        vol_short = returns.rolling(20).std()
        vol_long = returns.rolling(100).std()
        features["volatility_level"] = vol_short / (vol_long + 1e-10)
        
        # 3. Volatility Trend
        features["volatility_trend"] = vol_short.pct_change(10)
        
        # 4. Cross-Asset Correlation (average pairwise)
        correlation = self._calculate_avg_correlation(ohlcv_data)
        features["correlation_regime"] = correlation.reindex(features.index, method="ffill")
        
        # 5. Volume Trend
        vol_ma_short = btc_df["volume"].rolling(10).mean()
        vol_ma_long = btc_df["volume"].rolling(50).mean()
        features["volume_trend"] = vol_ma_short / (vol_ma_long + 1e-10) - 1
        
        # 6. Trend Strength
        features["trend_strength"] = self._calculate_trend_strength(btc_df, 20)
        
        # Drop NaN rows
        features = features.dropna()
        
        return features
    
    def _calculate_avg_correlation(
        self,
        ohlcv_data: Dict[str, pd.DataFrame],
        window: int = 20
    ) -> pd.Series:
        """Calculate average pairwise correlation of returns."""
        # Get returns for all symbols
        returns_dict = {}
        for symbol, df in ohlcv_data.items():
            returns_dict[symbol] = df["close"].pct_change()
        
        returns_df = pd.DataFrame(returns_dict)
        
        # Rolling correlation
        def avg_corr(x):
            corr_matrix = x.corr()
            # Get upper triangle (excluding diagonal)
            n = len(corr_matrix)
            if n < 2:
                return np.nan
            upper_tri = corr_matrix.values[np.triu_indices(n, k=1)]
            return np.nanmean(upper_tri)
        
        avg_correlation = returns_df.rolling(window).apply(
            lambda x: avg_corr(pd.DataFrame(x.values.reshape(-1, len(returns_dict)))),
            raw=False
        ).mean(axis=1)
        
        # Simplified approach: just use BTC correlation with market
        btc_cols = [c for c in returns_df.columns if "BTC" in c.upper()]
        if btc_cols:
            btc_returns = returns_df[btc_cols[0]]
            market_returns = returns_df.drop(columns=btc_cols, errors="ignore").mean(axis=1)
            avg_correlation = btc_returns.rolling(window).corr(market_returns)
        
        return avg_correlation
    
    def _calculate_trend_strength(
        self,
        ohlcv: pd.DataFrame,
        period: int
    ) -> pd.Series:
        """Calculate trend strength using R-squared of linear fit."""
        def r_squared(x):
            if len(x) < 2:
                return 0
            try:
                slope, intercept = np.polyfit(range(len(x)), x, 1)
                y_pred = slope * np.arange(len(x)) + intercept
                ss_res = np.sum((x - y_pred) ** 2)
                ss_tot = np.sum((x - np.mean(x)) ** 2)
                return 1 - (ss_res / (ss_tot + 1e-10))
            except:
                return 0
        
        return ohlcv["close"].rolling(period).apply(r_squared)
    
    def fit(
        self,
        ohlcv_data: Dict[str, pd.DataFrame],
        n_iter: int = 100
    ) -> "RegimeDetector":
        """
        Fit the regime detection model.
        
        Args:
            ohlcv_data: Dictionary of symbol -> OHLCV DataFrame
            n_iter: Number of EM iterations
            
        Returns:
            Self
        """
        # Prepare features
        features = self._prepare_features(ohlcv_data)
        
        if len(features) < 100:
            logger.warning("Insufficient data for regime detection")
            return self
        
        # Scale features
        X = self.scaler.fit_transform(features.values)
        
        # Fit model
        if self.use_hmm:
            self.model = GaussianHMM(
                n_components=self.n_states,
                covariance_type="full",
                n_iter=n_iter,
                random_state=self.random_state
            )
            self.model.fit(X)
        else:
            self.model = GaussianMixture(
                n_components=self.n_states,
                covariance_type="full",
                n_init=5,
                random_state=self.random_state
            )
            self.model.fit(X)
        
        self.is_fitted = True
        logger.info(f"Regime model fitted on {len(features)} observations")
        
        # Assign regime names based on characteristics
        self._assign_regime_names(features, X)
        
        return self
    
    def _assign_regime_names(
        self,
        features: pd.DataFrame,
        X: np.ndarray
    ) -> None:
        """
        Assign meaningful names to regimes based on feature characteristics.
        """
        # Get regime predictions
        if self.use_hmm:
            regimes = self.model.predict(X)
        else:
            regimes = self.model.predict(X)
        
        # Calculate mean features for each regime
        regime_features = {}
        for regime_id in range(self.n_states):
            mask = regimes == regime_id
            if mask.sum() > 0:
                regime_features[regime_id] = features.iloc[mask].mean()
        
        # Assign names based on characteristics
        name_mapping = {}
        
        # Handle case where no regimes have observations
        if not regime_features:
            for i in range(self.n_states):
                name_mapping[i] = f"regime_{i}"
            self.REGIME_NAMES = name_mapping
            logger.warning("No regime features computed, using default names")
            return
        
        # Sort by volatility level to find high/low vol (handle NaN)
        vol_sorted = sorted(
            regime_features.items(), 
            key=lambda x: x[1]["volatility_level"] if not np.isnan(x[1]["volatility_level"]) else 0
        )
        
        if len(vol_sorted) >= 2:
            name_mapping[vol_sorted[-1][0]] = "high_volatility"  # Highest vol
            name_mapping[vol_sorted[0][0]] = "low_volatility"    # Lowest vol
        
        # Remaining regimes: trending vs mean-reverting based on momentum
        # Only consider regimes that have observations in regime_features
        remaining = [r for r in range(self.n_states) if r not in name_mapping and r in regime_features]
        
        if remaining:
            mom_sorted = sorted(
                [(r, regime_features[r]["momentum_strength"]) for r in remaining],
                key=lambda x: abs(x[1]) if not np.isnan(x[1]) else 0,
                reverse=True
            )
            
            if len(mom_sorted) >= 1:
                name_mapping[mom_sorted[0][0]] = "trending"
            if len(mom_sorted) >= 2:
                name_mapping[mom_sorted[1][0]] = "mean_reverting"
        
        # Fill any remaining (including those with no observations)
        for i in range(self.n_states):
            if i not in name_mapping:
                name_mapping[i] = f"regime_{i}"
        
        self.REGIME_NAMES = name_mapping
        logger.info(f"Regime names: {self.REGIME_NAMES}")
    
    def predict(
        self,
        ohlcv_data: Dict[str, pd.DataFrame]
    ) -> pd.Series:
        """
        Predict market regimes.
        
        Args:
            ohlcv_data: Dictionary of symbol -> OHLCV DataFrame
            
        Returns:
            Series of regime names
        """
        if not self.is_fitted:
            logger.warning("Model not fitted, returning default regime")
            return pd.Series("trending", index=list(ohlcv_data.values())[0].index)
        
        # Prepare features
        features = self._prepare_features(ohlcv_data)
        
        if len(features) == 0:
            return pd.Series()
        
        # Scale and predict
        X = self.scaler.transform(features.values)
        
        if self.use_hmm:
            regime_ids = self.model.predict(X)
        else:
            regime_ids = self.model.predict(X)
        
        # Map to names
        regime_names = pd.Series(
            [self.REGIME_NAMES.get(r, f"regime_{r}") for r in regime_ids],
            index=features.index
        )
        
        return regime_names
    
    def predict_proba(
        self,
        ohlcv_data: Dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        """
        Predict regime probabilities.
        
        Args:
            ohlcv_data: Dictionary of symbol -> OHLCV DataFrame
            
        Returns:
            DataFrame with probability for each regime
        """
        if not self.is_fitted:
            return pd.DataFrame()
        
        # Prepare features
        features = self._prepare_features(ohlcv_data)
        
        if len(features) == 0:
            return pd.DataFrame()
        
        # Scale and predict probabilities
        X = self.scaler.transform(features.values)
        
        if self.use_hmm:
            # HMM predict_proba
            proba = self.model.predict_proba(X)
        else:
            proba = self.model.predict_proba(X)
        
        # Create DataFrame
        proba_df = pd.DataFrame(
            proba,
            index=features.index,
            columns=[self.REGIME_NAMES.get(i, f"regime_{i}") for i in range(self.n_states)]
        )
        
        return proba_df
    
    def get_current_regime(
        self,
        ohlcv_data: Dict[str, pd.DataFrame]
    ) -> Tuple[str, float]:
        """
        Get current regime and confidence.
        
        Args:
            ohlcv_data: Dictionary of symbol -> OHLCV DataFrame
            
        Returns:
            Tuple of (regime_name, confidence)
        """
        regimes = self.predict(ohlcv_data)
        proba = self.predict_proba(ohlcv_data)
        
        if len(regimes) == 0:
            return "trending", 0.25
        
        current_regime = regimes.iloc[-1]
        
        if len(proba) > 0:
            confidence = proba.iloc[-1].max()
        else:
            confidence = 0.25
        
        return current_regime, confidence
    
    def get_regime_statistics(
        self,
        ohlcv_data: Dict[str, pd.DataFrame]
    ) -> Dict[str, Dict]:
        """
        Get statistics for each regime.
        
        Args:
            ohlcv_data: Dictionary of symbol -> OHLCV DataFrame
            
        Returns:
            Dictionary of regime -> statistics
        """
        regimes = self.predict(ohlcv_data)
        features = self._prepare_features(ohlcv_data)
        
        if len(regimes) == 0:
            return {}
        
        stats = {}
        for regime_name in self.REGIME_NAMES.values():
            mask = regimes == regime_name
            if mask.sum() > 0:
                regime_features = features.loc[mask]
                stats[regime_name] = {
                    "count": int(mask.sum()),
                    "frequency": float(mask.mean()),
                    "avg_momentum": float(regime_features["momentum_strength"].mean()),
                    "avg_volatility": float(regime_features["volatility_level"].mean()),
                    "avg_correlation": float(regime_features["correlation_regime"].mean())
                }
        
        return stats
    
    def save(self, path: str) -> None:
        """Save model to file."""
        import joblib
        
        state = {
            "model": self.model,
            "scaler": self.scaler,
            "regime_names": self.REGIME_NAMES,
            "n_states": self.n_states,
            "is_fitted": self.is_fitted,
            "use_hmm": self.use_hmm
        }
        joblib.dump(state, path)
        logger.info(f"Regime model saved to {path}")
    
    def load(self, path: str) -> "RegimeDetector":
        """Load model from file."""
        import joblib
        
        state = joblib.load(path)
        self.model = state["model"]
        self.scaler = state["scaler"]
        self.REGIME_NAMES = state["regime_names"]
        self.n_states = state["n_states"]
        self.is_fitted = state["is_fitted"]
        self.use_hmm = state["use_hmm"]
        
        logger.info(f"Regime model loaded from {path}")
        return self
