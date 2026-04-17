"""Cross-asset signals for crypto futures trading."""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from loguru import logger


class CrossAssetSignals:
    """
    Advanced cross-asset signal generation.
    
    Includes:
    - BTC beta-adjusted signals
    - Sector momentum
    - Correlation regime signals
    - PCA factor exposure
    - Lead-lag relationships
    """
    
    def __init__(
        self,
        btc_beta_lookback: int = 60,
        correlation_lookback: int = 30,
        pca_components: int = 5,
        sector_momentum: bool = True,
        **kwargs
    ):
        self.btc_beta_lookback = btc_beta_lookback
        self.correlation_lookback = correlation_lookback
        self.pca_components = pca_components
        self.sector_momentum = sector_momentum
        
        # Sector definitions
        self.sectors = {
            "layer1": ["BTC", "ETH", "SOL", "AVAX", "ADA", "DOT", "ATOM"],
            "defi": ["UNI", "AAVE", "MKR", "COMP", "CRV", "SUSHI", "1INCH"],
            "meme": ["DOGE", "SHIB", "PEPE", "FLOKI", "BONK"],
            "gaming": ["AXS", "SAND", "MANA", "ENJ", "GALA", "IMX"],
            "infrastructure": ["LINK", "GRT", "FIL", "AR", "RNDR"],
        }
        
        # Cache
        self._btc_returns: Optional[pd.Series] = None
        self._correlation_matrix: Optional[pd.DataFrame] = None
        self._pca_loadings: Optional[np.ndarray] = None
    
    def calculate_btc_beta(
        self,
        returns: pd.Series,
        btc_returns: pd.Series,
        lookback: Optional[int] = None
    ) -> pd.Series:
        """
        Calculate rolling beta to BTC.
        
        Beta measures sensitivity to BTC movements.
        """
        lookback = lookback or self.btc_beta_lookback
        
        # Align data
        aligned = pd.DataFrame({
            "asset": returns,
            "btc": btc_returns
        }).dropna()
        
        if len(aligned) < lookback:
            return pd.Series(index=returns.index, dtype=float)
        
        # Rolling beta calculation
        def calc_beta(window):
            if len(window) < 10:
                return np.nan
            cov = window["asset"].cov(window["btc"])
            var = window["btc"].var()
            return cov / var if var > 0 else 0
        
        beta = aligned.rolling(lookback).apply(
            lambda x: calc_beta(pd.DataFrame({
                "asset": x[:len(x)//2],
                "btc": x[len(x)//2:]
            })),
            raw=False
        )
        
        # Simpler approach: use rolling covariance and variance
        cov = aligned["asset"].rolling(lookback).cov(aligned["btc"])
        var = aligned["btc"].rolling(lookback).var()
        beta = (cov / var).replace([np.inf, -np.inf], np.nan).fillna(1.0)
        
        return beta.reindex(returns.index)
    
    def btc_residual_momentum(
        self,
        returns: pd.Series,
        btc_returns: pd.Series,
        lookback: int = 20
    ) -> pd.Series:
        """
        Calculate momentum of BTC-adjusted returns (idiosyncratic momentum).
        
        This captures asset-specific momentum after removing BTC influence.
        """
        beta = self.calculate_btc_beta(returns, btc_returns)
        
        # Residual returns
        residual = returns - beta * btc_returns
        
        # Momentum of residuals
        momentum = residual.rolling(lookback).sum()
        
        # Normalize
        vol = residual.rolling(lookback).std()
        signal = (momentum / vol).replace([np.inf, -np.inf], 0).fillna(0)
        
        return signal.clip(-3, 3) / 3  # Normalize to [-1, 1]
    
    def calculate_sector_momentum(
        self,
        all_returns: Dict[str, pd.Series],
        lookback: int = 20
    ) -> Dict[str, pd.Series]:
        """
        Calculate sector-relative momentum signals.
        
        Returns signal for each asset based on sector performance.
        """
        signals = {}
        
        for symbol, returns in all_returns.items():
            # Find sector
            base_symbol = symbol.split("/")[0].replace("1000", "")
            asset_sector = None
            
            for sector, assets in self.sectors.items():
                if base_symbol in assets:
                    asset_sector = sector
                    break
            
            if asset_sector is None:
                # No sector found, use market momentum
                signals[symbol] = returns.rolling(lookback).sum().fillna(0)
                continue
            
            # Calculate sector average momentum
            sector_returns = []
            for other_symbol, other_returns in all_returns.items():
                other_base = other_symbol.split("/")[0].replace("1000", "")
                if other_base in self.sectors[asset_sector] and other_base != base_symbol:
                    sector_returns.append(other_returns)
            
            if sector_returns:
                sector_avg = pd.concat(sector_returns, axis=1).mean(axis=1)
                sector_mom = sector_avg.rolling(lookback).sum()
                asset_mom = returns.rolling(lookback).sum()
                
                # Signal: outperformance vs sector
                relative_strength = asset_mom - sector_mom
                vol = relative_strength.rolling(lookback).std()
                signal = (relative_strength / vol).replace([np.inf, -np.inf], 0).fillna(0)
                signals[symbol] = signal.clip(-3, 3) / 3
            else:
                signals[symbol] = returns.rolling(lookback).sum().fillna(0)
        
        return signals
    
    def correlation_regime_signal(
        self,
        all_returns: Dict[str, pd.Series],
        lookback: Optional[int] = None
    ) -> Tuple[pd.Series, str]:
        """
        Detect correlation regime and generate contrarian signals.
        
        High correlation -> reduce positions (crowded)
        Low correlation -> increase diversified positions
        """
        lookback = lookback or self.correlation_lookback
        
        # Build returns matrix
        returns_df = pd.DataFrame(all_returns)
        
        if len(returns_df) < lookback:
            return pd.Series(index=returns_df.index, dtype=float).fillna(0), "normal"
        
        # Rolling average correlation
        def avg_correlation(window):
            if len(window) < 10:
                return np.nan
            corr = window.corr()
            # Average of upper triangle (excluding diagonal)
            mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
            return corr.values[mask].mean()
        
        avg_corr = returns_df.rolling(lookback).apply(
            lambda x: x.corr().values[np.triu_indices(len(x.columns), k=1)].mean()
            if len(x) >= 10 else np.nan,
            raw=False
        ).mean(axis=1)
        
        # Simpler calculation
        correlations = []
        for i in range(lookback, len(returns_df)):
            window = returns_df.iloc[i-lookback:i]
            corr_matrix = window.corr()
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
            avg = corr_matrix.values[mask].mean()
            correlations.append(avg)
        
        avg_corr = pd.Series(
            [np.nan] * lookback + correlations,
            index=returns_df.index
        )
        
        # Determine regime
        corr_percentile = avg_corr.rolling(lookback * 2).rank(pct=True)
        
        if corr_percentile.iloc[-1] > 0.8:
            regime = "high_correlation"
        elif corr_percentile.iloc[-1] < 0.2:
            regime = "low_correlation"
        else:
            regime = "normal"
        
        # Signal: inverse of correlation for diversification
        signal = -avg_corr.fillna(0)
        signal = (signal - signal.rolling(lookback).mean()) / signal.rolling(lookback).std()
        signal = signal.replace([np.inf, -np.inf], 0).fillna(0).clip(-2, 2) / 2
        
        return signal, regime
    
    def lead_lag_signal(
        self,
        btc_returns: pd.Series,
        alt_returns: pd.Series,
        max_lag: int = 5
    ) -> pd.Series:
        """
        Detect lead-lag relationship between BTC and altcoins.
        
        BTC often leads altcoin moves; use lagged BTC momentum as signal.
        """
        signals = pd.Series(index=alt_returns.index, dtype=float)
        
        # Test different lags
        best_lag = 1
        best_corr = 0
        
        for lag in range(1, max_lag + 1):
            corr = btc_returns.shift(lag).corr(alt_returns)
            if abs(corr) > abs(best_corr):
                best_corr = corr
                best_lag = lag
        
        # Use lagged BTC momentum as predictor
        btc_mom = btc_returns.rolling(5).sum()
        signal = btc_mom.shift(best_lag) * np.sign(best_corr)
        
        # Normalize
        vol = signal.rolling(20).std()
        signal = (signal / vol).replace([np.inf, -np.inf], 0).fillna(0)
        
        return signal.clip(-2, 2) / 2
    
    def funding_flow_signal(
        self,
        funding_rates: Dict[str, pd.Series],
        lookback: int = 24
    ) -> Dict[str, pd.Series]:
        """
        Cross-asset funding rate flow signal.
        
        When funding is high across all assets, expect mean reversion.
        Individual deviation from average funding suggests opportunity.
        """
        signals = {}
        
        # Calculate average funding
        funding_df = pd.DataFrame(funding_rates)
        avg_funding = funding_df.mean(axis=1)
        
        for symbol, funding in funding_rates.items():
            # Deviation from average
            deviation = funding - avg_funding
            
            # Rolling z-score of deviation
            z_score = (deviation - deviation.rolling(lookback).mean()) / deviation.rolling(lookback).std()
            
            # Contrarian signal: high funding -> expect short, low -> expect long
            signal = -z_score.replace([np.inf, -np.inf], 0).fillna(0)
            signals[symbol] = signal.clip(-2, 2) / 2
        
        return signals
    
    def volatility_spillover_signal(
        self,
        all_returns: Dict[str, pd.Series],
        btc_returns: pd.Series,
        lookback: int = 20
    ) -> Dict[str, pd.Series]:
        """
        Volatility spillover from BTC to altcoins.
        
        When BTC volatility spikes, altcoins often follow with delay.
        """
        signals = {}
        
        btc_vol = btc_returns.rolling(lookback).std()
        btc_vol_change = btc_vol.pct_change(5)  # 5-period vol change
        
        for symbol, returns in all_returns.items():
            if "BTC" in symbol:
                signals[symbol] = pd.Series(index=returns.index, dtype=float).fillna(0)
                continue
            
            # Beta to BTC
            beta = self.calculate_btc_beta(returns, btc_returns)
            
            # When BTC vol is rising, reduce positions in high-beta assets
            vol_signal = -btc_vol_change * beta
            
            # Normalize
            vol = vol_signal.rolling(lookback).std()
            signal = (vol_signal / vol).replace([np.inf, -np.inf], 0).fillna(0)
            signals[symbol] = signal.clip(-2, 2) / 2
        
        return signals
    
    def get_all_signals(
        self,
        ohlcv_data: Dict[str, pd.DataFrame],
        funding_data: Optional[Dict[str, pd.DataFrame]] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Generate all cross-asset signals for each symbol.
        
        Returns dict of symbol -> DataFrame with signal columns.
        """
        # Calculate returns
        all_returns = {}
        for symbol, df in ohlcv_data.items():
            all_returns[symbol] = df["close"].pct_change()
        
        # Get BTC returns
        btc_symbol = None
        for s in all_returns.keys():
            if "BTC" in s:
                btc_symbol = s
                break
        
        if btc_symbol is None:
            logger.warning("BTC not found in data, cross-asset signals limited")
            btc_returns = pd.Series(index=list(ohlcv_data.values())[0].index, dtype=float).fillna(0)
        else:
            btc_returns = all_returns[btc_symbol]
        
        # Generate signals
        sector_mom = self.calculate_sector_momentum(all_returns)
        corr_signal, _ = self.correlation_regime_signal(all_returns)
        vol_spillover = self.volatility_spillover_signal(all_returns, btc_returns)
        
        if funding_data:
            funding_rates = {s: df["funding_rate"] for s, df in funding_data.items() if "funding_rate" in df.columns}
            funding_flow = self.funding_flow_signal(funding_rates) if funding_rates else {}
        else:
            funding_flow = {}
        
        # Combine into DataFrames
        result = {}
        for symbol in ohlcv_data.keys():
            signals_df = pd.DataFrame(index=ohlcv_data[symbol].index)
            
            signals_df["btc_residual_mom"] = self.btc_residual_momentum(
                all_returns[symbol], btc_returns
            )
            
            signals_df["sector_momentum"] = sector_mom.get(
                symbol, pd.Series(index=signals_df.index, dtype=float).fillna(0)
            )
            
            signals_df["correlation_regime"] = corr_signal.reindex(signals_df.index).fillna(0)
            
            signals_df["lead_lag"] = self.lead_lag_signal(btc_returns, all_returns[symbol])
            
            signals_df["vol_spillover"] = vol_spillover.get(
                symbol, pd.Series(index=signals_df.index, dtype=float).fillna(0)
            )
            
            if symbol in funding_flow:
                signals_df["funding_flow"] = funding_flow[symbol]
            else:
                signals_df["funding_flow"] = 0
            
            result[symbol] = signals_df.fillna(0)
        
        return result
