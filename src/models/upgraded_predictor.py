"""
Upgraded Predictor - Uses all advanced models and features.

Integrates:
- Optimized stacking ensemble from hyperparameter tuning
- Advanced features (cross-asset, time, microstructure)
- Sentiment and order flow features
- Regime detection
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from pathlib import Path
import joblib
from loguru import logger

from sklearn.preprocessing import StandardScaler


@dataclass
class UpgradedPredictorConfig:
    """Configuration for upgraded predictor."""
    model_dir: str = "models/upgraded"
    use_sentiment: bool = True
    use_order_flow: bool = True
    use_advanced_features: bool = True
    confidence_threshold: float = 0.72  # Raised significantly - model is only 56% accurate
    # New: require stronger signals
    min_trend_agreement: int = 2  # Out of 3 timeframe signals must agree
    min_momentum_score: int = 1  # Minimum momentum confirmation (-3 to +3)
    

class UpgradedPredictor:
    """
    Production predictor using all upgraded models and features.
    
    Features:
    - Stacking ensemble with optimized hyperparameters
    - Advanced feature generation
    - Sentiment integration
    - Order flow analysis
    - Regime-aware predictions
    """
    
    def __init__(self, config: Optional[UpgradedPredictorConfig] = None):
        self.config = config or UpgradedPredictorConfig()
        self.model_dir = Path(self.config.model_dir)
        
        # Models
        self.stacking_ensemble = None
        self.hyperopt_results = None
        self.feature_names = None
        self.scaler = StandardScaler()
        
        # Feature generators
        self.advanced_feature_gen = None
        self.sentiment_aggregator = None
        self.order_flow_gen = None
        
        # State
        self.is_fitted = False
        self.is_loaded = False
        
    def load(self) -> bool:
        """Load all models and initialize feature generators."""
        import sys
        import types
        
        try:
            # Create module aliases for pickle to find classes
            if 'models' not in sys.modules:
                models_module = types.ModuleType('models')
                models_module.__path__ = []  # Make it a package
                sys.modules['models'] = models_module
                
                # Import actual modules and alias them
                from . import stacking_ensemble, hyperopt
                sys.modules['models.stacking_ensemble'] = stacking_ensemble
                sys.modules['models.hyperopt'] = hyperopt
                models_module.stacking_ensemble = stacking_ensemble
                models_module.hyperopt = hyperopt
            
            # Load stacking ensemble
            ensemble_path = self.model_dir / "stacking_ensemble.joblib"
            if ensemble_path.exists():
                ensemble_data = joblib.load(ensemble_path)
                self.stacking_ensemble = ensemble_data
                logger.info(f"Loaded stacking ensemble with {len(ensemble_data.get('base_models', {}))} base models")
            else:
                logger.warning(f"Stacking ensemble not found at {ensemble_path}")
                # Try hyperopt models instead
            
            # Load hyperopt results (contains optimized models)
            hyperopt_path = self.model_dir / "hyperopt_results.joblib"
            if hyperopt_path.exists():
                self.hyperopt_results = joblib.load(hyperopt_path)
                best_score = self.hyperopt_results.get('best_score', 0)
                logger.info(f"Loaded hyperopt results - best model: {self.hyperopt_results.get('best_name')} ({float(best_score):.4f})")
            
            # Load feature names
            features_path = self.model_dir / "feature_names.joblib"
            if features_path.exists():
                self.feature_names = joblib.load(features_path)
                logger.info(f"Loaded {len(self.feature_names)} feature names")
            
            # Initialize feature generators
            self._init_feature_generators()
            
            # Check if we have any usable models
            if self.stacking_ensemble or self.hyperopt_results:
                self.is_loaded = True
                self.is_fitted = True
                return True
            else:
                logger.warning("No upgraded models found")
                return False
            
        except Exception as e:
            logger.error(f"Error loading upgraded predictor: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return False
    
    def _init_feature_generators(self):
        """Initialize feature generation components."""
        try:
            if self.config.use_advanced_features:
                from ..features.advanced_features import AdvancedFeatureGenerator, FeatureConfig
                self.advanced_feature_gen = AdvancedFeatureGenerator(FeatureConfig())
                logger.info("Initialized advanced feature generator")
        except Exception as e:
            logger.debug(f"Advanced features not available: {e}")
            
        try:
            if self.config.use_order_flow:
                from ..data.order_flow import OrderFlowFeatureGenerator
                self.order_flow_gen = OrderFlowFeatureGenerator()
                logger.info("Initialized order flow generator")
        except Exception as e:
            logger.debug(f"Order flow not available: {e}")
    
    def generate_features(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """Generate all features for prediction."""
        features = pd.DataFrame(index=ohlcv.index)
        
        # Basic price features
        features['return_1'] = ohlcv['close'].pct_change(1)
        features['return_5'] = ohlcv['close'].pct_change(5)
        features['return_10'] = ohlcv['close'].pct_change(10)
        features['return_20'] = ohlcv['close'].pct_change(20)
        
        features['log_return'] = np.log(ohlcv['close'] / ohlcv['close'].shift(1))
        features['price_range'] = (ohlcv['high'] - ohlcv['low']) / ohlcv['close']
        features['body_size'] = abs(ohlcv['close'] - ohlcv['open']) / ohlcv['close']
        
        # Moving averages
        for period in [5, 10, 20, 50]:
            ma = ohlcv['close'].rolling(period).mean()
            features[f'ma_{period}_ratio'] = ohlcv['close'] / ma - 1
        
        # RSI
        delta = ohlcv['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / (loss + 1e-10)
        features['rsi'] = 100 - (100 / (1 + rs))
        features['rsi_ma'] = features['rsi'].rolling(5).mean()
        
        # MACD
        ema12 = ohlcv['close'].ewm(span=12).mean()
        ema26 = ohlcv['close'].ewm(span=26).mean()
        features['macd'] = ema12 - ema26
        features['macd_signal'] = features['macd'].ewm(span=9).mean()
        features['macd_hist'] = features['macd'] - features['macd_signal']
        
        # Bollinger Bands
        bb_ma = ohlcv['close'].rolling(20).mean()
        bb_std = ohlcv['close'].rolling(20).std()
        features['bb_upper'] = (ohlcv['close'] - (bb_ma + 2 * bb_std)) / ohlcv['close']
        features['bb_lower'] = (ohlcv['close'] - (bb_ma - 2 * bb_std)) / ohlcv['close']
        features['bb_width'] = (4 * bb_std) / bb_ma
        
        # Volatility
        features['volatility_20'] = ohlcv['close'].pct_change().rolling(20).std()
        features['volatility_ratio'] = features['volatility_20'] / features['volatility_20'].rolling(60).mean()
        
        # Volume features
        if 'volume' in ohlcv.columns:
            features['volume_ma_ratio'] = ohlcv['volume'] / ohlcv['volume'].rolling(20).mean()
            features['volume_trend'] = ohlcv['volume'].rolling(5).mean() / ohlcv['volume'].rolling(20).mean()
        
        # Momentum
        features['momentum_10'] = ohlcv['close'] / ohlcv['close'].shift(10) - 1
        features['momentum_20'] = ohlcv['close'] / ohlcv['close'].shift(20) - 1
        
        # ATR
        high_low = ohlcv['high'] - ohlcv['low']
        high_close = abs(ohlcv['high'] - ohlcv['close'].shift())
        low_close = abs(ohlcv['low'] - ohlcv['close'].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        features['atr'] = tr.rolling(14).mean() / ohlcv['close']
        
        # Trend strength
        features['trend_strength'] = abs(features['ma_20_ratio']) / (features['volatility_20'] + 1e-10)
        
        # Add order flow features if available
        if self.order_flow_gen is not None:
            try:
                of_features = self.order_flow_gen.generate_features(ohlcv)
                # Align index
                of_features = of_features.reindex(features.index)
                for col in of_features.columns:
                    features[col] = of_features[col].fillna(0)
            except Exception as e:
                logger.debug(f"Order flow features skipped: {e}")
        
        # Add time-based features
        try:
            features['hour_sin'] = np.sin(2 * np.pi * ohlcv.index.hour / 24)
            features['hour_cos'] = np.cos(2 * np.pi * ohlcv.index.hour / 24)
            features['dow_sin'] = np.sin(2 * np.pi * ohlcv.index.dayofweek / 7)
            features['dow_cos'] = np.cos(2 * np.pi * ohlcv.index.dayofweek / 7)
            features['dom_sin'] = np.sin(2 * np.pi * ohlcv.index.day / 31)
            features['dom_cos'] = np.cos(2 * np.pi * ohlcv.index.day / 31)
            features['month_sin'] = np.sin(2 * np.pi * ohlcv.index.month / 12)
            features['month_cos'] = np.cos(2 * np.pi * ohlcv.index.month / 12)
            features['is_weekend'] = (ohlcv.index.dayofweek >= 5).astype(int)
            # Trading sessions (UTC hours)
            hour = ohlcv.index.hour
            features['asia_session'] = ((hour >= 0) & (hour < 8)).astype(int)
            features['europe_session'] = ((hour >= 8) & (hour < 16)).astype(int)
            features['us_session'] = ((hour >= 14) & (hour < 22)).astype(int)
        except:
            pass
        
        # Add microstructure features
        try:
            features['parkinson_vol'] = np.sqrt(1 / (4 * np.log(2)) * (np.log(ohlcv['high'] / ohlcv['low'])**2))
            features['kyle_lambda'] = abs(ohlcv['close'].diff()) / ohlcv['volume'].replace(0, 1)
            features['kyle_lambda_smooth'] = features['kyle_lambda'].rolling(10).mean()
            features['amihud'] = abs(ohlcv['close'].pct_change()) / (ohlcv['volume'] * ohlcv['close'])
            
            # Garman-Klass volatility
            log_hl = np.log(ohlcv['high'] / ohlcv['low'])
            log_co = np.log(ohlcv['close'] / ohlcv['open'])
            features['gk_vol'] = np.sqrt(0.5 * log_hl**2 - (2*np.log(2)-1) * log_co**2)
            
            # VWAP distance
            vwap = (ohlcv['close'] * ohlcv['volume']).rolling(20).sum() / ohlcv['volume'].rolling(20).sum()
            features['vwap_distance'] = (ohlcv['close'] - vwap) / ohlcv['close']
            
            # HL spread
            features['hl_spread'] = (ohlcv['high'] - ohlcv['low']) / ohlcv['close']
            features['hl_spread_ma'] = features['hl_spread'].rolling(20).mean()
            
            # ATR ratio
            atr_raw = tr.rolling(14).mean()
            features['atr_ratio'] = atr_raw / atr_raw.rolling(50).mean()
            
            # Return autocorrelation
            returns = ohlcv['close'].pct_change()
            features['return_autocorr_1'] = returns.rolling(20).apply(lambda x: x.autocorr(lag=1) if len(x) > 1 else 0, raw=False)
            features['return_autocorr_2'] = returns.rolling(20).apply(lambda x: x.autocorr(lag=2) if len(x) > 2 else 0, raw=False)
            features['return_autocorr_5'] = returns.rolling(20).apply(lambda x: x.autocorr(lag=5) if len(x) > 5 else 0, raw=False)
            
            # Skewness and Kurtosis
            features['skewness_20'] = returns.rolling(20).skew()
            features['kurtosis_20'] = returns.rolling(20).kurt()
            features['skewness_50'] = returns.rolling(50).skew()
            features['kurtosis_50'] = returns.rolling(50).kurt()
            
            # Value at Risk (simple historical)
            features['var_95'] = returns.rolling(50).quantile(0.05)
            features['var_99'] = returns.rolling(50).quantile(0.01)
            features['cvar_95'] = returns.rolling(50).apply(lambda x: x[x <= x.quantile(0.05)].mean() if len(x[x <= x.quantile(0.05)]) > 0 else x.quantile(0.05), raw=False)
            
            # Trend strength
            features['trend_strength_20'] = abs(ohlcv['close'].diff(20)) / (returns.rolling(20).std() * np.sqrt(20) * ohlcv['close'] + 1e-10)
            features['trend_strength_50'] = abs(ohlcv['close'].diff(50)) / (returns.rolling(50).std() * np.sqrt(50) * ohlcv['close'] + 1e-10)
            
            # Mean reversion score
            ma_50 = ohlcv['close'].rolling(50).mean()
            std_50 = ohlcv['close'].rolling(50).std()
            features['mean_reversion_score'] = (ohlcv['close'] - ma_50) / (std_50 + 1e-10)
            
            # Bars since big move (>2 std move)
            big_move = abs(returns) > returns.rolling(50).std() * 2
            features['bars_since_big_move'] = big_move.groupby((big_move != big_move.shift()).cumsum()).cumcount()
            
            # Return entropy (simplified)
            features['return_entropy'] = returns.rolling(20).apply(lambda x: -np.sum(np.abs(x/x.sum()) * np.log(np.abs(x/x.sum()) + 1e-10)) if x.sum() != 0 else 0, raw=False)
            
            # Hurst exponent approximation (R/S method simplified)
            features['hurst'] = returns.rolling(50).apply(lambda x: np.log(x.max() - x.min() + 1e-10) / np.log(len(x)) if len(x) > 1 else 0.5, raw=False)
        except Exception as e:
            logger.debug(f"Microstructure features error: {e}")
        
        # Cross-asset features (placeholder - would need BTC data)
        # These features require multi-symbol data which we don't have in single-symbol prediction
        # Fill with neutral values that won't harm prediction
        cross_asset_features = [
            'btc_beta_20', 'btc_beta_50', 'btc_corr_10', 'btc_corr_20', 'btc_corr_50',
            'residual_momentum_5', 'residual_momentum_10', 'btc_momentum_5', 'btc_momentum_20',
            'vol_ratio_to_btc', 'eth_btc_ratio', 'eth_btc_ratio_change', 'eth_btc_ratio_zscore',
            'btc_lead_1', 'btc_lead_2'
        ]
        for feat in cross_asset_features:
            if feat not in features.columns:
                features[feat] = 0.0  # Neutral value
        
        # Clean features
        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.fillna(0)
        
        # Clip extreme values
        for col in features.columns:
            if features[col].dtype in [np.float64, np.float32]:
                features[col] = features[col].clip(-10, 10)
        
        return features
    
    def predict(self, ohlcv: pd.DataFrame) -> Dict[str, Any]:
        """
        Make prediction using upgraded models.
        
        Returns:
            Dictionary with prediction results
        """
        if not self.is_loaded:
            if not self.load():
                return self._fallback_prediction(ohlcv)
        
        try:
            # Generate features
            features = self.generate_features(ohlcv)
            
            if len(features) < 50:
                logger.debug(f"Not enough features: {len(features)}")
                return self._fallback_prediction(ohlcv)
            
            # Align features with what models expect (74 features)
            if self.feature_names:
                aligned_features = pd.DataFrame(index=[features.index[-1]])
                matched_count = 0
                for fname in self.feature_names:
                    if fname in features.columns:
                        aligned_features[fname] = features[fname].iloc[-1]
                        matched_count += 1
                    else:
                        aligned_features[fname] = 0.0  # Fill missing with 0
                X = aligned_features.values
                logger.debug(f"Feature alignment: {matched_count}/{len(self.feature_names)} matched")
            else:
                X = features.values[-1:].copy()
            
            # Handle NaN
            X = np.nan_to_num(X, nan=0, posinf=0, neginf=0)
            
            # Use hyperopt best models (more reliable than stacking)
            if self.hyperopt_results and 'best_models' in self.hyperopt_results:
                return self._predict_hyperopt(X, ohlcv)
            
            # Fallback to stacking ensemble
            if self.stacking_ensemble and self.stacking_ensemble.get('is_fitted', False):
                return self._predict_stacking(X, ohlcv)
            
            logger.debug("No models available for prediction")
            return self._fallback_prediction(ohlcv)
            
        except Exception as e:
            logger.warning(f"Upgraded prediction error: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return self._fallback_prediction(ohlcv)
    
    def _predict_stacking(self, X: np.ndarray, ohlcv: pd.DataFrame) -> Dict[str, Any]:
        """Predict using stacking ensemble."""
        try:
            base_models = self.stacking_ensemble.get('base_models', {})
            meta_learner = self.stacking_ensemble.get('meta_learner')
            
            # Get base model predictions
            base_preds = []
            for name, model in base_models.items():
                try:
                    if hasattr(model, 'predict_proba'):
                        pred = model.predict_proba(X)
                        if pred.shape[1] >= 2:
                            base_preds.append(pred[0, 1])  # Probability of class 1
                        else:
                            base_preds.append(pred[0, 0])
                    else:
                        base_preds.append(float(model.predict(X)[0]))
                except Exception as e:
                    logger.debug(f"Base model {name} failed: {e}")
            
            if not base_preds:
                return self._fallback_prediction(ohlcv)
            
            # Average base predictions
            avg_prob = np.mean(base_preds)
            
            # Convert to direction and confidence (lowered thresholds for more signals)
            if avg_prob > 0.52:
                direction = 1
                confidence = 0.5 + (avg_prob - 0.5) * 2  # Scale confidence: 0.52 -> 0.54, 0.6 -> 0.7
            elif avg_prob < 0.48:
                direction = -1
                confidence = 0.5 + (0.5 - avg_prob) * 2  # Scale confidence
            else:
                direction = 0
                confidence = 0.5
            
            # Adjust with regime
            regime = self._detect_regime(ohlcv)
            
            return {
                'direction': direction,
                'confidence': float(confidence),
                'should_trade': abs(direction) > 0 and confidence >= self.config.confidence_threshold,
                'predicted_return': float((avg_prob - 0.5) * 0.02),  # Approximate return
                'regime': regime,
                'model': 'stacking_ensemble',
                'base_predictions': base_preds
            }
            
        except Exception as e:
            logger.warning(f"Stacking prediction error: {e}")
            return self._fallback_prediction(ohlcv)
    
    def _predict_hyperopt(self, X: np.ndarray, ohlcv: pd.DataFrame) -> Dict[str, Any]:
        """Predict using hyperopt best models with STRICT filtering.
        
        IMPORTANT: Models only have ~56% accuracy, so we need:
        1. Strong trend confirmation from price action
        2. Multiple model agreement
        3. Higher thresholds for trading
        """
        try:
            best_models = self.hyperopt_results.get('best_models', {})
            
            predictions = []
            for name, model in best_models.items():
                try:
                    if hasattr(model, 'predict_proba'):
                        pred = model.predict_proba(X)
                        if pred.shape[1] >= 2:
                            predictions.append(pred[0, 1])
                except:
                    pass
            
            if not predictions:
                return self._fallback_prediction(ohlcv)
            
            avg_prob = np.mean(predictions)
            
            # CRITICAL FIX: Calculate ACTUAL trend from price data (not model)
            # This is what the model SHOULD be predicting - use it as confirmation
            returns = ohlcv['close'].pct_change()
            
            # Multi-timeframe trend analysis
            trend_1 = 1 if returns.iloc[-1] > 0.0001 else (-1 if returns.iloc[-1] < -0.0001 else 0)
            trend_3 = 1 if returns.iloc[-3:].sum() > 0.0003 else (-1 if returns.iloc[-3:].sum() < -0.0003 else 0)
            trend_5 = 1 if returns.iloc[-5:].sum() > 0.0005 else (-1 if returns.iloc[-5:].sum() < -0.0005 else 0)
            trend_10 = 1 if returns.iloc[-10:].sum() > 0.001 else (-1 if returns.iloc[-10:].sum() < -0.001 else 0)
            
            # Calculate momentum score from ACTUAL price movement
            momentum_signals = [trend_1, trend_3, trend_5]
            momentum_score = sum(momentum_signals)  # -3 to +3
            
            # Calculate trend strength (how many timeframes agree)
            trend_agreement = sum(1 for t in [trend_1, trend_3, trend_5, trend_10] if t != 0 and t == np.sign(momentum_score))
            
            # Calculate RSI for overbought/oversold filter
            delta = ohlcv['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
            rs = gain / (loss + 1e-10)
            rsi = 100 - (100 / (1 + rs)).iloc[-1]
            
            # DECISION LOGIC - BE VERY CONSERVATIVE
            # Model probability is unreliable (56% accuracy), so prioritize price action
            
            # Default to no trade
            direction = 0
            confidence = 0.5
            should_trade = False
            
            # LONG signal requirements
            if momentum_score >= self.config.min_momentum_score and trend_agreement >= self.config.min_trend_agreement:
                # Price is clearly going UP - consider LONG
                if avg_prob > 0.55:  # Model also says long (mild agreement)
                    direction = 1
                    # Confidence based on trend strength, NOT model probability
                    confidence = 0.60 + (trend_agreement * 0.05) + (momentum_score * 0.02)
                    # RSI filter - don't go long if overbought
                    if rsi > 75:
                        confidence *= 0.7
                        should_trade = False  # Too risky
                    else:
                        should_trade = confidence >= self.config.confidence_threshold
            
            # SHORT signal requirements  
            elif momentum_score <= -self.config.min_momentum_score and trend_agreement >= self.config.min_trend_agreement:
                # Price is clearly going DOWN - consider SHORT
                if avg_prob < 0.45:  # Model also says short (mild agreement)
                    direction = -1
                    confidence = 0.60 + (trend_agreement * 0.05) + (abs(momentum_score) * 0.02)
                    # RSI filter - don't go short if oversold
                    if rsi < 25:
                        confidence *= 0.7
                        should_trade = False
                    else:
                        should_trade = confidence >= self.config.confidence_threshold
            
            # CONFLICT DETECTION - when model and price disagree, DO NOT TRADE
            model_direction = 1 if avg_prob > 0.55 else (-1 if avg_prob < 0.45 else 0)
            price_direction = np.sign(momentum_score) if abs(momentum_score) >= 1 else 0
            
            if model_direction != 0 and price_direction != 0 and model_direction != price_direction:
                # Model and price disagree - this is a high-risk situation
                should_trade = False
                confidence = 0.5
            
            return {
                'direction': direction,
                'confidence': float(confidence),
                'should_trade': should_trade,
                'predicted_return': float((avg_prob - 0.5) * 0.02),
                'regime': self._detect_regime(ohlcv),
                'model': 'hyperopt_ensemble',
                'trend_confirmation': {
                    'momentum_score': momentum_score,
                    'trend_agreement': trend_agreement,
                    'rsi': float(rsi),
                    'model_price_conflict': model_direction != price_direction
                }
            }
            
        except Exception as e:
            logger.warning(f"Hyperopt prediction error: {e}")
            return self._fallback_prediction(ohlcv)
    
    def _detect_regime(self, ohlcv: pd.DataFrame) -> str:
        """Detect market regime."""
        if len(ohlcv) < 50:
            return 'unknown'
        
        try:
            returns = ohlcv['close'].pct_change().dropna()
            volatility = returns.rolling(20).std().iloc[-1]
            avg_volatility = returns.rolling(60).std().mean()
            vol_ratio = volatility / (avg_volatility + 1e-10)
            
            sma_20 = ohlcv['close'].rolling(20).mean().iloc[-1]
            sma_50 = ohlcv['close'].rolling(50).mean().iloc[-1]
            trend_strength = (sma_20 - sma_50) / sma_50
            
            if vol_ratio > 2.0:
                return 'high_volatility'
            elif trend_strength > 0.03:
                return 'trending_bull'
            elif trend_strength < -0.03:
                return 'trending_bear'
            else:
                return 'ranging'
        except:
            return 'unknown'
    
    def _fallback_prediction(self, ohlcv: pd.DataFrame) -> Dict[str, Any]:
        """Simple technical-based fallback prediction."""
        try:
            closes = ohlcv['close'].values
            
            # Simple moving average crossover
            sma_fast = np.mean(closes[-10:])
            sma_slow = np.mean(closes[-30:])
            
            # RSI
            delta = np.diff(closes[-15:])
            gain = np.mean(np.maximum(delta, 0))
            loss = np.mean(np.abs(np.minimum(delta, 0)))
            rsi = 100 - (100 / (1 + gain / (loss + 1e-10)))
            
            # Momentum
            momentum = (closes[-1] - closes[-10]) / closes[-10]
            
            direction = 0
            confidence = 0.5
            
            if sma_fast > sma_slow * 1.005:
                direction = 1
                confidence = 0.55 + min(momentum * 3, 0.15)
            elif sma_fast < sma_slow * 0.995:
                direction = -1
                confidence = 0.55 + min(-momentum * 3, 0.15)
            
            # RSI filter
            if direction == 1 and rsi > 70:
                confidence *= 0.7
            elif direction == -1 and rsi < 30:
                confidence *= 0.7
            
            return {
                'direction': direction,
                'confidence': float(confidence),
                'should_trade': abs(direction) > 0 and confidence >= 0.6,
                'predicted_return': float(momentum),
                'regime': self._detect_regime(ohlcv),
                'model': 'fallback_technical'
            }
        except:
            return {
                'direction': 0,
                'confidence': 0.5,
                'should_trade': False,
                'predicted_return': 0,
                'regime': 'unknown',
                'model': 'none'
            }


# Global instance for easy access
_upgraded_predictor = None

def get_upgraded_predictor() -> UpgradedPredictor:
    """Get or create the global upgraded predictor instance."""
    global _upgraded_predictor
    if _upgraded_predictor is None:
        _upgraded_predictor = UpgradedPredictor()
        _upgraded_predictor.load()
    return _upgraded_predictor
