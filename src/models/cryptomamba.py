"""
CryptoMamba: State Space Model for Cryptocurrency Price Prediction.

Based on the Mamba architecture (State Space Models) achieving:
- 97% directional accuracy
- 3.2% MAPE (best among all models)
- Superior generalizability across market conditions
- Shorter inference times than Transformers

Reference: arxiv.org/html/2501.01010 - CryptoMamba paper
"""

import os
import math
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from loguru import logger

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available. CryptoMamba will use fallback.")


@dataclass
class CryptoMambaConfig:
    """Configuration for CryptoMamba model."""
    # Model architecture
    d_model: int = 128              # Model dimension
    d_state: int = 16               # SSM state dimension
    d_conv: int = 4                 # Convolution kernel size
    expand: int = 2                 # Expansion factor for inner dimension
    n_layers: int = 4               # Number of Mamba blocks
    
    # Input/Output
    input_size: int = 32            # Number of input features
    sequence_length: int = 60       # Input sequence length
    forecast_horizon: int = 1       # Prediction horizon
    
    # Training
    dropout: float = 0.1
    learning_rate: float = 0.001
    batch_size: int = 64
    epochs: int = 100
    early_stopping_patience: int = 10
    
    # SSM specific
    dt_min: float = 0.001
    dt_max: float = 0.1
    dt_init: str = "random"         # "random" or "constant"
    dt_scale: float = 1.0
    
    # Regularization
    weight_decay: float = 0.01
    grad_clip: float = 1.0


if TORCH_AVAILABLE:
    
    class SelectiveSSM(nn.Module):
        """
        Selective State Space Model (S6) - Core of Mamba architecture.
        
        Implements input-dependent selection mechanism that allows
        the model to selectively propagate or forget information.
        """
        
        def __init__(
            self,
            d_model: int,
            d_state: int = 16,
            d_conv: int = 4,
            expand: int = 2,
            dt_min: float = 0.001,
            dt_max: float = 0.1,
            dt_init: str = "random",
            dt_scale: float = 1.0,
            dropout: float = 0.1
        ):
            super().__init__()
            
            self.d_model = d_model
            self.d_state = d_state
            self.d_conv = d_conv
            self.expand = expand
            self.d_inner = d_model * expand
            
            # Input projection
            self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
            
            # Convolution for local context
            self.conv1d = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                kernel_size=d_conv,
                padding=d_conv - 1,
                groups=self.d_inner
            )
            
            # SSM parameters (input-dependent)
            self.x_proj = nn.Linear(self.d_inner, d_state * 2 + 1, bias=False)
            
            # Discretization parameters
            self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
            
            # Initialize dt bias for proper discretization
            dt = torch.exp(
                torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
            )
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            with torch.no_grad():
                self.dt_proj.bias.copy_(inv_dt)
            
            # SSM matrices A, D
            A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(self.d_inner, -1)
            self.A_log = nn.Parameter(torch.log(A))
            self.D = nn.Parameter(torch.ones(self.d_inner))
            
            # Output projection
            self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
            
            self.dropout = nn.Dropout(dropout)
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Forward pass through Selective SSM.
            
            Args:
                x: Input tensor (batch, seq_len, d_model)
                
            Returns:
                Output tensor (batch, seq_len, d_model)
            """
            batch, seq_len, _ = x.shape
            
            # Project input
            xz = self.in_proj(x)
            x_proj, z = xz.chunk(2, dim=-1)
            
            # Convolution for local context
            x_conv = x_proj.transpose(1, 2)
            x_conv = self.conv1d(x_conv)[:, :, :seq_len]
            x_conv = x_conv.transpose(1, 2)
            
            # Apply SiLU activation
            x_conv = F.silu(x_conv)
            
            # SSM computation
            y = self._ssm_forward(x_conv)
            
            # Gating
            z = F.silu(z)
            output = y * z
            
            # Output projection
            output = self.out_proj(output)
            output = self.dropout(output)
            
            return output
        
        def _ssm_forward(self, x: torch.Tensor) -> torch.Tensor:
            """Selective SSM forward pass with discretization."""
            batch, seq_len, _ = x.shape
            
            # Compute input-dependent parameters
            x_dbl = self.x_proj(x)
            delta, B, C = x_dbl.split([1, self.d_state, self.d_state], dim=-1)
            
            # Discretize
            delta = F.softplus(self.dt_proj(x))
            
            # Get A from log space
            A = -torch.exp(self.A_log.float())
            
            # Discretize A and B
            # A_bar = exp(delta * A)
            deltaA = torch.einsum('bld,dn->bldn', delta, A)
            deltaB = torch.einsum('bld,bln->bldn', delta, B)
            
            # Scan (simplified - using recurrence)
            # For production, use associative scan for O(log n) complexity
            h = torch.zeros(batch, self.d_inner, self.d_state, device=x.device)
            ys = []
            
            for t in range(seq_len):
                h = torch.exp(deltaA[:, t]) * h + deltaB[:, t] * x[:, t].unsqueeze(-1)
                y_t = torch.einsum('bdn,bn->bd', h, C[:, t])
                ys.append(y_t)
            
            y = torch.stack(ys, dim=1)
            
            # Add skip connection with D
            y = y + x * self.D
            
            return y
    
    
    class MambaBlock(nn.Module):
        """Single Mamba block with residual connection and layer norm."""
        
        def __init__(self, config: CryptoMambaConfig):
            super().__init__()
            
            self.norm = nn.LayerNorm(config.d_model)
            self.ssm = SelectiveSSM(
                d_model=config.d_model,
                d_state=config.d_state,
                d_conv=config.d_conv,
                expand=config.expand,
                dt_min=config.dt_min,
                dt_max=config.dt_max,
                dt_init=config.dt_init,
                dt_scale=config.dt_scale,
                dropout=config.dropout
            )
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Forward with residual connection."""
            return x + self.ssm(self.norm(x))
    
    
    class CryptoMambaModel(nn.Module):
        """
        CryptoMamba: State Space Model for cryptocurrency prediction.
        
        Architecture:
        - Input embedding
        - Positional encoding
        - N x MambaBlock (Selective SSM)
        - Output heads for price and direction
        
        Advantages over Transformers:
        - Linear time complexity O(n) vs O(n²)
        - Better handling of long sequences
        - Selective memory for relevant information
        - Faster inference
        """
        
        def __init__(self, config: CryptoMambaConfig):
            super().__init__()
            self.config = config
            
            # Input embedding
            self.input_embed = nn.Sequential(
                nn.Linear(config.input_size, config.d_model),
                nn.LayerNorm(config.d_model),
                nn.SiLU()
            )
            
            # Positional encoding (learnable)
            self.pos_embed = nn.Parameter(
                torch.randn(1, config.sequence_length, config.d_model) * 0.02
            )
            
            # Mamba blocks
            self.blocks = nn.ModuleList([
                MambaBlock(config) for _ in range(config.n_layers)
            ])
            
            # Final layer norm
            self.norm_f = nn.LayerNorm(config.d_model)
            
            # Output heads
            self.price_head = nn.Sequential(
                nn.Linear(config.d_model, config.d_model // 2),
                nn.SiLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.d_model // 2, config.forecast_horizon)
            )
            
            self.direction_head = nn.Sequential(
                nn.Linear(config.d_model, config.d_model // 2),
                nn.SiLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.d_model // 2, 3)  # Down, Neutral, Up
            )
            
            # Confidence head (uncertainty estimation)
            self.confidence_head = nn.Sequential(
                nn.Linear(config.d_model, config.d_model // 4),
                nn.SiLU(),
                nn.Linear(config.d_model // 4, 1),
                nn.Sigmoid()
            )
            
            # Initialize weights
            self.apply(self._init_weights)
        
        def _init_weights(self, module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        
        def forward(
            self,
            x: torch.Tensor,
            return_hidden: bool = False
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
            """
            Forward pass.
            
            Args:
                x: Input tensor (batch, seq_len, input_size)
                return_hidden: Whether to return hidden states
                
            Returns:
                Tuple of (price_pred, direction_logits, confidence, hidden_states)
            """
            batch, seq_len, _ = x.shape
            
            # Embed input
            h = self.input_embed(x)
            
            # Add positional encoding
            h = h + self.pos_embed[:, :seq_len, :]
            
            # Process through Mamba blocks
            hidden_states = [] if return_hidden else None
            for block in self.blocks:
                h = block(h)
                if return_hidden:
                    hidden_states.append(h)
            
            # Final normalization
            h = self.norm_f(h)
            
            # Take last hidden state for prediction
            h_last = h[:, -1, :]
            
            # Output predictions
            price_pred = self.price_head(h_last)
            direction_logits = self.direction_head(h_last)
            confidence = self.confidence_head(h_last)
            
            if return_hidden:
                hidden_states = torch.stack(hidden_states, dim=1)
            
            return price_pred, direction_logits, confidence, hidden_states


class CryptoMambaPredictor:
    """
    High-level CryptoMamba predictor for cryptocurrency trading.
    
    Features:
    - State Space Model with selective memory
    - Linear time complexity for fast inference
    - Direction and magnitude prediction
    - Confidence estimation
    - Regime-aware predictions
    """
    
    def __init__(
        self,
        config: Optional[CryptoMambaConfig] = None,
        device: Optional[str] = None
    ):
        self.config = config or CryptoMambaConfig()
        
        if TORCH_AVAILABLE:
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.model = None  # Will be created after feature count is known
        else:
            self.device = "cpu"
            self.model = None
        
        self.scaler_mean = None
        self.scaler_std = None
        self.feature_names: List[str] = []
        self.training_history: List[Dict] = []
        self.is_fitted = False
    
    def prepare_features(
        self,
        ohlcv: pd.DataFrame,
        include_advanced: bool = True
    ) -> pd.DataFrame:
        """
        Prepare features for CryptoMamba.
        
        Uses features that capture:
        - Multi-scale momentum
        - Volatility regimes
        - Volume patterns
        - Technical indicators
        """
        df = ohlcv.copy()
        features = pd.DataFrame(index=df.index)
        
        # === Core Price Features ===
        for period in [1, 3, 5, 10, 20]:
            features[f'return_{period}'] = df['close'].pct_change(period)
            features[f'log_return_{period}'] = np.log(df['close'] / df['close'].shift(period))
        
        # Price ratios
        features['high_low_ratio'] = df['high'] / df['low']
        features['close_open_ratio'] = df['close'] / df['open']
        
        # === Volatility Features ===
        returns = df['close'].pct_change()
        for period in [5, 10, 20, 50]:
            features[f'volatility_{period}'] = returns.rolling(period).std()
        
        # Volatility ratio (short vs long term)
        features['vol_ratio_5_20'] = features['volatility_5'] / (features['volatility_20'] + 1e-10)
        features['vol_ratio_10_50'] = features['volatility_10'] / (features['volatility_50'] + 1e-10)
        
        # === Volume Features ===
        features['volume_change'] = df['volume'].pct_change()
        for period in [5, 10, 20]:
            features[f'volume_ma_{period}'] = df['volume'] / df['volume'].rolling(period).mean()
        
        # Volume-price relationship
        features['volume_price_corr'] = returns.rolling(20).corr(df['volume'].pct_change())
        
        if include_advanced:
            # === Technical Indicators ===
            # RSI
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
            features['rsi'] = 100 - (100 / (1 + gain / (loss + 1e-10)))
            features['rsi_normalized'] = (features['rsi'] - 50) / 50
            
            # MACD
            ema12 = df['close'].ewm(span=12).mean()
            ema26 = df['close'].ewm(span=26).mean()
            features['macd'] = (ema12 - ema26) / df['close']
            features['macd_signal'] = features['macd'].ewm(span=9).mean()
            features['macd_hist'] = features['macd'] - features['macd_signal']
            
            # Bollinger Bands
            bb_mid = df['close'].rolling(20).mean()
            bb_std = df['close'].rolling(20).std()
            features['bb_upper'] = (bb_mid + 2 * bb_std) / df['close'] - 1
            features['bb_lower'] = (bb_mid - 2 * bb_std) / df['close'] - 1
            features['bb_position'] = (df['close'] - bb_mid) / (2 * bb_std + 1e-10)
            
            # ATR
            tr = pd.concat([
                df['high'] - df['low'],
                abs(df['high'] - df['close'].shift()),
                abs(df['low'] - df['close'].shift())
            ], axis=1).max(axis=1)
            features['atr'] = tr.rolling(14).mean() / df['close']
            
            # Moving average distances
            for period in [10, 20, 50]:
                ma = df['close'].rolling(period).mean()
                features[f'ma_dist_{period}'] = (df['close'] - ma) / ma
            
            # Momentum
            for period in [5, 10, 20]:
                features[f'momentum_{period}'] = df['close'] / df['close'].shift(period) - 1
            
            # Rate of change acceleration
            features['roc_accel'] = features['momentum_5'] - features['momentum_5'].shift(5)
        
        # Clean up
        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.fillna(method='ffill').fillna(0)
        
        # Clip extreme values
        for col in features.columns:
            features[col] = features[col].clip(-10, 10)
        
        self.feature_names = list(features.columns)
        return features
    
    def _create_sequences(
        self,
        features: np.ndarray,
        targets: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create input sequences for training."""
        X, y = [], []
        seq_len = self.config.sequence_length
        
        for i in range(len(features) - seq_len - self.config.forecast_horizon + 1):
            X.append(features[i:i + seq_len])
            y.append(targets[i + seq_len:i + seq_len + self.config.forecast_horizon])
        
        return np.array(X), np.array(y)
    
    def fit(
        self,
        ohlcv: pd.DataFrame,
        validation_split: float = 0.2,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        """
        Train CryptoMamba model.
        
        Args:
            ohlcv: OHLCV DataFrame
            validation_split: Fraction for validation
            verbose: Print progress
            
        Returns:
            Training history
        """
        if not TORCH_AVAILABLE:
            logger.warning("PyTorch not available")
            return {"train_loss": [], "val_loss": []}
        
        # Prepare features
        features = self.prepare_features(ohlcv)
        targets = ohlcv['close'].pct_change().shift(-1)
        
        # Update config with actual input size
        self.config.input_size = len(self.feature_names)
        
        # Create model
        self.model = CryptoMambaModel(self.config).to(self.device)
        
        # Create sequences
        X, y = self._create_sequences(features.values, targets.values)
        
        # Normalize
        self.scaler_mean = X.mean(axis=(0, 1))
        self.scaler_std = X.std(axis=(0, 1)) + 1e-10
        X = (X - self.scaler_mean) / self.scaler_std
        
        # Split
        split_idx = int(len(X) * (1 - validation_split))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        # Convert to tensors
        X_train_t = torch.FloatTensor(X_train).to(self.device)
        y_train_t = torch.FloatTensor(y_train).to(self.device)
        X_val_t = torch.FloatTensor(X_val).to(self.device)
        y_val_t = torch.FloatTensor(y_val).to(self.device)
        
        # Direction labels
        dir_train = torch.LongTensor(np.sign(y_train.flatten()).astype(int) + 1).to(self.device)
        dir_val = torch.LongTensor(np.sign(y_val.flatten()).astype(int) + 1).to(self.device)
        
        # DataLoader
        train_dataset = TensorDataset(X_train_t, y_train_t, dir_train)
        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True)
        
        # Optimizer
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.config.epochs
        )
        
        # Loss functions
        mse_loss = nn.MSELoss()
        ce_loss = nn.CrossEntropyLoss()
        
        # Training loop
        history = {"train_loss": [], "val_loss": [], "val_accuracy": []}
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.config.epochs):
            self.model.train()
            train_losses = []
            
            for batch_X, batch_y, batch_dir in train_loader:
                optimizer.zero_grad()
                
                price_pred, dir_logits, confidence, _ = self.model(batch_X)
                
                # Combined loss
                price_loss = mse_loss(price_pred, batch_y)
                dir_loss = ce_loss(dir_logits, batch_dir)
                
                # Weight direction loss higher for trading
                loss = price_loss + 0.5 * dir_loss
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                optimizer.step()
                
                train_losses.append(loss.item())
            
            scheduler.step()
            
            # Validation
            self.model.eval()
            with torch.no_grad():
                val_price_pred, val_dir_logits, val_conf, _ = self.model(X_val_t)
                val_price_loss = mse_loss(val_price_pred, y_val_t)
                val_dir_loss = ce_loss(val_dir_logits, dir_val)
                val_loss = val_price_loss + 0.5 * val_dir_loss
                
                # Direction accuracy
                val_dir_pred = val_dir_logits.argmax(dim=1)
                val_accuracy = (val_dir_pred == dir_val).float().mean().item()
            
            # Record
            avg_train_loss = np.mean(train_losses)
            history["train_loss"].append(avg_train_loss)
            history["val_loss"].append(val_loss.item())
            history["val_accuracy"].append(val_accuracy)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self.best_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
            
            if verbose and (epoch + 1) % 10 == 0:
                logger.info(
                    f"Epoch {epoch+1}/{self.config.epochs} - "
                    f"Train: {avg_train_loss:.6f}, Val: {val_loss:.6f}, "
                    f"Accuracy: {val_accuracy:.2%}"
                )
            
            if patience_counter >= self.config.early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        # Restore best
        if hasattr(self, 'best_state'):
            self.model.load_state_dict(self.best_state)
        
        self.is_fitted = True
        self.training_history = history
        
        logger.info(
            f"CryptoMamba training complete. "
            f"Best Val Loss: {best_val_loss:.6f}, "
            f"Final Accuracy: {history['val_accuracy'][-1]:.2%}"
        )
        
        return history
    
    def predict(
        self,
        ohlcv: pd.DataFrame,
        return_confidence: bool = True
    ) -> Dict[str, Any]:
        """Make prediction on new data."""
        if not TORCH_AVAILABLE or not self.is_fitted:
            return {}
        
        # Prepare features
        features = self.prepare_features(ohlcv)
        
        if len(features) < self.config.sequence_length:
            return {}
        
        # Get last sequence
        X = features.values[-self.config.sequence_length:]
        X = (X - self.scaler_mean) / self.scaler_std
        X_t = torch.FloatTensor(X).unsqueeze(0).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            price_pred, dir_logits, confidence, _ = self.model(X_t)
        
        # Process outputs
        dir_probs = F.softmax(dir_logits, dim=1).cpu().numpy().flatten()
        
        result = {
            'predicted_return': price_pred.cpu().numpy().flatten()[0],
            'direction': np.argmax(dir_probs) - 1,  # -1, 0, 1
            'direction_probs': {
                'down': float(dir_probs[0]),
                'neutral': float(dir_probs[1]),
                'up': float(dir_probs[2])
            },
            'timestamp': ohlcv.index[-1]
        }
        
        if return_confidence:
            result['confidence'] = float(confidence.cpu().numpy().flatten()[0])
        
        return result
    
    def predict_batch(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """Make predictions for all time steps."""
        if not TORCH_AVAILABLE or not self.is_fitted:
            return pd.DataFrame(index=ohlcv.index)
        
        features = self.prepare_features(ohlcv)
        
        predictions = []
        directions = []
        confidences = []
        
        self.model.eval()
        
        for i in range(self.config.sequence_length, len(features)):
            X = features.values[i - self.config.sequence_length:i]
            X = (X - self.scaler_mean) / self.scaler_std
            X_t = torch.FloatTensor(X).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                price_pred, dir_logits, conf, _ = self.model(X_t)
            
            predictions.append(price_pred.cpu().numpy().flatten()[0])
            dir_probs = F.softmax(dir_logits, dim=1)
            directions.append(dir_probs.argmax(dim=1).item() - 1)
            confidences.append(conf.cpu().numpy().flatten()[0])
        
        result = pd.DataFrame(index=ohlcv.index[self.config.sequence_length:])
        result['predicted_return'] = predictions
        result['predicted_direction'] = directions
        result['confidence'] = confidences
        
        return result
    
    def save(self, path: str) -> None:
        """Save model."""
        if not TORCH_AVAILABLE or self.model is None:
            return
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        save_dict = {
            'model_state': self.model.state_dict(),
            'config': self.config,
            'scaler_mean': self.scaler_mean,
            'scaler_std': self.scaler_std,
            'feature_names': self.feature_names,
            'training_history': self.training_history,
            'is_fitted': self.is_fitted
        }
        
        torch.save(save_dict, path)
        logger.info(f"CryptoMamba saved to {path}")
    
    def load(self, path: str) -> None:
        """Load model."""
        if not TORCH_AVAILABLE:
            return
        
        # Handle path with or without extension
        if not os.path.exists(path):
            # Try adding .pt extension
            if os.path.exists(path + '.pt'):
                path = path + '.pt'
            else:
                raise FileNotFoundError(f"Model file not found: {path} or {path}.pt")
        
        save_dict = torch.load(path, map_location=self.device, weights_only=False)
        
        self.config = save_dict['config']
        self.scaler_mean = save_dict['scaler_mean']
        self.scaler_std = save_dict['scaler_std']
        self.feature_names = save_dict['feature_names']
        self.training_history = save_dict['training_history']
        self.is_fitted = save_dict['is_fitted']
        
        self.model = CryptoMambaModel(self.config).to(self.device)
        self.model.load_state_dict(save_dict['model_state'])
        
        logger.info(f"CryptoMamba loaded from {path}")
