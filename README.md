# Crypto Futures Trading Strategy Model

## Overview

This repository contains the complete theoretical design and mathematical specification for an advanced intraday cryptocurrency futures trading strategy targeting the top 50 assets by market capitalization.

## Documents

| Document | Description |
|----------|-------------|
| [01_universe_and_data.md](01_universe_and_data.md) | Asset universe definition, data sources, preprocessing pipeline |
| [02_signal_mathematics.md](02_signal_mathematics.md) | Signal formulas, regime detection, aggregation logic |
| [03_portfolio_and_risk.md](03_portfolio_and_risk.md) | Portfolio optimization, constraints, risk management |
| [04_evaluation_protocol.md](04_evaluation_protocol.md) | Backtesting methodology, metrics, validation |

## Strategy Summary

### Universe
- **Assets:** Top 50 cryptocurrencies by market cap
- **Instruments:** Perpetual futures
- **Exchanges:** Binance, Bybit, OKX

### Signals
Five signal categories with regime-adaptive weighting:
1. **Momentum** - Time-series and cross-sectional momentum
2. **Mean-Reversion** - RSI, Bollinger Band, funding rate reversal
3. **Funding/Basis** - Carry and basis spread signals
4. **Volatility** - Breakout and compression patterns
5. **Order Flow** - Volume imbalance, book pressure, liquidations

### Risk Framework
- Maximum leverage: 3x (regime-dependent)
- Individual position limit: 10% (20% for BTC/ETH)
- Daily VaR limit: 5%
- Maximum drawdown trigger: 20%
- Liquidation buffer: 25% above maintenance margin

### Performance Targets

| Metric | Target |
|--------|--------|
| Annualized Sharpe | > 2.0 |
| Sortino Ratio | > 2.5 |
| Maximum Drawdown | < 15% |
| Win Rate | > 52% |
| Profit Factor | > 1.5 |

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    STRATEGY PIPELINE                        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  MARKET DATA ──► FEATURE ENGINE ──► SIGNAL GENERATION      │
│                                            │                │
│                                            ▼                │
│                                     REGIME DETECTION        │
│                                            │                │
│                                            ▼                │
│                                     ALPHA AGGREGATION       │
│                                            │                │
│                                            ▼                │
│                                   PORTFOLIO OPTIMIZER       │
│                                            │                │
│                                            ▼                │
│                                    RISK MANAGEMENT          │
│                                            │                │
│                                            ▼                │
│                                      EXECUTION              │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## Mathematical Foundations

### Alpha Model
$$\alpha_{i,t} = \sum_{c} w_c^{(R_t)} \cdot s_{c,i,t}$$

Where $w_c^{(R_t)}$ are regime-dependent category weights.

### Portfolio Optimization
$$\max_{\mathbf{w}} \quad \mathbf{w}^\top \boldsymbol{\alpha} - \frac{\gamma}{2} \mathbf{w}^\top \boldsymbol{\Sigma} \mathbf{w} - \text{TC}(\mathbf{w}) - \text{FC}(\mathbf{w})$$

Subject to position, leverage, sector, and risk constraints.

### Risk Metrics
- **VaR (95%):** $-\mu_p + 1.645 \cdot \sigma_p$
- **CVaR (95%):** $\mathbb{E}[L | L > \text{VaR}]$
- **Kelly Fraction:** $f^* = \mu / \sigma^2$ (use 0.25x Kelly)

## Validation Protocol

1. **Walk-Forward Testing** - Rolling 180-day train, 30-day test
2. **Combinatorial Cross-Validation** - 12-fold purged CV
3. **Overfitting Detection** - PBO < 0.5, DSR > 0
4. **Stress Testing** - Historical crisis replay + synthetic scenarios
5. **Paper Trading** - Minimum 30 days before live deployment

## Key Assumptions

- Execution latency: < 100ms
- Expected slippage: 5-15 bps depending on size
- Funding rate: Net cost ~0.01% per 8 hours
- Exchange fees: 2-4 bps (maker/taker)

## Next Steps

To implement this model:
1. Set up data infrastructure for real-time feeds
2. Implement signal calculation engine
3. Build portfolio optimizer with constraints
4. Develop risk management module
5. Create execution management system
6. Run comprehensive backtests
7. Paper trade for validation
8. Deploy with gradual capital allocation

## References

- Marcos Lopez de Prado, "Advances in Financial Machine Learning"
- Ernest Chan, "Algorithmic Trading"
- Rishi Narang, "Inside the Black Box"
- Aronson, "Evidence-Based Technical Analysis"

## ⚠️ Disclaimer

This repository contains research material, strategy design documents, and code for algorithmic crypto futures trading. It is provided **for educational and research purposes only** and is **not** financial advice. Any backtest or report output reflects historical simulation — past performance does **not** guarantee future results. Trading perpetual futures is extremely high risk, and leverage can lead to rapid liquidation and losses exceeding initial capital. The author assumes no liability for losses arising from use of this software.
