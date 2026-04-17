# Universe & Data Specification

## 1. Asset Universe Definition

### 1.1 Universe Selection Criteria

The tradable universe consists of the **top 50 cryptocurrencies by market capitalization** with active perpetual futures contracts on major exchanges.

**Selection Rules:**
- Market cap rank ≤ 50 (rolling 30-day average)
- Daily trading volume > $10M (perpetual futures)
- Perpetual futures available on ≥ 2 major exchanges
- Listing age > 90 days
- Not flagged for delisting or regulatory issues

**Universe Rebalancing:**
- Frequency: Weekly (Sunday 00:00 UTC)
- Buffer zone: Assets ranked 45–55 use hysteresis (enter at rank ≤ 45, exit at rank > 55)
- Transition period: 24-hour linear position wind-down for removed assets

### 1.2 Reference Exchanges

| Priority | Exchange | Data Type | Latency Target |
|----------|----------|-----------|----------------|
| Primary | Binance Futures | OHLCV, Order Book, Funding | < 50ms |
| Secondary | Bybit | OHLCV, Order Book, Funding | < 100ms |
| Tertiary | OKX | OHLCV, Order Book, Funding | < 100ms |
| Index | CoinGecko/CMC | Market Cap, Spot Price | Daily |

---

## 2. Data Sources & Fields

### 2.1 OHLCV Data (Candlestick)

**Timeframes Required:**
- 1-minute (primary execution)
- 5-minute (signal generation)
- 15-minute (regime detection)
- 1-hour (trend confirmation)
- 4-hour (macro regime)

**Fields per candle:**

| Field | Symbol | Description |
|-------|--------|-------------|
| Open | $O_t$ | Opening price at interval start |
| High | $H_t$ | Maximum price during interval |
| Low | $L_t$ | Minimum price during interval |
| Close | $C_t$ | Closing price at interval end |
| Volume | $V_t$ | Base asset volume traded |
| Quote Volume | $Q_t$ | Quote asset (USDT) volume |
| Trade Count | $N_t$ | Number of individual trades |
| Taker Buy Volume | $V_t^{buy}$ | Volume from taker buy orders |

### 2.2 Order Book Data

**Snapshot Frequency:** 100ms (aggregated to 1s for storage)

**Depth Levels:** Top 20 bid/ask levels

| Field | Symbol | Description |
|-------|--------|-------------|
| Bid prices | $\{P_i^{bid}\}_{i=1}^{20}$ | Price at each bid level |
| Bid sizes | $\{Q_i^{bid}\}_{i=1}^{20}$ | Quantity at each bid level |
| Ask prices | $\{P_i^{ask}\}_{i=1}^{20}$ | Price at each ask level |
| Ask sizes | $\{Q_i^{ask}\}_{i=1}^{20}$ | Quantity at each ask level |

**Derived Metrics:**

$$\text{Mid Price: } P_t^{mid} = \frac{P_1^{bid} + P_1^{ask}}{2}$$

$$\text{Spread: } S_t = \frac{P_1^{ask} - P_1^{bid}}{P_t^{mid}}$$

$$\text{Book Imbalance (Level } k \text{): } I_t^{(k)} = \frac{\sum_{i=1}^{k} Q_i^{bid} - \sum_{i=1}^{k} Q_i^{ask}}{\sum_{i=1}^{k} Q_i^{bid} + \sum_{i=1}^{k} Q_i^{ask}}$$

$$\text{Weighted Mid: } P_t^{wmid} = \frac{P_1^{bid} \cdot Q_1^{ask} + P_1^{ask} \cdot Q_1^{bid}}{Q_1^{bid} + Q_1^{ask}}$$

### 2.3 Funding Rate Data

**Frequency:** Every 8 hours (or exchange-specific)

| Field | Symbol | Description |
|-------|--------|-------------|
| Funding Rate | $F_t$ | Periodic funding payment rate |
| Predicted Funding | $\hat{F}_{t+1}$ | Next period predicted rate |
| Funding Interval | $\tau_F$ | Hours between payments |

**Annualized Funding:**

$$F_t^{ann} = F_t \times \frac{365 \times 24}{\tau_F}$$

### 2.4 Liquidation Data

**Frequency:** Real-time (aggregated to 1-minute)

| Field | Symbol | Description |
|-------|--------|-------------|
| Long Liquidations | $L_t^{long}$ | USD value of long liquidations |
| Short Liquidations | $L_t^{short}$ | USD value of short liquidations |
| Net Liquidations | $L_t^{net}$ | $L_t^{long} - L_t^{short}$ |

### 2.5 Open Interest Data

**Frequency:** 5-minute

| Field | Symbol | Description |
|-------|--------|-------------|
| Open Interest | $OI_t$ | Total open contracts (USD) |
| OI Change | $\Delta OI_t$ | $OI_t - OI_{t-1}$ |
| Long/Short Ratio | $LSR_t$ | Ratio of long to short positions |

### 2.6 Volatility Proxies

**Realized Volatility (Yang-Zhang estimator):**

$$\sigma_{YZ}^2 = \sigma_o^2 + k \cdot \sigma_c^2 + (1-k) \cdot \sigma_{rs}^2$$

Where:
- $\sigma_o^2$: Overnight variance (close-to-open)
- $\sigma_c^2$: Close-to-close variance
- $\sigma_{rs}^2$: Rogers-Satchell variance
- $k = \frac{0.34}{1.34 + \frac{n+1}{n-1}}$, $n$ = number of periods

**Rogers-Satchell Volatility:**

$$\sigma_{RS,t}^2 = \ln\frac{H_t}{C_t} \cdot \ln\frac{H_t}{O_t} + \ln\frac{L_t}{C_t} \cdot \ln\frac{L_t}{O_t}$$

**Parkinson Volatility:**

$$\sigma_{P,t}^2 = \frac{1}{4 \ln 2} \left( \ln \frac{H_t}{L_t} \right)^2$$

---

## 3. Data Preprocessing Pipeline

### 3.1 Missing Data Handling

**Rule 1: Forward Fill (Short Gaps)**
- If gap ≤ 3 intervals: forward-fill from last valid observation
- Apply to: OHLCV, Funding, OI

**Rule 2: Cross-Exchange Imputation (Medium Gaps)**
- If gap 4–15 intervals: use secondary exchange data with basis adjustment
- Basis adjustment: $P_t^{imputed} = P_t^{secondary} \times \bar{\beta}_{30d}$

**Rule 3: Exclusion (Long Gaps)**
- If gap > 15 intervals: exclude asset from signal generation for that period
- Resume after 2 valid intervals post-gap

### 3.2 Outlier Detection & Treatment

**Price Outliers (Flash Crash/Spike Detection):**

$$z_t = \frac{r_t - \mu_{r,60}}{\sigma_{r,60}}$$

Where $r_t = \ln(C_t / C_{t-1})$ is the log return.

**Treatment Rules:**
- If $|z_t| > 5$: flag as outlier
- Replace with: $C_t^{adj} = C_{t-1} \cdot \exp(\text{sign}(r_t) \cdot 5 \cdot \sigma_{r,60})$
- Log outlier for manual review

**Volume Outliers:**

$$z_t^V = \frac{V_t - \mu_{V,60}}{\sigma_{V,60}}$$

- If $z_t^V > 10$: cap at $\mu_{V,60} + 10 \cdot \sigma_{V,60}$

### 3.3 Data Synchronization

**Timestamp Alignment:**
- All data aligned to exchange server time (UTC)
- Cross-exchange alignment: nearest-neighbor within 500ms tolerance
- Backtest uses T+1 data convention (signal at $t$ uses data available at $t$)

**Lookahead Bias Prevention:**
- All features computed using only data available at decision time
- Funding rate: use last observed, not next predicted
- Order book: use snapshot at signal time, not interval close

### 3.4 Return Calculations

**Log Returns (for analysis):**

$$r_t = \ln \frac{C_t}{C_{t-1}}$$

**Arithmetic Returns (for PnL):**

$$R_t = \frac{C_t - C_{t-1}}{C_{t-1}}$$

**Funding-Adjusted Returns:**

$$R_t^{adj} = R_t - F_t \cdot \text{sign}(w_t)$$

Where $w_t$ is the position weight (+1 long, -1 short).

### 3.5 Normalization Methods

**Z-Score Normalization (Cross-Sectional):**

$$\tilde{x}_{i,t} = \frac{x_{i,t} - \mu_{t}}{\sigma_{t}}$$

Where $\mu_t, \sigma_t$ are computed across all assets at time $t$.

**Rolling Z-Score (Time-Series):**

$$\hat{x}_{i,t} = \frac{x_{i,t} - \mu_{i,t}^{(L)}}{\sigma_{i,t}^{(L)}}$$

Where $\mu_{i,t}^{(L)}, \sigma_{i,t}^{(L)}$ are rolling mean/std over lookback $L$.

**Rank Normalization:**

$$\bar{x}_{i,t} = \frac{\text{rank}(x_{i,t}) - 0.5}{N_t}$$

Scaled to $[0, 1]$ where $N_t$ is the number of assets.

**Winsorization:**
- Clip values to $[\mu - 3\sigma, \mu + 3\sigma]$ before normalization

---

## 4. Data Quality Checks

### 4.1 Real-Time Validation

| Check | Threshold | Action |
|-------|-----------|--------|
| Price staleness | > 5 min | Switch to backup exchange |
| Spread spike | > 10x normal | Pause trading for asset |
| Volume drop | < 10% of 24h avg | Flag liquidity warning |
| Book depth collapse | Top 10 < $50K | Reduce position limits |

### 4.2 Historical Validation

| Metric | Acceptable Range | Frequency |
|--------|------------------|-----------|
| Missing data rate | < 1% per asset | Daily |
| Outlier rate | < 0.1% | Daily |
| Cross-exchange divergence | < 50 bps avg | Hourly |
| Timestamp drift | < 100ms | Continuous |

---

## 5. Storage & Retrieval

### 5.1 Data Architecture

```
├── raw/
│   ├── ohlcv/          # Parquet, partitioned by date/asset
│   ├── orderbook/      # Compressed snapshots
│   ├── funding/        # CSV/Parquet
│   └── liquidations/   # Parquet
├── processed/
│   ├── features/       # Computed signals
│   ├── returns/        # Adjusted returns
│   └── metadata/       # Universe snapshots
└── cache/
    └── live/           # Real-time feature cache
```

### 5.2 Retention Policy

| Data Type | Granularity | Retention |
|-----------|-------------|-----------|
| 1-min OHLCV | Full | 2 years |
| Order book snapshots | 1s | 30 days |
| Order book aggregates | 1-min | 1 year |
| Funding rates | Full | Indefinite |
| Features | Full | 1 year |

---

## 6. Summary Statistics Requirements

For model validation, compute and store:

| Statistic | Frequency | Purpose |
|-----------|-----------|---------|
| Daily return distribution | Daily | Regime detection |
| Correlation matrix | Daily | Portfolio construction |
| Volume profile (hourly) | Weekly | Execution timing |
| Spread statistics | Hourly | Transaction cost model |
| Funding rate term structure | 8-hourly | Carry signal |
