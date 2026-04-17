# Backtest & Evaluation Protocol

## 1. Backtesting Framework

### 1.1 Simulation Architecture

**Event-Driven Backtester:**
- Processes data chronologically
- Maintains realistic order book state
- Tracks margin, funding, and PnL in real-time
- No lookahead bias by construction

**Components:**

```
┌─────────────────────────────────────────────────────────────┐
│                   BACKTEST ARCHITECTURE                     │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────┐     ┌─────────────┐     ┌─────────────┐   │
│  │  Data Feed  │────►│   Engine    │────►│   Broker    │   │
│  │  (Historical)│     │  (Signals)  │     │  (Execution)│   │
│  └─────────────┘     └─────────────┘     └─────────────┘   │
│         │                   │                   │           │
│         │                   │                   │           │
│         ▼                   ▼                   ▼           │
│  ┌─────────────┐     ┌─────────────┐     ┌─────────────┐   │
│  │  Order Book │     │  Portfolio  │     │    Risk     │   │
│  │   Replay    │     │   Manager   │     │   Monitor   │   │
│  └─────────────┘     └─────────────┘     └─────────────┘   │
│                             │                               │
│                             ▼                               │
│                      ┌─────────────┐                       │
│                      │  Analytics  │                       │
│                      │   Engine    │                       │
│                      └─────────────┘                       │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 1.2 Time Conventions

**Data Timestamps:**
- All times in UTC
- Candle timestamps represent interval END
- Signals computed at interval close, executed at next interval open

**Lookahead Prevention:**

| Data Point | Available At | Used For Decision At |
|------------|--------------|---------------------|
| Close price $C_t$ | $t$ | $t+1$ |
| Funding rate $F_t$ | Settlement time | Next interval |
| Order book | Snapshot time | Same interval |
| Volume | Interval end | $t+1$ |

### 1.3 Fill Simulation

**Market Orders:**

$$P_{fill} = P_{mid} + \text{sign}(\text{order}) \cdot \left( \frac{S}{2} + \text{MI}(Q) \right)$$

**Limit Orders:**
- Fill probability based on historical fill rates
- Partial fills modeled for large orders
- Time-to-fill distribution from historical data

**Slippage Model:**

$$\text{Slippage} = \eta \cdot \sigma \cdot \sqrt{\frac{Q}{\text{ADV}}} + \frac{S}{2}$$

**Parameters Calibration:**
- $\eta$ calibrated to historical execution data
- Spread $S$ from tick data
- ADV from rolling 30-day average

---

## 2. Walk-Forward Validation

### 2.1 Rolling Window Protocol

**Expanding Window:**
- Training window: Starts at $t_0$, expands over time
- Minimum training period: 180 days
- Test period: 30 days
- Step: 30 days

**Fixed Window (Alternative):**
- Training window: Fixed 365 days
- Test period: 30 days
- Rolls forward by 30 days

**Diagram:**

```
Time ──────────────────────────────────────────────────────────►

     ├──── Train 1 ────┤ Test 1 │
     ├────── Train 2 ──────┤ Test 2 │
     ├──────── Train 3 ────────┤ Test 3 │
     ├────────── Train 4 ──────────┤ Test 4 │
                        ...
```

### 2.2 Parameter Fitting Protocol

**In-Sample (Training):**
- Estimate covariance matrix
- Calibrate signal IC weights
- Fit regime model (HMM)
- Tune transaction cost parameters

**Out-of-Sample (Test):**
- Apply frozen parameters
- No recalibration during test period
- Record all performance metrics

### 2.3 Cross-Validation Scheme

**Combinatorial Purged Cross-Validation (CPCV):**

1. Divide data into $k$ non-overlapping folds
2. For each combination of $(k-1)$ training folds:
   - Purge overlap period (embargo gap)
   - Train on combined folds
   - Test on remaining fold

**Embargo Gap:**

$$\text{Embargo} = \max(\text{signal\_lookback}, \text{holding\_period})$$

Typically 48 hours for intraday strategy.

**Number of Paths:**

$$\binom{k}{k-1} = k$$

For $k=12$ monthly folds → 12 test paths.

### 2.4 Purging and Embargo

**Purpose:** Prevent information leakage between train and test sets.

**Purging:**
- Remove observations from training set that could overlap with test set
- If signal at $t$ depends on data from $[t-L, t]$, purge training data in $[t_{test,start} - L, t_{test,end}]$

**Embargo:**
- Gap between end of training and start of test
- Minimum: 24 hours
- Recommended: 48 hours for intraday

---

## 3. Performance Metrics

### 3.1 Return Metrics

#### 3.1.1 Total Return

$$R_{total} = \frac{\text{NAV}_{end}}{\text{NAV}_{start}} - 1$$

#### 3.1.2 Annualized Return

$$R_{ann} = (1 + R_{total})^{365/T} - 1$$

Where $T$ is the number of days in the backtest period.

#### 3.1.3 CAGR (Compound Annual Growth Rate)

$$\text{CAGR} = \left( \frac{\text{NAV}_{end}}{\text{NAV}_{start}} \right)^{1/Y} - 1$$

Where $Y$ is the number of years.

### 3.2 Risk Metrics

#### 3.2.1 Volatility

**Annualized Volatility:**

$$\sigma_{ann} = \sigma_{daily} \cdot \sqrt{365}$$

Where:

$$\sigma_{daily} = \sqrt{\frac{1}{T-1} \sum_{t=1}^{T} (r_t - \bar{r})^2}$$

#### 3.2.2 Downside Volatility

$$\sigma_{down} = \sqrt{\frac{1}{T_{down}} \sum_{t: r_t < 0} r_t^2}$$

Where $T_{down}$ is the number of negative return periods.

#### 3.2.3 Maximum Drawdown

$$\text{MDD} = \max_{t \in [0,T]} \left( \frac{\max_{s \leq t} \text{NAV}_s - \text{NAV}_t}{\max_{s \leq t} \text{NAV}_s} \right)$$

#### 3.2.4 Drawdown Duration

$$\text{DD\_Duration} = \max \{ t_2 - t_1 : \text{NAV}_t < \text{NAV}_{t_1} \text{ for all } t \in (t_1, t_2) \}$$

Maximum time to recover from drawdown.

#### 3.2.5 Value at Risk (VaR)

**Historical VaR (95%):**

$$\text{VaR}_{95} = -\text{Percentile}_{5\%}(r_1, r_2, \ldots, r_T)$$

**Parametric VaR:**

$$\text{VaR}_{95} = -(\mu - 1.645 \cdot \sigma)$$

#### 3.2.6 Conditional VaR (CVaR)

$$\text{CVaR}_{95} = -\mathbb{E}[r | r < -\text{VaR}_{95}]$$

#### 3.2.7 Tail Loss

**Worst 5% of Days:**

$$\text{Tail\_Loss} = \text{Mean of worst 5% daily returns}$$

### 3.3 Risk-Adjusted Returns

#### 3.3.1 Sharpe Ratio

$$\text{Sharpe} = \frac{R_{ann} - R_f}{\sigma_{ann}}$$

Where $R_f$ is the risk-free rate (typically 0% or stablecoin yield).

**Benchmark Target:** Sharpe > 1.5

#### 3.3.2 Sortino Ratio

$$\text{Sortino} = \frac{R_{ann} - R_f}{\sigma_{down,ann}}$$

**Benchmark Target:** Sortino > 2.0

#### 3.3.3 Calmar Ratio

$$\text{Calmar} = \frac{R_{ann}}{\text{MDD}}$$

**Benchmark Target:** Calmar > 1.0

#### 3.3.4 Omega Ratio

$$\Omega(\theta) = \frac{\int_{\theta}^{\infty} (1 - F(r)) \, dr}{\int_{-\infty}^{\theta} F(r) \, dr}$$

Where $F$ is the CDF of returns and $\theta$ is the threshold (often 0).

$$\Omega(0) = \frac{\text{Mean of positive returns}}{\text{Mean of negative returns}} \cdot \frac{P(\text{positive})}{P(\text{negative})}$$

**Benchmark Target:** Omega(0) > 1.5

#### 3.3.5 Information Ratio

$$\text{IR} = \frac{R_p - R_b}{\sigma_{tracking}}$$

Where $R_b$ is benchmark return (e.g., BTC) and $\sigma_{tracking}$ is tracking error.

### 3.4 Trading Metrics

#### 3.4.1 Win Rate

$$\text{Win\_Rate} = \frac{\text{Number of winning trades}}{\text{Total trades}}$$

#### 3.4.2 Profit Factor

$$\text{PF} = \frac{\sum \text{Winning PnL}}{\sum |\text{Losing PnL}|}$$

**Benchmark Target:** PF > 1.5

#### 3.4.3 Average Win/Loss

$$\text{Avg\_Win} = \frac{\sum \text{Winning PnL}}{N_{win}}$$

$$\text{Avg\_Loss} = \frac{\sum |\text{Losing PnL}|}{N_{loss}}$$

$$\text{Win/Loss Ratio} = \frac{\text{Avg\_Win}}{\text{Avg\_Loss}}$$

#### 3.4.4 Expectancy

$$\text{Expectancy} = (\text{Win\_Rate} \times \text{Avg\_Win}) - ((1 - \text{Win\_Rate}) \times \text{Avg\_Loss})$$

#### 3.4.5 Turnover

**Daily Turnover:**

$$\tau_t = \frac{1}{2} \sum_{i=1}^{N} |w_{i,t} - w_{i,t-1}|$$

**Average Turnover:**

$$\bar{\tau} = \frac{1}{T} \sum_{t=1}^{T} \tau_t$$

#### 3.4.6 Break-Even Cost

$$\text{BE\_Cost} = \frac{R_{ann}}{\bar{\tau} \cdot 365}$$

Maximum one-way transaction cost where strategy breaks even.

### 3.5 Signal Quality Metrics

#### 3.5.1 Information Coefficient (IC)

$$\text{IC}_t = \text{corr}(\alpha_{t-1}, r_t)$$

**Rolling IC:**

$$\bar{\text{IC}}_{rolling} = \text{Mean}(\text{IC}_{t-60:t})$$

**IC t-statistic:**

$$t_{IC} = \frac{\bar{\text{IC}}}{\text{std}(\text{IC})} \cdot \sqrt{T}$$

**Target:** $t_{IC} > 2.0$ (statistically significant)

#### 3.5.2 IC Information Ratio

$$\text{ICIR} = \frac{\bar{\text{IC}}}{\text{std}(\text{IC})}$$

**Target:** ICIR > 0.5

#### 3.5.3 Hit Rate by Decile

For top/bottom decile of alpha scores:

$$\text{Hit}_{top} = P(r_i > 0 | \alpha_i \in \text{top 10%})$$

$$\text{Hit}_{bottom} = P(r_i < 0 | \alpha_i \in \text{bottom 10%})$$

#### 3.5.4 Spread Return

$$\text{Spread}_t = \bar{r}_{top,t} - \bar{r}_{bottom,t}$$

Average return of top decile minus bottom decile.

**Target:** Positive spread > 0.5% per rebalance period

### 3.6 Stability Metrics

#### 3.6.1 Return Consistency

**Monthly Hit Rate:**

$$\text{Monthly\_Hit} = \frac{\text{Positive months}}{\text{Total months}}$$

**Target:** > 60%

#### 3.6.2 Rolling Sharpe Stability

$$\text{Sharpe\_Stability} = \frac{\text{Mean}(\text{Sharpe}_{rolling,60d})}{\text{Std}(\text{Sharpe}_{rolling,60d})}$$

#### 3.6.3 Regime Performance

Sharpe ratio by market regime:

| Regime | Sharpe Target |
|--------|---------------|
| Trending | > 2.0 |
| Mean-Reverting | > 1.5 |
| High Volatility | > 0.5 |
| Low Volatility | > 1.0 |

---

## 4. Statistical Validation

### 4.1 Significance Testing

#### 4.1.1 T-Test for Returns

**Null Hypothesis:** Mean return = 0

$$t = \frac{\bar{r}}{\sigma_r / \sqrt{T}}$$

**Significance Level:** $\alpha = 0.05$

**Degrees of Freedom:** $T - 1$

#### 4.1.2 Sharpe Ratio Significance

**Standard Error of Sharpe:**

$$\text{SE}_{Sharpe} \approx \sqrt{\frac{1 + 0.5 \cdot \text{Sharpe}^2}{T}}$$

**Confidence Interval:**

$$\text{Sharpe} \pm z_{0.975} \cdot \text{SE}_{Sharpe}$$

#### 4.1.3 Bootstrap Confidence Intervals

**Procedure:**
1. Resample returns with replacement (1000+ iterations)
2. Compute metric for each resample
3. Report 2.5th and 97.5th percentiles

**Block Bootstrap (preferred):**
- Block size: 20 days (preserve autocorrelation)
- Circular blocks to avoid end effects

### 4.2 Multiple Testing Correction

**Bonferroni Correction:**

$$\alpha_{adjusted} = \frac{\alpha}{N_{tests}}$$

For $N_{tests} = 20$ metrics, $\alpha_{adjusted} = 0.0025$.

**Holm-Bonferroni (less conservative):**
- Order p-values: $p_1 \leq p_2 \leq \ldots \leq p_N$
- Reject $H_i$ if $p_i < \frac{\alpha}{N - i + 1}$

**False Discovery Rate (FDR):**

$$\text{Reject } H_i \text{ if } p_i \leq \frac{i \cdot \alpha}{N}$$

### 4.3 Overfitting Detection

#### 4.3.1 Deflated Sharpe Ratio

Adjusts Sharpe for multiple strategy trials:

$$\text{DSR} = \text{Sharpe}_{obs} - \sqrt{2} \cdot \text{erf}^{-1}\left(1 - \frac{1}{N_{trials}}\right) \cdot \text{SE}_{Sharpe}$$

**Rule:** DSR > 0 indicates likely true positive.

#### 4.3.2 Probability of Backtest Overfitting (PBO)

**Combinatorial Symmetric Cross-Validation:**

1. Generate all training/test splits
2. For each split, select best in-sample strategy
3. Count splits where best IS strategy underperforms OOS

$$\text{PBO} = \frac{\text{Count}(\text{OOS\_rank} > \text{median})}{\text{Total splits}}$$

**Target:** PBO < 0.5

#### 4.3.3 In-Sample vs Out-of-Sample Ratio

$$\text{IS/OOS} = \frac{\text{Sharpe}_{IS}}{\text{Sharpe}_{OOS}}$$

**Target:** IS/OOS < 1.5 (minimal degradation)

### 4.4 Regime Robustness

**Performance by Period:**

| Period Type | Min Sharpe | Max Drawdown |
|-------------|------------|--------------|
| Bull market | 1.5 | 10% |
| Bear market | 0.5 | 20% |
| Sideways | 1.0 | 15% |
| High volatility | 0.3 | 25% |

**Stress Period Analysis:**
- May 2021 crash (-50% BTC)
- Nov 2022 FTX collapse
- March 2023 banking crisis

---

## 5. Stress Testing

### 5.1 Historical Stress Scenarios

**Replay Specific Events:**

| Event | Dates | BTC Move | Expected Portfolio |
|-------|-------|----------|-------------------|
| COVID Crash | Mar 2020 | -50% in 2 days | DD < 25% |
| May 2021 Crash | May 2021 | -35% in 1 week | DD < 20% |
| Luna Collapse | May 2022 | -30% in 3 days | DD < 15% |
| FTX Collapse | Nov 2022 | -25% in 1 week | DD < 15% |

### 5.2 Synthetic Stress Scenarios

**Monte Carlo Stress:**
1. Simulate correlated returns with extreme parameters
2. Correlation: $\rho = 0.9$ (crisis correlation)
3. Volatility: $3 \times$ historical
4. Mean: $-2\sigma$ per day

**Scenario Generation:**

$$r_t^{stress} = \mu_{stress} + L \cdot \epsilon_t$$

Where:
- $\mu_{stress} = -0.05$ (5% daily loss)
- $L$ = Cholesky decomposition of stress covariance
- $\epsilon_t \sim N(0, I)$

### 5.3 Sensitivity Analysis

**Parameter Sensitivity:**

| Parameter | Range | Metric to Track |
|-----------|-------|-----------------|
| Lookback windows | ±50% | Sharpe, Turnover |
| Risk aversion $\gamma$ | [1, 10] | Sharpe, Volatility |
| Transaction cost | 0-50 bps | Net return |
| Leverage cap | [1x, 5x] | Return, Max DD |

**Correlation Sensitivity:**

$$\text{Test: } \rho_{ij}^{stress} = 0.5 + 0.5 \cdot \rho_{ij}^{historical}$$

Push all correlations toward 1.

### 5.4 Liquidity Stress

**Scenario:**
- Spread: $5 \times$ normal
- Depth: $0.2 \times$ normal
- Market impact: $3 \times$ normal

**Test:**
- Can strategy exit 50% of positions in 1 hour?
- What is PnL impact of emergency liquidation?

---

## 6. Reporting Framework

### 6.1 Performance Dashboard

**Daily Report:**
- PnL (gross, net)
- Sharpe (rolling 30d, 90d)
- Current positions and exposures
- Risk metrics (VaR, margin usage)

**Weekly Report:**
- Performance attribution by signal
- Regime analysis
- Turnover and cost analysis
- Top/bottom contributors

**Monthly Report:**
- Full metrics table
- Comparison to benchmark
- Strategy review and adjustments
- Forward-looking risk assessment

### 6.2 Metrics Summary Table

| Metric | Target | Warning | Critical |
|--------|--------|---------|----------|
| Sharpe (annualized) | > 2.0 | < 1.5 | < 1.0 |
| Sortino | > 2.5 | < 2.0 | < 1.5 |
| Max Drawdown | < 15% | > 20% | > 25% |
| Daily VaR (95%) | < 3% | > 4% | > 5% |
| Win Rate | > 52% | < 50% | < 48% |
| Profit Factor | > 1.5 | < 1.3 | < 1.1 |
| IC (average) | > 0.03 | < 0.02 | < 0.01 |
| Monthly Hit Rate | > 65% | < 55% | < 50% |
| Turnover (daily) | < 100% | > 150% | > 200% |
| Break-even cost | > 20 bps | < 15 bps | < 10 bps |

### 6.3 Attribution Analysis

**Signal Attribution:**

$$\text{Contrib}_c = \sum_{t} \sum_{i} w_{i,t}^{(c)} \cdot r_{i,t+1}$$

Where $w_{i,t}^{(c)}$ is the weight attributed to signal category $c$.

**Risk Attribution:**

$$\text{Risk\_Contrib}_i = w_i \cdot (\boldsymbol{\Sigma} \mathbf{w})_i / \sigma_p$$

### 6.4 Visual Reports

**Essential Charts:**

1. **Equity Curve** with drawdown overlay
2. **Rolling Sharpe** (30d, 90d windows)
3. **Return Distribution** histogram
4. **Monthly Returns** heatmap
5. **Sector Exposure** over time
6. **IC Time Series** by signal category
7. **Correlation Matrix** evolution
8. **Turnover** time series

---

## 7. Continuous Monitoring

### 7.1 Live vs. Backtest Comparison

**Tracking Metrics:**

$$\text{Slippage\_Diff} = \text{Actual\_Slippage} - \text{Model\_Slippage}$$

$$\text{Fill\_Rate} = \frac{\text{Filled\_Volume}}{\text{Intended\_Volume}}$$

$$\text{Timing\_Diff} = \text{Actual\_Entry} - \text{Signal\_Time}$$

**Alert Thresholds:**
- Slippage > 2x model: Investigate
- Fill rate < 90%: Review liquidity assumptions
- Timing diff > 30s: Check latency

### 7.2 Model Decay Detection

**Rolling IC Degradation:**

$$\Delta IC = \text{IC}_{recent,30d} - \text{IC}_{historical,180d}$$

**Alert:** If $\Delta IC < -0.02$, trigger review.

**Sharpe Decay:**

$$\text{If Sharpe}_{60d} < 0.5 \times \text{Sharpe}_{historical}$, pause strategy.$$

### 7.3 Regime Shift Detection

**Monitor:**
- Correlation regime (sudden increase)
- Volatility regime (persistent elevation)
- Market structure (spread widening, depth collapse)

**CUSUM Test for Mean Shift:**

$$S_t = \max(0, S_{t-1} + r_t - \mu - k)$$

Alert when $S_t > h$ (threshold).

---

## 8. Validation Checklist

### 8.1 Pre-Launch Checklist

- [ ] Walk-forward Sharpe > 1.5 across all test periods
- [ ] Maximum drawdown < 20% in all test periods
- [ ] PBO < 0.5 (no overfitting)
- [ ] DSR > 0 (deflated Sharpe positive)
- [ ] Stress test passes (historical scenarios)
- [ ] Slippage model validated against tick data
- [ ] Funding cost model validated
- [ ] Risk limits properly implemented
- [ ] Emergency procedures tested
- [ ] Paper trading for minimum 30 days

### 8.2 Ongoing Validation

- [ ] Weekly: Compare live vs backtest metrics
- [ ] Monthly: Full performance attribution
- [ ] Quarterly: Re-estimate parameters, check for decay
- [ ] Annually: Complete strategy review and recalibration

---

## 9. Summary: Validation Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                  VALIDATION PIPELINE                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌───────────────────────────────────────────────────────────┐ │
│  │                  STAGE 1: DEVELOPMENT                     │ │
│  │  • Initial backtest on in-sample data                     │ │
│  │  • Parameter tuning and signal selection                  │ │
│  │  • Basic metrics validation                               │ │
│  └───────────────────────────────────────────────────────────┘ │
│                            │                                    │
│                            ▼                                    │
│  ┌───────────────────────────────────────────────────────────┐ │
│  │                  STAGE 2: WALK-FORWARD                    │ │
│  │  • Rolling window validation                              │ │
│  │  • Out-of-sample performance                              │ │
│  │  • Regime-specific analysis                               │ │
│  └───────────────────────────────────────────────────────────┘ │
│                            │                                    │
│                            ▼                                    │
│  ┌───────────────────────────────────────────────────────────┐ │
│  │                  STAGE 3: ROBUSTNESS                      │ │
│  │  • PBO and DSR calculation                                │ │
│  │  • Bootstrap confidence intervals                         │ │
│  │  • Sensitivity analysis                                   │ │
│  └───────────────────────────────────────────────────────────┘ │
│                            │                                    │
│                            ▼                                    │
│  ┌───────────────────────────────────────────────────────────┐ │
│  │                  STAGE 4: STRESS TESTING                  │ │
│  │  • Historical scenario replay                             │ │
│  │  • Synthetic stress scenarios                             │ │
│  │  • Liquidity stress test                                  │ │
│  └───────────────────────────────────────────────────────────┘ │
│                            │                                    │
│                            ▼                                    │
│  ┌───────────────────────────────────────────────────────────┐ │
│  │                  STAGE 5: PAPER TRADING                   │ │
│  │  • Live data, simulated execution                         │ │
│  │  • Minimum 30 days                                        │ │
│  │  • Compare to backtest expectations                       │ │
│  └───────────────────────────────────────────────────────────┘ │
│                            │                                    │
│                            ▼                                    │
│  ┌───────────────────────────────────────────────────────────┐ │
│  │                  STAGE 6: LIVE DEPLOYMENT                 │ │
│  │  • Gradual capital allocation (25% → 100%)                │ │
│  │  • Continuous monitoring                                  │ │
│  │  • Regular revalidation                                   │ │
│  └───────────────────────────────────────────────────────────┘ │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```
