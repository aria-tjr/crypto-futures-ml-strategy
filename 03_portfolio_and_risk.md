# Portfolio Construction & Risk Management

## 1. Portfolio Optimization Framework

### 1.1 Objective Function

The portfolio optimizer maximizes **risk-adjusted expected return** subject to constraints.

**Primary Objective (Mean-Variance with Costs):**

$$\max_{\mathbf{w}} \quad \mu_p(\mathbf{w}) - \frac{\gamma}{2} \sigma_p^2(\mathbf{w}) - \text{TC}(\mathbf{w}, \mathbf{w}_{t-1}) - \text{FC}(\mathbf{w})$$

Where:
- $\mathbf{w} = [w_1, \ldots, w_N]^\top$ is the vector of portfolio weights
- $\mu_p(\mathbf{w}) = \mathbf{w}^\top \boldsymbol{\alpha}$ is expected portfolio return
- $\sigma_p^2(\mathbf{w}) = \mathbf{w}^\top \boldsymbol{\Sigma} \mathbf{w}$ is portfolio variance
- $\gamma$ is risk aversion parameter
- $\text{TC}$ is transaction cost penalty
- $\text{FC}$ is funding cost penalty

### 1.2 Expected Return Model

**Alpha-Based Expected Return:**

$$\mu_i = \kappa \cdot \alpha_i^{final} \cdot \sigma_i$$

Where:
- $\alpha_i^{final}$ is the normalized alpha score from signal aggregation
- $\sigma_i$ is the asset's volatility
- $\kappa$ is a scaling factor calibrated to historical IC

**Calibration:**

$$\kappa = \text{IC}_{historical} \cdot \sqrt{252 \cdot \text{rebal\_per\_day}}$$

### 1.3 Covariance Matrix Estimation

**Shrinkage Estimator (Ledoit-Wolf):**

$$\boldsymbol{\Sigma}^{shrunk} = \delta \cdot \boldsymbol{F} + (1-\delta) \cdot \boldsymbol{S}$$

Where:
- $\boldsymbol{S}$ is the sample covariance matrix
- $\boldsymbol{F}$ is the structured target (single-factor model)
- $\delta$ is the optimal shrinkage intensity

**Single-Factor Target:**

$$\boldsymbol{F} = \boldsymbol{\beta} \boldsymbol{\beta}^\top \sigma_m^2 + \text{diag}(\boldsymbol{\sigma}_\epsilon^2)$$

Where $\boldsymbol{\beta}$ are betas to BTC (market proxy).

**Exponential Weighting:**

$$\sigma_{ij,t} = \sum_{k=0}^{L-1} \lambda^k (r_{i,t-k} - \bar{r}_i)(r_{j,t-k} - \bar{r}_j) \bigg/ \sum_{k=0}^{L-1} \lambda^k$$

**Parameters:**
- Lookback $L = 60$ trading periods
- Decay $\lambda = 0.94$ (half-life ≈ 11 periods)

### 1.4 Transaction Cost Model

**Total Transaction Cost:**

$$\text{TC}(\mathbf{w}, \mathbf{w}_{t-1}) = \sum_{i=1}^{N} \text{TC}_i(|\Delta w_i|)$$

**Per-Asset Cost:**

$$\text{TC}_i(\Delta) = \left( \frac{S_i}{2} + \text{MI}_i(\Delta) + c_{fee} \right) \cdot |\Delta| \cdot \text{GMV}$$

Where:
- $S_i$ is the bid-ask spread (half-spread cost)
- $\text{MI}_i(\Delta)$ is market impact
- $c_{fee}$ is exchange fee (maker/taker)
- $\text{GMV}$ is gross market value

**Market Impact (Square-Root Model):**

$$\text{MI}_i(\Delta) = \eta_i \cdot \sigma_i \cdot \sqrt{\frac{|\Delta| \cdot \text{GMV}}{\text{ADV}_i}}$$

Where:
- $\eta_i$ is the impact coefficient (≈ 0.1 for liquid crypto)
- $\text{ADV}_i$ is average daily volume

### 1.5 Funding Cost Model

**Expected Funding Cost:**

$$\text{FC}(\mathbf{w}) = \sum_{i=1}^{N} w_i \cdot F_i^{expected} \cdot \tau_{hold}$$

Where:
- $F_i^{expected}$ is expected funding rate (EMA of recent rates)
- $\tau_{hold}$ is expected holding period

**Funding Cost Penalty in Optimizer:**

$$\text{FC}(\mathbf{w}) = \lambda_{FC} \sum_{i=1}^{N} |w_i| \cdot |F_i^{expected}|$$

Where $\lambda_{FC}$ is the funding penalty coefficient.

---

## 2. Optimization Constraints

### 2.1 Position Limits

**Individual Asset Limits:**

$$-w_{max} \leq w_i \leq w_{max}, \quad \forall i$$

**Default:** $w_{max} = 0.10$ (10% of portfolio per asset)

**BTC/ETH Exception:**

$$-w_{max}^{major} \leq w_i \leq w_{max}^{major}, \quad i \in \{BTC, ETH\}$$

**Default:** $w_{max}^{major} = 0.20$

### 2.2 Gross and Net Exposure

**Gross Exposure (Leverage):**

$$\sum_{i=1}^{N} |w_i| \leq L_{max}$$

**Default:** $L_{max} = 3.0$ (3x leverage)

**Net Exposure:**

$$-\beta_{net}^{max} \leq \sum_{i=1}^{N} w_i \leq \beta_{net}^{max}$$

**Default:** $\beta_{net}^{max} = 1.0$ (allows net long or short up to 100%)

**Soft Constraint (Penalty):**

$$\text{Penalty}_{net} = \lambda_{net} \cdot \max\left(0, \left|\sum_i w_i\right| - \beta_{soft}\right)^2$$

### 2.3 Sector/Chain Exposure

**Sector Classification:**
- Layer 1 (BTC, ETH, SOL, AVAX, ...)
- Layer 2 / Scaling (MATIC, ARB, OP, ...)
- DeFi (UNI, AAVE, CRV, ...)
- Meme/Speculative (DOGE, SHIB, PEPE, ...)
- Infrastructure (LINK, GRT, FIL, ...)

**Sector Constraint:**

$$\sum_{i \in \text{sector}_s} |w_i| \leq w_{sector}^{max}, \quad \forall s$$

**Default:** $w_{sector}^{max} = 0.40$

**Meme/Speculative Cap:**

$$\sum_{i \in \text{Meme}} |w_i| \leq 0.15$$

### 2.4 Concentration Limits

**Top-N Concentration:**

$$\sum_{j=1}^{k} |w_{(j)}| \leq c_k, \quad k \in \{3, 5, 10\}$$

Where $|w_{(j)}|$ is the $j$-th largest absolute weight.

**Defaults:**
- Top 3: $c_3 = 0.50$
- Top 5: $c_5 = 0.65$
- Top 10: $c_{10} = 0.85$

### 2.5 Turnover Constraint

**Daily Turnover Limit:**

$$\sum_{i=1}^{N} |w_i - w_{i,t-1}| \leq \tau_{max}$$

**Default:** $\tau_{max} = 2.0$ (200% daily turnover)

**Soft Penalty Alternative:**

$$\text{Penalty}_{TO} = \lambda_{TO} \cdot \left(\sum_i |w_i - w_{i,t-1}|\right)^2$$

### 2.6 Liquidity Constraint

**Position Size vs. ADV:**

$$|w_i| \cdot \text{GMV} \leq \phi \cdot \text{ADV}_i, \quad \forall i$$

**Default:** $\phi = 0.05$ (position ≤ 5% of daily volume)

**Participation Rate Constraint:**

$$\frac{|w_i - w_{i,t-1}| \cdot \text{GMV}}{\text{VWAP\_window\_vol}_i} \leq \psi$$

**Default:** $\psi = 0.10$ (trade ≤ 10% of expected volume in rebalance window)

---

## 3. Risk Management Rules

### 3.1 Portfolio-Level Risk Controls

#### 3.1.1 Value at Risk (VaR) Limit

**Daily VaR (95%):**

$$\text{VaR}_{95} = -\mu_p + z_{0.95} \cdot \sigma_p$$

Where $z_{0.95} = 1.645$.

**Constraint:**

$$\text{VaR}_{95} \leq \text{VaR}_{limit}$$

**Default:** $\text{VaR}_{limit} = 0.05$ (5% daily VaR)

#### 3.1.2 Conditional VaR (CVaR / Expected Shortfall)

**CVaR (95%):**

$$\text{CVaR}_{95} = \mathbb{E}[L | L > \text{VaR}_{95}]$$

Estimated via historical simulation or parametric:

$$\text{CVaR}_{95} \approx \mu_p + \sigma_p \cdot \frac{\phi(z_{0.95})}{0.05}$$

**Constraint:**

$$\text{CVaR}_{95} \leq 1.5 \cdot \text{VaR}_{limit}$$

#### 3.1.3 Maximum Drawdown Control

**Trailing Maximum:**

$$\text{MaxNAV}_t = \max_{s \leq t} \text{NAV}_s$$

**Drawdown:**

$$\text{DD}_t = \frac{\text{MaxNAV}_t - \text{NAV}_t}{\text{MaxNAV}_t}$$

**Action Thresholds:**

| Drawdown Level | Action |
|----------------|--------|
| DD > 5% | Reduce leverage by 25% |
| DD > 10% | Reduce leverage by 50% |
| DD > 15% | Reduce to 50% position sizing |
| DD > 20% | Halt new positions, wind down |

### 3.2 Position-Level Risk Controls

#### 3.2.1 Stop-Loss Rules

**Individual Position Stop:**

$$\text{If } \frac{P_{i,t} - P_{i,entry}}{P_{i,entry}} \cdot \text{sign}(w_i) < -\text{SL}_i \text{, exit position}$$

**Adaptive Stop-Loss:**

$$\text{SL}_i = \min\left( \max(\text{ATR}_i \cdot k_{ATR}, \text{SL}_{min}), \text{SL}_{max} \right)$$

**Defaults:**
- $k_{ATR} = 2.0$
- $\text{SL}_{min} = 0.02$ (2%)
- $\text{SL}_{max} = 0.10$ (10%)

#### 3.2.2 Take-Profit Rules

**Trailing Take-Profit:**

$$\text{Trail}_i = \max_{s \geq t_{entry}} P_{i,s} \cdot (1 - \delta_{trail})$$

Exit if $P_{i,t} < \text{Trail}_i$ (for longs).

**Default:** $\delta_{trail} = 0.03$ (3% trailing stop)

#### 3.2.3 Time-Based Exit

**Maximum Holding Period:**

$$\text{If } t - t_{entry} > T_{max} \text{, reduce position by 50%}$$

**Default:** $T_{max} = 48$ hours

### 3.3 Leverage & Margin Management

#### 3.3.1 Leverage Limits by Regime

| Regime | Max Gross Leverage | Maintenance Buffer |
|--------|-------------------|-------------------|
| Trending | 3.0x | 25% above maint. |
| Mean-Reverting | 2.5x | 30% above maint. |
| High Volatility | 1.5x | 50% above maint. |
| Low Volatility | 2.0x | 35% above maint. |

#### 3.3.2 Liquidation Buffer

**Maintenance Margin:**

$$\text{MM}_i = \frac{1}{2 \cdot L_i^{max}}$$

Where $L_i^{max}$ is the maximum leverage for asset $i$.

**Safety Buffer:**

$$\text{Buffer} = \text{Equity} - \text{MM}_{total} \cdot (1 + \text{buffer\_pct})$$

**Constraint:**

$$\text{Buffer} \geq 0.25 \cdot \text{Equity}$$

#### 3.3.3 Dynamic Leverage Adjustment

**Volatility-Scaled Leverage:**

$$L_{adj} = L_{base} \cdot \min\left(1, \frac{\bar{\sigma}_{long}}{\sigma_{current}}\right)$$

Where:
- $\bar{\sigma}_{long}$ is long-term average volatility
- $\sigma_{current}$ is current realized volatility

### 3.4 Correlation Risk

#### 3.4.1 Correlation Regime Detection

**Average Pairwise Correlation:**

$$\bar{\rho}_t = \frac{2}{N(N-1)} \sum_{i<j} \rho_{ij,t}$$

**High Correlation Alert:**

$$\text{If } \bar{\rho}_t > 0.7 \text{, reduce gross exposure by } (\bar{\rho}_t - 0.5) \times 50\%$$

#### 3.4.2 Principal Component Risk

**Factor Exposure:**

$$\text{PC1\_exposure} = |\mathbf{w}^\top \mathbf{v}_1|$$

Where $\mathbf{v}_1$ is the first principal component.

**Constraint:**

$$\text{PC1\_exposure} \leq 0.60$$

### 3.5 Tail Risk Controls

#### 3.5.1 Extreme Move Detection

**Flash Crash Detection:**

$$\text{If } |r_{i,t}^{1min}| > 5 \cdot \sigma_{i}^{1min} \text{, pause trading for asset}$$

**Action:** Pause for 15 minutes, reassess.

#### 3.5.2 Correlation Spike Response

**If correlation spikes during drawdown:**

$$\text{If } \bar{\rho}_t > 0.8 \text{ AND } \text{DD}_t > 5\% \text{, immediate 50% position reduction}$$

#### 3.5.3 Stress Scenarios

**Pre-defined Stress Tests:**

| Scenario | BTC Move | Alt Move | Correlation | Action |
|----------|----------|----------|-------------|--------|
| Flash Crash | -15% | -25% | 0.95 | Halt, hedge |
| Altcoin Collapse | -5% | -30% | 0.80 | Reduce alts |
| Funding Spike | 0% | 0% | 0.50 | Close carry |
| Exchange Outage | N/A | N/A | N/A | Emergency exit |

---

## 4. Execution Framework

### 4.1 Rebalancing Schedule

**Intraday Rebalancing:**
- Primary: Every 15 minutes
- Threshold-triggered: When alpha signal changes > 1 std dev

**Scheduled Times (UTC):**
- 00:00, 04:00, 08:00, 12:00, 16:00, 20:00 (major rebalances)
- 15-minute intervals (minor adjustments)

### 4.2 Order Execution

#### 4.2.1 Order Types

| Trade Size | Order Type | Time Horizon |
|------------|------------|--------------|
| < 0.5% ADV | Market | Immediate |
| 0.5-2% ADV | Limit (passive) | 1-5 min |
| 2-5% ADV | TWAP | 5-15 min |
| > 5% ADV | VWAP | 15-60 min |

#### 4.2.2 Slippage Budget

**Expected Slippage:**

$$\text{Slip}_i = \frac{S_i}{2} + \eta_i \cdot \sigma_i \cdot \sqrt{\frac{Q}{\text{ADV}_i}}$$

**Slippage Limit:**

$$\text{Slip}_i \leq 0.20\%$$

If expected slippage exceeds limit, extend execution window.

#### 4.2.3 Execution Timing

**Avoid:**
- 5 minutes before/after funding settlement
- Low liquidity hours (02:00-06:00 UTC weekdays)
- Major economic announcements

**Prefer:**
- High volume periods (US/EU overlap: 13:00-17:00 UTC)
- Post-funding period (+15 min)

### 4.3 Emergency Procedures

#### 4.3.1 Circuit Breakers

| Trigger | Action |
|---------|--------|
| Portfolio down > 3% in 15 min | Halt new entries |
| Single position down > 5% in 5 min | Close position |
| Exchange API errors > 3 in 1 min | Switch to backup |
| Funding rate > 1% (8hr) | Close affected positions |

#### 4.3.2 Failsafe Positions

**Hedge Positions:**
- Maintain ability to quickly enter BTC short as portfolio hedge
- Keep 20% of margin available for emergency hedging

---

## 5. Capital Allocation

### 5.1 Risk Budgeting

**Risk Parity Allocation:**

$$w_i^{RP} = \frac{1/\sigma_i}{\sum_j 1/\sigma_j}$$

**Alpha-Tilted Risk Parity:**

$$w_i = w_i^{RP} \cdot (1 + \kappa \cdot \tilde{\alpha}_i)$$

Then normalize: $w_i \leftarrow w_i / \sum_j |w_j|$

### 5.2 Kelly Criterion Scaling

**Full Kelly:**

$$f^* = \frac{\mu}{\sigma^2}$$

**Fractional Kelly (Conservative):**

$$f = 0.25 \cdot f^*$$

**Portfolio Kelly:**

$$w_i^{Kelly} = \frac{\mu_i}{\gamma \cdot \sigma_i^2}$$

### 5.3 Drawdown-Adjusted Sizing

**CPPI-Style Adjustment:**

$$m_t = \frac{\text{NAV}_t - \text{Floor}_t}{\text{NAV}_t}$$

Where $\text{Floor}_t = 0.80 \cdot \text{MaxNAV}_t$ (20% max drawdown floor).

**Adjusted Weights:**

$$w_i^{adj} = w_i \cdot m_t$$

---

## 6. Optimization Solver

### 6.1 Quadratic Programming Formulation

**Standard Form:**

$$\min_{\mathbf{w}} \quad \frac{1}{2} \mathbf{w}^\top \mathbf{Q} \mathbf{w} + \mathbf{c}^\top \mathbf{w}$$

Subject to:
$$\mathbf{A}_{eq} \mathbf{w} = \mathbf{b}_{eq}$$
$$\mathbf{A}_{ineq} \mathbf{w} \leq \mathbf{b}_{ineq}$$
$$\mathbf{lb} \leq \mathbf{w} \leq \mathbf{ub}$$

**Mapping:**
- $\mathbf{Q} = \gamma \boldsymbol{\Sigma}$
- $\mathbf{c} = -\boldsymbol{\alpha} + \lambda_{TC} \cdot |\mathbf{w}_{t-1}|$ (linearized TC)

### 6.2 Handling Non-Convex Constraints

**L1 Constraints (Gross Exposure):**

Introduce auxiliary variables $\mathbf{w}^+, \mathbf{w}^-$:

$$w_i = w_i^+ - w_i^-, \quad w_i^+, w_i^- \geq 0$$
$$\sum_i (w_i^+ + w_i^-) \leq L_{max}$$

**Turnover Linearization:**

$$\sum_i (d_i^+ + d_i^-) \leq \tau_{max}$$

Where $w_i - w_{i,t-1} = d_i^+ - d_i^-$.

### 6.3 Solver Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Solver | ECOS / OSQP | Fast QP solvers |
| Tolerance | 1e-6 | Convergence threshold |
| Max iterations | 1000 | Iteration limit |
| Warm start | Yes | Use previous solution |

---

## 7. Summary: Optimization Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                  PORTFOLIO OPTIMIZATION FLOW                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────┐     ┌─────────────┐     ┌─────────────┐       │
│  │   Alpha     │     │ Covariance  │     │    Cost     │       │
│  │   Scores    │     │   Matrix    │     │   Models    │       │
│  └──────┬──────┘     └──────┬──────┘     └──────┬──────┘       │
│         │                   │                   │               │
│         └─────────────┬─────┴─────────────────┬─┘               │
│                       │                       │                 │
│                       ▼                       ▼                 │
│              ┌─────────────────────────────────────┐            │
│              │        OBJECTIVE FUNCTION           │            │
│              │  max: α'w - γ/2 w'Σw - TC - FC      │            │
│              └─────────────────┬───────────────────┘            │
│                                │                                │
│                                ▼                                │
│              ┌─────────────────────────────────────┐            │
│              │          CONSTRAINTS                │            │
│              │  • Position limits                  │            │
│              │  • Leverage caps                    │            │
│              │  • Sector exposure                  │            │
│              │  • Turnover limits                  │            │
│              │  • Liquidity bounds                 │            │
│              │  • Risk limits (VaR, CVaR)          │            │
│              └─────────────────┬───────────────────┘            │
│                                │                                │
│                                ▼                                │
│              ┌─────────────────────────────────────┐            │
│              │          QP SOLVER                  │            │
│              │  (ECOS/OSQP with warm start)        │            │
│              └─────────────────┬───────────────────┘            │
│                                │                                │
│                                ▼                                │
│              ┌─────────────────────────────────────┐            │
│              │        OPTIMAL WEIGHTS              │            │
│              └─────────────────┬───────────────────┘            │
│                                │                                │
│                                ▼                                │
│              ┌─────────────────────────────────────┐            │
│              │       RISK MANAGEMENT               │            │
│              │  • Stop-loss check                  │            │
│              │  • Leverage adjustment              │            │
│              │  • Drawdown scaling                 │            │
│              └─────────────────┬───────────────────┘            │
│                                │                                │
│                                ▼                                │
│              ┌─────────────────────────────────────┐            │
│              │        EXECUTION ORDERS             │            │
│              └─────────────────────────────────────┘            │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```
