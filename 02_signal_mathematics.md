# Signal Mathematics & Regime Logic

## 1. Signal Architecture Overview

The strategy employs a **multi-factor alpha model** combining five signal categories:

1. **Momentum Signals** - Trend-following across timeframes
2. **Mean-Reversion Signals** - Short-term reversal patterns
3. **Funding Basis Signals** - Carry and basis arbitrage
4. **Volatility Signals** - Breakout and compression patterns
5. **Order Flow Signals** - Microstructure-based signals

Each signal is normalized, weighted, and aggregated into a composite alpha score per asset.

---

## 2. Momentum Signals

### 2.1 Time-Series Momentum (TSMOM)

**Definition:** Trend signal based on past returns over lookback $L$.

$$\text{TSMOM}_{i,t}^{(L)} = \frac{r_{i,t-L:t}}{\sigma_{i,t}^{(L)}}$$

Where:
- $r_{i,t-L:t} = \ln(C_{i,t} / C_{i,t-L})$ is the cumulative log return
- $\sigma_{i,t}^{(L)}$ is realized volatility over the lookback

**Lookbacks Used:** $L \in \{15\text{min}, 1\text{hr}, 4\text{hr}, 24\text{hr}\}$

**Signal Transformation:**

$$s_{\text{TSMOM},i,t} = \tanh\left( \frac{\text{TSMOM}_{i,t}^{(L)}}{2} \right)$$

### 2.2 Cross-Sectional Momentum (XSMOM)

**Definition:** Relative strength compared to universe peers.

$$\text{XSMOM}_{i,t}^{(L)} = \frac{r_{i,t-L:t} - \bar{r}_{t-L:t}}{\sigma_{XS,t}}$$

Where:
- $\bar{r}_{t-L:t} = \frac{1}{N} \sum_{j=1}^{N} r_{j,t-L:t}$ is the cross-sectional mean
- $\sigma_{XS,t}$ is the cross-sectional standard deviation of returns

**Lookbacks Used:** $L \in \{4\text{hr}, 24\text{hr}, 7\text{d}\}$

### 2.3 Dual Momentum Composite

**Definition:** Combines time-series and cross-sectional momentum.

$$\text{MOM}_{i,t} = w_{TS} \cdot s_{\text{TSMOM},i,t} + w_{XS} \cdot s_{\text{XSMOM},i,t}$$

**Default Weights:** $w_{TS} = 0.6$, $w_{XS} = 0.4$

### 2.4 Moving Average Crossover Signal

**Definition:** Normalized distance from moving average crossover.

$$\text{MAC}_{i,t}^{(f,s)} = \frac{\text{EMA}_{i,t}^{(f)} - \text{EMA}_{i,t}^{(s)}}{\text{ATR}_{i,t}^{(s)}}$$

Where:
- EMA$(f)$: Fast exponential moving average (e.g., 12 periods)
- EMA$(s)$: Slow exponential moving average (e.g., 26 periods)
- ATR$(s)$: Average True Range over slow period

**EMA Formula:**

$$\text{EMA}_{t}^{(k)} = \alpha \cdot C_t + (1-\alpha) \cdot \text{EMA}_{t-1}^{(k)}, \quad \alpha = \frac{2}{k+1}$$

---

## 3. Mean-Reversion Signals

### 3.1 RSI-Based Reversal

**Relative Strength Index:**

$$\text{RSI}_{i,t}^{(L)} = 100 - \frac{100}{1 + RS_{i,t}^{(L)}}$$

Where:

$$RS_{i,t}^{(L)} = \frac{\text{EMA}(U, L)}{\text{EMA}(D, L)}$$

- $U_t = \max(C_t - C_{t-1}, 0)$ (up moves)
- $D_t = \max(C_{t-1} - C_t, 0)$ (down moves)

**Reversal Signal:**

$$s_{\text{RSI},i,t} = -\frac{\text{RSI}_{i,t} - 50}{50}$$

Signal is positive when RSI < 50 (oversold → expect up), negative when RSI > 50.

### 3.2 Bollinger Band Deviation

**Bollinger Bands:**

$$\text{Upper}_t = \text{SMA}_t^{(L)} + k \cdot \sigma_t^{(L)}$$
$$\text{Lower}_t = \text{SMA}_t^{(L)} - k \cdot \sigma_t^{(L)}$$

**Normalized Position:**

$$\text{BB}_{i,t} = \frac{C_{i,t} - \text{SMA}_{i,t}^{(L)}}{k \cdot \sigma_{i,t}^{(L)}}$$

**Mean-Reversion Signal:**

$$s_{\text{BB},i,t} = -\tanh(\text{BB}_{i,t})$$

**Parameters:** $L = 20$, $k = 2$

### 3.3 Funding Rate Mean-Reversion

**Observation:** Extreme funding rates tend to revert.

$$\text{FR\_MR}_{i,t} = -\text{sign}(F_{i,t}) \cdot \min\left( \frac{|F_{i,t}|}{F_{thresh}}, 1 \right)$$

Where $F_{thresh} = 0.1\%$ (0.001) is the threshold for extreme funding.

**Interpretation:** 
- High positive funding → short signal (longs are crowded)
- High negative funding → long signal (shorts are crowded)

### 3.4 Overnight Gap Reversal

**Definition:** Exploits tendency of large gaps to partially reverse.

$$\text{Gap}_{i,t} = \frac{O_{i,t} - C_{i,t-1}}{C_{i,t-1}}$$

$$s_{\text{Gap},i,t} = -\text{sign}(\text{Gap}_{i,t}) \cdot \min\left( \frac{|\text{Gap}_{i,t}|}{\sigma_{i,t}^{(20)}}, 2 \right)$$

---

## 4. Funding Basis Signals

### 4.1 Funding Carry Signal

**Definition:** Capture funding payments by positioning opposite to the prevailing rate.

$$s_{\text{Carry},i,t} = -\text{sign}(F_{i,t}) \cdot \min\left( \frac{|F_{i,t}^{ann}|}{\sigma_{i,t}^{ann}}, 1 \right)$$

Where $\sigma_{i,t}^{ann}$ is annualized volatility.

**Risk-Adjusted Carry:**

$$\text{Carry\_RA}_{i,t} = \frac{-F_{i,t}^{ann}}{\sigma_{i,t}^{ann}}$$

### 4.2 Funding Momentum

**Definition:** Trend in funding rates indicates persistent sentiment.

$$\text{F\_Mom}_{i,t} = \frac{F_{i,t} - \text{EMA}(F, 7d)}{\text{std}(F, 7d)}$$

**Signal:** Positive funding momentum → short signal (crowding increasing)

$$s_{\text{FMom},i,t} = -\tanh(\text{F\_Mom}_{i,t})$$

### 4.3 Basis Spread

**Definition:** Difference between perpetual price and spot index.

$$\text{Basis}_{i,t} = \frac{P_{i,t}^{perp} - P_{i,t}^{spot}}{P_{i,t}^{spot}}$$

**Signal:** Large basis indicates potential reversion.

$$s_{\text{Basis},i,t} = -\frac{\text{Basis}_{i,t} - \mu_{Basis,i}^{(30d)}}{\sigma_{Basis,i}^{(30d)}}$$

---

## 5. Volatility Signals

### 5.1 Volatility Breakout

**Definition:** Price breaking out of low-volatility consolidation.

**Volatility Ratio:**

$$\text{VR}_{i,t} = \frac{\sigma_{i,t}^{(5)}}{\sigma_{i,t}^{(20)}}$$

**Breakout Detection:**

$$\text{Breakout}_{i,t} = \mathbb{1}\left[ \text{VR}_{i,t} > 1.5 \right] \cdot \text{sign}(r_{i,t}^{(5)})$$

**Signal Strength:**

$$s_{\text{VBreak},i,t} = \text{Breakout}_{i,t} \cdot \min(\text{VR}_{i,t} - 1, 1)$$

### 5.2 Volatility Compression

**Definition:** Identifies consolidation periods that often precede moves.

**Bollinger Band Width:**

$$\text{BBW}_{i,t} = \frac{\text{Upper}_t - \text{Lower}_t}{\text{SMA}_t}$$

**Compression Score:**

$$\text{Compress}_{i,t} = 1 - \frac{\text{BBW}_{i,t}}{\max(\text{BBW}_{i,t-100:t})}$$

**Signal:** No directional signal alone; used as a regime indicator (see Section 7).

### 5.3 ATR Trend

**Definition:** Rising ATR with price trend indicates strong momentum.

$$\text{ATR\_Trend}_{i,t} = \frac{\text{ATR}_{i,t} - \text{ATR}_{i,t-10}}{\text{ATR}_{i,t-10}}$$

$$s_{\text{ATR},i,t} = \text{sign}(r_{i,t}^{(10)}) \cdot \tanh(\text{ATR\_Trend}_{i,t})$$

---

## 6. Order Flow Signals

### 6.1 Volume-Weighted Order Imbalance

**Definition:** Cumulative volume imbalance predicts short-term direction.

$$\text{VOI}_{i,t} = \frac{\sum_{k=t-L}^{t} (V_k^{buy} - V_k^{sell})}{\sum_{k=t-L}^{t} V_k}$$

Where $V^{sell} = V - V^{buy}$ (taker sell volume).

**Signal:**

$$s_{\text{VOI},i,t} = \text{rank\_normalize}(\text{VOI}_{i,t})$$

**Lookbacks:** $L \in \{5\text{min}, 15\text{min}, 1\text{hr}\}$

### 6.2 Book Imbalance Pressure

**Definition:** Order book imbalance across multiple levels.

$$\text{BIP}_{i,t}^{(k)} = \frac{\sum_{j=1}^{k} w_j \cdot Q_j^{bid} - \sum_{j=1}^{k} w_j \cdot Q_j^{ask}}{\sum_{j=1}^{k} w_j \cdot (Q_j^{bid} + Q_j^{ask})}$$

Where $w_j = e^{-\lambda j}$ (exponential decay, $\lambda = 0.3$).

**Signal:**

$$s_{\text{BIP},i,t} = \tanh(3 \cdot \text{BIP}_{i,t}^{(10)})$$

### 6.3 Trade Flow Toxicity (VPIN Adaptation)

**VPIN (Volume-synchronized Probability of Informed Trading):**

**Bucket Construction:**
- Divide trading into volume buckets of size $V_{bucket}$
- For each bucket $b$: classify trades as buy/sell

$$\text{VPIN}_t = \frac{1}{n} \sum_{b=t-n}^{t} \frac{|V_b^{buy} - V_b^{sell}|}{V_b}$$

**Signal:** High VPIN indicates informed trading; use as confidence scaler.

$$\text{Toxicity}_{i,t} = 1 - \text{VPIN}_{i,t}$$

Used to scale down signals when toxicity is high (informed traders present).

### 6.4 Liquidation Cascade Signal

**Definition:** Large liquidations create temporary price dislocations.

$$\text{Liq\_Imb}_{i,t} = \frac{L_t^{long} - L_t^{short}}{L_t^{long} + L_t^{short} + \epsilon}$$

**Signal (Contrarian):**

$$s_{\text{Liq},i,t} = -\text{sign}(\text{Liq\_Imb}_{i,t}) \cdot \min\left( \frac{L_t^{total}}{\bar{L}^{30d}}, 2 \right)$$

**Rationale:** Extreme long liquidations → price oversold → long signal.

### 6.5 Open Interest Divergence

**Definition:** Price moving without OI confirmation suggests weak move.

$$\text{OI\_Div}_{i,t} = \text{sign}(r_{i,t}^{(L)}) \cdot \left( \frac{\Delta OI_{i,t}^{(L)}}{OI_{i,t-L}} \right)$$

**Signal:** Positive when price and OI move together (confirmation).

$$s_{\text{OI},i,t} = \tanh(\text{OI\_Div}_{i,t})$$

---

## 7. Regime Detection

### 7.1 Regime Classification

The market is classified into one of four regimes at any time:

| Regime | Characteristics | Signal Weights |
|--------|-----------------|----------------|
| **Trending** | High momentum, rising volatility | Favor momentum signals |
| **Mean-Reverting** | Low momentum, stable volatility | Favor MR signals |
| **High Volatility** | Elevated vol, erratic moves | Reduce all signals, widen stops |
| **Low Volatility** | Compressed vol, range-bound | Reduce size, await breakout |

### 7.2 Regime State Variables

**Momentum Strength:**

$$M_t = \frac{1}{N} \sum_{i=1}^{N} |\text{TSMOM}_{i,t}^{(24hr)}|$$

**Volatility Level:**

$$V_t = \frac{\sigma_t^{BTC}}{\bar{\sigma}_{90d}^{BTC}}$$

**Correlation Regime:**

$$\rho_t = \text{avg\_pairwise\_corr}(r_{i,t}^{(24hr)})$$

### 7.3 Regime Transition Model

**Hidden Markov Model (HMM) Specification:**

States: $S \in \{1: \text{Trending}, 2: \text{MeanRev}, 3: \text{HighVol}, 4: \text{LowVol}\}$

**Observation Vector:**

$$\mathbf{y}_t = [M_t, V_t, \rho_t, \text{BBW}_t^{BTC}]^\top$$

**Transition Matrix (estimated):**

$$A = \begin{pmatrix}
0.90 & 0.05 & 0.03 & 0.02 \\
0.05 & 0.88 & 0.04 & 0.03 \\
0.10 & 0.10 & 0.75 & 0.05 \\
0.05 & 0.10 & 0.05 & 0.80
\end{pmatrix}$$

**Regime Probability:**

$$P(S_t = s | \mathbf{y}_{1:t}) \propto P(\mathbf{y}_t | S_t = s) \sum_{s'} A_{s',s} \cdot P(S_{t-1} = s')$$

### 7.4 Regime-Adaptive Signal Weights

**Weight Matrix by Regime:**

| Signal Category | Trending | Mean-Rev | High-Vol | Low-Vol |
|-----------------|----------|----------|----------|---------|
| Momentum | 0.40 | 0.10 | 0.15 | 0.20 |
| Mean-Reversion | 0.10 | 0.40 | 0.20 | 0.25 |
| Funding/Basis | 0.20 | 0.25 | 0.15 | 0.30 |
| Volatility | 0.15 | 0.10 | 0.30 | 0.10 |
| Order Flow | 0.15 | 0.15 | 0.20 | 0.15 |

**Regime-Weighted Signal:**

$$s_{i,t}^{regime} = \sum_{c \in \text{categories}} w_c^{(R_t)} \cdot s_{c,i,t}$$

Where $R_t$ is the current regime.

---

## 8. Signal Aggregation

### 8.1 Within-Category Aggregation

**Weighted Average by Lookback:**

$$s_{c,i,t} = \sum_{L \in \mathcal{L}_c} w_L \cdot s_{c,i,t}^{(L)}$$

Weights $w_L$ are proportional to historical Information Coefficient (IC):

$$w_L \propto \text{IC}_L^{(60d)} = \text{corr}(s_{c,i,t-60:t}^{(L)}, r_{i,t-60+1:t+1})$$

### 8.2 Cross-Category Aggregation

**Final Alpha Score:**

$$\alpha_{i,t} = \sum_{c=1}^{5} w_c^{(R_t)} \cdot s_{c,i,t}$$

**Normalization:**

$$\tilde{\alpha}_{i,t} = \frac{\alpha_{i,t} - \mu_{\alpha,t}}{\sigma_{\alpha,t}}$$

Cross-sectionally standardized to have zero mean and unit variance.

### 8.3 Signal Decay

**Exponential Decay for Slow Signals:**

$$\alpha_{i,t}^{decayed} = \lambda \cdot \alpha_{i,t} + (1-\lambda) \cdot \alpha_{i,t-1}^{decayed}$$

**Decay Factor by Signal Type:**

| Signal Type | $\lambda$ | Effective Half-Life |
|-------------|-----------|---------------------|
| Order Flow | 0.9 | ~7 intervals |
| Momentum (short) | 0.7 | ~2 intervals |
| Momentum (long) | 0.5 | ~1 interval |
| Mean-Reversion | 0.8 | ~3 intervals |
| Funding/Basis | 0.3 | ~0.4 intervals |

### 8.4 Confidence Scaling

**Signal Confidence Multiplier:**

$$c_{i,t} = \min\left( \frac{V_{i,t}}{\bar{V}_{i}^{30d}}, 1 \right) \cdot \text{Toxicity}_{i,t} \cdot \text{Spread\_Quality}_{i,t}$$

**Spread Quality:**

$$\text{Spread\_Quality}_{i,t} = \max\left(0, 1 - \frac{S_{i,t} / \bar{S}_i^{30d} - 1}{2}\right)$$

**Confidence-Adjusted Alpha:**

$$\alpha_{i,t}^{final} = \tilde{\alpha}_{i,t} \cdot c_{i,t}$$

---

## 9. Signal Quality Metrics

### 9.1 Information Coefficient (IC)

$$\text{IC}_t = \text{corr}(\alpha_{i,t-1}, r_{i,t})$$

Rolling 60-day average: $\bar{\text{IC}}_{60d}$

**Target:** $\bar{\text{IC}} > 0.03$

### 9.2 Information Ratio (IR)

$$\text{IR} = \frac{\bar{\text{IC}}}{\text{std}(\text{IC})}$$

**Target:** $\text{IR} > 0.5$

### 9.3 Turnover-Adjusted IC

$$\text{IC}_{adj} = \text{IC} \times (1 - \text{daily\_turnover})$$

Accounts for transaction cost drag.

### 9.4 Signal Autocorrelation

$$\rho_{\alpha}(k) = \text{corr}(\alpha_{i,t}, \alpha_{i,t+k})$$

**Target:** $\rho_{\alpha}(1) > 0.7$ (stable signals, lower turnover)

---

## 10. Signal Implementation Summary

```
┌─────────────────────────────────────────────────────────────┐
│                    SIGNAL PIPELINE                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  RAW DATA                                                   │
│     │                                                       │
│     ▼                                                       │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐         │
│  │  Momentum   │  │ Mean-Rev    │  │  Funding    │         │
│  │  Signals    │  │  Signals    │  │  Signals    │         │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘         │
│         │                │                │                 │
│  ┌──────┴──────┐  ┌──────┴──────┐                          │
│  │ Volatility  │  │ Order Flow  │                          │
│  │  Signals    │  │  Signals    │                          │
│  └──────┬──────┘  └──────┬──────┘                          │
│         │                │                                  │
│         └───────┬────────┘                                  │
│                 │                                           │
│                 ▼                                           │
│         ┌───────────────┐                                   │
│         │ Regime Filter │◄──── Regime HMM                  │
│         └───────┬───────┘                                   │
│                 │                                           │
│                 ▼                                           │
│         ┌───────────────┐                                   │
│         │  Aggregation  │◄──── IC-Weighted                 │
│         └───────┬───────┘                                   │
│                 │                                           │
│                 ▼                                           │
│         ┌───────────────┐                                   │
│         │  Confidence   │◄──── Volume/Toxicity/Spread      │
│         │   Scaling     │                                   │
│         └───────┬───────┘                                   │
│                 │                                           │
│                 ▼                                           │
│         ┌───────────────┐                                   │
│         │  Final Alpha  │──────► Portfolio Optimizer        │
│         └───────────────┘                                   │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```
