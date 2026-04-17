"""Performance visualization and reporting."""

import os
from typing import Dict, List, Optional, Any
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from loguru import logger


class PerformanceVisualizer:
    """
    Generate comprehensive performance charts and reports.
    """
    
    def __init__(self, output_dir: str = "results"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8-darkgrid')
        plt.rcParams['figure.figsize'] = (14, 8)
        plt.rcParams['font.size'] = 10
    
    def plot_equity_curve(
        self,
        equity_df: pd.DataFrame,
        title: str = "Portfolio Equity Curve",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot equity curve with drawdown overlay."""
        fig, axes = plt.subplots(3, 1, figsize=(14, 12), height_ratios=[3, 1, 1])
        
        # Equity curve
        ax1 = axes[0]
        equity = equity_df['equity'] if 'equity' in equity_df.columns else equity_df.iloc[:, 0]
        ax1.plot(equity.index, equity.values, 'b-', linewidth=1.5, label='Portfolio Value')
        ax1.fill_between(equity.index, equity.values, alpha=0.3)
        ax1.set_ylabel('Equity ($)')
        ax1.set_title(title, fontsize=14, fontweight='bold')
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        # Format x-axis
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax1.xaxis.set_major_locator(mdates.AutoDateLocator())
        
        # Drawdown
        ax2 = axes[1]
        rolling_max = equity.expanding().max()
        drawdown = (equity - rolling_max) / rolling_max * 100
        ax2.fill_between(equity.index, drawdown.values, 0, 
                         color='red', alpha=0.5, label='Drawdown')
        ax2.set_ylabel('Drawdown (%)')
        ax2.set_ylim(drawdown.min() * 1.1, 0)
        ax2.legend(loc='lower left')
        ax2.grid(True, alpha=0.3)
        
        # Returns histogram
        ax3 = axes[2]
        returns = equity.pct_change().dropna() * 100
        ax3.hist(returns, bins=50, color='steelblue', alpha=0.7, edgecolor='white')
        ax3.axvline(returns.mean(), color='green', linestyle='--', 
                   label=f'Mean: {returns.mean():.2f}%')
        ax3.axvline(0, color='black', linestyle='-', alpha=0.5)
        ax3.set_xlabel('Return (%)')
        ax3.set_ylabel('Frequency')
        ax3.legend()
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved equity curve to {save_path}")
        
        return fig
    
    def plot_monthly_returns(
        self,
        equity_df: pd.DataFrame,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot monthly returns heatmap."""
        equity = equity_df['equity'] if 'equity' in equity_df.columns else equity_df.iloc[:, 0]
        
        # Calculate monthly returns
        monthly = equity.resample('ME').last().pct_change().dropna() * 100
        
        if len(monthly) < 2:
            logger.warning("Not enough data for monthly returns plot")
            return plt.figure()
        
        # Create pivot table
        monthly_df = pd.DataFrame({
            'Year': monthly.index.year,
            'Month': monthly.index.month,
            'Return': monthly.values
        })
        
        pivot = monthly_df.pivot(index='Year', columns='Month', values='Return')
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Color map
        cmap = plt.cm.RdYlGn
        im = ax.imshow(pivot.values, cmap=cmap, aspect='auto', 
                       vmin=-10, vmax=10)
        
        # Labels
        ax.set_xticks(range(12))
        ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                           'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        
        # Add text annotations
        for i in range(len(pivot.index)):
            for j in range(12):
                if j + 1 in pivot.columns:
                    val = pivot.iloc[i, pivot.columns.get_loc(j + 1)]
                    if not np.isnan(val):
                        text_color = 'white' if abs(val) > 5 else 'black'
                        ax.text(j, i, f'{val:.1f}%', ha='center', va='center',
                               color=text_color, fontsize=9)
        
        ax.set_title('Monthly Returns (%)', fontsize=14, fontweight='bold')
        plt.colorbar(im, ax=ax, label='Return (%)')
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved monthly returns to {save_path}")
        
        return fig
    
    def plot_trade_analysis(
        self,
        trades: List[Any],
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot trade analysis charts."""
        if not trades or len(trades) == 0:
            logger.warning("No trades to analyze")
            return plt.figure()
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Extract trade data
        pnls = [t.pnl for t in trades if hasattr(t, 'pnl')]
        symbols = [t.symbol for t in trades if hasattr(t, 'symbol')]
        sides = [t.side for t in trades if hasattr(t, 'side')]
        
        if not pnls:
            return fig
        
        # PnL distribution
        ax1 = axes[0, 0]
        colors = ['green' if p > 0 else 'red' for p in pnls]
        ax1.hist(pnls, bins=50, color='steelblue', alpha=0.7, edgecolor='white')
        ax1.axvline(np.mean(pnls), color='green', linestyle='--',
                   label=f'Mean: ${np.mean(pnls):.2f}')
        ax1.axvline(0, color='black', linestyle='-', linewidth=2)
        ax1.set_xlabel('PnL ($)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Trade PnL Distribution')
        ax1.legend()
        
        # Cumulative PnL
        ax2 = axes[0, 1]
        cumulative_pnl = np.cumsum(pnls)
        ax2.plot(range(len(cumulative_pnl)), cumulative_pnl, 'b-', linewidth=1.5)
        ax2.fill_between(range(len(cumulative_pnl)), cumulative_pnl, 0,
                        where=[p >= 0 for p in cumulative_pnl], color='green', alpha=0.3)
        ax2.fill_between(range(len(cumulative_pnl)), cumulative_pnl, 0,
                        where=[p < 0 for p in cumulative_pnl], color='red', alpha=0.3)
        ax2.axhline(0, color='black', linestyle='-', alpha=0.5)
        ax2.set_xlabel('Trade Number')
        ax2.set_ylabel('Cumulative PnL ($)')
        ax2.set_title('Cumulative Trade PnL')
        
        # PnL by symbol
        ax3 = axes[1, 0]
        symbol_pnl = {}
        for t in trades:
            if hasattr(t, 'symbol') and hasattr(t, 'pnl'):
                s = t.symbol.split('/')[0][:8]  # Truncate symbol name
                symbol_pnl[s] = symbol_pnl.get(s, 0) + t.pnl
        
        if symbol_pnl:
            symbols_sorted = sorted(symbol_pnl.keys(), key=lambda x: symbol_pnl[x])
            pnl_values = [symbol_pnl[s] for s in symbols_sorted]
            colors = ['green' if v > 0 else 'red' for v in pnl_values]
            ax3.barh(symbols_sorted, pnl_values, color=colors, alpha=0.7)
            ax3.axvline(0, color='black', linestyle='-')
            ax3.set_xlabel('Total PnL ($)')
            ax3.set_title('PnL by Symbol')
        
        # Win rate by side
        ax4 = axes[1, 1]
        long_wins = sum(1 for t in trades if hasattr(t, 'side') and t.side == 'long' and t.pnl > 0)
        long_total = sum(1 for t in trades if hasattr(t, 'side') and t.side == 'long')
        short_wins = sum(1 for t in trades if hasattr(t, 'side') and t.side == 'short' and t.pnl > 0)
        short_total = sum(1 for t in trades if hasattr(t, 'side') and t.side == 'short')
        
        categories = ['Long', 'Short']
        win_rates = [
            long_wins / long_total * 100 if long_total > 0 else 0,
            short_wins / short_total * 100 if short_total > 0 else 0
        ]
        totals = [long_total, short_total]
        
        x = np.arange(len(categories))
        width = 0.35
        ax4.bar(x, win_rates, width, label='Win Rate (%)', color='steelblue')
        ax4.set_xticks(x)
        ax4.set_xticklabels([f'{cat}\n(n={tot})' for cat, tot in zip(categories, totals)])
        ax4.set_ylabel('Win Rate (%)')
        ax4.set_ylim(0, 100)
        ax4.axhline(50, color='gray', linestyle='--', alpha=0.5)
        ax4.set_title('Win Rate by Side')
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved trade analysis to {save_path}")
        
        return fig
    
    def plot_rolling_metrics(
        self,
        equity_df: pd.DataFrame,
        window: int = 30,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot rolling performance metrics."""
        equity = equity_df['equity'] if 'equity' in equity_df.columns else equity_df.iloc[:, 0]
        returns = equity.pct_change().dropna()
        
        if len(returns) < window:
            logger.warning("Not enough data for rolling metrics")
            return plt.figure()
        
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
        
        # Rolling returns
        ax1 = axes[0]
        rolling_return = returns.rolling(window).sum() * 100
        ax1.plot(rolling_return.index, rolling_return.values, 'b-', linewidth=1)
        ax1.fill_between(rolling_return.index, rolling_return.values, 0,
                        where=rolling_return.values >= 0, color='green', alpha=0.3)
        ax1.fill_between(rolling_return.index, rolling_return.values, 0,
                        where=rolling_return.values < 0, color='red', alpha=0.3)
        ax1.axhline(0, color='black', linestyle='-', alpha=0.5)
        ax1.set_ylabel(f'{window}-Period Return (%)')
        ax1.set_title(f'Rolling Performance Metrics (Window: {window})', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Rolling volatility
        ax2 = axes[1]
        rolling_vol = returns.rolling(window).std() * np.sqrt(365 * 24) * 100
        ax2.plot(rolling_vol.index, rolling_vol.values, 'orange', linewidth=1)
        ax2.fill_between(rolling_vol.index, rolling_vol.values, alpha=0.3, color='orange')
        ax2.set_ylabel('Volatility (% ann.)')
        ax2.grid(True, alpha=0.3)
        
        # Rolling Sharpe
        ax3 = axes[2]
        rolling_mean = returns.rolling(window).mean()
        rolling_std = returns.rolling(window).std()
        rolling_sharpe = (rolling_mean / rolling_std * np.sqrt(365 * 24)).clip(-5, 10)
        ax3.plot(rolling_sharpe.index, rolling_sharpe.values, 'purple', linewidth=1)
        ax3.axhline(0, color='black', linestyle='-', alpha=0.5)
        ax3.axhline(1, color='green', linestyle='--', alpha=0.5, label='Sharpe = 1')
        ax3.axhline(2, color='green', linestyle=':', alpha=0.5, label='Sharpe = 2')
        ax3.set_ylabel('Sharpe Ratio')
        ax3.set_xlabel('Date')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved rolling metrics to {save_path}")
        
        return fig
    
    def generate_report(
        self,
        results: Dict,
        equity_df: pd.DataFrame,
        trades: List[Any],
        timestamp: Optional[str] = None
    ) -> str:
        """Generate complete performance report with all charts."""
        timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
        report_dir = os.path.join(self.output_dir, f"report_{timestamp}")
        os.makedirs(report_dir, exist_ok=True)
        
        # Generate all plots
        try:
            self.plot_equity_curve(
                equity_df, 
                save_path=os.path.join(report_dir, "equity_curve.png")
            )
        except Exception as e:
            logger.warning(f"Error generating equity curve: {e}")
        
        try:
            self.plot_monthly_returns(
                equity_df,
                save_path=os.path.join(report_dir, "monthly_returns.png")
            )
        except Exception as e:
            logger.warning(f"Error generating monthly returns: {e}")
        
        try:
            self.plot_trade_analysis(
                trades,
                save_path=os.path.join(report_dir, "trade_analysis.png")
            )
        except Exception as e:
            logger.warning(f"Error generating trade analysis: {e}")
        
        try:
            self.plot_rolling_metrics(
                equity_df,
                save_path=os.path.join(report_dir, "rolling_metrics.png")
            )
        except Exception as e:
            logger.warning(f"Error generating rolling metrics: {e}")
        
        # Generate text report
        report_text = self._generate_text_report(results, trades)
        report_path = os.path.join(report_dir, "performance_report.txt")
        with open(report_path, 'w') as f:
            f.write(report_text)
        
        logger.info(f"Generated complete report in {report_dir}")
        
        # Close all figures to free memory
        plt.close('all')
        
        return report_dir
    
    def _generate_text_report(self, results: Dict, trades: List[Any]) -> str:
        """Generate text performance report."""
        lines = [
            "=" * 60,
            "CRYPTO FUTURES STRATEGY - PERFORMANCE REPORT",
            "=" * 60,
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "-" * 60,
            "SUMMARY METRICS",
            "-" * 60,
        ]
        
        # Extract metrics from results
        if 'total_return' in results:
            lines.append(f"Total Return:        {results['total_return']:.2%}")
        if 'sharpe_ratio' in results:
            lines.append(f"Sharpe Ratio:        {results['sharpe_ratio']:.2f}")
        if 'sortino_ratio' in results:
            lines.append(f"Sortino Ratio:       {results['sortino_ratio']:.2f}")
        if 'max_drawdown' in results:
            lines.append(f"Max Drawdown:        {results['max_drawdown']:.2%}")
        if 'calmar_ratio' in results:
            lines.append(f"Calmar Ratio:        {results['calmar_ratio']:.2f}")
        
        lines.extend([
            "",
            "-" * 60,
            "TRADE STATISTICS",
            "-" * 60,
        ])
        
        if trades:
            pnls = [t.pnl for t in trades if hasattr(t, 'pnl')]
            wins = [p for p in pnls if p > 0]
            losses = [p for p in pnls if p < 0]
            
            lines.append(f"Total Trades:        {len(trades)}")
            lines.append(f"Win Rate:            {len(wins)/len(pnls)*100:.1f}%" if pnls else "Win Rate: N/A")
            lines.append(f"Avg Win:             ${np.mean(wins):.2f}" if wins else "Avg Win: N/A")
            lines.append(f"Avg Loss:            ${np.mean(losses):.2f}" if losses else "Avg Loss: N/A")
            lines.append(f"Profit Factor:       {abs(sum(wins)/sum(losses)):.2f}" if losses and sum(losses) != 0 else "Profit Factor: N/A")
        
        lines.extend([
            "",
            "-" * 60,
            "RISK METRICS",
            "-" * 60,
        ])
        
        if 'var_95' in results:
            lines.append(f"VaR (95%):           {results['var_95']:.2%}")
        if 'cvar_95' in results:
            lines.append(f"CVaR (95%):          {results['cvar_95']:.2%}")
        if 'volatility' in results:
            lines.append(f"Volatility (ann.):   {results['volatility']:.2%}")
        
        lines.extend([
            "",
            "=" * 60,
            "END OF REPORT",
            "=" * 60,
        ])
        
        return "\n".join(lines)
