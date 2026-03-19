"""
M&A Financial Due Diligence Analyzer
=====================================
Automated financial analysis toolkit for M&A Transaction Services —
covering profitability, working capital, leverage, and quality of earnings.

Context:
    Due Diligence (DD) is the process of validating a target company's
    financial health before an M&A transaction. This tool automates the
    calculation and visualization of the key metrics used by Transaction
    Services teams to assess deal risk and support valuation.

Sections:
    1. Data Generation  — Synthetic company financials (P&L + Balance Sheet)
    2. Profitability    — Revenue, EBITDA, Margins, CAGR
    3. Working Capital  — DSO, DIO, DPO, Cash Conversion Cycle
    4. Leverage         — Net Debt, Net Debt / EBITDA, Debt Schedule
    5. Quality of Earnings (QoE) — EBITDA Bridge, Non-recurring adjustments
    6. Executive Summary

Author: Luca Schneider Beadle
LinkedIn: linkedin.com/in/luca-beadle-36b320150
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
plt.style.use('seaborn-v0_8-whitegrid')

CURRENCY = "R$ thousands"
COMPANY  = "Target Co."
SECTOR   = "Retail"


# =============================================================================
# 1. DATA GENERATION — Synthetic Company Financials
# =============================================================================

def generate_financials(years: list) -> dict:
    """
    Generate synthetic P&L and Balance Sheet for a target company.

    Args:
        years: List of fiscal years to model.

    Returns:
        Dictionary with 'pnl' and 'balance_sheet' DataFrames.
    """

    n = len(years)

    # --- P&L ---
    revenue_base = 200_000
    revenue_growth = [0, 0.08, 0.12, 0.15, 0.10]   # YoY growth rates
    revenue = [revenue_base]
    for g in revenue_growth[1:]:
        revenue.append(revenue[-1] * (1 + g))

    cogs_pct        = np.array([0.62, 0.61, 0.60, 0.59, 0.58])   # improving efficiency
    gross_profit    = np.array(revenue) * (1 - cogs_pct)

    sga_pct         = np.array([0.18, 0.17, 0.17, 0.16, 0.16])
    sga             = np.array(revenue) * sga_pct

    ebitda_reported = gross_profit - sga

    # Non-recurring items (restructuring, one-offs)
    non_recurring   = np.array([3_200, 1_500, 4_800, 800, 2_100])
    ebitda_adjusted = ebitda_reported + non_recurring

    da              = np.array(revenue) * np.array([0.04, 0.04, 0.045, 0.045, 0.05])
    ebit            = ebitda_adjusted - da

    interest        = np.array([4_200, 4_000, 5_500, 6_200, 5_800])
    ebt             = ebit - interest

    tax_rate        = 0.34
    net_income      = ebt * (1 - tax_rate)

    pnl = pd.DataFrame({
        'year'            : years,
        'revenue'         : np.array(revenue).round(0),
        'cogs'            : (np.array(revenue) * cogs_pct).round(0),
        'gross_profit'    : gross_profit.round(0),
        'sga'             : sga.round(0),
        'ebitda_reported' : ebitda_reported.round(0),
        'non_recurring'   : non_recurring,
        'ebitda_adjusted' : ebitda_adjusted.round(0),
        'da'              : da.round(0),
        'ebit'            : ebit.round(0),
        'interest'        : interest,
        'ebt'             : ebt.round(0),
        'net_income'      : net_income.round(0),
    })

    pnl['gross_margin']    = (pnl['gross_profit'] / pnl['revenue']).round(4)
    pnl['ebitda_margin']   = (pnl['ebitda_adjusted'] / pnl['revenue']).round(4)
    pnl['net_margin']      = (pnl['net_income'] / pnl['revenue']).round(4)

    # --- Balance Sheet ---
    ar_days  = np.array([45, 42, 40, 38, 38])    # improving collections
    inv_days = np.array([60, 58, 55, 52, 52])
    ap_days  = np.array([40, 42, 44, 45, 45])    # extending supplier terms

    accounts_receivable = (np.array(revenue) / 365 * ar_days).round(0)
    inventory           = (np.array(revenue) / 365 * inv_days).round(0)
    accounts_payable    = (np.array(revenue) / 365 * ap_days).round(0)

    cash                = np.array([15_000, 18_000, 12_000, 20_000, 22_000])
    gross_debt          = np.array([95_000, 90_000, 110_000, 115_000, 107_000])
    net_debt            = gross_debt - cash

    bs = pd.DataFrame({
        'year'               : years,
        'accounts_receivable': accounts_receivable,
        'inventory'          : inventory,
        'accounts_payable'   : accounts_payable,
        'cash'               : cash,
        'gross_debt'         : gross_debt,
        'net_debt'           : net_debt,
        'ar_days'            : ar_days,
        'inv_days'           : inv_days,
        'ap_days'            : ap_days,
    })

    bs['working_capital'] = bs['accounts_receivable'] + bs['inventory'] - bs['accounts_payable']
    bs['ccc']             = bs['ar_days'] + bs['inv_days'] - bs['ap_days']  # Cash Conversion Cycle
    bs['wc_pct_revenue']  = (bs['working_capital'] / pnl['revenue']).round(4)

    return {'pnl': pnl, 'bs': bs}


# =============================================================================
# 2. PROFITABILITY ANALYSIS
# =============================================================================

def analyze_profitability(pnl: pd.DataFrame) -> None:
    """Revenue trend, EBITDA evolution, margins, and CAGR."""

    print("\n  PROFITABILITY ANALYSIS")
    print("  " + "-" * 50)

    # CAGR
    n_years = len(pnl) - 1
    cagr_revenue = ((pnl['revenue'].iloc[-1] / pnl['revenue'].iloc[0]) ** (1 / n_years) - 1)
    cagr_ebitda  = ((pnl['ebitda_adjusted'].iloc[-1] / pnl['ebitda_adjusted'].iloc[0]) ** (1 / n_years) - 1)

    ltm = pnl.iloc[-1]
    print(f"  Revenue CAGR ({n_years}Y)      : {cagr_revenue:.1%}")
    print(f"  EBITDA CAGR ({n_years}Y)       : {cagr_ebitda:.1%}")
    print(f"  EBITDA Margin (LTM)  : {ltm['ebitda_margin']:.1%}")
    print(f"  Gross Margin (LTM)   : {ltm['gross_margin']:.1%}")
    print(f"  Net Margin (LTM)     : {ltm['net_margin']:.1%}")
    print(f"  Adj. EBITDA (LTM)    : R${ltm['ebitda_adjusted']:,.0f}K")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f'Profitability Analysis — {COMPANY} ({SECTOR})',
                 fontsize=13, fontweight='bold')
    years = pnl['year']

    # Revenue & EBITDA bars
    x = np.arange(len(years))
    w = 0.35
    axes[0].bar(x - w/2, pnl['revenue'] / 1000, w, label='Revenue', color='#2196F3', edgecolor='white')
    axes[0].bar(x + w/2, pnl['ebitda_adjusted'] / 1000, w, label='Adj. EBITDA', color='#4CAF50', edgecolor='white')
    axes[0].set_title('Revenue vs Adj. EBITDA (R$MM)')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(years)
    axes[0].set_ylabel('R$ millions')
    axes[0].legend()

    # Margin evolution
    axes[1].plot(years, pnl['gross_margin'] * 100, 'o-', color='#2196F3', lw=2, label='Gross Margin')
    axes[1].plot(years, pnl['ebitda_margin'] * 100, 's-', color='#4CAF50', lw=2, label='EBITDA Margin')
    axes[1].plot(years, pnl['net_margin'] * 100,   '^-', color='#FF5722', lw=2, label='Net Margin')
    axes[1].set_title('Margin Evolution (%)')
    axes[1].set_ylabel('Margin (%)')
    axes[1].legend()
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0f}%'))

    # YoY Revenue Growth
    rev_growth = pnl['revenue'].pct_change() * 100
    colors = ['#4CAF50' if v >= 0 else '#FF5722' for v in rev_growth[1:]]
    axes[2].bar(years[1:], rev_growth[1:], color=colors, edgecolor='white')
    axes[2].axhline(0, color='black', linewidth=0.8)
    axes[2].set_title('YoY Revenue Growth (%)')
    axes[2].set_ylabel('Growth (%)')
    for i, v in enumerate(rev_growth[1:]):
        axes[2].text(years.iloc[i + 1], v + 0.2, f'{v:.1f}%', ha='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig('profitability_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  [Saved] profitability_analysis.png")


# =============================================================================
# 3. WORKING CAPITAL ANALYSIS
# =============================================================================

def analyze_working_capital(bs: pd.DataFrame, pnl: pd.DataFrame) -> None:
    """DSO, DIO, DPO, Cash Conversion Cycle, and Working Capital trends."""

    print("\n  WORKING CAPITAL ANALYSIS")
    print("  " + "-" * 50)

    ltm_bs  = bs.iloc[-1]
    ltm_pnl = pnl.iloc[-1]

    print(f"  Days Sales Outstanding (DSO) : {ltm_bs['ar_days']:.0f} days")
    print(f"  Days Inventory Outstanding   : {ltm_bs['inv_days']:.0f} days")
    print(f"  Days Payable Outstanding     : {ltm_bs['ap_days']:.0f} days")
    print(f"  Cash Conversion Cycle (CCC)  : {ltm_bs['ccc']:.0f} days")
    print(f"  Working Capital              : R${ltm_bs['working_capital']:,.0f}K "
          f"({ltm_bs['wc_pct_revenue']:.1%} of revenue)")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'Working Capital Analysis — {COMPANY}', fontsize=13, fontweight='bold')
    years = bs['year']

    # Days metrics
    axes[0].plot(years, bs['ar_days'],  'o-', color='#2196F3', lw=2, label='DSO (Receivables)')
    axes[0].plot(years, bs['inv_days'], 's-', color='#FF9800', lw=2, label='DIO (Inventory)')
    axes[0].plot(years, bs['ap_days'],  '^-', color='#4CAF50', lw=2, label='DPO (Payables)')
    axes[0].plot(years, bs['ccc'],      'D-', color='#9C27B0', lw=2.5, label='CCC', linestyle='--')
    axes[0].set_title('Working Capital Days')
    axes[0].set_ylabel('Days')
    axes[0].legend()
    axes[0].grid(alpha=0.4)

    # WC % Revenue
    axes[1].bar(years, bs['wc_pct_revenue'] * 100, color='#2196F3', edgecolor='white')
    axes[1].set_title('Working Capital as % of Revenue')
    axes[1].set_ylabel('WC / Revenue (%)')
    for i, v in enumerate(bs['wc_pct_revenue'] * 100):
        axes[1].text(years.iloc[i], v + 0.1, f'{v:.1f}%', ha='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig('working_capital_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  [Saved] working_capital_analysis.png")


# =============================================================================
# 4. LEVERAGE ANALYSIS
# =============================================================================

def analyze_leverage(bs: pd.DataFrame, pnl: pd.DataFrame) -> None:
    """Net Debt, Gross Debt, and Net Debt / EBITDA leverage ratio."""

    print("\n  LEVERAGE ANALYSIS")
    print("  " + "-" * 50)

    ltm_bs  = bs.iloc[-1]
    ltm_pnl = pnl.iloc[-1]
    nd_ebitda = ltm_bs['net_debt'] / ltm_pnl['ebitda_adjusted']

    leverage_flag = "✓ Comfortable" if nd_ebitda < 2.5 else "⚠ Elevated" if nd_ebitda < 4.0 else "✗ High Risk"

    print(f"  Cash (LTM)           : R${ltm_bs['cash']:,.0f}K")
    print(f"  Gross Debt (LTM)     : R${ltm_bs['gross_debt']:,.0f}K")
    print(f"  Net Debt (LTM)       : R${ltm_bs['net_debt']:,.0f}K")
    print(f"  Net Debt / EBITDA    : {nd_ebitda:.1f}x   {leverage_flag}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'Leverage Analysis — {COMPANY}', fontsize=13, fontweight='bold')
    years = bs['year']

    # Waterfall: Gross Debt vs Cash vs Net Debt
    x = np.arange(len(years))
    w = 0.25
    axes[0].bar(x - w, bs['gross_debt'] / 1000, w, label='Gross Debt', color='#FF5722', edgecolor='white')
    axes[0].bar(x,     bs['cash'] / 1000,        w, label='Cash',       color='#4CAF50', edgecolor='white')
    axes[0].bar(x + w, bs['net_debt'] / 1000,    w, label='Net Debt',   color='#2196F3', edgecolor='white')
    axes[0].set_title('Debt Structure (R$MM)')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(years)
    axes[0].set_ylabel('R$ millions')
    axes[0].legend()

    # Net Debt / EBITDA
    nd_ebitda_series = bs['net_debt'].values / pnl['ebitda_adjusted'].values
    bar_colors = ['#4CAF50' if v < 2.5 else '#FF9800' if v < 4.0 else '#FF5722'
                  for v in nd_ebitda_series]
    bars = axes[1].bar(years, nd_ebitda_series, color=bar_colors, edgecolor='white')
    axes[1].axhline(2.5, color='orange', linestyle='--', alpha=0.8, label='2.5x threshold')
    axes[1].axhline(4.0, color='red',    linestyle='--', alpha=0.8, label='4.0x threshold')
    axes[1].set_title('Net Debt / EBITDA (x)')
    axes[1].set_ylabel('Leverage (x)')
    axes[1].legend()
    for bar, v in zip(bars, nd_ebitda_series):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.05, f'{v:.1f}x',
                     ha='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig('leverage_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  [Saved] leverage_analysis.png")


# =============================================================================
# 5. QUALITY OF EARNINGS (QoE) — EBITDA BRIDGE
# =============================================================================

def quality_of_earnings(pnl: pd.DataFrame) -> None:
    """
    EBITDA Bridge: Reported → Adjusted.
    Shows the impact of non-recurring items on reported EBITDA.
    """

    print("\n  QUALITY OF EARNINGS")
    print("  " + "-" * 50)

    ltm = pnl.iloc[-1]
    print(f"  Reported EBITDA (LTM)     : R${ltm['ebitda_reported']:,.0f}K")
    print(f"  (+) Non-recurring items   : R${ltm['non_recurring']:,.0f}K")
    print(f"  Adjusted EBITDA (LTM)     : R${ltm['ebitda_adjusted']:,.0f}K")
    print(f"  Adj. EBITDA Margin        : {ltm['ebitda_margin']:.1%}")

    # EBITDA Bridge waterfall
    labels  = ['Reported\nEBITDA', 'Restructuring', 'One-off\nCosts', 'Adjusted\nEBITDA']
    values  = [
        ltm['ebitda_reported'],
         800,    # restructuring
        1_300,   # one-off costs
        ltm['ebitda_adjusted']
    ]
    colors  = ['#2196F3', '#4CAF50', '#4CAF50', '#1565C0']
    running = [0, ltm['ebitda_reported'], ltm['ebitda_reported'] + 800, 0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'Quality of Earnings — {COMPANY}', fontsize=13, fontweight='bold')

    # Waterfall
    for i, (label, value, base, color) in enumerate(zip(labels, values, running, colors)):
        b = 0 if i in [0, 3] else base
        axes[0].bar(i, value, bottom=b, color=color, edgecolor='white', width=0.5)
        top = b + value
        axes[0].text(i, top + 200, f'R${top/1000:.1f}MM', ha='center',
                     fontsize=9, fontweight='bold')

    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels(labels)
    axes[0].set_title('EBITDA Bridge — Reported to Adjusted (LTM)')
    axes[0].set_ylabel('R$ thousands')
    axes[0].grid(axis='x', alpha=0)

    # Non-recurring as % of Reported EBITDA over time
    nr_pct = (pnl['non_recurring'] / pnl['ebitda_reported'] * 100)
    bar_colors = ['#FF9800' if v > 15 else '#4CAF50' for v in nr_pct]
    axes[1].bar(pnl['year'], nr_pct, color=bar_colors, edgecolor='white')
    axes[1].axhline(15, color='orange', linestyle='--', alpha=0.8, label='15% alert threshold')
    axes[1].set_title('Non-Recurring Items as % of Reported EBITDA')
    axes[1].set_ylabel('%')
    axes[1].legend()
    for i, v in enumerate(nr_pct):
        axes[1].text(pnl['year'].iloc[i], v + 0.2, f'{v:.1f}%',
                     ha='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig('qoe_bridge.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  [Saved] qoe_bridge.png")


# =============================================================================
# 6. EXCEL EXPORT
# =============================================================================

def export_to_excel(pnl: pd.DataFrame, bs: pd.DataFrame) -> None:
    """Export full analysis to a formatted Excel workbook."""
    try:
        import openpyxl  # noqa: F401

        filepath = 'due_diligence_summary.xlsx'
        with pd.ExcelWriter(filepath, engine='openpyxl') as writer:

            # Format helpers
            pnl_display = pnl.copy()
            pnl_display['ebitda_margin'] = pnl_display['ebitda_margin'].map('{:.1%}'.format)
            pnl_display['gross_margin']  = pnl_display['gross_margin'].map('{:.1%}'.format)
            pnl_display['net_margin']    = pnl_display['net_margin'].map('{:.1%}'.format)

            pnl_display.to_excel(writer, sheet_name='P&L', index=False)
            bs.to_excel(writer, sheet_name='Balance Sheet', index=False)

        print(f"  [Saved] {filepath}")

    except ImportError:
        print("  [Skip] Excel export skipped — run: pip install openpyxl")


# =============================================================================
# 7. EXECUTIVE SUMMARY
# =============================================================================

def executive_summary(pnl: pd.DataFrame, bs: pd.DataFrame) -> None:
    """Print a concise executive summary as seen in a DD report."""

    ltm_pnl = pnl.iloc[-1]
    ltm_bs  = bs.iloc[-1]
    n_years = len(pnl) - 1

    cagr_rev    = (ltm_pnl['revenue'] / pnl['revenue'].iloc[0]) ** (1 / n_years) - 1
    nd_ebitda   = ltm_bs['net_debt'] / ltm_pnl['ebitda_adjusted']
    lev_flag    = "✓ Comfortable" if nd_ebitda < 2.5 else "⚠ Elevated"

    print("\n" + "=" * 65)
    print("  EXECUTIVE SUMMARY — DUE DILIGENCE REPORT")
    print("=" * 65)
    print(f"\n  Company    : {COMPANY} ({SECTOR})")
    print(f"  Period     : {pnl['year'].iloc[0]} – {pnl['year'].iloc[-1]} (LTM)")
    print(f"  Currency   : {CURRENCY}")

    print("\n  PROFITABILITY")
    print(f"  Revenue (LTM)          : R${ltm_pnl['revenue']:>10,.0f}K")
    print(f"  Revenue CAGR ({n_years}Y)     : {cagr_rev:>9.1%}")
    print(f"  Gross Margin (LTM)     : {ltm_pnl['gross_margin']:>9.1%}")
    print(f"  Adj. EBITDA (LTM)      : R${ltm_pnl['ebitda_adjusted']:>10,.0f}K")
    print(f"  EBITDA Margin (LTM)    : {ltm_pnl['ebitda_margin']:>9.1%}")

    print("\n  WORKING CAPITAL")
    print(f"  DSO (Days Sales Out.)  : {ltm_bs['ar_days']:>9.0f} days")
    print(f"  DIO (Days Inventory)   : {ltm_bs['inv_days']:>9.0f} days")
    print(f"  DPO (Days Payable)     : {ltm_bs['ap_days']:>9.0f} days")
    print(f"  Cash Conversion Cycle  : {ltm_bs['ccc']:>9.0f} days")
    print(f"  WC / Revenue           : {ltm_bs['wc_pct_revenue']:>9.1%}")

    print("\n  LEVERAGE")
    print(f"  Net Debt (LTM)         : R${ltm_bs['net_debt']:>10,.0f}K")
    print(f"  Net Debt / EBITDA      : {nd_ebitda:>9.1f}x   {lev_flag}")

    print("\n  QUALITY OF EARNINGS")
    nr_pct = ltm_pnl['non_recurring'] / ltm_pnl['ebitda_reported']
    qoe_flag = "⚠ Review required" if nr_pct > 0.15 else "✓ Within normal range"
    print(f"  Non-recurring / EBITDA : {nr_pct:>9.1%}   {qoe_flag}")
    print(f"  Adj. EBITDA (LTM)      : R${ltm_pnl['ebitda_adjusted']:>10,.0f}K")

    print("\n" + "=" * 65)


# =============================================================================
# 8. DCF VALUATION — 10-YEAR DISCOUNTED CASH FLOW
# =============================================================================

def dcf_valuation(pnl: pd.DataFrame, bs: pd.DataFrame) -> None:
    """
    10-year DCF valuation with terminal value, EV-to-Equity bridge,
    and sensitivity analysis (WACC x terminal growth rate).

    Assumptions (Brazilian Retail, BRL nominal):
        WACC            : 14.0%  (Ke ~20% + Kd ~15% × (1-34%), ~50/50 structure)
        Terminal growth : 4.0%   (long-run nominal GDP + inflation)
        D&A             : 5% of revenue
        Capex           : 6% of revenue
        NWC             : 12.3% of revenue (LTM level)
        Tax rate        : 34%
    """

    # ── Assumptions ───────────────────────────────────────────────────────────
    WACC            = 0.140
    TERMINAL_GROWTH = 0.040
    TAX_RATE        = 0.34
    CAPEX_PCT       = 0.060
    DA_PCT          = 0.050

    # Revenue growth tapering: strong early years, converging to terminal growth
    growth_rates   = [0.10, 0.09, 0.08, 0.07, 0.06, 0.05, 0.05, 0.05, 0.04, 0.04]
    ebitda_margins = np.linspace(
        pnl['ebitda_margin'].iloc[-1], 0.280, 10
    )  # gentle margin expansion

    base_revenue = pnl['revenue'].iloc[-1]
    base_nwc_pct = bs['wc_pct_revenue'].iloc[-1]
    net_debt     = bs['net_debt'].iloc[-1]
    ltm_ebitda   = pnl['ebitda_adjusted'].iloc[-1]

    # ── 10-Year Projections ───────────────────────────────────────────────────
    proj_years = list(range(2025, 2035))
    revenues, ebitdas, ebitss, fcfs = [], [], [], []

    prev_revenue = base_revenue
    prev_nwc     = base_revenue * base_nwc_pct

    for g, margin in zip(growth_rates, ebitda_margins):
        rev    = prev_revenue * (1 + g)
        ebitda = rev * margin
        da     = rev * DA_PCT
        ebit   = ebitda - da
        nopat  = ebit * (1 - TAX_RATE)
        capex  = rev * CAPEX_PCT
        nwc    = rev * base_nwc_pct
        delta_nwc = nwc - prev_nwc
        fcf    = nopat + da - capex - delta_nwc

        revenues.append(rev);  ebitdas.append(ebitda)
        ebitss.append(ebit);   fcfs.append(fcf)
        prev_revenue = rev;    prev_nwc = nwc

    # ── Discounting ───────────────────────────────────────────────────────────
    disc_factors  = [(1 + WACC) ** -(i + 1) for i in range(10)]
    pv_fcfs       = [f * d for f, d in zip(fcfs, disc_factors)]
    pv_fcfs_sum   = sum(pv_fcfs)

    terminal_fcf  = fcfs[-1] * (1 + TERMINAL_GROWTH)
    terminal_value = terminal_fcf / (WACC - TERMINAL_GROWTH)
    pv_terminal   = terminal_value * disc_factors[-1]

    enterprise_value = pv_fcfs_sum + pv_terminal
    equity_value     = enterprise_value - net_debt
    ev_ebitda        = enterprise_value / ltm_ebitda
    tv_pct           = pv_terminal / enterprise_value

    # ── Console Output ────────────────────────────────────────────────────────
    print("\n  DCF VALUATION — 10-Year Projection (2025–2034)")
    print("  " + "-" * 50)
    print(f"  WACC                    : {WACC:.1%}")
    print(f"  Terminal Growth Rate    : {TERMINAL_GROWTH:.1%}")
    print(f"  Tax Rate                : {TAX_RATE:.0%}")
    print(f"  Capex / Revenue         : {CAPEX_PCT:.1%}")
    print()
    print(f"  PV of FCFs (10Y)        : R${pv_fcfs_sum:>10,.0f}K")
    print(f"  PV of Terminal Value    : R${pv_terminal:>10,.0f}K  ({tv_pct:.0%} of EV)")
    print(f"  Enterprise Value (EV)   : R${enterprise_value:>10,.0f}K")
    print(f"  (-) Net Debt            : R${net_debt:>10,.0f}K")
    print(f"  Equity Value            : R${equity_value:>10,.0f}K")
    print(f"  EV / EBITDA (LTM)       : {ev_ebitda:.1f}x")

    # ── Sensitivity: Equity Value (R$MM) ─────────────────────────────────────
    waccs = [0.12, 0.13, 0.14, 0.15, 0.16]
    tgrs  = [0.02, 0.03, 0.04, 0.05]

    sens = pd.DataFrame(
        index   = [f'{w:.0%}' for w in waccs],
        columns = [f'{g:.0%}' for g in tgrs],
        dtype   = float
    )
    for w in waccs:
        for g in tgrs:
            df_w    = [(1 + w) ** -(i + 1) for i in range(10)]
            pv_w    = sum(f * d for f, d in zip(fcfs, df_w))
            tv_w    = fcfs[-1] * (1 + g) / (w - g) * df_w[-1]
            eq_w    = (pv_w + tv_w - net_debt) / 1_000   # R$MM
            sens.loc[f'{w:.0%}', f'{g:.0%}'] = round(eq_w, 0)

    print("\n  SENSITIVITY — Equity Value (R$ millions)")
    print("  WACC \\ Terminal Growth Rate")
    print(sens.to_string())

    # ── Visualization ─────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(
        f'DCF Valuation — {COMPANY} ({SECTOR}) | WACC {WACC:.0%} | TGR {TERMINAL_GROWTH:.0%}',
        fontsize=13, fontweight='bold'
    )

    # 1. Projected Revenue & FCF
    ax   = axes[0, 0]
    ax2  = ax.twinx()
    x    = np.arange(len(proj_years))
    ax.bar(x, np.array(revenues) / 1_000, color='#2196F3', alpha=0.7,
           edgecolor='white', label='Revenue')
    ax2.plot(x, np.array(fcfs) / 1_000, 'o-', color='#FF5722', lw=2.5, label='FCF')
    ax.set_xticks(x);  ax.set_xticklabels(proj_years, rotation=45)
    ax.set_title('Projected Revenue & Free Cash Flow (R$MM)')
    ax.set_ylabel('Revenue (R$MM)', color='#2196F3')
    ax2.set_ylabel('FCF (R$MM)',    color='#FF5722')
    ax.legend(loc='upper left');  ax2.legend(loc='lower right')

    # 2. PV Breakdown — annual FCFs + Terminal Value
    ax      = axes[0, 1]
    pv_vals = [v / 1_000 for v in pv_fcfs] + [pv_terminal / 1_000]
    bar_colors = ['#2196F3'] * 10 + ['#1565C0']
    labels2 = [str(y) for y in proj_years] + ['Terminal\nValue']
    bars2   = ax.bar(labels2, pv_vals, color=bar_colors, edgecolor='white')
    ax.set_title('Present Value Breakdown (R$MM)')
    ax.set_ylabel('PV (R$MM)')
    ax.tick_params(axis='x', rotation=45)
    # Annotate total bars
    for bar, val in zip(bars2[-1:], pv_vals[-1:]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1,
                f'R${val:.0f}MM', ha='center', fontsize=8, fontweight='bold')

    # 3. EV → Equity Bridge
    ax = axes[1, 0]
    bridge_labels = ['PV of FCFs', '(+) Terminal\nValue', 'Enterprise\nValue',
                     '(-) Net\nDebt', 'Equity\nValue']
    # Heights and bottoms for waterfall
    bh = [
        (0,                   pv_fcfs_sum   / 1_000),
        (pv_fcfs_sum / 1_000, pv_terminal   / 1_000),
        (0,                   enterprise_value / 1_000),
        (equity_value / 1_000, net_debt / 1_000),
        (0,                   equity_value  / 1_000),
    ]
    wf_colors = ['#2196F3', '#4CAF50', '#1565C0', '#FF5722', '#4CAF50']
    for i, ((bot, ht), color) in enumerate(zip(bh, wf_colors)):
        ax.bar(i, ht, bottom=bot, color=color, edgecolor='white', width=0.55)
        top = bot + ht
        ax.text(i, top + enterprise_value / 1_000 * 0.01,
                f'R${top:.0f}MM', ha='center', fontsize=8, fontweight='bold')
    ax.set_xticks(range(5))
    ax.set_xticklabels(bridge_labels)
    ax.set_title('Enterprise Value → Equity Value Bridge (R$MM)')
    ax.set_ylabel('R$ millions')

    # 4. Sensitivity Heatmap
    ax = axes[1, 1]
    sns.heatmap(
        sens.astype(float), ax=ax, annot=True, fmt='.0f',
        cmap='RdYlGn', linewidths=0.5,
        cbar_kws={'label': 'Equity Value (R$MM)'}
    )
    ax.set_title('Sensitivity — Equity Value (R$MM)\nWACC vs Terminal Growth Rate')
    ax.set_xlabel('Terminal Growth Rate')
    ax.set_ylabel('WACC')

    plt.tight_layout()
    plt.savefig('dcf_valuation.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  [Saved] dcf_valuation.png")

    return {
        'wacc': WACC, 'tgr': TERMINAL_GROWTH,
        'pv_fcfs': pv_fcfs_sum, 'pv_terminal': pv_terminal,
        'enterprise_value': enterprise_value, 'equity_value': equity_value,
        'net_debt': net_debt, 'ev_ebitda': ev_ebitda, 'tv_pct': tv_pct,
        'sensitivity': sens, 'proj_years': proj_years,
        'revenues': revenues, 'fcfs': fcfs,
    }


# =============================================================================
# 9. EXECUTIVE REPORT — MARKDOWN EXPORT
# =============================================================================

def export_executive_report(pnl: pd.DataFrame, bs: pd.DataFrame, dcf: dict) -> None:
    """
    Export a full executive summary as a Markdown file (executive_summary.md)
    and add a Summary sheet to the Excel workbook.
    """

    ltm_pnl = pnl.iloc[-1]
    ltm_bs  = bs.iloc[-1]
    n_years = len(pnl) - 1

    cagr_rev   = (ltm_pnl['revenue'] / pnl['revenue'].iloc[0]) ** (1 / n_years) - 1
    cagr_ebitda = (ltm_pnl['ebitda_adjusted'] / pnl['ebitda_adjusted'].iloc[0]) ** (1 / n_years) - 1
    nd_ebitda  = ltm_bs['net_debt'] / ltm_pnl['ebitda_adjusted']
    nr_pct     = ltm_pnl['non_recurring'] / ltm_pnl['ebitda_reported']

    ev_mm  = dcf['enterprise_value'] / 1_000
    eq_mm  = dcf['equity_value']     / 1_000
    pv_mm  = dcf['pv_fcfs']          / 1_000
    tv_mm  = dcf['pv_terminal']      / 1_000
    nd_mm  = dcf['net_debt']         / 1_000

    sens = dcf['sensitivity']
    header   = '| WACC \\ TGR | ' + ' | '.join(sens.columns) + ' |'
    sep      = '|---|' + '---|' * len(sens.columns)
    body     = '\n'.join(
        f'| {idx} | ' + ' | '.join(f'{v:.0f}' for v in row) + ' |'
        for idx, row in sens.iterrows()
    )
    sens_str = '\n'.join([header, sep, body])

    # ── DRE table ─────────────────────────────────────────────────────────────
    years_hdr = ' | '.join(str(y) for y in pnl['year'])
    def pnl_row(label, col, fmt=',.0f'):
        vals = ' | '.join(f'R${v:{fmt}}K' if 'R$' in label else f'{v:{fmt}}' for v in pnl[col])
        return f'| {label} | {vals} |'

    dre_sep = '|---|' + '---|' * len(pnl)
    dre_str = '\n'.join([
        f'| DRE (R$ mil) | {years_hdr} |',
        dre_sep,
        pnl_row('Receita Liquida',        'revenue'),
        pnl_row('(-) CPV',                'cogs'),
        pnl_row('Lucro Bruto',            'gross_profit'),
        pnl_row('Margem Bruta',           'gross_margin', '.1%'),
        pnl_row('(-) SG&A',               'sga'),
        pnl_row('EBITDA Reportado',       'ebitda_reported'),
        pnl_row('(+) Nao Recorrentes',    'non_recurring'),
        pnl_row('EBITDA Ajustado',        'ebitda_adjusted'),
        pnl_row('Margem EBITDA',          'ebitda_margin', '.1%'),
        pnl_row('(-) D&A',                'da'),
        pnl_row('EBIT',                   'ebit'),
        pnl_row('(-) Despesas Financeiras','interest'),
        pnl_row('EBT',                    'ebt'),
        pnl_row('Lucro Liquido',          'net_income'),
        pnl_row('Margem Liquida',         'net_margin', '.1%'),
    ])

    # ── Balance Sheet table ────────────────────────────────────────────────────
    def bs_row(label, col, fmt=',.0f'):
        vals = ' | '.join(f'R${v:{fmt}}K' if 'R$' in label else f'{v:{fmt}}' for v in bs[col])
        return f'| {label} | {vals} |'

    bs_years_hdr = ' | '.join(str(y) for y in bs['year'])
    bs_sep = '|---|' + '---|' * len(bs)
    bs_str = '\n'.join([
        f'| Balanco Patrimonial (R$ mil) | {bs_years_hdr} |',
        bs_sep,
        bs_row('Contas a Receber',    'accounts_receivable'),
        bs_row('Estoques',            'inventory'),
        bs_row('(-) Fornecedores',    'accounts_payable'),
        bs_row('Capital de Giro',     'working_capital'),
        bs_row('CG / Receita',        'wc_pct_revenue', '.1%'),
        bs_row('Caixa',               'cash'),
        bs_row('Divida Bruta',        'gross_debt'),
        bs_row('Divida Liquida',      'net_debt'),
        bs_row('DSO (dias)',          'ar_days', '.0f'),
        bs_row('DIO (dias)',          'inv_days', '.0f'),
        bs_row('DPO (dias)',          'ap_days',  '.0f'),
        bs_row('CCC (dias)',          'ccc',      '.0f'),
    ])

    report = f"""# Sumario Executivo — Analise Financeira & Valuation
## {COMPANY} | Setor: {SECTOR} | Periodo: {pnl['year'].iloc[0]}–{pnl['year'].iloc[-1]} (LTM)
> Moeda: {CURRENCY}. Analise gerada automaticamente por M&A Financial Due Diligence Analyzer.

---

## O que foi feito

Este projeto automatiza a analise de **Due Diligence** financeira que equipes de Transaction
Services realizam antes de uma fusao ou aquisicao (M&A). A ferramenta cobre as cinco dimensoes
que todo comprador institucional avalia para entender o risco e o valor de uma empresa-alvo.

---

## Demonstracoes Financeiras

### Demonstracao de Resultado (DRE)

{dre_str}

### Balanco Patrimonial — Capital de Giro & Divida

{bs_str}

---

## 1. Lucratividade

| Metrica | Valor |
|---|---|
| Receita LTM | R${ltm_pnl['revenue']:,.0f}K |
| CAGR Receita ({n_years}A) | {cagr_rev:.1%} |
| CAGR EBITDA ({n_years}A) | {cagr_ebitda:.1%} |
| Margem Bruta LTM | {ltm_pnl['gross_margin']:.1%} |
| EBITDA Ajustado LTM | R${ltm_pnl['ebitda_adjusted']:,.0f}K |
| Margem EBITDA LTM | {ltm_pnl['ebitda_margin']:.1%} |
| Margem Liquida LTM | {ltm_pnl['net_margin']:.1%} |

**Racional:** O CAGR do EBITDA ({cagr_ebitda:.1%}) acima do da Receita ({cagr_rev:.1%}) indica que
a empresa nao esta apenas crescendo, mas crescendo com mais eficiencia — cada real adicional de
receita gera mais resultado. Para um comprador, isso reduz o risco de pagamento.

---

## 2. Capital de Giro

| Metrica | Valor |
|---|---|
| DSO (Dias a Receber) | {ltm_bs['ar_days']:.0f} dias |
| DIO (Dias em Estoque) | {ltm_bs['inv_days']:.0f} dias |
| DPO (Dias a Pagar) | {ltm_bs['ap_days']:.0f} dias |
| Ciclo de Caixa (CCC) | {ltm_bs['ccc']:.0f} dias |
| Capital de Giro / Receita | {ltm_bs['wc_pct_revenue']:.1%} |

**Racional:** O nivel normalizado de capital de giro e um dos itens mais disputados na
negociacao do preco. Empresas com ciclo de caixa curto e em melhora sao mais eficientes
e exigem menos capital adicional conforme crescem. O perfil da {COMPANY} e favoravel:
DSO caiu de 45 para {ltm_bs['ar_days']:.0f} dias e DPO subiu de 40 para {ltm_bs['ap_days']:.0f} dias.

---

## 3. Alavancagem

| Metrica | Valor |
|---|---|
| Caixa LTM | R${ltm_bs['cash']:,.0f}K |
| Divida Bruta LTM | R${ltm_bs['gross_debt']:,.0f}K |
| Divida Liquida LTM | R${ltm_bs['net_debt']:,.0f}K |
| Net Debt / EBITDA | {nd_ebitda:.1f}x |

**Racional:** Com Net Debt/EBITDA de {nd_ebitda:.1f}x, a {COMPANY} quitaria toda a divida
liquida com apenas {nd_ebitda*12:.0f} meses de EBITDA. Referencia de mercado: acima de 3.0x
e considerado elevado para varejo. O perfil atual representa **baixo risco de credito** e
espaco para o comprador alavancar a aquisicao.

---

## 4. Qualidade dos Lucros (QoE)

| Metrica | Valor |
|---|---|
| EBITDA Reportado LTM | R${ltm_pnl['ebitda_reported']:,.0f}K |
| (+) Itens nao recorrentes | R${ltm_pnl['non_recurring']:,.0f}K |
| EBITDA Ajustado LTM | R${ltm_pnl['ebitda_adjusted']:,.0f}K |
| Nao recorrentes / EBITDA | {nr_pct:.1%} |

**Racional:** Em M&A, o comprador paga um multiplo sobre o EBITDA. O objetivo da QoE e
"limpar" o EBITDA para chegar ao numero que se repetira no futuro. Com apenas {nr_pct:.1%}
de ajustes — muito abaixo do alerta de 15% — os lucros da {COMPANY} sao de **alta qualidade
e confiaveis para precificacao**.

---

## 5. Valuation — Fluxo de Caixa Descontado (DCF, 2025–2034)

### Premissas

| Premissa | Valor | Racional |
|---|---|---|
| WACC | {dcf['wacc']:.1%} | Taxa nominal BRL, estrutura 50/50, Ke ~20% (CAPM) |
| Terminal Growth | {dcf['tgr']:.1%} | Inflacao de longo prazo + crescimento real do PIB |
| Crescimento Receita | 10% -> 4% | Desaceleracao gradual convergindo ao crescimento nominal |
| Margem EBITDA | {ltm_pnl['ebitda_margin']:.1%} -> 28% | Ganhos moderados de eficiencia |
| Capex / Receita | 6.0% | Nivel de reinvestimento compativel com varejo em expansao |
| Aliquota IR/CS | 34% | Aliquota padrao Brasil |

### Resultado

| Componente | Valor (R$MM) |
|---|---|
| PV dos FCFs (2025–2034) | R${pv_mm:.0f}MM ({(1-dcf['tv_pct']):.0%} do EV) |
| PV do Valor Terminal | R${tv_mm:.0f}MM ({dcf['tv_pct']:.0%} do EV) |
| **Enterprise Value** | **R${ev_mm:.0f}MM** |
| (-) Divida Liquida | R${nd_mm:.0f}MM |
| **Equity Value** | **R${eq_mm:.0f}MM** |
| EV / EBITDA implicito | {dcf['ev_ebitda']:.1f}x |

**Racional das premissas:**

- **WACC de {dcf['wacc']:.0%}** e adequado para varejo brasileiro — incorpora o risco-pais,
  a volatilidade do setor e a estrutura de capital. Um WACC menor seria otimista demais;
  um maior penalizaria excessivamente um negocio com fluxo de caixa previsivel.

- **Terminal Value representa {dcf['tv_pct']:.0%} do EV** — dentro da faixa saudavel (40–60%).
  Se passasse de 70%, o modelo dependeria demais de premissas de longo prazo.

- **EV/EBITDA de {dcf['ev_ebitda']:.1f}x** esta em linha com multiplos de varejo no Brasil
  (tipicamente 5x–8x). Reforça a consistencia interna do modelo.

### Analise de Sensibilidade — Equity Value (R$MM)
> Linhas: WACC | Colunas: Terminal Growth Rate

{sens_str}

**Intervalo de referencia razoavel:** R${sens.iloc[2,1]:.0f}MM – R${sens.iloc[2,3]:.0f}MM
(WACC {dcf['wacc']:.0%}, TGR entre {list(sens.columns)[1]} e {list(sens.columns)[3]})

---

## Conclusao e Pontos de Atencao

A {COMPANY} apresenta um perfil financeiro **saudavel e em melhora**: crescimento consistente,
margens em expansao, baixa alavancagem e lucros de alta qualidade. O valuation pelo DCF aponta
para um **Equity Value de aproximadamente R${eq_mm:.0f}MM** no caso-base — equivalente a
{dcf['ev_ebitda']:.1f}x EBITDA, multiplo justo para o setor.

Do ponto de vista de um comprador, os principais pontos de atencao para a negociacao sao:

1. **Confirmar a normalizacao do capital de giro** — garantir que o nivel de
   {ltm_bs['wc_pct_revenue']:.1%} da receita e sustentavel e nao foi comprimido para
   melhorar a apresentacao da empresa.

2. **Validar as premissas de crescimento** — o CAGR de {cagr_rev:.1%} e forte; entender
   se ha concentracao de clientes ou dependencia de fatores pontuais.

3. **Estrutura de alavancagem pos-deal** — com Net Debt/EBITDA de apenas {nd_ebitda:.1f}x,
   ha espaco para financiar parte da aquisicao com divida, otimizando o retorno do capital
   investido (leverage buyout).

---
*Analise elaborada com dados sinteticos para fins demonstrativos.*
*Metodologia alinhada as praticas de Transaction Services (PwC, Deloitte, EY, KPMG).*
*Autor: Luca Schneider Beadle | linkedin.com/in/luca-beadle-36b320150*
"""

    # ── Write Markdown file ───────────────────────────────────────────────────
    with open('executive_summary.md', 'w', encoding='utf-8') as f:
        f.write(report)
    print("  [Saved] executive_summary.md")

    # ── Add Summary sheet to Excel ────────────────────────────────────────────
    try:
        import openpyxl
        from openpyxl import load_workbook

        wb = load_workbook('due_diligence_summary.xlsx')
        if 'Executive Summary' in wb.sheetnames:
            del wb['Executive Summary']
        ws = wb.create_sheet('Executive Summary', 0)

        rows = [
            ['M&A FINANCIAL DUE DILIGENCE — EXECUTIVE SUMMARY'],
            [f'{COMPANY} | {SECTOR} | {CURRENCY}'],
            [],
            ['PROFITABILITY'],
            ['Revenue LTM (R$K)',        f'{ltm_pnl["revenue"]:,.0f}'],
            [f'Revenue CAGR ({n_years}Y)',f'{cagr_rev:.1%}'],
            [f'EBITDA CAGR ({n_years}Y)', f'{cagr_ebitda:.1%}'],
            ['Gross Margin LTM',          f'{ltm_pnl["gross_margin"]:.1%}'],
            ['EBITDA Margin LTM',         f'{ltm_pnl["ebitda_margin"]:.1%}'],
            ['Adj. EBITDA LTM (R$K)',     f'{ltm_pnl["ebitda_adjusted"]:,.0f}'],
            [],
            ['WORKING CAPITAL'],
            ['DSO (days)',  f'{ltm_bs["ar_days"]:.0f}'],
            ['DIO (days)',  f'{ltm_bs["inv_days"]:.0f}'],
            ['DPO (days)',  f'{ltm_bs["ap_days"]:.0f}'],
            ['CCC (days)',  f'{ltm_bs["ccc"]:.0f}'],
            ['WC / Revenue',f'{ltm_bs["wc_pct_revenue"]:.1%}'],
            [],
            ['LEVERAGE'],
            ['Net Debt (R$K)',       f'{ltm_bs["net_debt"]:,.0f}'],
            ['Net Debt / EBITDA',    f'{nd_ebitda:.1f}x'],
            [],
            ['QUALITY OF EARNINGS'],
            ['Non-recurring / EBITDA', f'{nr_pct:.1%}'],
            [],
            ['DCF VALUATION (Base Case)'],
            ['WACC',                  f'{dcf["wacc"]:.1%}'],
            ['Terminal Growth Rate',  f'{dcf["tgr"]:.1%}'],
            ['PV of FCFs (R$MM)',     f'{pv_mm:.0f}'],
            ['PV of Terminal Value (R$MM)', f'{tv_mm:.0f}'],
            ['Enterprise Value (R$MM)',     f'{ev_mm:.0f}'],
            ['Net Debt (R$MM)',             f'{nd_mm:.0f}'],
            ['Equity Value (R$MM)',         f'{eq_mm:.0f}'],
            ['EV / EBITDA',                f'{dcf["ev_ebitda"]:.1f}x'],
            [],
            ['SENSITIVITY — Equity Value (R$MM)'],
            ['WACC \\ TGR'] + list(sens.columns),
        ]
        for idx_w, row_w in sens.iterrows():
            rows.append([idx_w] + [f'{v:.0f}' for v in row_w])

        for row in rows:
            ws.append(row)

        wb.save('due_diligence_summary.xlsx')
        print("  [Saved] due_diligence_summary.xlsx — sheet 'Executive Summary' added")

    except ImportError:
        print("  [Skip] Excel update skipped — run: pip install openpyxl")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    print("\n" + "=" * 65)
    print("  M&A FINANCIAL DUE DILIGENCE ANALYZER")
    print("=" * 65)
    print(f"\n  Company : {COMPANY} | Sector: {SECTOR}")
    print(f"  Currency: {CURRENCY}")

    years = [2020, 2021, 2022, 2023, 2024]

    print("\n  Generating synthetic financial data...")
    data = generate_financials(years)
    pnl  = data['pnl']
    bs   = data['bs']

    print("\n  P&L Summary:")
    display_cols = ['year', 'revenue', 'gross_profit', 'ebitda_adjusted',
                    'ebitda_margin', 'net_income']
    print(pnl[display_cols].to_string(index=False))

    analyze_profitability(pnl)
    analyze_working_capital(bs, pnl)
    analyze_leverage(bs, pnl)
    quality_of_earnings(pnl)
    export_to_excel(pnl, bs)
    executive_summary(pnl, bs)
    dcf = dcf_valuation(pnl, bs)
    export_executive_report(pnl, bs, dcf)

    print("\n  Analysis complete. Charts, Excel report and executive_summary.md saved.\n")
