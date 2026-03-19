# M&A Financial Due Diligence Analyzer

Automated financial analysis toolkit for M&A Due Diligence — calculating key metrics across working capital, profitability, leverage, and quality of earnings.

## Business Context

In M&A transactions, the Due Diligence process involves analyzing a target company's financial statements to validate the deal thesis and identify risks. This toolkit automates the calculation and visualization of the most critical financial metrics used in Transaction Services engagements.

**Inspired by real-world work:** built drawing on experience at PwC Brasil (Deals – Transaction Services), where I executed Due Diligence across 10+ industries including Payments, Energy, Retail, and Real Estate.

## Project Structure

```
02_ma_financial_analysis/
├── financial_analysis.py    # Main analysis script
├── requirements.txt         # Dependencies
└── README.md
```

## Key Analyses

### 1. Profitability Analysis
- Revenue trend and CAGR
- Gross Profit and EBITDA evolution
- EBITDA margin analysis
- Normalization adjustments (non-recurring items)

### 2. Working Capital Analysis
- Accounts Receivable, Inventory, Accounts Payable days
- Cash Conversion Cycle (CCC)
- Working Capital as % of Revenue
- Seasonal patterns

### 3. Net Debt & Leverage
- Net Debt evolution
- Net Debt / EBITDA ratio
- Debt maturity profile

### 4. Quality of Earnings (QoE)
- Recurring vs non-recurring revenue split
- EBITDA bridge (reported → adjusted)
- Revenue concentration by customer

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Pandas](https://img.shields.io/badge/Pandas-latest-green)
![Matplotlib](https://img.shields.io/badge/Matplotlib-latest-orange)
![Plotly](https://img.shields.io/badge/Plotly-latest-purple)

- Python, Pandas, NumPy
- Matplotlib, Seaborn, Plotly
- OpenPyXL (Excel export)

## How to Run

```bash
pip install -r requirements.txt
python financial_analysis.py
```

## Output

The script generates:
- `profitability_analysis.png` — Revenue, EBITDA, Margins
- `working_capital_analysis.png` — CCC, Days metrics
- `leverage_analysis.png` — Net Debt / EBITDA
- `qoe_bridge.png` — Quality of Earnings EBITDA bridge
- `due_diligence_summary.xlsx` — Full Excel report

## Sample Output

```
============================================================
  M&A FINANCIAL DUE DILIGENCE ANALYZER
============================================================

  Company     : Target Co. (Retail Sector)
  Period      : 2020 – 2024 (LTM)
  Currency    : R$ thousands

  PROFITABILITY SUMMARY
  Revenue CAGR (3Y)   :  12.4%
  EBITDA Margin (LTM) :  18.7%
  Adj. EBITDA (LTM)   :  R$47,200K

  WORKING CAPITAL
  Days Sales Outstanding : 38 days
  Days Inventory         : 52 days
  Days Payable           : 45 days
  Cash Conversion Cycle  : 45 days

  LEVERAGE
  Net Debt (LTM)         : R$85,000K
  Net Debt / EBITDA      : 1.8x     ✓ Comfortable
```

## Author

**Luca Schneider Beadle**
[LinkedIn](https://www.linkedin.com/in/luca-beadle-36b320150/) | lucabeadle97@gmail.com
