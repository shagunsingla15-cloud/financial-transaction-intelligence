from pathlib import Path
import html
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# (file path, title, icon)
PAGES = [
    ("pages/1_Overview.py", "Overview", ":material/dashboard:"),
    ("pages/2_Transactions.py", "Transactions", ":material/receipt_long:"),
    ("pages/3_Fraud_Alerts.py", "Fraud Alerts", ":material/notifications:"),
    ("pages/4_Cardholder_Insights.py", "Cardholder Insights", ":material/person_search:"),
    ("pages/5_Transaction_Investigation.py", "Transaction Investigation", ":material/manage_search:"),
    ("pages/6_Model_Analytics.py", "Model Analytics", ":material/query_stats:"),
]
PAGE_TRANSACTIONS = "pages/2_Transactions.py"
PAGE_INVESTIGATION = "pages/5_Transaction_Investigation.py"

def page_exists(path: str) -> bool:
    return (ROOT / path).exists()

def esc(x) -> str:
    return html.escape(str(x))

def fmt_int(n) -> str:
    return "—" if n is None or pd.isna(n) else f"{int(n):,}"

def fmt_currency(x) -> str:
    return "—" if x is None or pd.isna(x) else f"${x:,.2f}"

def fmt_pct(x, digits=2) -> str:
    return "—" if x is None or pd.isna(x) else f"{x * 100:.{digits}f}%"

def fmt_prob(x) -> str:
    if x is None or pd.isna(x):
        return "—"
    return "<0.1%" if x < 0.001 else f"{x * 100:.1f}%"

def fmt_dt(x) -> str:
    return "—" if x is None or pd.isna(x) else pd.Timestamp(x).strftime("%Y-%m-%d %H:%M")

def mask_id(x) -> str:
    s = str(x)
    return "•••• " + s[-4:] if len(s) > 4 else s