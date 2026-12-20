import streamlit as st
from utils.helpers import PAGE_INVESTIGATION, PAGE_TRANSACTIONS, page_exists

DEFAULT_FILTERS = {
    "search": "", "category": [], "amount_range": None,
    "prediction": "All", "risk": "All",
    "outcome": "All", "cardholder_id": None, "sort": "Newest first",
    "page": 0, "page_size": 25,
}

DEFAULT_ALERT_FILTERS = {
    "status": "All", "outcome": "All", "severity": "All", "sort": "Newest first",
    "page": 0, "page_size": 25,
}

DEFAULTS = {
    "theme": "light",
    "date_range": None,
    "selected_transaction_id": None,
    "selected_cardholder_id": None,
    "transaction_filters": dict(DEFAULT_FILTERS),
    "alert_status_by_id": {},
    "alert_filters": dict(DEFAULT_ALERT_FILTERS),
}

def init_state():
    for k, v in DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v.copy() if isinstance(v, (dict, list)) else v

def toggle_theme():
    st.session_state.theme = "dark" if st.session_state.get("_theme_toggle") else "light"

def _go(page: str, label: str):
    if page_exists(page):
        st.switch_page(page)
    else:
        st.info(f"The {label} page hasn't been added yet.")

def open_transaction(txn_id):
    st.session_state.selected_transaction_id = txn_id
    _go(PAGE_INVESTIGATION, "Transaction Investigation")

def open_transactions(**filters):
    f = dict(DEFAULT_FILTERS)
    f.update(filters)
    st.session_state.transaction_filters = f
    _go(PAGE_TRANSACTIONS, "Transactions")