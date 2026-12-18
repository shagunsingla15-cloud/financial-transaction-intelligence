import streamlit as st
from utils.helpers import esc

def metric_cards(cards):
    """cards: list of dict(label, value, sub='', accent='')  accent in {'', 'fraud', 'accent'}"""
    cols = st.columns(len(cards))
    for col, c in zip(cols, cards):
        col.markdown(
            f'<div class="fti-card accent-{c.get("accent", "")}">'
            f'<div class="fti-card-label" title="{esc(c.get("help", ""))}">{esc(c["label"])}</div>'
            f'<div class="fti-card-value">{esc(c["value"])}</div>'
            f'<div class="fti-card-sub">{esc(c.get("sub", ""))}</div></div>',
            unsafe_allow_html=True,
        )