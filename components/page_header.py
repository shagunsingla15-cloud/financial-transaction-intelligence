import streamlit as st
from utils.helpers import esc

def page_header(title: str, description: str):
    st.markdown(
        f'<div class="fti-title">{esc(title)}</div><div class="fti-desc">{esc(description)}</div>',
        unsafe_allow_html=True,
    )