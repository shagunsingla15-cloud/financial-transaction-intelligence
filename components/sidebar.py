import streamlit as st
from utils.helpers import PAGES, page_exists
from utils.state import toggle_theme

def render_sidebar():
    with st.sidebar:
        st.markdown(
            '<div class="fti-brand"><div class="fti-logo">FTI</div><div>'
            '<div class="fti-brand-name">Financial Transaction<br>Intelligence</div>'
            '<div class="fti-brand-sub">Fraud analytics workspace</div></div></div>',
            unsafe_allow_html=True,
        )
        for path, title, icon in PAGES:
            if page_exists(path):
                st.page_link(path, label=title, icon=icon)
            else:
                st.markdown(f'<div class="fti-nav-soon">{title}</div>', unsafe_allow_html=True)
        st.divider()
        st.toggle("Dark mode", value=st.session_state.theme == "dark",
                  key="_theme_toggle", on_change=toggle_theme)