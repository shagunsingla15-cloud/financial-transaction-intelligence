import streamlit as st

st.set_page_config(page_title="FTI · Financial Transaction Intelligence",
                   page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

from utils.state import init_state
from utils.theme import apply_theme
from utils.helpers import PAGES, page_exists
from components.sidebar import render_sidebar

init_state()
apply_theme()
render_sidebar()

pages = [st.Page(p, title=t, icon=i, default=(n == 0))
         for n, (p, t, i) in enumerate(PAGES) if page_exists(p)]
st.navigation(pages, position="hidden").run()