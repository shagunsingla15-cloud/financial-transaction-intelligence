import streamlit as st

TOKENS = {
    "light": dict(bg="#F4F2EE", panel="#FFFFFF", text="#0F1B2D", muted="#5B6778",
                  border="#E2DED6", accent="#0E8F9A", fraud="#B5443A", review="#B7791F",
                  legit="#2E8B57", sidebar="#0B1B30", grid="#ECE8E0", input="#FFFFFF"),
    "dark":  dict(bg="#0C1626", panel="#14233A", text="#E6EDF5", muted="#93A1B5",
                  border="#223552", accent="#2BB3BF", fraud="#D4574E", review="#D9A441",
                  legit="#4CAF7A", sidebar="#07111F", grid="#223552", input="#0F1D31"),
}

CSS = """
<style>
html, body, .stApp, [class*="css"] { font-family: "Inter","Segoe UI",system-ui,-apple-system,sans-serif; }
.stApp { background: __bg__; color: __text__; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.4rem; max-width: 1400px; }
[data-testid="stMain"] p, [data-testid="stMain"] label, [data-testid="stMain"] span,
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3,
[data-testid="stMain"] li { color: __text__; }
[data-testid="stMain"] [data-testid="stCaptionContainer"] * { color: __muted__; }

/* Sidebar (always dark navy) */
section[data-testid="stSidebar"] { background: __sidebar__; border-right: 1px solid #16294a; }
section[data-testid="stSidebar"] * { color: #C9D4E3; }
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] { border-radius: 6px; padding: .45rem .6rem; }
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover { background: rgba(255,255,255,.07); }
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"] { background: rgba(43,179,191,.18); }
section[data-testid="stSidebar"] a[aria-current="page"] * { color: #FFFFFF; font-weight: 600; }
.fti-brand { display:flex; align-items:center; gap:.6rem; padding:.4rem .2rem 1rem .2rem; }
.fti-logo { width:34px; height:34px; border-radius:7px; background:#2BB3BF; color:#07111F !important;
            font-weight:800; display:flex; align-items:center; justify-content:center; letter-spacing:.5px; }
.fti-brand-name { font-weight:700; color:#FFFFFF !important; line-height:1.1; font-size:.95rem; }
.fti-brand-sub { font-size:.7rem; color:#8FA3BD !important; }
.fti-nav-soon { padding:.45rem .6rem; font-size:.88rem; opacity:.4; }

/* Panels (st.container(key="panel_*")) */
div[class*="st-key-panel_"] { background: __panel__; border: 1px solid __border__; border-radius: 8px;
                              padding: 1rem 1.1rem; box-shadow: 0 1px 2px rgba(0,0,0,.05); }
.fti-panel-title { font-size:.95rem; font-weight:600; margin:0 0 .15rem 0; color:__text__; }
.fti-panel-sub { font-size:.78rem; color:__muted__; margin-bottom:.4rem; }

/* Header */
.fti-title { font-size:1.55rem; font-weight:700; margin:0; color:__text__; }
.fti-desc  { font-size:.9rem; color:__muted__; margin:.15rem 0 .9rem 0; }

/* KPI cards */
.fti-card { background:__panel__; border:1px solid __border__; border-radius:8px; padding:.85rem 1rem;
            box-shadow:0 1px 2px rgba(0,0,0,.05); min-height:104px; }
.fti-card-label { font-size:.74rem; text-transform:uppercase; letter-spacing:.05em; color:__muted__; font-weight:600; }
.fti-card-value { font-size:1.7rem; font-weight:700; color:__text__; margin:.15rem 0; }
.fti-card-sub { font-size:.76rem; color:__muted__; }
.fti-card.accent-fraud .fti-card-value { color:__fraud__; }
.fti-card.accent-accent .fti-card-value { color:__accent__; }

/* Chips */
.fti-chip { display:inline-block; padding:.1rem .55rem; border-radius:999px; font-size:.72rem; font-weight:600; border:1px solid; }
.fti-chip.fraud  { color:__fraud__;  border-color:__fraud__;  background: color-mix(in srgb, __fraud__ 12%, transparent); }
.fti-chip.review { color:__review__; border-color:__review__; background: color-mix(in srgb, __review__ 12%, transparent); }
.fti-chip.legit  { color:__legit__;  border-color:__legit__;  background: color-mix(in srgb, __legit__ 12%, transparent); }
.fti-chip.muted  { color:__muted__;  border-color:__border__; }

/* Table rows */
.fti-th { font-size:.72rem; text-transform:uppercase; letter-spacing:.05em; color:__muted__; font-weight:600; }
.fti-td { font-size:.85rem; color:__text__; padding:.25rem 0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.fti-mono { font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace; font-size:.8rem; }
.fti-hr { border:none; border-top:1px solid __border__; margin:.2rem 0; }

/* Inputs & buttons */
[data-testid="stMain"] [data-baseweb="input"], [data-testid="stMain"] [data-baseweb="select"] > div,
[data-testid="stMain"] [data-baseweb="base-input"] { background: __input__ !important; border-color: __border__ !important; }
[data-testid="stMain"] input { color: __text__ !important; }
[data-baseweb="popover"] ul, [data-baseweb="popover"] [data-baseweb="calendar"] { background: __panel__ !important; color: __text__ !important; }
[data-testid="stMain"] .stButton > button { background: __panel__; color: __text__; border:1px solid __border__; border-radius:6px; }
[data-testid="stMain"] .stButton > button:hover { border-color: __accent__; color: __accent__; }
[data-testid="stMain"] .stButton > button[kind="primary"] { background: __accent__; color:#fff; border-color:__accent__; }
hr { border-color: __border__; }
.js-plotly-plot .modebar { display: none !important; }
</style>
"""

def tokens() -> dict:
    return TOKENS[st.session_state.get("theme", "light")]

def apply_theme():
    css = CSS
    for k, v in tokens().items():
        css = css.replace(f"__{k}__", v)
    st.markdown(css, unsafe_allow_html=True)