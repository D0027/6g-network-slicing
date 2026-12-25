"""Fonts, CSS, header and the Plotly template of the Delta app."""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

from . import palette as P

FONTS = "https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Figtree:wght@400;500;600&display=swap"

CSS = f"""
<style>
@import url('{FONTS}');
:root {{
  --ink:{P.INK}; --ink2:{P.INK2}; --text:{P.TEXT}; --muted:{P.MUTED}; --line:rgba(232,241,242,.14);
  --mint:{P.MINT}; --coral:{P.CORAL}; --amber:{P.AMBER};
  --display:'Bricolage Grotesque','Trebuchet MS',system-ui,sans-serif;
  --body:'Figtree',system-ui,-apple-system,'Segoe UI',sans-serif;
}}
html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {{
  background:
    radial-gradient(1000px 520px at 90% -10%, rgba(46,230,200,.10) 0%, transparent 62%),
    radial-gradient(900px 560px at -8% 20%, rgba(91,200,255,.08) 0%, transparent 60%),
    linear-gradient(180deg, #04121a 0%, #05141b 55%, #061a22 100%) !important;
  color: var(--text); font-family: var(--body);
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stToolbar"], #MainMenu, footer {{ visibility: hidden; height: 0; }}
.block-container {{ max-width: 1240px; padding-top: 1.5rem; padding-bottom: 4rem; }}
h1, h2, h3, h4 {{ font-family: var(--display) !important; font-weight: 700 !important; letter-spacing: -.02em; color: var(--text); }}
h2 {{ font-size: 1.5rem !important; margin-top: 1.7rem; }}
h3 {{ font-size: 1.1rem !important; }}
p, li, label, span, div[data-testid="stMarkdownContainer"] {{ font-family: var(--body); }}
p, li {{ line-height: 1.62; }}
a {{ color: var(--mint); }}

.dl-head {{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:14px 36px; margin:0 0 4px; }}
.dl-brand {{ display:flex; align-items:center; gap:16px; }}
.dl-title {{ font-family: var(--display); font-weight:700; font-size:clamp(2.4rem,4.8vw,3.5rem); line-height:1; letter-spacing:-.045em; }}
.dl-sub {{ max-width:36rem; color:var(--muted); font-size:1.03rem; line-height:1.5; }}
.dl-mark path {{ fill:none; stroke-width:3.2; stroke-linecap:round; stroke-dasharray: 5 7; animation: dl-flow 2.6s linear infinite; }}
.dl-mark path.trunk {{ stroke:#e8f1f2; }}
@keyframes dl-flow {{ to {{ stroke-dashoffset: -24; }} }}
.dl-rule {{ height:1px; margin:14px 0 4px; background:linear-gradient(90deg, rgba(232,241,242,.0), rgba(232,241,242,.22), rgba(232,241,242,.0)); }}

[role="tablist"] {{ gap: 4px; border-bottom: 1px solid var(--line); }}
[data-testid="stTab"], button[data-baseweb="tab"] {{ background: transparent !important; padding: 10px 14px; }}
[data-testid="stTab"] p, button[data-baseweb="tab"] p {{ font-family: var(--display) !important; font-size: .86rem !important; color: var(--muted); font-weight: 500; }}
[data-testid="stTab"][aria-selected="true"] p, button[data-baseweb="tab"][aria-selected="true"] p {{ color: var(--text); }}
[data-testid="stTab"]:hover p {{ color: var(--text); }}
.react-aria-SelectionIndicator, div[data-baseweb="tab-highlight"] {{ background: linear-gradient(90deg, #2ee6c8, #5bc8ff) !important; height: 3px !important; border-radius: 3px; }}
div[data-baseweb="tab-border"] {{ background: transparent !important; }}
[role="tabpanel"] {{ padding-top: 1.1rem; animation: dl-in .45s ease both; }}
@keyframes dl-in {{ from {{ opacity: 0; transform: translateY(4px); }} to {{ opacity: 1; transform: none; }} }}

.dl-note {{ border-left: 3px solid var(--mint); padding: 2px 0 2px 16px; margin: 10px 0 18px; max-width: 64rem; }}
.dl-note.warn {{ border-left-color: var(--amber); }}
.dl-note.bad {{ border-left-color: var(--coral); }}
.dl-cap {{ color: var(--muted); font-size: .92rem; }}
.dl-badge {{ display:inline-block; padding:5px 12px; border-radius:99px; font-size:.86rem; font-weight:500; border:1px solid currentColor; }}
.dl-badge.ok {{ color: var(--mint); background: rgba(107,227,161,.08); }}
.dl-badge.no {{ color: #ff8a7e; background: rgba(255,107,107,.09); }}

.dl-flow {{ display:grid; grid-template-columns:repeat(5,1fr); gap:0; margin:14px 0 8px; }}
.dl-step {{ position:relative; padding:14px 14px 16px 0; }}
.dl-step h4 {{ font-size:.95rem !important; margin:0 0 6px; }}
.dl-step p {{ font-size:.9rem; color:var(--muted); margin:0; line-height:1.5; }}
.dl-step::after {{ content:""; position:absolute; top:0; left:0; right:0; height:3px; border-radius:3px; background:rgba(232,241,242,.12); }}
.dl-step::before {{ content:""; position:absolute; top:0; left:0; width:34%; height:3px; border-radius:3px; z-index:1;
  background:linear-gradient(90deg, transparent, #2ee6c8, transparent); animation: dl-run 3.6s linear infinite; animation-delay: var(--d,0s); }}
@keyframes dl-run {{ from {{ transform: translateX(-60%); opacity:0; }} 15% {{ opacity:1; }} 85% {{ opacity:1; }} to {{ transform: translateX(300%); opacity:0; }} }}
@media (max-width: 900px) {{ .dl-flow {{ grid-template-columns:1fr; }} }}
@media (prefers-reduced-motion: reduce) {{ .dl-mark path, .dl-step::before, [role="tabpanel"] {{ animation: none; }} }}

.stButton > button {{ border-radius: 999px; border: 1px solid var(--line); background: rgba(232,241,242,.05); color: var(--text); font-family: var(--body); font-weight: 500; }}
.stButton > button:hover {{ border-color: var(--mint); color: var(--mint); }}
[data-testid="stDataFrame"] {{ border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }}
</style>
"""


def header_html() -> str:
    cols = P.SLICE_COLORS
    branches = [(0, 4), (1, 18), (2, 32), (3, 46), (4, 60)]
    paths = "".join(
        f'<path d="M6 32 C 30 32, 34 {y}, 64 {y}" stroke="{cols[i]}" style="animation-delay:{i * -0.4}s"/>' for i, y in [(0, 6), (1, 19), (2, 32), (3, 45), (4, 58)])
    mark = f'<svg class="dl-mark" width="64" height="64" viewBox="0 0 70 64" aria-hidden="true"><path class="trunk" d="M0 32 H8"/>{paths}</svg>'
    return f"""
<div class="dl-head">
  <div class="dl-brand">{mark}<div class="dl-title">Delta</div></div>
  <div class="dl-sub">One 6G carrier, five customers: a surgeon, a car, a gamer, a sensor swarm and a movie. A model predicts how late their packets will be, and the spectrum is re-split every second.</div>
</div>
<div class="dl-rule" aria-hidden="true"></div>
"""


def plotly_template() -> go.layout.Template:
    t = go.layout.Template()
    t.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Figtree, system-ui, sans-serif", color=P.TEXT, size=13),
        colorway=[P.ALLOCATORS["AI allocator"][1], "#5bc8ff", P.AMBER, "#b79cff", P.CORAL, P.MINT],
        xaxis=dict(gridcolor="rgba(232,241,242,.07)", zerolinecolor="rgba(232,241,242,.2)", linecolor="rgba(232,241,242,.2)"),
        yaxis=dict(gridcolor="rgba(232,241,242,.07)", zerolinecolor="rgba(232,241,242,.2)", linecolor="rgba(232,241,242,.2)"),
        hoverlabel=dict(bgcolor=P.INK2, bordercolor="rgba(232,241,242,.3)", font=dict(family="Figtree, sans-serif", color=P.TEXT)),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=10, r=10, t=36, b=10),
    )
    return t


pio.templates["delta"] = plotly_template()
pio.templates.default = "delta"
