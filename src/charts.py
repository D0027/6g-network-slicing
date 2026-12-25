"""Plotly figures. Every number comes from the saved artifacts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import data, palette as P
from . import theme  # noqa: F401  (registers the template)

MAIN = ["Equal split", "Best static split", "Strict priority", "Analytic M/G/1 + DP", "Learned latency, last load", "AI allocator", "Oracle"]
COL = {k: v[1] for k, v in P.ALLOCATORS.items()}
COL["Analytic + forecast"] = "#a07fa0"
SHORT = data.SHORT
SNAMES = ["Surgery", "VR", "Streaming", "IoT", "V2X"]


def _fig(h=380, **kw):
    f = go.Figure(); f.update_layout(height=h, **kw); return f


def penalty_bars() -> go.Figure:
    t = data.allocator_results()["weighted penalty"]
    names = sorted(MAIN, key=lambda n: -t[n])
    f = _fig(380)
    f.add_trace(go.Bar(y=[SHORT[n] for n in names], x=[t[n] for n in names], orientation="h", marker_color=[COL[n] for n in names],
                       text=[f"{t[n]:,.0f}" for n in names], textposition="outside", cliponaxis=False,
                       hovertemplate="%{y}: %{x:,.1f}<extra></extra>"))
    f.update_xaxes(title="Weighted SLA penalty on 30 unseen scenarios (lower is better)")
    f.update_layout(margin=dict(l=10, r=50, t=20, b=10))
    return f


def violation_heat() -> go.Figure:
    r = data.allocator_results()
    cols = [f"{s} viol %" for s in SNAMES]
    z = r.loc[MAIN, cols].values
    f = _fig(400)
    f.add_trace(go.Heatmap(z=np.sqrt(z), x=SNAMES, y=[SHORT[n] for n in MAIN], text=[[f"{v:.1f}" for v in row] for row in z], texttemplate="%{text}",
                           colorscale=[[0, "#0a2630"], [0.35, "#2f6f76"], [0.7, "#e0a15a"], [1, "#ff6b6b"]], zmin=0, zmax=10, showscale=False,
                           hovertemplate="%{y} · %{x}: %{text}% of packets late<extra></extra>"))
    f.update_yaxes(autorange="reversed")
    f.update_layout(margin=dict(l=10, r=10, t=10, b=10))
    return f


def gains() -> go.Figure:
    R = data.results(); pen = R["penalty"]
    order = ["Equal split", "Best static split", "Strict priority", "Analytic M/G/1 + DP", "Learned latency, last load", "Analytic + forecast"]
    f = _fig(330)
    for n in order:
        p = R["paired_vs_ai"][n]; base = pen[n]
        f.add_trace(go.Scatter(x=[100 * p["mean_gain"] / base], y=[SHORT[n]], mode="markers", marker=dict(size=13, color=COL[n], line=dict(color=P.INK, width=2)),
                               error_x=dict(type="data", symmetric=False, array=[100 * (p["hi"] - p["mean_gain"]) / base], arrayminus=[100 * (p["mean_gain"] - p["lo"]) / base], color=COL[n], thickness=2.4, width=6),
                               customdata=[[p["wins"], p["n"]]], hovertemplate="AI cuts the penalty by %{x:.0f}%<br>better in %{customdata[0]} of %{customdata[1]} scenarios<extra></extra>", showlegend=False))
    f.add_vline(x=0, line=dict(color="rgba(232,241,242,.4)", width=1))
    f.update_xaxes(title="How much less penalty the AI allocator has (%, with 95% interval)", range=[0, 100])
    f.update_yaxes(autorange="reversed")
    f.update_layout(margin=dict(l=10, r=10, t=10, b=10))
    return f


def stress() -> go.Figure:
    d = data.table("stress_tests.csv")
    order = ["traffic ×0.8", "traffic ×1.0", "traffic ×1.2", "traffic ×1.4", "channel −3 dB"]
    f = _fig(360)
    for n in ["Equal split", "Strict priority", "Analytic M/G/1 + DP", "AI allocator"]:
        s = d[d.allocator == n].set_index("condition").loc[order]
        f.add_trace(go.Bar(x=order, y=s.penalty, name=SHORT[n], marker_color=COL[n], hovertemplate="%{x}: %{y:,.0f}<extra>" + SHORT[n] + "</extra>"))
    f.update_layout(barmode="group", yaxis_type="log", margin=dict(l=10, r=10, t=36, b=10))
    f.update_yaxes(title="Weighted penalty (log)", tickvals=[100, 300, 1000, 3000], ticktext=["100", "300", "1,000", "3,000"])
    return f


def unseen() -> go.Figure:
    d = data.table("unseen_sets.csv"); d = d[~d.allocator.str.startswith("AI gain")]
    f = _fig(360)
    for n in ["Strict priority", "Analytic M/G/1 + DP", "Learned latency, last load", "AI allocator"]:
        s = d[d.allocator == n]
        f.add_trace(go.Bar(x=s.set, y=s.penalty, name=SHORT[n], marker_color=COL[n]))
    f.update_layout(barmode="group", margin=dict(l=10, r=10, t=36, b=10)); f.update_yaxes(title="Weighted penalty")
    return f


def spectrum() -> go.Figure:
    d = data.table("spectrum_sweep.csv"); R = data.results()["spectrum_saving"]
    f = _fig(400)
    for n in ["Strict priority", "Analytic M/G/1 + DP", "AI allocator"]:
        s = d[d.allocator == n].sort_values("bw")
        f.add_trace(go.Scatter(x=100 * s.bw, y=s.penalty, mode="lines+markers", name=SHORT[n], line=dict(color=COL[n], width=4 if n == "AI allocator" else 2.2), marker=dict(size=8)))
    tgt = R["Strict priority"]["target"]
    f.add_hline(y=tgt, line=dict(color=P.AMBER, dash="dash", width=1.2), annotation_text="what Strict priority achieves with the whole carrier", annotation_font_color=P.AMBER, annotation_position="top right")
    f.add_vline(x=100 * R["Strict priority"]["ai_bw"], line=dict(color=COL["AI allocator"], dash="dot", width=1.4))
    f.update_yaxes(type="log", title="Weighted penalty (log)"); f.update_xaxes(title="Share of the 100 MHz carrier made available [%]")
    return f


def forecaster() -> go.Figure:
    d = data.table("forecaster_metrics.csv").set_index("model")
    cols = [("MAE all loads (Mbps)", "All seconds (Mbps)"), ("MAE on ramps (Mbps)", "When load jumps (Mbps)"), ("IoT storm (%)", "IoT storm error (%)")]
    f = make_subplots(rows=1, cols=3, horizontal_spacing=0.08, subplot_titles=[c[1] for c in cols])
    colors = ["#6b8186", "#8aa4a8", "#a9bbbe", "#c4a3b8", "#2ee6c8"]
    for i, (c, _) in enumerate(cols, start=1):
        f.add_trace(go.Bar(y=[m.replace(" (ours)", "") for m in d.index][::-1], x=d[c].values[::-1], orientation="h", marker_color=colors[::-1], showlegend=False,
                           text=[f"{v:.1f}" for v in d[c].values[::-1]], textposition="outside", cliponaxis=False), row=1, col=i)
    for i in (2, 3):
        f.update_yaxes(showticklabels=False, row=1, col=i)
    f.update_layout(height=340, margin=dict(l=10, r=40, t=40, b=10))
    for a in f.layout.annotations: a.update(font=dict(size=13, color=P.MUTED))
    return f


def latency_models() -> go.Figure:
    d = data.table("latency_predictor_metrics.csv").set_index("model")
    colors = ["#6b8186", "#8aa4a8", "#5bc8ff", "#2ee6c8"]
    f = make_subplots(rows=1, cols=3, horizontal_spacing=0.08, subplot_titles=["Error in late-packet share (pp)", "Spots SLA breaches (AUC)", "p99 within ×1.5 of truth (%)"])
    for i, c in enumerate(["violation MAE (pp)", "breach AUC", "p99 within ×1.5"], start=1):
        f.add_trace(go.Bar(y=list(d.index)[::-1], x=d[c].values[::-1], orientation="h", marker_color=colors[::-1], showlegend=False,
                           text=[f"{v:.2f}" if c == "breach AUC" else f"{v:.1f}" for v in d[c].values[::-1]], textposition="outside", cliponaxis=False), row=1, col=i)
    f.update_xaxes(range=[0.8, 1.02], row=1, col=2)
    for i in (2, 3):
        f.update_yaxes(showticklabels=False, row=1, col=i)
    f.update_layout(height=340, margin=dict(l=10, r=40, t=40, b=10))
    for a in f.layout.annotations: a.update(font=dict(size=13, color=P.MUTED))
    return f


def curves(i: int) -> go.Figure:
    z = np.load(data.ART / "latency_curves_demo.npz")
    a = z["a"] * 100; s = int(z["s"][i]); sla = data.sla()[s]
    f = make_subplots(rows=1, cols=2, horizontal_spacing=0.1, subplot_titles=["Packets late (%)", "p99 delay (ms, log)"])
    for k, (nm, key, col, dash) in enumerate([("Digital twin (truth)", "true", P.SLICE_COLORS[s], "solid"), ("Learned model", "pred", "#2ee6c8", "dot"), ("M/G/1 formula", "ana", "#93acb0", "dash")]):
        f.add_trace(go.Scatter(x=a, y=100 * z[f"{key}_v"][i], mode="lines", name=nm, line=dict(color=col, width=3.2 if k < 2 else 2, dash=dash)), row=1, col=1)
        f.add_trace(go.Scatter(x=a, y=np.maximum(z[f"{key}_p"][i], 0.5), mode="lines", name=nm, line=dict(color=col, width=3.2 if k < 2 else 2, dash=dash), showlegend=False), row=1, col=2)
    f.add_trace(go.Scatter(x=[0, 60], y=[sla, sla], mode="lines", line=dict(color=P.AMBER, dash="dash", width=1.4), name=f"SLA {sla:g} ms"), row=1, col=2)
    f.update_yaxes(type="log", range=[0, 3.85], row=1, col=2)
    f.update_yaxes(range=[-2, 102], row=1, col=1)
    f.update_xaxes(title="Share of the carrier given to the slice (%)", range=[0, 60])
    f.update_layout(height=420, margin=dict(l=10, r=10, t=44, b=10), legend=dict(orientation="h", y=-0.22, x=0))
    for an in f.layout.annotations: an.update(font=dict(size=13, color=P.MUTED))
    return f


def events() -> go.Figure:
    d = data.event_violation()
    f = _fig(400)
    for n in MAIN:
        f.add_trace(go.Bar(x=[c.replace("\n", "<br>") for c in d.columns], y=d.loc[n].values, name=SHORT[n], marker_color=COL[n], hovertemplate="%{x}<br>" + SHORT[n] + ": %{y:.1f}% late<extra></extra>"))
    f.update_layout(barmode="group", margin=dict(l=10, r=10, t=40, b=10)); f.update_yaxes(title="Packets late during the event (%)")
    return f


def storm_zoom(e: int, names=None, half=12) -> go.Figure:
    tr = data.trace_data(); ks = np.where(tr["storm_frac"][e] > 0)[0]; ks = ks[(ks >= half) & (ks < tr["obs"].shape[2] - half)]
    k0 = int(ks[len(ks) // 2]); lo, hi = k0 - half, k0 + half
    f = make_subplots(rows=1, cols=2, horizontal_spacing=0.1, subplot_titles=["Spectrum given to IoT (%)", "IoT packets late (%)"])
    for n in (names or ["Strict priority", "Analytic M/G/1 + DP", "AI allocator", "Oracle"]):
        u, v, _, _ = data.alloc_arrays(n); x = np.arange(lo, hi)
        w = 4 if n == "AI allocator" else 2
        f.add_trace(go.Scatter(x=x, y=2 * u[e, lo:hi, 3], mode="lines+markers", name=SHORT[n], line=dict(color=COL[n], width=w), marker=dict(size=4)), row=1, col=1)
        f.add_trace(go.Scatter(x=x, y=100 * v[e, lo:hi, 3], mode="lines+markers", name=SHORT[n], line=dict(color=COL[n], width=w), marker=dict(size=4), showlegend=False), row=1, col=2)
    for c in (1, 2):
        f.add_vline(x=k0, line=dict(color=P.MINT, dash="dot", width=2), row=1, col=c)
    f.update_xaxes(title="second"); f.update_layout(height=400, margin=dict(l=10, r=10, t=44, b=10), legend=dict(orientation="h", y=-0.28, x=0))
    for a in f.layout.annotations: a.update(font=dict(size=13, color=P.MUTED))
    return f


def alloc_stack(e: int, name: str) -> go.Figure:
    u, _, _, _ = data.alloc_arrays(name); order = P.LANE_ORDER
    f = _fig(300)
    for s in order:
        f.add_trace(go.Scatter(x=np.arange(u.shape[1]), y=2 * u[e, :, s], mode="lines", stackgroup="a", name=SNAMES[s], line=dict(width=0.6, color=P.SLICE_COLORS[s]), fillcolor=P.SLICE_COLORS[s] + "cc"))
    f.update_yaxes(title="Share of the carrier (%)", range=[0, 100]); f.update_xaxes(title="second")
    f.update_layout(margin=dict(l=10, r=10, t=20, b=10))
    return f


# ── live workbench ──
def lab_curves(res: dict, splits: dict) -> go.Figure:
    from .lab import A_GRID
    f = make_subplots(rows=1, cols=5, horizontal_spacing=0.035, subplot_titles=SNAMES)
    mk = {"You": ("diamond", "#ffffff"), "Equal": ("square", "#8aa4a8"), "Rule of thumb": ("triangle-up", "#d98f6b"), "Best possible": ("star", "#2ee6c8")}
    for s in range(5):
        f.add_trace(go.Scatter(x=A_GRID * 100, y=100 * res["v"][s], mode="lines", line=dict(color=P.SLICE_COLORS[s], width=3), showlegend=False,
                               hovertemplate="share %{x:.0f}% → %{y:.1f}% late<extra></extra>"), row=1, col=s + 1)
        for nm, u in splits.items():
            f.add_trace(go.Scatter(x=[u[s] * 2], y=[100 * res["v"][s, u[s] - 1]], mode="markers", marker=dict(symbol=mk[nm][0], size=12, color=mk[nm][1], line=dict(color=P.INK, width=1.5)),
                                   name=nm, legendgroup=nm, showlegend=(s == 0)), row=1, col=s + 1)
    f.update_xaxes(range=[0, 60], title=None); f.update_yaxes(range=[-3, 103])
    f.update_yaxes(title="packets late (%)", row=1, col=1)
    for j in range(2, 6): f.update_yaxes(showticklabels=False, row=1, col=j)
    f.update_layout(height=330, margin=dict(l=10, r=10, t=60, b=10), legend=dict(y=1.22))
    for a in f.layout.annotations: a.update(font=dict(size=13, color=P.MUTED))
    return f


def lab_split(splits: dict) -> go.Figure:
    f = _fig(250)
    names = list(splits)[::-1]
    for s in P.LANE_ORDER:
        f.add_trace(go.Bar(y=names, x=[2 * splits[n][s] for n in names], orientation="h", name=SNAMES[s], marker_color=P.SLICE_COLORS[s],
                           text=[f"{splits[n][s]}" for n in names], textposition="inside", insidetextanchor="middle"))
    f.update_layout(barmode="stack", margin=dict(l=10, r=10, t=36, b=10)); f.update_xaxes(title="Share of the carrier (%) · numbers are resource units out of 50", range=[0, 100])
    return f


def impact_bars(rows: pd.DataFrame, col: str, title: str) -> go.Figure:
    f = _fig(300)
    f.add_trace(go.Bar(x=[SHORT[i] for i in rows.index], y=rows[col], marker_color=[COL[i] for i in rows.index], text=[f"{v:,.1f}" for v in rows[col]], textposition="outside", cliponaxis=False))
    f.update_yaxes(title=title, rangemode="tozero"); f.update_layout(margin=dict(l=10, r=10, t=30, b=10))
    return f
