"""Delta · AI-native 6G network slicing: latency predictor + resource allocator (Streamlit app)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src import charts, data, hero, lab, palette as P, theme, widgets

st.set_page_config(page_title="Delta · 6G network slicing", page_icon="🔀", layout="wide", initial_sidebar_state="collapsed")
st.markdown(theme.CSS, unsafe_allow_html=True)
st.markdown(theme.header_html(), unsafe_allow_html=True)

R = data.results()
AR = data.allocator_results()
PEN = R["penalty"]
PAIR = R["paired_vs_ai"]
SAVE = R["spectrum_saving"]
AI, ANA, PRI, LRN, ORC = "AI allocator", "Analytic M/G/1 + DP", "Strict priority", "Learned latency, last load", "Oracle"
BUDGET_NOTE = "Weights are assumptions"


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def note(text: str, kind: str = ""):
    st.markdown(f'<div class="dl-note {kind}">{text}</div>', unsafe_allow_html=True)


def embed(html: str, height: int):
    """st.iframe on current Streamlit, components.html on older ones."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:  # pragma: no cover
        components.html(html, height=height)


def readouts(items, height=150, animate=True):
    embed(widgets.readouts_html(items, animate), height)


@st.cache_data(show_spinner=False)
def hero_page(e: int) -> str:
    return hero.html(e=e)


@st.cache_data(show_spinner=False)
def run_bench(load: tuple, shift: float, bw: float, storm: bool, seed: int):
    return lab.workbench(load, shift, bw, storm, seed)


tabs = st.tabs(["The delta", "Scoreboard", "Latency lab", "Workbench", "Storms", "Spectrum", "How it works"])

# ═══════════════════════════════════════════════════════════════════════════
#  1 · The delta
# ═══════════════════════════════════════════════════════════════════════════
with tabs[0]:
    c1, c2 = st.columns([1, 3])
    with c1:
        scen = st.selectbox("Scenario (5 minutes of unseen traffic)", list(range(data.n_scenarios())), format_func=lambda i: f"Scenario {i + 1}", index=0)
    with c2:
        st.markdown('<p class="dl-cap" style="margin-top:1.9rem">The top bar is the carrier cut into 50 units. Each lane is one customer; its thickness is the share it gets this second. '
                    'Dots are packets, red ones missed the SLA. Switch allocators, compare two on the same traffic, or jump to a moment.</p>', unsafe_allow_html=True)
    embed(hero_page(scen), 830)
    st.markdown('<p class="dl-cap">Everything on the canvas comes from the saved simulation of this scenario. Keys: space plays or pauses, arrows step, 1 to 7 pick an allocator.</p>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
#  2 · Scoreboard
# ═══════════════════════════════════════════════════════════════════════════
with tabs[1]:
    pa, pr = PAIR[ANA], PAIR[PRI]
    readouts([
        dict(value=pa["rel"], decimals=0, unit="%", label="less SLA penalty than the best classical method", note=f"the M/G/1 formula with the same exact optimiser; better in {pa['wins']} of {pa['n']} scenarios", tone="good"),
        dict(value=pr["rel"], decimals=0, unit="%", label="less than strict priority", note="the usual operator rule of thumb", tone="good"),
        dict(value=SAVE[PRI]["saving_pct"], decimals=0, unit="%", label="of the spectrum saved", note="the AI allocator matches strict priority's best result with 73% of the carrier", tone="good"),
        dict(value=100 * (PEN[AI] - PEN[ORC]) / PEN[AI], decimals=0, unit="%", label="of the penalty still above the oracle", note="room left: the oracle sees the real outcome of every split", tone="warn"),
    ], height=175)

    ai_row, an_row = AR.loc[AI], AR.loc[ANA]
    ev = data.event_violation()
    note(f"<b>The headline:</b> over 30 unseen five-minute scenarios the AI allocator's weighted SLA penalty is {PEN[AI]:,.0f}, against {PEN[ANA]:,.0f} for the analytic method, "
         f"{PEN[PRI]:,.0f} for strict priority and {PEN['Equal split']:,.0f} for an equal split. The oracle reaches {PEN[ORC]:,.0f}.")
    note(f"<b>Where it is not better.</b> On the surgery slice the analytic method is slightly safer ({an_row['Surgery viol %']:.2f}% of packets late against {ai_row['Surgery viol %']:.2f}%): the AI accepts a sliver of surgery risk to cut VR, IoT and streaming misses. "
         f"During VR flash crowds strict priority beats it ({ev.loc[PRI].iloc[1]:.1f}% late against {ev.loc[AI].iloc[1]:.1f}%). Streaming is the slice that gives way: {ai_row['Streaming viol %']:.0f}% late, because the penalty weights make it the cheapest to sacrifice.", "warn")
    note(f"<b>What decides the ranking.</b> The learned latency predictor alone ({PEN[LRN]:,.0f}) is already far ahead of the formula ({PEN[ANA]:,.0f}). Adding the forecaster takes it from {PEN[LRN]:,.0f} to {PEN[AI]:,.0f}. "
         f"Giving the same forecast to the formula only gets {PEN['Analytic + forecast']:,.0f}: the forecast helps most when the latency model is accurate enough to use it.")

    st.markdown("## Penalty by allocator")
    show(charts.penalty_bars())
    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.markdown("## Who misses which SLA")
        st.markdown('<p class="dl-cap">Share of packets that were late, per slice. Colour is on a square-root scale so small values stay visible.</p>', unsafe_allow_html=True)
        show(charts.violation_heat())
    with c2:
        st.markdown("## How sure are we")
        st.markdown('<p class="dl-cap">Penalty reduction of the AI allocator against each alternative, over the same 30 scenarios, with a 95% bootstrap interval.</p>', unsafe_allow_html=True)
        show(charts.gains())
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("## Stress tests")
        st.markdown('<p class="dl-cap">More traffic and a worse channel. The forecaster is re-run, nothing is re-tuned.</p>', unsafe_allow_html=True)
        show(charts.stress())
    with c4:
        st.markdown("## Three unseen scenario sets")
        st.markdown('<p class="dl-cap">Fresh random scenarios from new seeds, same trained models and settings.</p>', unsafe_allow_html=True)
        show(charts.unseen())
    st.markdown("## Full table")
    tbl = AR.copy(); tbl.index = [data.SHORT.get(i, i) for i in tbl.index]
    st.dataframe(tbl.round(2), width="stretch")

# ═══════════════════════════════════════════════════════════════════════════
#  3 · Latency lab
# ═══════════════════════════════════════════════════════════════════════════
with tabs[2]:
    lm = data.table("latency_predictor_metrics.csv").set_index("model")
    g, f_ = lm.loc["Gradient boosting (free)"], lm.loc["M/G/1 formula"]
    readouts([
        dict(value=g["violation MAE (pp)"], decimals=1, unit="pp", label="average error in the share of late packets (most accurate learned model)", note=f"the M/G/1 formula is off by {f_['violation MAE (pp)']:.1f} pp", tone="good"),
        dict(value=g["breach AUC"], decimals=3, label="at telling which splits break an SLA (AUC)", note=f"formula: {f_['breach AUC']:.3f}", tone="good"),
        dict(value=g["p99 within ×1.5"], decimals=0, unit="%", label="of p99 predictions within ×1.5 of the truth", note=f"formula: {f_['p99 within ×1.5']:.0f}%"),
    ], height=160)
    st.markdown("Every second the allocator asks one question per slice: **if this slice gets share *a*, how late will its packets be?** "
                "A queueing formula answers it from average load. The learned model answers it from the load, the channel and the backlog already in the queue, and it was trained on the twin's own answers to millions of 'what if' splits.")
    show(charts.latency_models())
    nm = R["nonmonotone_pct"]
    mono = lm.loc["Gradient boosting (monotone in share)"]
    note(f"<b>A trap worth knowing about.</b> The most accurate model ({g['violation MAE (pp)']:.1f} pp) sometimes predicts that giving a slice <i>less</i> spectrum helps ({nm['free']:.0f}% of the curves tested). An optimiser would exploit that. "
         f"Two fixes were compared in closed loop on the validation scenarios: a monotone constraint on the share ({mono['violation MAE (pp)']:.1f} pp error) and a monotone repair of the free model. "
         f"The allocator uses the one that won there: <b>{R['tuned']['ai']['kind']}</b>.", "warn")

    st.markdown("## Browse the curves")
    z = np.load(data.ART / "latency_curves_demo.npz")
    sl_names = data.slice_names()
    cA, cB = st.columns([1, 2])
    with cA:
        pick = st.selectbox("Slice", list(range(5)), format_func=lambda i: sl_names[i], index=0)
    idxs = [i for i in range(len(z["s"])) if int(z["s"][i]) == pick]
    with cB:
        j = st.select_slider("Example (offered load and channel differ)", options=list(range(len(idxs))), value=0,
                             format_func=lambda k: f"{z['Lb'][idxs[k]] + z['Ls'][idxs[k]]:.0f} Mbps · {z['mu'][idxs[k]]:.0f} dB") if idxs else 0
    if idxs:
        show(charts.curves(idxs[j]))
        st.markdown('<p class="dl-cap">Each curve is a different way to answer the same question for one second of traffic. The twin is the truth; the learned model follows its knee, the formula places it in the wrong spot.</p>', unsafe_allow_html=True)
    else:
        st.info("No saved example for this slice. Pick another one.")

# ═══════════════════════════════════════════════════════════════════════════
#  4 · Workbench (live twin)
# ═══════════════════════════════════════════════════════════════════════════
LOADS = [("Surgery sessions", "surgery", 0, 6), ("VR players", "vr", 0, 20), ("Streaming users", "streaming", 0, 45), ("IoT devices (thousands)", "iot", 1, 40), ("Vehicles (V2X)", "v2x", 0, 40)]
st.session_state.setdefault("wb_seed", 1)

with tabs[3]:
    st.markdown("Build one second of traffic, split the carrier yourself, and see what the digital twin says. "
                "The twin simulates this second for **every** possible share and an exact optimiser finds the best split. That is the best any allocator could do for this exact second.")
    left, right = st.columns([1, 2.6], gap="large")
    with left:
        vals = {}
        for lab_, key, lo, hi in LOADS:
            vals[key] = st.slider(lab_, lo, hi, lab.DEFAULT_LOAD[key], key=f"wb_{key}")
        shift = st.slider("Channel quality vs normal (dB)", -6.0, 4.0, 0.0, 0.5, key="wb_shift")
        bw = st.slider("Share of the carrier available (%)", 60, 100, 85, 5, key="wb_bw") / 100
        storm = st.toggle("IoT report storm this second", key="wb_storm")
        if st.button("Re-roll the fading and arrivals", key="wb_reroll"):
            st.session_state["wb_seed"] += 1
        st.markdown("**Your split** (relative weights)")
        mine = [st.slider(n, 1, 10, 5, key=f"wb_mine_{i}") for i, n in enumerate(["Surgery", "VR", "Streaming", "IoT", "V2X"])]
    with right:
        load = (vals["surgery"], vals["vr"], vals["streaming"], vals["iot"], vals["v2x"])
        with st.spinner("Running the twin for every share"):
            res = run_bench(load, float(shift), float(bw), bool(storm), int(st.session_state["wb_seed"]))
        splits = {"You": lab.units_from_weights(mine), "Equal": np.full(5, 10), "Rule of thumb": lab.rule_units(res["offered"], res["mu"], bw), "Best possible": res["best"]}
        ev_ = {k: lab.evaluate(res, u) for k, u in splits.items()}
        tone = lambda p: "good" if p < 20 else ("warn" if p < 300 else "bad")
        readouts([dict(value=ev_[k]["penalty"], decimals=0, label=f"{k}: SLA penalty", note=f"{int(np.sum(ev_[k]['viol'] > 0.01))} of 5 slices miss their SLA", tone=tone(ev_[k]["penalty"])) for k in splits], height=170, animate=False)
        show(charts.lab_split({k: [int(x) for x in v["units"]] for k, v in ev_.items()}))
        show(charts.lab_curves(res, {k: [int(x) for x in v["units"]] for k, v in ev_.items()}))
        t = pd.DataFrame({k: (100 * v["viol"]).round(1) for k, v in ev_.items()}, index=["Surgery", "VR", "Streaming", "IoT", "V2X"])
        st.markdown("**Packets late (%) per slice**")
        st.dataframe(t, width="stretch")
        st.markdown('<p class="dl-cap">Each curve shows how the share of late packets falls as a slice gets more spectrum, for the traffic you built. Markers show where each split puts it. '
                    'The knee of the curve is the whole problem: a few percent too little and the slice collapses; a few percent too much is spectrum taken from someone else.</p>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
#  5 · Storms
# ═══════════════════════════════════════════════════════════════════════════
with tabs[4]:
    fc = data.table("forecaster_metrics.csv").set_index("model")
    g_, p_ = fc.loc["Gradient boosting (ours)"], fc.loc["Persistence"]
    fe = R["forecaster"]["error_vs_persistence_pct"]
    readouts([
        dict(value=fe["storms"], decimals=0, unit="%", label="smaller error on IoT storms than 'repeat the last value'", note="storms come every 30 s, so they can be seen coming", tone="good"),
        dict(value=fe["ramps"], decimals=0, unit="%", label="smaller error when load jumps", note="flash crowds and session starts", tone="good"),
        dict(value=fe["all"], decimals=0, unit="%", label="smaller error overall", note="a modest, honest gain"),
    ], height=170)
    st.markdown("The IoT slice sends nothing for most of a minute, then thousands of reports at once. A controller that looks at the last second sees an empty slice and gives it almost no spectrum, "
                "then the storm hits. The forecaster has seen the previous storm 30 seconds earlier.")
    show(charts.forecaster())
    st.markdown("## Who prepares for an event?")
    st.markdown('<p class="dl-cap">Share of packets that were late during three kinds of events, averaged over all 30 test scenarios.</p>', unsafe_allow_html=True)
    show(charts.events())
    evt = data.event_violation()
    storm_col = evt.columns[0]
    note(f"<b>Reading it honestly.</b> During IoT storms the AI allocator has {evt.loc[AI, storm_col]:.1f}% of packets late, against {evt.loc[ANA, storm_col]:.1f}% for the analytic method and {evt.loc[PRI, storm_col]:.1f}% for strict priority. "
         f"The equal split scores {evt.loc['Equal split', storm_col]:.1f}% only because it hands the IoT slice 20% of the carrier all the time, which costs it everywhere else. "
         f"For VR flash crowds the AI allocator ({evt.loc[AI].iloc[1]:.1f}%) is behind strict priority ({evt.loc[PRI].iloc[1]:.1f}%).", "warn")
    st.markdown("## Watch one storm")
    cS, cT = st.columns([1, 3])
    with cS:
        e_s = st.selectbox("Scenario ", list(range(data.n_scenarios())), format_func=lambda i: f"Scenario {i + 1}", index=0, key="storm_scen")
    show(charts.storm_zoom(e_s))
    st.markdown('<p class="dl-cap">The dotted line is the storm second. A prepared allocator raises the IoT share <i>for</i> that second (the choice is made one second earlier). A reactive one only reacts in the second after.</p>', unsafe_allow_html=True)
    cu, cv = st.columns([1, 3])
    with cu:
        who = st.selectbox("Allocation over the whole scenario", [AI, ANA, PRI, "Equal split", ORC], format_func=lambda n: data.SHORT[n], index=0)
    show(charts.alloc_stack(e_s, who))

# ═══════════════════════════════════════════════════════════════════════════
#  6 · Spectrum
# ═══════════════════════════════════════════════════════════════════════════
with tabs[5]:
    sp, sa = SAVE[PRI], SAVE[ANA]
    readouts([
        dict(value=100 * sp["ai_bw"], decimals=0, unit="%", label="of the carrier is enough for the AI allocator", note="to match what strict priority gets from the whole carrier", tone="good"),
        dict(value=sp["saving_pct"], decimals=0, unit="%", label="spectrum saved against strict priority", tone="good"),
        dict(value=sa["saving_pct"], decimals=0, unit="%", label="saved against the analytic method", note="a smaller margin, since it is already a good optimiser", tone="warn"),
    ], height=170)
    st.markdown("Spectrum is the expensive part of a network. Instead of asking how many packets are late at a fixed carrier, this asks the reverse: **how little spectrum does each allocator need to hit the same penalty?**")
    show(charts.spectrum())
    st.markdown("## What that is worth")
    k1, k2 = st.columns(2)
    mhz = k1.slider("Carrier per cell (MHz)", 20, 400, 100, step=10)
    cells = k2.slider("Cells in the network", 1, 2000, 100, step=1)
    freed = mhz * sp["saving_pct"] / 100
    readouts([
        dict(value=freed, decimals=1, unit="MHz", label="freed per cell", note="at the same penalty as strict priority on the full carrier"),
        dict(value=freed * cells, decimals=0, unit="MHz", label=f"freed across {cells:,} cells", note="available for another service, another operator's slice, or deferred purchases"),
    ], height=150, animate=False)
    note("This is capacity in simulation, not a price. Real spectrum value depends on the band, the licence and the market, so the page stops at megahertz. "
         "The saving is largest against rule-of-thumb allocation and smaller against a good analytic baseline.", "warn")

# ═══════════════════════════════════════════════════════════════════════════
#  7 · How it works
# ═══════════════════════════════════════════════════════════════════════════
with tabs[6]:
    st.markdown("""
<div class="dl-flow">
  <div class="dl-step" style="--d:0s"><h4>A digital twin of one cell</h4><p>1 ms steps, fading, HARQ, video frames at 30 and 90 fps, IoT storms, FIFO queues that carry over from second to second.</p></div>
  <div class="dl-step" style="--d:.7s"><h4>Forecast the next second</h4><p>Gradient boosting predicts each slice's load and channel from the last 32 seconds.</p></div>
  <div class="dl-step" style="--d:1.4s"><h4>Predict the lateness</h4><p>A second model predicts the share of late packets and the p99 delay for any share of the carrier.</p></div>
  <div class="dl-step" style="--d:2.1s"><h4>Solve for the split</h4><p>An exact dynamic programme picks the best split of 50 units, weighing the five slices by how much a late packet costs.</p></div>
  <div class="dl-step" style="--d:2.8s"><h4>Measure fairly</h4><p>Every allocator sees identical traffic and fading. Settings are tuned on validation scenarios, results come from 30 unseen ones.</p></div>
</div>
""", unsafe_allow_html=True)
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("### The five customers")
        rows = pd.DataFrame({"Slice": data.slice_names(), "SLA (ms)": data.sla(), "Penalty weight": data.weights()}).set_index("Slice")
        st.dataframe(rows, width="stretch")
        st.markdown("The weights say how much a late packet costs. They are **assumptions**, not measurements: a missed surgical packet is judged 50 times worse than a late video chunk. "
                    "Changing them changes the exact numbers, and the Workbench tab lets you see the trade-off directly.")
        st.markdown("### Why the optimiser is exact")
        st.markdown("Slices only interact through the budget: the shares must add up to the whole carrier. Given a cost curve per slice, the best split is a small dynamic programme over 5 slices and 50 units, solved to the optimum every second. "
                    "So every difference between allocators comes from the quality of the cost curves, which is a clean test of the forecaster and the latency model.")
    with b:
        st.markdown("### What this project does not claim")
        st.markdown(
            "- **The traffic is simulated.** The value is the method, the baselines and the twin. Real operator traces would be the next test.\n"
            "- **The weights and SLAs are assumptions**, and the carrier is made tight on purpose (85% available).\n"
            "- **Slices are independent given their share.** No interference between slices, one cell, one carrier, FIFO queues.\n"
            "- **The oracle is the best split on a 2%-granular grid**, not a global optimum, and it sees the true outcome of this second only.\n"
            "- **Streaming gives way.** With these weights it is the cheapest slice to sacrifice, and it misses its SLA about one second in five.\n"
            "- **The latency model files** in `artifacts/models` were trained on Kaggle's scikit-learn version and may not load on another one. The app does not need them: it uses saved traces and the live twin.")
        st.markdown("### Run it yourself")
        st.code("pip install -r requirements.txt\nstreamlit run app.py\n\n# optional: compile the twin for speed\npip install numba\n\npython tests/test_twin.py\npython tests/test_app.py", language="bash")
        st.markdown("The notebook in `notebooks/` regenerates every file in `artifacts/`.")

st.markdown('<p class="dl-cap" style="margin-top:2.2rem">Project 2 of the 6G + AI series. All traffic and latency figures come from a simulation with documented assumptions.</p>', unsafe_allow_html=True)
