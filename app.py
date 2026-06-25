"""
Robust Portfolios on a Probabilistic Computer
Team 60, Quantum Dice Trinity Challenge 2026.

A small end-to-end product around the Stage 3 method: the problem, the data, the method,
an interactive solver, and the validation. Deployed with the classical simulated-annealing
solver from Stage 2, because ORBIT may not live in a public repository. On the identical
QUBO, ORBIT matches this to within 0.2% of energy (see the report), so the stability
signal shown here is the one ORBIT produces on hardware.
"""
import math
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

import engine as E

st.set_page_config(page_title="Conviction | Robust Portfolios on a Probabilistic Computer",
                   layout="wide", initial_sidebar_state="expanded")

NAVY, TEAL, AMBER, RED, GREY = "#1f3a5f", "#2a9d8f", "#e9a23b", "#c1432e", "#9aa0a6"
INK = "#1f2933"
SECTOR_COLORS = ["#1f3a5f", "#2a9d8f", "#e9a23b", "#c1432e", "#6a7fb5", "#7d6f9e",
                 "#3d8c7f", "#b07d3a", "#5b8c5a", "#9a5b6e", "#4a6fa5"]

st.markdown(f"""
<style>
  .block-container {{padding-top: 2.0rem; padding-bottom: 2.5rem; max-width: 1200px;}}
  #MainMenu, footer {{visibility: hidden;}}
  h1, h2, h3 {{color: {NAVY}; letter-spacing: -0.2px;}}
  h1 {{font-size: 2.0rem;}}
  .lede {{color:#52606d; font-size:1.02rem; line-height:1.55;}}
  .rule {{height:3px;width:64px;background:{TEAL};border-radius:3px;margin:0.4rem 0 1.1rem 0;}}
  .note {{background:#eef6f4;border-left:4px solid {TEAL};padding:0.7rem 1rem;
          border-radius:6px;color:#26544c;font-size:0.9rem;line-height:1.5;}}
  .warn {{background:#fbf4e8;border-left:4px solid {AMBER};padding:0.7rem 1rem;
          border-radius:6px;color:#7a5a1e;font-size:0.9rem;line-height:1.5;}}
  .card {{background:#ffffff;border:1px solid #eceae3;border-radius:12px;
          padding:0.9rem 1.1rem;box-shadow:0 1px 2px rgba(0,0,0,0.03);height:100%;}}
  .card .lab {{color:#7b8794;font-size:0.76rem;text-transform:uppercase;letter-spacing:0.6px;}}
  .card .val {{color:{NAVY};font-size:1.5rem;font-weight:700;line-height:1.2;margin-top:2px;}}
  .card .sub {{color:#9aa0a6;font-size:0.78rem;margin-top:1px;}}
  .step {{background:#fff;border:1px solid #eceae3;border-radius:12px;padding:1rem 1.2rem;height:100%;}}
  .step .n {{color:{TEAL};font-weight:700;font-size:0.85rem;letter-spacing:0.5px;}}
  .step .t {{color:{NAVY};font-weight:700;font-size:1.02rem;margin:2px 0 4px 0;}}
  .step .d {{color:#52606d;font-size:0.9rem;line-height:1.45;}}
  .pill {{display:inline-block;padding:2px 9px;border-radius:999px;font-size:0.74rem;font-weight:600;}}
  .pill-hi {{background:#e2f1ee;color:#1f7a6b;}}
  .pill-lo {{background:#fbeedd;color:#b3781f;}}
  .stPlotlyChart {{border:1px solid #eceae3;border-radius:12px;background:#fff;padding:6px;}}
  .sidenote {{color:#9aa0a6;font-size:0.8rem;line-height:1.4;}}
  /* brand */
  .brand {{display:flex;align-items:center;gap:10px;margin:0 0 2px 2px;}}
  .brand-mark {{width:36px;height:36px;border-radius:10px;
     background:linear-gradient(135deg,{TEAL},{NAVY});display:flex;align-items:center;
     justify-content:center;color:#fff;font-size:1.05rem;font-weight:800;box-shadow:0 2px 6px rgba(31,58,95,0.25);}}
  .brand-name {{font-weight:800;color:{NAVY};font-size:1.25rem;line-height:1;letter-spacing:-0.4px;}}
  .brand-sub {{color:#7b8794;font-size:0.74rem;margin-top:4px;}}
  .navlabel {{color:#9aa0a6;font-size:0.7rem;letter-spacing:1.2px;text-transform:uppercase;margin:0.2rem 0 0.3rem 4px;}}
  /* nav radio -> menu */
  section[data-testid="stSidebar"] div[role="radiogroup"] {{gap:3px;}}
  section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
     display:flex;align-items:center;width:100%;padding:9px 12px;border-radius:9px;margin:0;
     cursor:pointer;color:#46535f;font-size:0.96rem;transition:all .12s ease;}}
  section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{background:#ecefe9;}}
  section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {{display:none !important;}}
  section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
     background:#e2f1ee;color:{NAVY};font-weight:600;box-shadow:inset 3px 0 0 {TEAL};}}
  /* overview contrast cards */
  .contrast {{border-radius:12px;padding:1.1rem 1.2rem;height:100%;}}
  .c-old {{background:#f3f2ee;border:1px solid #e6e3da;}}
  .c-new {{background:#eef6f4;border:1px solid #cfe6e0;}}
  .contrast .h {{font-size:0.76rem;text-transform:uppercase;letter-spacing:0.6px;font-weight:700;margin-bottom:6px;}}
  .c-old .h {{color:#8a8175;}}
  .c-new .h {{color:#1f7a6b;}}
  .contrast .big {{color:{NAVY};font-weight:700;font-size:1.05rem;margin-bottom:10px;line-height:1.3;}}
  .contrast .d {{color:#52606d;font-size:0.9rem;line-height:1.5;}}
  .holding {{display:flex;justify-content:space-between;padding:4px 0;font-size:0.92rem;border-bottom:1px solid rgba(0,0,0,0.04);}}
  .holding .nm {{color:{INK};font-weight:600;}}
  .tag-hi {{color:#1f7a6b;font-weight:600;}} .tag-mid {{color:#b3781f;font-weight:600;}} .tag-lo {{color:{RED};font-weight:600;}}
  .muted {{color:#9aa0a6;}}
</style>""", unsafe_allow_html=True)


def card(label, value, sub=""):
    return (f"<div class='card'><div class='lab'>{label}</div>"
            f"<div class='val'>{value}</div><div class='sub'>{sub}</div></div>")


def step(n, t, d):
    return f"<div class='step'><div class='n'>{n}</div><div class='t'>{t}</div><div class='d'>{d}</div></div>"


def human_count(c):
    if c < 1e4:   return f"{c:,}"
    if c < 1e6:   return f"{c/1e3:.0f} thousand"
    if c < 1e9:   return f"{c/1e6:.1f} million"
    if c < 1e12:  return f"{c/1e9:.1f} billion"
    if c < 1e15:  return f"{c/1e12:.1f} trillion"
    e = int(math.floor(math.log10(c)))
    return f"{c/10**e:.1f} x 10^{e}"


def base_layout(fig, h, **kw):
    fig.update_layout(template="simple_white", height=h, font=dict(color=INK, size=12),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", **kw)
    return fig


# --------------------------------------------------------------------------- #
#  Cached data and computation                                                #
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_real():
    rets = pd.read_csv("data/returns_real_clean.csv", index_col=0)
    liq = pd.read_csv("data/liquidity.csv", index_col=0).iloc[:, 0]
    sec = pd.read_csv("data/sector_map.csv", index_col=0).iloc[:, 0]
    return rets, liq, sec


@st.cache_data(show_spinner=False)
def universe_table(N):
    rets, liq, sec = load_real()
    names = liq.index[:N].tolist()
    R = rets[names].values
    ann_ret = R.mean(0) * 252 * 100
    ann_vol = R.std(0) * np.sqrt(252) * 100
    se = (R.std(0) / np.sqrt(len(R))) * 252 * 100
    df = pd.DataFrame({"ticker": names, "sector": [sec.get(n, "n/a") for n in names],
                       "ann_ret": ann_ret, "ann_vol": ann_vol, "se": se})
    return df


@st.cache_data(show_spinner=False)
def corr_block(N):
    rets, liq, sec = load_real()
    names = liq.index[:N].tolist()
    secs = pd.Series([sec.get(n, "zzz") for n in names], index=names)
    order = secs.sort_values().index.tolist()
    C = np.corrcoef(rets[order].values, rowvar=False)
    return order, [str(secs[n]) for n in order], C


@st.cache_data(show_spinner=False)
def compute_synth(N, K, lam, reads, T, seed):
    rng = np.random.default_rng(seed)
    mk = E.build_true_market(N, 4, rng)
    R = E.simulate_returns(mk, T, 4, rng)
    mu, Sig = E.estimate_params(R)
    Q, c = E.build_qubo(mu, Sig, lam, K, 0.05)
    cl = E.classical_pipeline(Q, c, K, reads, 500, rng, tol_frac=0.40, n_proj=reads)
    feasible = math.comb(N, K)
    ex = E.exact_inclusion(Q, c, N, K, tol_frac=0.40) if feasible <= 800_000 else None
    stats = E.portfolio_stats(cl["x_opt"], mk["mu_true"], mk["Sigma_true"])
    return dict(labels=[f"S{i+1:02d}" for i in range(N)], incl=cl["incl"], x_opt=cl["x_opt"],
                ens=cl["ens_size"], feasible=feasible, stats=stats,
                signflips=int((mu < 0).sum()),
                exact_incl=(ex["incl"] if ex else None),
                corr=(float(np.corrcoef(cl["incl"], ex["incl"])[0, 1]) if ex else None),
                sectors=mk["sector_of"])


@st.cache_data(show_spinner=False)
def compute_real(N, K, lam, reads, seed):
    rets, liq, sec = load_real()
    names = liq.index[:N].tolist()
    R = rets[names].values[:252]
    mu, Sig = E.estimate_params(R)
    Q, c = E.build_qubo(mu, Sig, lam, K, 0.005)
    rng = np.random.default_rng(seed)
    cl = E.classical_pipeline(Q, c, K, reads, 500, rng, tol_frac=0.40, n_proj=reads)
    q = E.bootstrap_q(R, K, lam, 0.005, 12, 80, 400, rng)
    stats = E.portfolio_stats(cl["x_opt"], mu, Sig)
    return dict(labels=names, incl=cl["incl"], x_opt=cl["x_opt"], ens=cl["ens_size"],
                feasible=math.comb(N, K), stats=stats, q=q,
                corr=float(np.corrcoef(cl["incl"], q)[0, 1]),
                sectors=[sec.get(n, "") for n in names])


# --------------------------------------------------------------------------- #
#  PAGE: Overview                                                             #
# --------------------------------------------------------------------------- #
def page_overview():
    st.markdown("<h1 style='margin-bottom:2px'>Conviction</h1>", unsafe_allow_html=True)
    st.markdown("<div class='rule'></div>", unsafe_allow_html=True)
    st.markdown("<div class='lede'><b>Which of your holdings can you actually trust?</b> Conviction turns "
                "a single solve of a portfolio problem on a probabilistic computer into a confidence score "
                "for every position, so a manager can see at a glance which names are robust and which are "
                "just noise dressed up as a decision.</div>", unsafe_allow_html=True)
    st.write("")

    st.markdown("#### The problem")
    st.markdown("<div class='lede'>A manager picking, say, 12 stocks out of 60 wants the combination that "
                "best balances return against risk. The catch is that the expected returns driving that "
                "choice are estimated from a few years of noisy history. Re-estimate on slightly different "
                "data and the so-called optimal set shifts. A classical optimiser still hands back one "
                "confident-looking book of names, partly fitted to that noise, with no way to tell which "
                "positions are real and which are accidents of the sample.</div>", unsafe_allow_html=True)
    st.write("")

    L, R = st.columns(2)
    L.markdown("<div class='contrast c-old'><div class='h'>What you get today</div>"
               "<div class='big'>One book of names, take it or leave it</div>"
               "<div class='holding'><span class='nm'>MU</span><span class='muted'>selected</span></div>"
               "<div class='holding'><span class='nm'>NFLX</span><span class='muted'>selected</span></div>"
               "<div class='holding'><span class='nm'>JNJ</span><span class='muted'>selected</span></div>"
               "<div class='d' style='margin-top:10px'>Every name looks equally certain. Nothing warns you "
               "that NFLX or JNJ might vanish the moment you re-estimate on new data.</div></div>",
               unsafe_allow_html=True)
    R.markdown("<div class='contrast c-new'><div class='h'>What a probabilistic solve gives you</div>"
               "<div class='big'>The same book, with a confidence on every name</div>"
               "<div class='holding'><span class='nm'>MU</span><span class='tag-hi'>97%  trust</span></div>"
               "<div class='holding'><span class='nm'>NFLX</span><span class='tag-mid'>79%  watch</span></div>"
               "<div class='holding'><span class='nm'>JNJ</span><span class='tag-lo'>33%  fragile</span></div>"
               "<div class='d' style='margin-top:10px'>The robust core separates from the names that are "
               "really just noise, so you know where to lean in and where to size down.</div></div>",
               unsafe_allow_html=True)
    st.write("")

    st.markdown("#### How it gets there")
    a, b, c = st.columns(3)
    a.markdown(step("STEP 1", "Ask the question many times",
                    "A probabilistic computer does not return one answer. From a single run it produces a "
                    "whole population of near-optimal portfolios, each a slightly different good answer."),
               unsafe_allow_html=True)
    b.markdown(step("STEP 2", "Count how often each name wins",
                    "The fraction of those near-optimal portfolios that include a given name is its "
                    "confidence. Robust names appear in almost all of them; fragile names flicker in and out."),
               unsafe_allow_html=True)
    c.markdown(step("STEP 3", "Trust the names that keep showing up",
                    "That confidence ranking is the output. It costs nothing extra, it is a by-product of "
                    "one solve, and it is exactly the answer a single point optimum cannot give."),
               unsafe_allow_html=True)
    st.write("")

    st.markdown("#### Does it actually work?")
    st.markdown("<div class='lede'>Yes, and we checked it where checking is possible. On a small market we "
                "can enumerate every portfolio, so the one-run confidence can be compared to the exact "
                "answer: they agree at about <b>r = 0.98</b>. On real S&amp;P 500 data, where enumeration is "
                "impossible, the one-run confidence predicts what slow, repeated re-estimation finds at about "
                "<b>r = 0.90</b>, and the result holds at a hundred-name scale and across different market "
                "periods. The <b>Validation</b> page shows all of it.</div>", unsafe_allow_html=True)
    st.write("")

    st.markdown("<div class='note'><b>Take a look around.</b> <b>Explore the data</b> shows the real universe "
                "and the estimation noise behind the problem. <b>How it works</b> has the method and the "
                "maths. <b>Stability Lab</b> lets you run a solve yourself and read the confidence signal. "
                "<b>Validation</b> is the evidence.</div>", unsafe_allow_html=True)
    st.markdown("<div class='warn' style='margin-top:0.7rem'><b>Honest scope and the solver.</b> This is a "
                "robustness aid, not a promise of higher returns. Against simple equal weighting the "
                "optimised book is a draw under estimation error; the value is knowing which positions to "
                "trust. The public app runs the classical Stage 2 solver, since ORBIT may not go in a public "
                "repo; on the identical problem ORBIT matches it to within 0.2% of energy, so this is the "
                "signal ORBIT produces on hardware.</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
#  PAGE: Explore the data                                                     #
# --------------------------------------------------------------------------- #
def page_data():
    st.markdown("## Explore the data")
    st.markdown("<div class='rule'></div>", unsafe_allow_html=True)
    st.markdown("<div class='lede'>The application universe is the most liquid S&amp;P 500 names over "
                "five years of split-adjusted daily returns. Two features of this data drive the whole "
                "method: returns are dominated by sector co-movement, and the mean returns cannot be "
                "estimated precisely from five years of history.</div>", unsafe_allow_html=True)
    st.write("")
    N = st.slider("Universe size (most liquid N names)", 20, 60, 60, step=5)
    df = universe_table(N)

    k1, k2, k3 = st.columns(3)
    k1.markdown(card("Names", f"{N}", "ranked by liquidity"), unsafe_allow_html=True)
    k2.markdown(card("Sectors", f"{df['sector'].nunique()}", "GICS classification"), unsafe_allow_html=True)
    k3.markdown(card("History", "1,258 days", "approx. 2013 to 2018"), unsafe_allow_html=True)
    st.write("")

    st.markdown("#### Return against risk, by sector")
    st.caption("Each point is one name: annualised mean return against annualised volatility, over the "
               "full history. The spread within and across sectors is what an optimiser tries to exploit.")
    secs = sorted(df["sector"].unique())
    cmap = {s: SECTOR_COLORS[i % len(SECTOR_COLORS)] for i, s in enumerate(secs)}
    fig = go.Figure()
    for s in secs:
        d = df[df["sector"] == s]
        fig.add_trace(go.Scatter(x=d["ann_vol"], y=d["ann_ret"], mode="markers", name=s,
                                 marker=dict(size=10, color=cmap[s], opacity=0.8,
                                             line=dict(color="white", width=0.5)),
                                 text=d["ticker"],
                                 hovertemplate="%{text}<br>vol %{x:.0f}%<br>ret %{y:.0f}%<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=GREY, width=1, dash="dot"))
    base_layout(fig, 420, margin=dict(l=10, r=10, t=10, b=40),
                legend=dict(orientation="h", y=-0.18, font=dict(size=10)),
                xaxis=dict(title="annualised volatility (%)"),
                yaxis=dict(title="annualised return (%)"))
    st.plotly_chart(fig, width='stretch', config={"displayModeBar": False})

    cL, cR = st.columns([1.05, 1])
    with cL:
        st.markdown("#### Why returns are hard to separate")
        st.caption("Estimated annualised mean return for the 24 most liquid names, with one-standard-error "
                   "bars. The bars are wide and most cross zero, so from five years of data you often "
                   "cannot even tell a winner from a loser. This is the noise the signal guards against.")
        d = df.head(24).sort_values("ann_ret")
        col = [TEAL if v - s > 0 else (RED if v + s < 0 else AMBER) for v, s in zip(d["ann_ret"], d["se"])]
        fig2 = go.Figure(go.Bar(y=d["ticker"], x=d["ann_ret"], orientation="h",
                                error_x=dict(type="data", array=d["se"], color=GREY, thickness=1),
                                marker=dict(color=col, line=dict(color="rgba(0,0,0,0.05)", width=1))))
        fig2.add_vline(x=0, line=dict(color=INK, width=1))
        base_layout(fig2, 520, margin=dict(l=10, r=10, t=10, b=36),
                    xaxis=dict(title="annualised mean return (%)  +/- 1 s.e."), yaxis=dict(title=""))
        st.plotly_chart(fig2, width='stretch', config={"displayModeBar": False})
        st.markdown(f"<span class='pill pill-hi'>clearly positive</span>&nbsp;"
                    f"<span class='pill pill-lo'>indistinct from zero</span>", unsafe_allow_html=True)
    with cR:
        st.markdown("#### Sector co-movement")
        st.caption("Correlation of daily returns, names grouped by sector. The blocks along the diagonal "
                   "are sectors moving together, the risk structure the optimiser must diversify across.")
        order, osec, C = corr_block(N)
        fig3 = go.Figure(go.Heatmap(z=C, colorscale=[[0, "#f4f7f9"], [0.5, "#7fb2a8"], [1, NAVY]],
                                    zmin=0, zmax=1, showscale=True,
                                    colorbar=dict(title="corr", thickness=12, len=0.7)))
        base_layout(fig3, 520, margin=dict(l=6, r=6, t=10, b=10),
                    xaxis=dict(showticklabels=False),
                    yaxis=dict(showticklabels=False, autorange="reversed"))
        st.plotly_chart(fig3, width='stretch', config={"displayModeBar": False})
        st.caption("Source and cleaning are documented in DATA_SOURCES in the submission.")


# --------------------------------------------------------------------------- #
#  PAGE: How it works                                                         #
# --------------------------------------------------------------------------- #
def page_method():
    st.markdown("## How it works")
    st.markdown("<div class='rule'></div>", unsafe_allow_html=True)
    st.markdown("<div class='lede'>The method is four steps: write selection as a QUBO, sample it on a "
                "probabilistic solver, project the reads to exactly K holdings, and read the inclusion "
                "frequency across the near-optimal books.</div>", unsafe_allow_html=True)
    st.write("")

    st.markdown("#### 1. Selection as a QUBO")
    st.markdown("With a binary vector $x\\in\\{0,1\\}^N$ marking which names are held, the trade-off "
                "between risk and return under a cardinality target $K$ is")
    st.latex(r"\min_{x}\;\; \lambda\, x^{\top}\Sigma x \;-\; (1-\lambda)\,\mu^{\top}x \;+\; "
             r"P\big(\textstyle\sum_i x_i - K\big)^2")
    st.markdown("The first term is portfolio variance, the second is expected return, and the penalty "
                "$P(\\sum_i x_i-K)^2$ pushes the solution toward exactly $K$ holdings. Expanding the "
                "penalty turns this into a quadratic in binary variables, a QUBO, the native input "
                "format for a probabilistic Ising or p-bit solver.")

    st.markdown("#### 2. Sampling on a probabilistic solver")
    st.markdown("A probabilistic bit settles into state 1 with a probability set by its local field, "
                "and the sampler runs many such bits under a cooling schedule:")
    st.latex(r"\Pr(x_i = 1) \;=\; \sigma\!\big(\beta\, h_i(x)\big), \qquad h_i = -\,\partial E/\partial x_i")
    st.markdown("Run once, it does not return a single answer. It returns a population of low-energy "
                "reads. This app uses the classical simulated-annealing model of that process from Stage "
                "2; ORBIT is the physical p-bit version, and on the identical QUBO the two agree to "
                "within 0.2% of energy.")

    st.markdown("#### 3. Projection to feasibility")
    st.markdown("Because the cardinality penalty is soft and the sampler runs at finite temperature, the "
                "raw reads cluster near but not exactly at $K$ holdings. A light greedy add-and-drop "
                "projects each read to exactly $K$ while preserving the names it explored, and the best "
                "read is finished with a zero-temperature local search to the optimum.")

    st.markdown("#### 4. The stability signal")
    st.markdown("Collect the reads within a small energy band of the optimum, the near-optimal ensemble, "
                "and for each name compute its inclusion frequency")
    st.latex(r"p_i \;=\; \frac{1}{|\mathcal{E}|}\sum_{x\in\mathcal{E}} x_i \;\in\; [0,1]")
    st.markdown("Names with $p_i$ near 1 are in almost every near-optimal book and are robust; names with "
                "middling $p_i$ drift in and out and are artefacts of the particular estimate. That "
                "ranking is the stability spectrum, and the **Validation** page shows it reproduces exact "
                "ground truth where that can be computed and predicts re-estimation where it cannot.")
    st.markdown("<div class='warn'><b>Honest scope.</b> This is a robustness and decision aid. Against "
                "naive equal weighting, the optimised book is a draw under estimation error; the value "
                "is in knowing which of the chosen positions to trust, which a single point optimum "
                "cannot tell you.</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
#  PAGE: Stability Lab                                                         #
# --------------------------------------------------------------------------- #
def page_lab(p):
    st.markdown("## Stability Lab")
    st.markdown("<div class='rule'></div>", unsafe_allow_html=True)
    st.markdown("<div class='lede'>Set up a universe in the sidebar and run one solve. The hero chart is "
                "the <b>stability spectrum</b>: your chosen holdings ranked by how often they appear "
                "across near-optimal books.</div>", unsafe_allow_html=True)
    st.write("")

    if not st.session_state.get("ran", False):
        st.markdown("<div class='note'>Press <b>Run solve</b> in the sidebar. Synthetic mode is small "
                    "enough to check against the exact answer; real mode runs on S&amp;P 500 history "
                    "where enumeration is impossible (a run takes a few seconds).</div>",
                    unsafe_allow_html=True)
        return

    with st.spinner("Sampling near-optimal portfolios and measuring the stability signal..."):
        res = (compute_synth(p["N"], p["K"], p["lam"], p["reads"], p["T"], p["seed"]) if p["synthetic"]
               else compute_real(p["N"], p["K"], p["lam"], p["reads"], p["seed"]))
    incl, x_opt, labels = res["incl"], res["x_opt"], res["labels"]
    held = np.where(x_opt == 1)[0]
    order = held[np.argsort(incl[held])]
    n_hi = int((incl[held] >= 0.8).sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(card("Feasible portfolios", human_count(res["feasible"]), f"choose {p['K']} of {p['N']}"),
                unsafe_allow_html=True)
    c2.markdown(card("Near-optimal ensemble", f"{res['ens']}", "books within the band"), unsafe_allow_html=True)
    c3.markdown(card("Optimum Sharpe", f"{res['stats']['sharpe']:.2f}",
                     "true, annualised" if p["synthetic"] else "in-sample, annualised"), unsafe_allow_html=True)
    corr_txt = f"r = {res['corr']:.2f}" if res.get("corr") is not None else "n/a"
    c4.markdown(card("Signal accuracy", corr_txt,
                     "vs ground truth" if p["synthetic"] else "vs re-estimation"), unsafe_allow_html=True)
    st.write("")

    st.markdown("### The chosen book, ranked by confidence")
    st.caption(f"{n_hi} of {p['K']} holdings are high-confidence (in at least 80% of near-optimal books); "
               f"the rest are contested, where a manager would size down or look closer.")
    bcol = [TEAL if incl[i] >= 0.8 else AMBER for i in order]
    fig = go.Figure(go.Bar(x=incl[order], y=[labels[i] for i in order], orientation="h",
                           marker=dict(color=bcol, line=dict(color="rgba(0,0,0,0.06)", width=1)),
                           text=[f"{incl[i]:.0%}" for i in order], textposition="outside",
                           textfont=dict(size=11, color=INK), hoverinfo="skip"))
    fig.add_vline(x=0.8, line=dict(color=GREY, width=1, dash="dot"))
    base_layout(fig, max(260, 30 * len(order) + 70), margin=dict(l=10, r=40, t=10, b=30),
                xaxis=dict(range=[0, 1.08], tickformat=".0%",
                           title="inclusion frequency across near-optimal portfolios"), yaxis=dict(title=""))
    st.plotly_chart(fig, width='stretch', config={"displayModeBar": False})
    st.markdown(f"<span class='pill pill-hi'>high-confidence</span>&nbsp;&nbsp;"
                f"<span class='pill pill-lo'>contested</span>&nbsp;&nbsp;"
                f"<span style='color:{GREY};font-size:0.8rem'>dotted line = 80% trust threshold</span>",
                unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([1, 1.15])
    with left:
        st.markdown("### The book a desk would act on")
        rows = [{"Name": labels[i],
                 "Sector": str(res["sectors"][i]) if not p["synthetic"] else f"sector {res['sectors'][i]}",
                 "Confidence": f"{incl[i]:.0%}",
                 "Trust": "high" if incl[i] >= 0.8 else "contested"}
                for i in held[np.argsort(-incl[held])]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch',
                     height=min(440, 38 * len(rows) + 40))
    with right:
        if p["synthetic"] and res.get("exact_incl") is not None:
            st.markdown("### Checked against the true answer")
            st.caption(f"Small enough to enumerate all {res['feasible']:,} portfolios. The one-run signal "
                       f"is plotted against the exact answer; they agree at r = {res['corr']:.2f}. "
                       f"Estimation noise flipped the sign of {res['signflips']} of {p['N']} mean returns, "
                       f"which is why a single point optimum cannot be trusted alone.")
            px, py, xl, yl = res["incl"], res["exact_incl"], "sampler signal (one run)", "exact enumerated frequency"
        elif p["synthetic"]:
            st.markdown("### Validation")
            st.info("This N, K is too large to enumerate. Lower N or K for the exact check.")
            px = None
        else:
            st.markdown("### Checked against re-estimation")
            st.caption(f"Enumeration is impossible here. The history is bootstrap-resampled and re-solved "
                       f"many times; the single-run signal predicts that re-selection at r = {res['corr']:.2f}.")
            px, py, xl, yl = res["incl"], res["q"], "sampler signal (one run)", "bootstrap re-selection frequency"
        if px is not None:
            sc = go.Figure()
            sc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                    line=dict(color=GREY, width=1, dash="dash"), hoverinfo="skip"))
            sc.add_trace(go.Scatter(x=px, y=py, mode="markers",
                                    marker=dict(size=9, color=NAVY, opacity=0.65,
                                                line=dict(color="white", width=0.5)), hoverinfo="skip"))
            base_layout(sc, 380, showlegend=False, margin=dict(l=10, r=10, t=10, b=40),
                        xaxis=dict(title=xl, range=[-0.05, 1.05], tickformat=".0%"),
                        yaxis=dict(title=yl, range=[-0.05, 1.05], tickformat=".0%"))
            st.plotly_chart(sc, width='stretch', config={"displayModeBar": False})


# --------------------------------------------------------------------------- #
#  PAGE: Validation                                                           #
# --------------------------------------------------------------------------- #
def page_validation():
    st.markdown("## Validation")
    st.markdown("<div class='rule'></div>", unsafe_allow_html=True)
    st.markdown("<div class='lede'>Results from the full study (see the report). The Lab reproduces the "
                "same signal live with the classical solver; the figures below are the canonical runs.</div>",
                unsafe_allow_html=True)
    st.write("")
    a, b, c, d = st.columns(4)
    a.markdown(card("Synthetic", "r = 0.98", "signal vs exact truth"), unsafe_allow_html=True)
    b.markdown(card("Real (N=60)", "r = 0.90", "signal vs re-estimation"), unsafe_allow_html=True)
    c.markdown(card("Scaled (N=100)", "r = 0.82", "5.4 x 10^20 feasible"), unsafe_allow_html=True)
    d.markdown(card("Two regimes", "0.85 / 0.87", "early / late windows"), unsafe_allow_html=True)
    st.write("")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Against exact ground truth (synthetic)")
        st.image("assets/fig_validation.png", width='stretch')
        st.caption("On a market small enough to enumerate, the sampled inclusion frequency reproduces the "
                   "exact enumerated value at r = 0.98.")
    with c2:
        st.markdown("#### Against re-estimation (real, N=60)")
        st.image("assets/fig_robustness_real.png", width='stretch')
        st.caption("On 60 real names, the one-run signal predicts bootstrap re-selection at r = 0.90, with "
                   "high-confidence holdings retained far more often than contested ones.")
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("#### Holds at scale (N=100)")
        st.image("assets/fig_scale.png", width='stretch')
        st.caption("At 100 names, about 5.4 x 10^20 feasible portfolios, ORBIT still matches the classical "
                   "optimum and the signal holds at r = 0.82 over five runs.")
    with c4:
        st.markdown("#### Holds across regimes")
        st.image("assets/fig_calibration.png", width='stretch')
        st.caption("In both an early and a late market window, higher inclusion frequency means higher "
                   "re-selection across the full range, not just at the extremes.")
    st.markdown("<div class='warn'><b>What this does and does not show.</b> It shows the stability signal "
                "is accurate where truth exists and predictive where it does not, at small and large scale "
                "and in two regimes. It does not claim an edge in return over naive diversification; under "
                "estimation error that comparison is a draw. The contribution is trustworthy robustness "
                "information from a single probabilistic solve.</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
#  Navigation                                                                 #
# --------------------------------------------------------------------------- #
PAGES = ["Overview", "Explore the data", "How it works", "Stability Lab", "Validation"]
NAVICON = {"Overview": "\u2460\u2002\u2002", "Explore the data": "\u2461\u2002\u2002",
           "How it works": "\u2462\u2002\u2002", "Stability Lab": "\u2463\u2002\u2002",
           "Validation": "\u2464\u2002\u2002"}
with st.sidebar:
    st.markdown("<div class='brand'><div class='brand-mark'>C</div><div>"
                "<div class='brand-name'>Conviction</div>"
                "<div class='brand-sub'>robust portfolios, probabilistically</div></div></div>",
                unsafe_allow_html=True)
    st.markdown("<div style='height:1px;background:#e3e0d8;margin:0.9rem 0 0.6rem 0'></div>",
                unsafe_allow_html=True)
    st.markdown("<div class='navlabel'>Sections</div>", unsafe_allow_html=True)
    page = st.radio("Navigate", PAGES, format_func=lambda p: NAVICON[p] + p,
                    label_visibility="collapsed")

    params = None
    if page == "Stability Lab":
        st.markdown("<div style='height:1px;background:#e3e0d8;margin:0.6rem 0'></div>", unsafe_allow_html=True)
        st.markdown("**Set up the solve**")
        mode = st.radio("Market", ["Real S&P 500", "Synthetic (known truth)"], index=0)
        synthetic = mode.startswith("Synthetic")
        if synthetic:
            N = st.slider("Universe size N", 12, 22, 20, step=2)
            K = st.slider("Holdings K", 4, max(5, N // 2), min(8, N // 2))
            T = st.select_slider("History (days)", [126, 189, 252, 504], value=252)
            seed = st.number_input("Market seed", 0, 9999, 7, step=1)
        else:
            N = st.slider("Universe size N", 20, 60, 40, step=5)
            K = st.slider("Holdings K", 5, min(20, N // 2), 10)
            T, seed = 252, st.number_input("Sampler seed", 0, 9999, 1, step=1)
        lam = st.slider("Risk aversion lambda", 0.2, 0.9, 0.6, step=0.05)
        reads = st.slider("Sampler reads", 200, 800, 500, step=100,
                          help="More reads give a richer ensemble and a smoother signal.")
        if st.button("Run solve", type="primary", width='stretch'):
            st.session_state.ran = True
        params = dict(synthetic=synthetic, N=N, K=K, T=T, seed=int(seed), lam=lam, reads=reads)

    st.markdown("<div style='height:1px;background:#e3e0d8;margin:0.8rem 0'></div>", unsafe_allow_html=True)
    st.markdown("<div class='sidenote'>Classical Stage 2 solver. ORBIT is the hardware counterpart, not "
                "in this public repo; on identical QUBOs it matches this to within 0.2% energy. "
                "Team 60, Quantum Dice Trinity Challenge 2026.</div>", unsafe_allow_html=True)

if page == "Overview":            page_overview()
elif page == "Explore the data":  page_data()
elif page == "How it works":      page_method()
elif page == "Stability Lab":     page_lab(params)
elif page == "Validation":        page_validation()
