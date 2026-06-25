# Conviction — Team 60

An interactive demo for the Quantum Dice Trinity Challenge 2026 (Stage 3). It shows the
end-user value of solving portfolio selection on a probabilistic computer: from a single
solve you get not one book of names but a **distribution** over near-optimal books, and
that distribution tells a manager which holdings are robust and which are artefacts of
noisy estimates.

## A note on the solver

ORBIT may not be placed in a public repository, so this public app runs the **classical
simulated-annealing solver from Stage 2**. This is not a downgrade of the idea. ORBIT and
this sampler solve the identical QUBO, and we verified they agree to within 0.2% of energy
at every size we tested. The near-optimal ensemble, and therefore the inclusion-frequency
stability signal the app displays, is the same object ORBIT produces on hardware. ORBIT is
the hardware story and lives in the report and video.

## What it does

The app has five pages (sidebar navigation):

- **Overview** — the problem and the idea: one optimiser answer is fragile under noisy
  estimates, while a probabilistic sampler returns a distribution whose inclusion
  frequencies are a stability signal.
- **Explore the data** — the real S&P 500 universe: a return-versus-risk map by sector,
  the correlation block structure, and the estimation-noise chart (mean returns with
  standard errors that cross zero) that motivates the method.
- **How it works** — the QUBO formulation, the probabilistic sampler, feasibility
  projection, and the inclusion-frequency signal, with equations.
- **Stability Lab** — the interactive solver. Set up a universe and run one solve; the
  hero chart is the stability spectrum, the chosen holdings ranked by confidence, with a
  validation panel. Synthetic mode is checked against the exact enumerated answer
  (roughly r = 0.95); real mode against bootstrap re-estimation (roughly r = 0.9).
- **Validation** — the canonical results from the full study (synthetic, real, scaled to
  N = 100, and across two regimes), tying the app to the report.

Throughout, the honest scope is stated: this is a robustness and decision aid, not a claim
of beating naive diversification.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a **public** GitHub repository and push the contents of this folder
   (`app.py`, `engine.py`, `requirements.txt`, `.streamlit/config.toml`, `data/`).
   Do not add ORBIT.
2. Go to https://share.streamlit.io, sign in with GitHub, and choose **New app**.
3. Point it at the repo, branch `main`, main file path `app.py`.
4. Deploy. The first build installs the requirements and may take a couple of minutes.
5. Use the app's **Settings → Sharing** to make the URL public/unlisted and paste that link
   into the submission email body.

## Files

```
app.py                  Streamlit application
engine.py               classical solver, QUBO, ensemble, synthetic market (no ORBIT)
requirements.txt        dependencies
.streamlit/config.toml  theme
data/                   cleaned real returns, sector map, liquidity (see report DATA_SOURCES)
```
