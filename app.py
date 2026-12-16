"""
SA20 live predictor - Streamlit demo.

Pick a past SA20 match and replay it ball by ball. For every ball you see:
  * the live win probability (both innings)
  * the projected first-innings score at overs 6, 10, 15 and 20, with an 80% range

Models were trained on other T20 leagues and on matches before 2024. They never saw SA20.
"""
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
st.set_page_config(page_title="SA20 live predictor", page_icon="🏏", layout="wide")


# ------------------------------------------------------------ loading
@st.cache_resource
def load_models():
    meta = json.loads((ROOT / "data" / "meta.json").read_text())
    m1 = joblib.load(ROOT / "models" / "live_inn1.joblib")
    m2 = joblib.load(ROOT / "models" / "live_inn2.joblib")
    sc = joblib.load(ROOT / "models" / "score_models.joblib")["models"]
    return meta, m1, m2, sc


@st.cache_data
def load_data():
    matches = pd.read_csv(ROOT / "data" / "matches.csv", parse_dates=["date"])
    live = pd.read_csv(ROOT / "data" / "sa20_live.csv")
    score = pd.read_csv(ROOT / "data" / "sa20_score.csv")
    return matches, live, score


meta, M1, M2, SCORE = load_models()
matches, live, score = load_data()
CPS = {int(ov): int(cp) for ov, cp in meta["cps"]}
PAR_COL = {int(k): v for k, v in meta["par_col"].items()}
F1, F2, FULL = meta["f1"], meta["f2"], meta["full"]


def design(d, cp):
    d = d.copy()
    d["balls_to_cp"] = cp - d["balls"]
    d["par_cp"] = d[PAR_COL[cp]]
    return d


def project_trace(sc_rows):
    """Projected final score (and 80% range) for every ball of the first innings."""
    d = design(sc_rows, 120)
    m = SCORE[120]
    mean = d["score"] + m["mean"].predict(d[FULL].values)
    lo = d["score"] + m["q10"].predict(d[FULL].values)
    hi = d["score"] + m["q90"].predict(d[FULL].values)
    return mean.values, np.minimum(lo.values, mean.values), np.maximum(hi.values, mean.values)


def project_now(row):
    """Projected score at each upcoming checkpoint from one state."""
    out = {}
    for ov, cp in CPS.items():
        if cp <= int(row["balls"].iloc[0]):
            continue
        d = design(row, cp)
        s = float(d["score"].iloc[0])
        m = SCORE[cp]
        out[ov] = (s + m["mean"].predict(d[FULL].values)[0],
                   s + m["q10"].predict(d[FULL].values)[0],
                   s + m["q90"].predict(d[FULL].values)[0])
    return out


# ------------------------------------------------------------ header
st.title("🏏 SA20 live predictor")
st.caption("A statistics and machine-learning project. Predictions are probabilities, not certainties, "
           "and this is not betting advice. The models never saw SA20 when they were trained.")

matches = matches.sort_values("date", ascending=False)
labels = {r.match_id: f"{r.date.date()}  |  {r.bat_first} {int(r.inn1_total)} v {r.chase_team} {int(r.inn2_total)}"
          for r in matches.itertuples()}
mid = st.sidebar.selectbox("Match", list(labels), format_func=labels.get, key="match")
hide_future = st.sidebar.checkbox("Hide the future (no spoilers)", value=True)
speed = st.sidebar.selectbox("Replay speed", ["Slow (1 ball)", "Medium (3 balls)", "Fast (6 balls)"], index=1)
step = {"Slow (1 ball)": 1, "Medium (3 balls)": 3, "Fast (6 balls)": 6}[speed]

info = matches[matches["match_id"] == mid].iloc[0]
g = live[live["match_id"] == mid].sort_values(["innings", "balls_bowled"]).reset_index(drop=True)
g1, g2 = g[g["innings"] == 1], g[g["innings"] == 2]
p_first = np.concatenate([M1.predict_proba(g1[F1].values)[:, 1],
                          1 - M2.predict_proba(g2[F2].values)[:, 1]])
n, n1 = len(g), len(g1)
sc_rows = score[score["match_id"] == mid].sort_values("balls").reset_index(drop=True)
has_score = len(sc_rows) > 0
if has_score:
    proj, proj_lo, proj_hi = project_trace(sc_rows)

key = f"ball_{mid}"
if key not in st.session_state:
    st.session_state[key] = 0


def move(delta):
    st.session_state[key] = int(np.clip(st.session_state[key] + delta, 0, n - 1))


c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1, 3])
c1.button("⏮ Start", on_click=lambda: st.session_state.update({key: 0}))
c2.button("◀ −1 ball", on_click=move, args=(-1,))
c3.button("+1 ball ▶", on_click=move, args=(1,))
c4.button("+1 over ⏭", on_click=move, args=(6,))
play = c5.button("▶ Replay from here")
st.slider("Ball of the match", 0, n - 1, key=key)

view = st.empty()


# ------------------------------------------------------------ drawing
def draw(i):
    r = g.iloc[i]
    innings = int(r["innings"])
    bat = info["bat_first"] if innings == 1 else info["chase_team"]
    overs = f"{int(r['balls_bowled']) // 6}.{int(r['balls_bowled']) % 6}"
    p = float(p_first[i])

    with view.container():
        a, b, c = st.columns(3)
        a.metric(f"{bat} batting (innings {innings})", f"{int(r['score'])}/{int(r['wickets'])}", f"{overs} overs",
                 delta_color="off")
        if innings == 2:
            need = max(int(r["target"] - r["score"]), 0)
            left = 120 - int(r["balls_bowled"])
            b.metric("Chase", f"need {need} off {left}", f"target {int(r['target'])}", delta_color="off")
        else:
            b.metric("First innings", "in progress", delta_color="off")
        c.metric("Win probability", f"{info['bat_first']} {p:.0%}  |  {info['chase_team']} {1 - p:.0%}")

        left_col, right_col = st.columns(2)
        with left_col:
            fig, ax = plt.subplots(figsize=(6, 3.6))
            ax.plot(np.arange(i + 1), p_first[:i + 1] * 100, lw=2)
            if not hide_future:
                ax.plot(np.arange(i, n), p_first[i:] * 100, lw=1, color="grey", alpha=0.5)
            ax.axhline(50, color="grey", ls="--", lw=0.8)
            ax.axvline(n1, color="grey", ls=":", lw=0.8)
            ax.set_xlim(0, n)
            ax.set_ylim(0, 100)
            ax.set_ylabel(f"{info['bat_first']} win chance (%)")
            ax.set_xlabel("balls (dotted line: innings break)")
            ax.set_title("Live win probability")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with right_col:
            if innings == 1 and has_score and i < len(proj):
                row = sc_rows[sc_rows["balls"] == int(r["balls_bowled"])]
                if len(row):
                    pr = project_now(row)
                    cols = st.columns(max(len(pr), 1))
                    for col, (ov, (m_, lo_, hi_)) in zip(cols, pr.items()):
                        col.metric(f"Over {ov}", f"{m_:.0f}", f"{lo_:.0f}-{hi_:.0f}", delta_color="off")
                fig, ax = plt.subplots(figsize=(6, 3.6))
                k = min(i + 1, len(proj))
                ax.fill_between(np.arange(k), proj_lo[:k], proj_hi[:k], alpha=0.2, label="80% range")
                ax.plot(np.arange(k), proj[:k], lw=2, label="projected final score")
                if not hide_future:
                    ax.axhline(info["inn1_total"], color="k", ls="--", lw=1, label=f"actual: {int(info['inn1_total'])}")
                ax.set_xlim(0, 120)
                ax.set_xlabel("legal balls bowled")
                ax.set_ylabel("runs")
                ax.set_title("Projected first-innings score")
                ax.legend(loc="best", fontsize=8)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            elif innings == 1:
                st.info("No score-projection data for this match.")
            else:
                st.info("The score projection is built for the first innings. In a chase, the win probability "
                        "tells the story: it weighs runs needed, balls left and wickets in hand.")

        if i == n - 1 or not hide_future:
            st.caption(f"Final result: {info['bat_first']} {int(info['inn1_total'])} v "
                       f"{info['chase_team']} {int(info['inn2_total'])}. "
                       f"{info['bat_first'] if info['bat_first_won'] else info['chase_team']} won.")


if play:
    for k in range(st.session_state[key], n, step):
        draw(k)
        time.sleep(0.05)
else:
    draw(st.session_state[key])

# ------------------------------------------------------------ honesty
with st.expander("How good are these predictions? (measured on SA20 matches the models never saw)"):
    st.markdown("""
**Before the match: no real edge.** Lineup ratings predict results between mismatched teams (international
T20s, about 67% accuracy), but in balanced franchise leagues like SA20 a pre-match model was no better than a
coin flip (log loss 0.697 against 0.693 for a coin flip). So this demo does not give a pre-match pick.

**Live win probability: strong, especially in the chase.**

| | log loss (coin flip = 0.693) | accuracy |
|---|---|---|
| Chase, all balls | 0.346 | 83% |
| Chase, last 5 overs | 0.176 | 94% |
| First innings, all balls | 0.609 | 64% |
| First innings, first 5 overs | 0.686 | 53% (near a coin flip, as it should be) |

**Projected score: beats a plain run-rate projection.** Average miss in runs, SA20, projecting the final score:

| made after | run rate | this model |
|---|---|---|
| over 6 | 28.0 | 21.5 |
| over 10 | 24.1 | 18.3 |
| over 15 | 16.8 | 12.8 |

The 80% ranges actually contained the result about 70-79% of the time, so read them as roughly three in four.
Player ratings added almost nothing once a match was under way. Models cannot foresee a collapse; they only react to one.
""")
