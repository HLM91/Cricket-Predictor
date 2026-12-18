"""
SA20 live predictor - Streamlit demo.

Two modes:
  * Replay a past SA20 match ball by ball, with live win probability and projected score.
  * Try your own situation: type in a score, wickets and overs and get the model's view,
    plus "what if the next over goes like this?" scenarios.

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


# ------------------------------------------------------------ shared helpers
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
    """Projected score at each upcoming checkpoint from one state (a one-row DataFrame)."""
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


def honesty():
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


# ------------------------------------------------------------ custom-situation helpers
def win_prob(innings, balls, runs, wkts, target, par20):
    """Probability that the BATTING side wins, from a typed-in state."""
    left = 120 - balls
    row = {"score": runs, "wickets": wkts, "balls_left": left, "par": par20}
    if innings == 2:
        need = target - runs
        row.update({"runs_needed": need, "wickets_in_hand": 10 - wkts, "rrr": need * 6 / left})
        return float(M2.predict_proba(np.array([[row[f] for f in F2]]))[0, 1])
    return float(M1.predict_proba(np.array([[row[f] for f in F1]]))[0, 1])


def projections(balls, runs, wkts, rl12, wl12, par20, pr):
    """Projected score at each upcoming checkpoint from a typed-in first-innings state."""
    ref = score.iloc[-1]                       # most recent SA20 league typicals, used only for shape
    scale = par20 / ref["lp20"]
    lp = {"lp6": ref["lp6"] * scale, "lp10": ref["lp10"] * scale, "lp15": ref["lp15"] * scale, "lp20": par20}
    out = {}
    for ov, cp in CPS.items():
        if cp <= balls:
            continue
        row = {"balls": balls, "score": runs, "wkts": wkts, "rl12": rl12, "wl12": wl12,
               "bats_left": max(9 - wkts, 0), "balls_to_cp": cp - balls, "par_cp": lp[PAR_COL[cp]],
               "lp20": par20, "vp20": par20, "striker_r": pr["striker"], "nonstriker_r": pr["nonstriker"],
               "rem_r": pr["rem"], "bat_xi": pr["bat_xi"], "bowl_xi": pr["bowl_xi"]}
        X = np.array([[row[f] for f in FULL]])
        m = SCORE[cp]
        mean = runs + m["mean"].predict(X)[0]
        lo, hi = runs + m["q10"].predict(X)[0], runs + m["q90"].predict(X)[0]
        out[ov] = (mean, min(lo, mean), max(hi, mean))
    return out


def custom_ui():
    st.subheader("Try your own situation")
    st.caption("Describe a moment in a T20 innings. The models read the score, wickets, overs and the ground's "
               "typical score. Nothing here is a real match, and it is not betting advice.")

    ref = score.iloc[-1]
    c1, c2 = st.columns(2)
    innings = c1.radio("Innings", [1, 2], horizontal=True, key="c_innings")
    par20 = c2.number_input("Typical first-innings score at this ground", 100, 220, int(round(ref["lp20"])),
                            step=5, key="c_par",
                            help="The default is SA20's recent average. Raise it for a high-scoring ground.")

    a, b, c, d = st.columns(4)
    overs_done = a.number_input("Overs completed", 0, 19, 10, key="c_ov")
    balls_in = b.number_input("Balls in the current over", 0, 5, 0, key="c_bl")
    runs = c.number_input("Score", 0, 300, 82, key="c_score")
    wkts = d.number_input("Wickets lost", 0, 9, 2, key="c_wk")
    balls = int(overs_done * 6 + balls_in)

    target = None
    if innings == 2:
        target = st.number_input("Target (runs needed to win)", 1, 300, 165, key="c_target")
        if runs >= target:
            st.success("The score has reached the target: the chasing side has won.")
            return

    known = st.checkbox("I know the runs and wickets in the last 2 overs", key="c_known")
    if known:
        e, f = st.columns(2)
        rl12 = e.number_input("Runs in the last 12 balls", 0, 60, min(int(runs), 12), key="c_rl")
        wl12 = f.number_input("Wickets in the last 12 balls", 0, 6, 0, key="c_wl")
    else:
        share = min(12, balls) / max(balls, 1)          # assume the recent past looks like the innings so far
        rl12, wl12 = runs * share, wkts * share

    with st.expander("Optional: player strength (advanced; leave at 0 for an average side)"):
        st.caption("Batting numbers are runs per 100 balls above the league average, bowling is runs per over "
                   "better than average. Once a match is under way these add very little, which is why 0 is fine.")
        g1, g2, g3 = st.columns(3)
        pr = {"striker": g1.slider("Batter on strike", -30, 30, 0, key="c_s1"),
              "nonstriker": g2.slider("Non-striker", -30, 30, 0, key="c_s2"),
              "rem": g3.slider("Batters still to come (average)", -30, 30, 0, key="c_s3")}
        h1, h2 = st.columns(2)
        pr["bat_xi"] = h1.slider("Batting side overall", -15, 15, 0, key="c_s4")
        pr["bowl_xi"] = h2.slider("Opposing attack", -1.0, 1.0, 0.0, 0.1, key="c_s5")

    st.divider()
    left = 120 - balls
    overs_txt = f"{balls // 6}.{balls % 6}"
    p = win_prob(innings, balls, runs, wkts, target, par20)
    pj = {}

    if innings == 1:
        m1_, m2_, m3_ = st.columns(3)
        m1_.metric("Score", f"{int(runs)}/{int(wkts)}", f"{overs_txt} overs", delta_color="off")
        m2_.metric("Batting side win chance", f"{p:.0%}")
        crr = runs * 6 / balls if balls else 0.0
        m3_.metric("Current run rate", f"{crr:.2f}")
        st.progress(min(max(p, 0.0), 1.0))
        if balls < 30:
            st.info("Early in the first innings, win probability stays close to 50%: a score after a few overs "
                    "says little about who wins. That's expected, not a flaw.")

        pj = projections(balls, runs, wkts, rl12, wl12, par20, pr)
        if pj:
            st.markdown("**Projected score** (80% range in brackets)")
            cols = st.columns(len(pj))
            for col, (ov, (mean, lo, hi)) in zip(cols, pj.items()):
                col.metric(f"At the end of over {ov}", f"{mean:.0f}", f"{lo:.0f}-{hi:.0f}", delta_color="off")
            fig, ax = plt.subplots(figsize=(6, 3))
            xs = list(pj)
            ys = np.array([pj[o][0] for o in xs])
            err = np.array([[pj[o][0] - pj[o][1] for o in xs], [pj[o][2] - pj[o][0] for o in xs]])
            ax.errorbar(xs, ys, yerr=err, fmt="o-", capsize=4)
            ax.set_xticks(xs)
            ax.set_xlabel("end of over")
            ax.set_ylabel("projected score")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
    else:
        need = int(target - runs)
        m1_, m2_, m3_ = st.columns(3)
        m1_.metric("Chasing side", f"{int(runs)}/{int(wkts)}", f"{overs_txt} overs", delta_color="off")
        m2_.metric("Need", f"{need} off {left}", f"required rate {need * 6 / left:.2f}", delta_color="off")
        m3_.metric("Chasing side win chance", f"{p:.0%}")
        st.progress(min(max(p, 0.0), 1.0))

    # ---- what if the next over goes like this?
    st.markdown("**What if the next over goes like this?**")
    scenarios = [("Quiet over: 4 runs", 4, 0), ("Good over: 10 runs", 10, 0),
                 ("Big over: 16 runs", 16, 0), ("A wicket and 4 runs", 4, 1)]
    rows = []
    label = "Batting side win chance" if innings == 1 else "Chasing side win chance"
    for name, r, w in scenarios:
        nb, nr, nw = balls + 6, runs + r, wkts + w
        if nb > 119 or nw > 9:
            continue
        if innings == 2 and nr >= target:
            rows.append({"Next over": name, "Score": f"{nr}/{nw}", label: "100% (target reached)",
                         "Projected final": "-"})
            continue
        pp = win_prob(innings, nb, nr, nw, target, par20)
        proj_txt = "-"
        if innings == 1:
            pj2 = projections(nb, nr, nw, rl12 / 2 + r, wl12 / 2 + w, par20, pr)
            if 20 in pj2:
                proj_txt = f"{pj2[20][0]:.0f}"
        rows.append({"Next over": name, "Score": f"{nr}/{nw}", label: f"{pp:.0%}", "Projected final": proj_txt})
    if rows:
        now_proj = f"{pj[20][0]:.0f}" if (innings == 1 and 20 in pj) else "-"
        rows.insert(0, {"Next over": "(right now)", "Score": f"{int(runs)}/{int(wkts)}", label: f"{p:.0%}",
                        "Projected final": now_proj})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("The scenarios assume the previous over looked like the last two overs on average. "
                   "They show how sensitive the model is to one over, which is why a wicket matters most early.")
    honesty()


# ------------------------------------------------------------ header and mode
st.title("🏏 SA20 live predictor")
st.caption("A statistics and machine-learning project. Predictions are probabilities, not certainties, "
           "and this is not betting advice. The models never saw SA20 when they were trained.")

mode = st.sidebar.radio("Mode", ["Replay a past match", "Try your own situation"], key="mode")
if mode == "Try your own situation":
    custom_ui()
    st.caption("Data: Cricsheet (cricsheet.org), used under the Open Data Commons Attribution License.")
    st.stop()

# ------------------------------------------------------------ replay mode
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

honesty()
st.caption("Data: Cricsheet (cricsheet.org), used under the Open Data Commons Attribution License.")
