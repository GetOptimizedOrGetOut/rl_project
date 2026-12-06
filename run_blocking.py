"""Blocking demonstration (Kamin blocking, as discussed in Schultz, Dayan & Montague 1997).

Three training phases, all ending in reward:
  1. Pretraining:  cue A -> behavior -> reward        (A comes to predict reward)
  2. Compound:     cue A + cue B -> behavior -> reward (B shown at the same time as A)
  3. B removed:    cue A -> behavior -> reward

Because A already predicts the reward perfectly during phase 2, the prediction
error there is zero and B's weights never grow: learning about B is "blocked".
When B is removed in phase 3, the reward expectation at cue onset does not
change, because A alone was driving it all along. A control run without
pretraining shows that B does acquire predictive value when it is not blocked.

With --reward-jitter, the delay from lever press to reward varies from trial to
trial (by default by -5..+5 steps around the fixed delay) in every phase.

Usage:  python run_blocking.py [--pretrain N] [--compound N] [--removed N] [--alpha A]
                               [--reward-jitter [LO HI]] [--seed S] [--show]
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from td_dopamine import TaskConfig, TDModel, make_trial
from td_dopamine.cli import add_reward_jitter_args, jitter_label, task_config
from td_dopamine.task import PREDICTORS

FIG_DIR = Path(__file__).parent / "figures"

INK = "#1f2933"
MUTED = "#7b8794"
CUE_A = "#2a78d6"
CUE_B = "#eb6834"
REWARD = "#1baf7a"

CUES = {"A": ("cue",), "A+B": ("cue", "added_cue"), "B": ("added_cue",)}


def cue_contribution(model: TDModel, cfg: TaskConfig, cue: str) -> float:
    """Value carried by one cue's delay line at its own onset (lag 0)."""
    return float(model.w[PREDICTORS.index(cue) * cfg.n_steps])


def train_phases(cfg, phases, alpha, seed):
    """Run (name, cues, n_trials) phases in order; record per-trial traces.

    The random reward times are drawn from a generator seeded with `seed`, so runs
    that share their first phases (e.g. the pretraining snapshot and the full run)
    see the same reward times on those phases.
    """
    rng = np.random.default_rng(seed)
    model = TDModel(cfg.n_features, alpha=alpha)
    trace = {"expect": [], "from_b": [], "delta_reward": []}
    bounds = []
    for name, cues, n in phases:
        start = len(trace["expect"])
        for _ in range(n):
            reward_time = cfg.sample_reward_time(rng)
            delta, V = model.run_trial(make_trial(cfg, "rewarded", cues, reward_time), learn=True)
            trace["expect"].append(V[cfg.cue_time])
            trace["from_b"].append(cue_contribution(model, cfg, "added_cue"))
            trace["delta_reward"].append(delta[reward_time])
        bounds.append((name, start, start + n))
    return model, {k: np.array(v) for k, v in trace.items()}, bounds


def probe(model, cfg, cues):
    return model.run_trial(make_trial(cfg, "rewarded", cues), learn=False)


def padded_limits(cfg, *series, lo, hi, pad=0.05):
    """(lo, hi), widened to fit the data when the reward is jittered (values then overshoot 0..1)."""
    if not cfg.jittered:
        return lo, hi
    data = np.concatenate([np.ravel(s) for s in series])
    return min(lo, data.min() - pad), max(hi, data.max() + pad)


def style_axis(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def plot(cfg, trace, bounds, v_before, v_after, v_b_only, bars, path):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(11, 8))
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1), hspace=0.45, wspace=0.28)

    # Across training: expectation at cue onset, and how much of it cue B carries.
    ax = fig.add_subplot(grid[0, :])
    ax.set_ylim(*padded_limits(cfg, *trace.values(), lo=-0.05, hi=1.1))
    shades = ("#f2f4f7", "#fdf1ea", "#f2f4f7")
    for (name, lo, hi), shade in zip(bounds, shades):
        ax.axvspan(lo + 0.5, hi + 0.5, color=shade, zorder=0)
        ax.text((lo + hi) / 2 + 0.5, ax.get_ylim()[1] + 0.02, name, ha="center", va="bottom",
                fontsize=9, color=INK)
    trials = np.arange(1, len(trace["expect"]) + 1)
    ax.plot(trials, trace["expect"], color=CUE_A, lw=2, label="Reward expectation at cue onset, V(cue)")
    ax.plot(trials, trace["delta_reward"], color=REWARD, lw=2, label="Prediction error at reward, δ(reward)")
    ax.plot(trials, trace["from_b"], color=CUE_B, lw=2, ls="--", label="Part of it carried by cue B")
    ax.set_xlim(0.5, trials[-1] + 0.5)
    ax.set_xlabel("Training trial", color=INK)
    ax.set_ylabel("Value", color=INK)
    title = "Blocking across training"
    if cfg.jittered:
        title += f" ({jitter_label(cfg.reward_jitter)})"
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=22)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    style_axis(ax)

    # Within a trial: V(t) for cue A before compound training vs after B is removed.
    ax = fig.add_subplot(grid[1, 0])
    t = np.arange(cfg.n_steps)
    for x, ls in ((cfg.cue_time, "-"), (cfg.behavior_time, "--"), (cfg.reward_time, ":")):
        ax.axvline(x, color=MUTED, lw=1, ls=ls, zorder=0)
    if cfg.jittered:
        first, last = cfg.reward_window
        ax.axvspan(first - 0.5, last + 0.5, color=MUTED, alpha=0.12, lw=0, zorder=0)
    ax.plot(t, v_before, color=CUE_A, lw=4, alpha=0.35, label="Cue A, end of pretraining")
    ax.plot(t, v_after, color=CUE_A, lw=2, label="Cue A, after B removed")
    ax.plot(t, v_b_only, color=CUE_B, lw=2, ls="--", label="Cue B alone (probe)")
    ax.set_ylim(*padded_limits(cfg, v_before, v_after, v_b_only, lo=-0.05, hi=1.1))
    ax.set_xlabel("Time step within trial  (cue | lever | reward)", color=INK)
    ax.set_ylabel("V(t)", color=INK)
    ax.set_title("Expectation within a trial", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.1, 0.85), handlelength=1.5)
    style_axis(ax)

    # Probe summary: expectation each cue evokes at its onset.
    ax = fig.add_subplot(grid[1, 1])
    labels = list(bars)
    heights = [bars[k] for k in labels]
    colors = [CUE_A, CUE_A, CUE_B, CUE_B]
    hatches = ["", "//", "", "xx"]
    for i, (h, c, hatch) in enumerate(zip(heights, colors, hatches)):
        ax.bar(i, h, width=0.6, color=c, edgecolor="white", hatch=hatch, linewidth=0)
        ax.text(i, h + (0.03 if h >= 0 else -0.03), f"{h:.2f}", ha="center",
                va="bottom" if h >= 0 else "top", fontsize=9, color=INK)
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    lo, hi = padded_limits(cfg, heights, lo=0.0, hi=1.15, pad=0.12)
    ax.set_ylim(lo, hi)
    if lo < 0:
        ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylabel("V at cue onset", color=INK)
    ax.set_title("Expectation evoked by each cue", loc="left", fontsize=11, color=INK)
    style_axis(ax)

    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pretrain", type=int, default=150, help="trials of cue A alone")
    parser.add_argument("--compound", type=int, default=150, help="trials of cue A + cue B")
    parser.add_argument("--removed", type=int, default=50, help="trials of cue A alone after B is removed")
    parser.add_argument("--alpha", type=float, default=0.2)
    add_reward_jitter_args(parser)
    parser.add_argument("--show", action="store_true", help="open the figure window after saving")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = task_config(args, parser)
    c = cfg.cue_time
    if cfg.jittered:
        lo, hi = cfg.reward_jitter
        print(f"Reward delay jittered by {lo:+d}..{hi:+d} steps: "
              f"reward at t = {cfg.reward_window[0]}..{cfg.reward_window[1]} (seed {args.seed})")

    phases = [("1. Pretraining: A → reward", CUES["A"], args.pretrain),
              ("2. Compound: A + B → reward", CUES["A+B"], args.compound),
              ("3. B removed", CUES["A"], args.removed)]

    # Snapshot after phase 1, then the full run.
    pre_model, _, _ = train_phases(cfg, phases[:1], args.alpha, args.seed)
    v_before = probe(pre_model, cfg, CUES["A"])[1]
    blocked_model, _, _ = train_phases(cfg, phases[:2], args.alpha, args.seed)
    model, trace, bounds = train_phases(cfg, phases, args.alpha, args.seed)
    v_after = probe(model, cfg, CUES["A"])[1]

    # Control: same compound training with no pretraining, so B is not blocked.
    control_model, _, _ = train_phases(cfg, phases[1:2], args.alpha, args.seed)

    bars = {
        "A alone": probe(blocked_model, cfg, CUES["A"])[1][c],
        "A + B": probe(blocked_model, cfg, CUES["A+B"])[1][c],
        "B alone\n(blocked)": probe(blocked_model, cfg, CUES["B"])[1][c],
        "B alone\n(control: no\npretraining)": probe(control_model, cfg, CUES["B"])[1][c],
    }
    v_b_only = probe(blocked_model, cfg, CUES["B"])[1]

    print("Expectation at cue onset, V(cue), after compound training:")
    for name, v in bars.items():
        print(f"  {name.replace(chr(10), ' '):<36}{v:.3f}")
    print(f"V(cue) for cue A: end of pretraining {v_before[c]:.3f}, after B removed {v_after[c]:.3f}")

    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / "blocking.png"
    plot(cfg, trace, bounds, v_before, v_after, v_b_only, bars, path)
    print(f"Saved {path}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
