"""Secondary (second-order) conditioning, as alluded to in Schultz, Dayan & Montague (1997).

Three training phases:
  Phase One:    cue A -> behavior -> reward             (A comes to predict reward)
  Phase Two:    cue B -> cue A -> behavior -> no reward (B appears before A)
  Phase Three:  cue B -> behavior -> reward             (A is no longer shown)

In Phase Two no reward is ever delivered, yet B acquires predictive value: A's
learned prediction acts as a reward for B. The dopamine-like prediction error
moves from A's onset to B's onset, because B now predicts A's arrival and A is
no longer surprising. In Phase Three, B is paired directly with reward.

Phase Two is kept fairly short on purpose: since A is never rewarded there, a
long Phase Two would eventually extinguish the predictions of both cues.

Early in Phase Three, the response to B first dips below zero. During Phase
Two, B's delay line learned negative weights from A's onset onward to cancel
A's unrewarded prediction. With A gone, nothing offsets them, so B's value
briefly collapses until the direct B -> reward association propagates back.

Usage:  python run_second_order.py [--phase1 N] [--phase2 N] [--phase3 N] [--alpha A] [--show]
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from td_dopamine import TaskConfig, TDModel, make_trial

FIG_DIR = Path(__file__).parent / "figures"

INK = "#1f2933"
MUTED = "#7b8794"
CUE_A = "#2a78d6"
CUE_B = "#eb6834"
REWARD = "#1baf7a"

CFG = TaskConfig(added_cue_time=5)  # B at 5, A at 10, lever at 20, reward at 30


def train_phases(cfg, phases, alpha):
    """Run (name, kind, cues, n_trials) phases in order; return per-trial delta and V."""
    model = TDModel(cfg.n_features, alpha=alpha)
    deltas, values, bounds = [], [], []
    for name, kind, cues, n in phases:
        trial = make_trial(cfg, kind, cues)
        start = len(deltas)
        for _ in range(n):
            delta, V = model.run_trial(trial, learn=True)
            deltas.append(delta)
            values.append(V)
        bounds.append((name, start, start + n))
    return np.array(deltas), np.array(values), bounds


def style_axis(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


EVENTS = (("Cue B", "added_cue", "-."), ("Cue A", "cue", "-"))


def mark_events(ax, cfg, color=MUTED, horizontal=False):
    times = [(label, cfg.onset(cue), ls) for label, cue, ls in EVENTS]
    times += [("Lever", cfg.behavior_time, "--"), ("Reward", cfg.reward_time, ":")]
    for label, x, ls in times:
        ax.axvline(x, color=color, lw=1, ls=ls, label=label, zorder=0)


def plot(cfg, deltas, bounds, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    b, a, r = cfg.onset("added_cue"), cfg.onset("cue"), cfg.reward_time
    trials = np.arange(1, len(deltas) + 1)

    fig = plt.figure(figsize=(11, 9))
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.15), hspace=0.42, wspace=0.32)

    # Across training: the response at each cue's onset, and at the reward.
    ax = fig.add_subplot(grid[0, :])
    for (name, lo, hi), shade in zip(bounds, ("#f2f4f7", "#fdf1ea", "#eef7f3")):
        ax.axvspan(lo + 0.5, hi + 0.5, color=shade, zorder=0)
        ax.text((lo + hi) / 2 + 0.5, 1.08, name, ha="center", va="bottom", fontsize=9, color=INK)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.plot(trials, deltas[:, a], color=CUE_A, lw=2, label=f"δ at cue A time (t = {a})")
    ax.plot(trials, deltas[:, b], color=CUE_B, lw=2, label=f"δ at cue B time (t = {b})")
    ax.plot(trials, deltas[:, r], color=REWARD, lw=2, label="δ at reward time")
    ax.set_xlim(0.5, trials[-1] + 0.5)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("Training trial", color=INK)
    ax.set_ylabel("Prediction error δ", color=INK)
    ax.set_title("Prediction error at each event across training", loc="left", fontsize=11, color=INK, pad=22)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style_axis(ax)

    # delta(t) on every trial: the response moves from A's onset to B's onset in Phase Two.
    ax = fig.add_subplot(grid[1, 0])
    im = ax.imshow(deltas, aspect="auto", origin="lower", cmap="RdBu_r",
                   norm=TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=1.0), interpolation="nearest",
                   extent=(-0.5, cfg.n_steps - 0.5, 0.5, len(deltas) + 0.5))
    mark_events(ax, cfg, color=INK)
    for _, lo, _ in bounds[1:]:
        ax.axhline(lo + 0.5, color=INK, lw=0.8)
    for name, lo, hi in bounds:
        ax.text(cfg.n_steps - 1.5, (lo + hi) / 2, name.split(":")[0], ha="right", va="center",
                fontsize=8, color=INK)
    ax.set_xlabel("Time step within trial", color=INK)
    ax.set_ylabel("Training trial", color=INK)
    ax.set_title("δ(t) on every trial", loc="left", fontsize=11, color=INK)
    fig.colorbar(im, ax=ax, fraction=0.05)

    # delta(t) at three snapshots.
    ax = fig.add_subplot(grid[1, 1])
    t = np.arange(cfg.n_steps)
    mark_events(ax, cfg)
    snapshots = ((bounds[0][2] - 1, CUE_A, "-", "End of Phase One"),
                 (bounds[1][2] - 1, CUE_B, "-", "End of Phase Two"),
                 (bounds[2][2] - 1, REWARD, "--", "End of Phase Three"))
    for i, color, ls, label in snapshots:
        ax.plot(t, deltas[i], color=color, lw=2, ls=ls, label=f"{label} (trial {i + 1})")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("Time step within trial", color=INK)
    ax.set_ylabel("δ(t)", color=INK)
    ax.set_title("δ(t) at the end of each phase", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right", ncol=1)
    style_axis(ax)

    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase1", type=int, default=150, help="trials of cue A -> reward")
    parser.add_argument("--phase2", type=int, default=40, help="trials of cue B -> cue A, no reward")
    parser.add_argument("--phase3", type=int, default=150, help="trials of cue B -> reward")
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--show", action="store_true", help="open the figure window after saving")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    phases = [("Phase One: A → reward", "rewarded", ("cue",), args.phase1),
              ("Phase Two: B → A, no reward", "omission", ("added_cue", "cue"), args.phase2),
              ("Phase Three: B → reward", "rewarded", ("added_cue",), args.phase3)]
    deltas, values, bounds = train_phases(CFG, phases, args.alpha)

    b, a, r = CFG.onset("added_cue"), CFG.onset("cue"), CFG.reward_time
    print(f"{'trial':<34}{'d@B':>8}{'d@A':>8}{'d@reward':>10}")
    for name, lo, hi in bounds:
        for i in (lo, hi - 1):
            print(f"{name.split(':')[0] + f' trial {i - lo + 1}':<34}"
                  f"{deltas[i, b]:>8.3f}{deltas[i, a]:>8.3f}{deltas[i, r]:>10.3f}")

    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / "second_order_conditioning.png"
    plot(CFG, deltas, bounds, path)
    print(f"Saved {path}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
