"""Reproduce Fig. 3 of Schultz, Dayan & Montague (1997).

"Development of prediction error signal through training." On each trial a
sensory cue is presented at time step 10 and a second event at time step 20
(here the lever press of the cue -> behavior -> reward sequence), followed by
reward r(t) = 1 at time step 60. Weights start at 0. On one intermediate
trial the reward is withheld, producing a large negative prediction error at
the time the reward was expected.

Top panel: prediction error delta(t) as a function of time and trial.
Bottom panel: the learned value function V(t).

With --reward-jitter, the reward time is redrawn on every trial from a window
around t = 60 (by default 55..65). The time axis is then extended past 60 so
the latest possible reward still falls inside the trial.

Usage:  python plot_fig3.py [--trials 40] [--stride 5] [--alpha 0.2] [--omit-trial 20]
                            [--reward-jitter [LO HI]] [--seed S] [--show]
"""

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np

from td_dopamine import TaskConfig, TDModel, make_trial
from td_dopamine.cli import add_reward_jitter_args, jitter_label, task_config

FIG_DIR = Path(__file__).parent / "figures"

# Fig. 3 timing: cues at 10 and 20, reward at 60, time axis 0..60.
FIG3_TASK = TaskConfig(n_steps=61, cue_time=10, behavior_time=20, reward_time=60)


def fig3_task(args, parser) -> TaskConfig:
    """FIG3_TASK with the requested jitter, lengthened so a late reward still fits in the trial."""
    if args.reward_jitter and len(args.reward_jitter) == 2:
        late = max(args.reward_jitter[1], 0)
    else:
        late = 5 if args.reward_jitter is not None else 0  # bare --reward-jitter: default window
    base = replace(FIG3_TASK, n_steps=FIG3_TASK.reward_time + 1 + late)
    return task_config(args, parser, base=base)


def simulate(cfg: TaskConfig, n_rows: int, stride: int, alpha: float, omit_row: int | None,
             rng: np.random.Generator):
    """Train for n_rows * stride trials, recording every stride-th trial.

    With a complete serial compound, TD(0) moves the prediction back by at most
    one time step per trial, so carrying it from the reward (t=60) to the first
    cue (t=10) takes on the order of a hundred trials at a modest learning rate.
    Each plotted row is therefore one sampled trial out of every `stride`.
    The omission trial is placed on a sampled trial so its dip is visible.

    If cfg is jittered, each rewarded trial gets its own random reward time.

    Returns delta and V arrays of shape (n_rows + 1, n_steps).
    """
    model = TDModel(cfg.n_features, alpha=alpha, gamma=1.0)
    omit_trial = omit_row * stride if omit_row is not None else None
    deltas = np.zeros((n_rows + 1, cfg.n_steps))
    values = np.zeros((n_rows + 1, cfg.n_steps))
    for k in range(n_rows * stride + 1):
        if k == omit_trial:
            trial = make_trial(cfg, "omission")
        else:
            trial = make_trial(cfg, "rewarded", reward_time=cfg.sample_reward_time(rng))
        delta, V = model.run_trial(trial, learn=True)
        if k % stride == 0:
            deltas[k // stride], values[k // stride] = delta, V
    return deltas, values


def mesh(ax, Z, zlabel, zlim, title, stride):
    """Wireframe of Z[trial, time], drawn like the mesh plots in the paper."""
    n_trials, n_steps = Z.shape
    T, K = np.meshgrid(np.arange(n_steps), np.arange(n_trials))
    ax.plot_wireframe(T, K, Z, rstride=1, cstride=1, color="#1f2933", linewidth=0.5)
    ax.set_xlim(0, n_steps - 1)
    ax.set_ylim(0, n_trials - 1)
    ax.set_zlim(*zlim)
    ax.set_xlabel("Time")
    ax.set_ylabel("Trial" if stride == 1 else f"Trial (×{stride})")
    ax.set_zlabel(zlabel, labelpad=8)
    ax.set_title(title, loc="left", fontsize=10)
    ax.view_init(elev=30, azim=-65)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=40, help="last plotted row on the Trial axis (rows 0..N)")
    parser.add_argument("--stride", type=int, default=5, help="training trials per plotted row")
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--omit-trial", type=int, default=20,
                        help="plotted row on which reward is withheld (-1 for none)")
    add_reward_jitter_args(parser)
    parser.add_argument("--show", action="store_true", help="open the figure window after saving")
    args = parser.parse_args()
    cfg = fig3_task(args, parser)

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    omit = args.omit_trial if args.omit_trial >= 0 else None
    rng = np.random.default_rng(args.seed)
    deltas, values = simulate(cfg, args.trials, args.stride, args.alpha, omit, rng)

    d_lim, v_lim = (-1, 1), (0, 1)
    title = "Development of prediction error signal through training"
    if cfg.jittered:
        # Trial-to-trial reward times make delta and V overshoot the usual range.
        d_max = max(1, np.abs(deltas).max())
        d_lim, v_lim = (-d_max, d_max), (min(0, values.min()), max(1, values.max()))
        first, last = cfg.reward_window
        title += f"\n({jitter_label(cfg.reward_jitter)}: reward at t = {first}–{last})"
        print(f"Reward at t = {first}..{last}, time axis 0..{cfg.n_steps - 1} (seed {args.seed})")

    fig = plt.figure(figsize=(8, 11))
    mesh(fig.add_subplot(2, 1, 1, projection="3d"), deltas, "Prediction error", d_lim,
         "Prediction error δ(t)", args.stride)
    mesh(fig.add_subplot(2, 1, 2, projection="3d"), values, "V", v_lim,
         "Value function V(t)", args.stride)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()

    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / "fig3_prediction_error_3d.png"
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
