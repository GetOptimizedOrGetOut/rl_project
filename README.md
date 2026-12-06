# rl_project

TD(0) model of dopamine prediction-error signals, after Schultz, Dayan & Montague,
"A Neural Substrate of Prediction and Reward", *Science* 275:1593–1599 (1997).

## Model

Each trial follows the **cue → behavior → reward** sequence: a light (CS) at step 10,
a lever press at step 20, and juice at step 30. The cue and the lever press are each
encoded as a tapped delay line (complete serial compound), so the learner can time
the reward relative to either event.

```
V(t)     = w · x(t)
δ(t)     = r(t) + γ V(t) − V(t−1)
w       ← w + α δ(t) x(t−1)
```

δ(t) stands for the phasic dopamine response.

## Run

```
python run_experiment.py            # 200 trials, α = 0.3, γ = 1
python run_experiment.py --show     # also open the figure windows
```

Figures are written to `figures/`:

| File | What it shows |
|---|---|
| `dopamine_responses.png` | Analogue of the paper's Fig. 1. Before learning, δ fires at the reward. After learning it fires at the cue. When the reward is omitted, δ dips at the expected reward time. An uncued reward still gives a burst. |
| `learning_heatmap.png` | δ(t) on every trial: the burst moves back from the reward, past the lever press, to the cue. |
| `value_snapshots.png` | V(t) and δ(t) on selected trials (backward chaining of the prediction). |

### Randomized reward delay

```
python run_experiment.py --reward-jitter            # reward 5 steps early to 5 steps late (t = 25–35)
python run_experiment.py --reward-jitter -2 3       # any window LO HI around the fixed delay
python run_experiment.py --reward-jitter --seed 4   # different random reward times
```

By default the reward comes a fixed 10 steps after the lever press. With `--reward-jitter`,
each trial adds an offset drawn uniformly from the window (−5 to +5 when no values are
given), so the reward arrives anywhere from t = 25 to t = 35. The window must keep the
reward after the press and inside the trial. `run_blocking.py`, `run_second_order.py`
and `plot_fig3.py` take the same `--reward-jitter` and `--seed` options. In second-order conditioning, only
Phases One and Three are jittered, because Phase Two has no reward. Without the flag,
every script gives exactly the same results as before.

The cue still predicts the reward, so the burst still moves back to the cue (δ ≈ 1 at
t = 10). However, the delay lines can't tell when in the window the reward will come,
or whether it has already come. As a result, the response at the reward never goes
away:

- **Reward delivered:** δ ≈ 1 − 1/11 ≈ 0.9 at the reward, whenever it falls in the
  window. A run with α = 0.01 over 20,000 trials gives 0.87–0.89 at t = 25, 30 and 35.
- **No reward at a given step:** each step in the window without the reward brings a
  small dip of about −1/11.
- **Reward omitted:** instead of a single −1 dip at t = 30, small dips spread across
  t = 25–35 and add up to about −1.

At the default α the reward responses are noisy from trial to trial (for example 0.90,
1.11 and 0.98 for rewards at t = 30, 25 and 35 with seed 0), because every trial pulls
the weights toward its own reward time. The same noise shows up in the other
experiments. Blocking still occurs: across seeds 0–4, cue B alone evokes −0.13 to +0.12,
against 0.46–0.58 for the unblocked control. In second-order conditioning, the burst
still moves from A to B in Phase Two.

Figures mark the window of possible reward times with a grey band, and the learning
heatmap marks the actual reward time on each trial. `dopamine_responses.png` adds the
earliest and latest rewards as probes.

### Fig. 3 reproduction

```
python plot_fig3.py                          # 40 rows × 5 trials, α = 0.2, reward omitted at row 20
python plot_fig3.py --stride 1 --trials 200  # plot every training trial
```

This uses the paper's Fig. 3 settings: cues at steps 10 and 20, reward r = 1 at step 60,
weights starting at 0, and the reward withheld on one intermediate trial.
`figures/fig3_prediction_error_3d.png` plots δ(t) (top) and V(t) (bottom) against
time and trial.

With a complete serial compound, TD(0) moves the error back at most one time step per
trial. At a learning rate small enough to give a gradual, smeared transfer (α = 0.2),
the response reaches the first cue only after about 110–200 trials. The Trial axis
therefore shows every 5th trial (`--stride`), and the omission is placed on a plotted
trial (row 20, which is training trial 100) so its dip is visible.

With `python plot_fig3.py --reward-jitter`, the reward time is redrawn on every trial
(t = 55–65 by default), and the time axis is extended to t = 65 so the latest reward
still fits. The δ ridge still moves back to the first cue. Near the reward, however,
δ and V stay rough from trial to trial instead of settling to zero, and the single
omission dip is hard to pick out from that noise.

A larger α (for example 0.5) gives a ridge that stays at full height. Both cue delay
lines are active from t = 20 onward, so the effective learning rate there is 2α = 1,
and an omission then wipes out the learned prediction completely.

### Blocking

```
python run_blocking.py              # 150 pretraining, 150 compound, 50 trials with B removed
```

1. **Pretraining:** cue A → lever → reward, until A predicts the reward.
2. **Compound:** cue B is shown at the same moment as A, and the reward is always delivered.
3. **B removed:** A alone again.

During the compound phase, A already predicts the reward, so δ = 0 and cue B's weights
never grow. Learning about B is *blocked*. Removing B leaves the expectation at cue
onset unchanged (V = 1.00 before and after), because A drives it. In a control run
with no pretraining, B gets a share of the prediction (V = 0.50).
`figures/blocking.png` shows the training curves, V(t) within a trial, and the
expectation each cue evokes.

### Second-order conditioning

```
python run_second_order.py          # 150 / 40 / 150 trials in Phases One / Two / Three
```

1. **Phase One:** cue A (t = 10) → lever → reward.
2. **Phase Two:** a new cue B (t = 5) comes before A, and no reward is delivered.
3. **Phase Three:** cue B → lever → reward, with A no longer shown.

In Phase Two, A's learned prediction acts as the reward for B. The prediction error
moves from A's onset (+1.00 → −0.21) to B's onset (0 → +0.91) even though no reward
is delivered. Phase Two is kept short (40 trials) because a long unrewarded phase
eventually extinguishes both cues.

Early in Phase Three the response to B dips below zero before rising to +0.99. In
Phase Two, B's delay line learned negative weights from A's time onward to cancel
A's unrewarded prediction. With A removed, nothing offsets them until the direct
B → reward link moves back to B.
`figures/second_order_conditioning.png` shows δ at each event across training, δ(t)
on every trial, and δ(t) at the end of each phase.

### Choosing to pull the lever

```
python run_lever_choice.py          # 300 trials, cue at t = 5–25, critic α = 0.3, actor β = 0.5, seed 0
```

At every time step the agent chooses to pull the lever or do nothing. The cue appears
at a random time on each trial (uniform over t = 5–25; `--cue-min`, `--cue-max`). Only
a pull at the moment the cue appears registers and earns the reward 20 steps after the
cue, the original cue → reward interval; every other outcome gives no reward. Because
the cue moves, pulling at a fixed clock time doesn't pay; the agent has to respond to
the cue itself. The critic is the same TD(0) learner as above, and a
registered pull starts the lever's delay line, as the scripted press did. An actor
holds P(pull) at each step and is trained by the same δ:
θ ← θ + β δ(t+1) (a(t) − p(t)) y(t), where y(t) is the cue's delay line plus a
"no cue yet" indicator.

Across seeds, P(pull) at the cue reaches about 0.97 within 300 trials, whenever the
cue appears; with the default seed, a cue at t = 23 gives P(pull) = 0.98 at t = 23
and 0.03 at t = 10. Once trained, δ fires at the cue. If the agent then does
nothing, δ dips right away, at the moment of the missed pull, not at the reward
time.

Choices at other times have no effect, so their probabilities are not driven
anywhere. Before the cue, the actor credits the cue's burst to whatever it did on
the step before, so that probability wanders to an arbitrary value from seed to
seed. Making the agent do nothing at those times would need a cost for pulling,
which the task as specified doesn't have.

## Layout

- `td_dopamine/task.py`: trial structure, delay-line stimulus representation, the trial types (rewarded, omission, unpredicted), the choice of cues shown, and the optional reward-delay jitter
- `td_dopamine/model.py`: the linear TD(0) learner
- `td_dopamine/cli.py`: the `--reward-jitter` / `--seed` options shared by the experiment scripts
- `run_experiment.py`: training, probe trials, and plots
- `plot_fig3.py`: the Fig. 3 3D reproduction
- `run_blocking.py`: the blocking demonstration
- `run_second_order.py`: the second-order conditioning demonstration
- `run_lever_choice.py`: the agent chooses when to pull the lever (TD(0) critic plus a δ-trained actor)

Requires NumPy and Matplotlib.
