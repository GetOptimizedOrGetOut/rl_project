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

## Layout

- `td_dopamine/task.py`: trial structure, delay-line stimulus representation, the trial types (rewarded, omission, unpredicted), and the choice of cues shown
- `td_dopamine/model.py`: the linear TD(0) learner
- `run_experiment.py`: training, probe trials, and plots
- `plot_fig3.py`: the Fig. 3 3D reproduction
- `run_blocking.py`: the blocking demonstration

Requires NumPy and Matplotlib.
