# LunarLaunch

Training PPO agents to land in Gymnasium's `LunarLander-v3`, then asking *why the agent still fails* and how much of that can be fixed.

**Headline results — 1,000 fixed evaluation seeds, deterministic policy**

| Configuration | Success |
|---|---:|
| PPO after 300k steps (V3) | 93.1% |
| PPO after 800k steps (V4) | 96.1% |
| V4 + hand-written post-contact rule | 96.6% |

Pure PPO improves from 93.1% to 96.1% with additional training. A simple post-contact stillness rule reduces timeouts further, with the size of the improvement varying across evaluation seeds. The rule is hand-written logic on top of the policy and is reported separately from the PPO results.

## Demo

| Successful landing (V4) | Crash example (V3) |
|---|---|
| ![V4 landing](assets/v4_landing.gif) | ![V3 crash](assets/v3_crash_seed1020.gif) |

## Results

Evaluation uses seeds `1000–1999`. *Success* is determined using Gymnasium's episode state: the episode terminates, the lander has not crashed, and the lander body is asleep. Landing on the designated pad is not required. Confidence intervals are 95% Wilson intervals.

| Configuration | Success | 95% CI | Crashes | Timeouts | Avg reward |
|---|---:|---|---:|---:|---:|
| V3 PPO (300k steps) | 93.1% | 91.4–94.5 | 30 | 39 | 243.3 |
| V3 + rest rule | 96.9% | 95.6–97.8 | 30 | 1 | 245.1 |
| V4 PPO (800k steps) | 96.1% | 94.7–97.1 | 23 | 16 | 262.0 |
| V4 + rest rule | 96.6% | 95.3–97.6 | 23 | 11 | 262.2 |

Earlier checkpoints, evaluated on the same seeds using the repository's NumPy backend, which closely reproduces the Stable-Baselines3 policy's outcomes:

| Checkpoint | Training steps | Success | Crashes | Timeouts |
|---|---:|---:|---:|---:|
| V1 (original reward) | 100k | 0.1% | 6 | 993 |
| Custom shaped reward (from scratch) | 100k | 3.2% | 55 | 913 |
| V2 | 200k | 76.1% | 232 | 7 |

Success appears only after 200k+ training steps, and continued training improved performance. V4 was trained as a controlled continuation of V3, using the same PPO settings and additional training steps.

## What goes wrong, and why

### Timeouts

Timeouts were the largest failure mode for V3.

In the six timeout episodes examined, the lander comes to rest on sloped terrain just outside the landing pad (horizontal position approximately 0.23–0.31, tilt approximately 13–16 degrees). The policy then alternates between no-op and a side engine every step.

These engine impulses keep the Box2D body awake, preventing episode termination until the 1,000-step time limit is reached.

![Timeout example, seed 1051](analysis/failure_analysis/episode_seed_1051.png)

### Crashes

In the three crashes examined, one leg touches the terrain several steps before the other. The spin begins at the first single-leg contact, and the policy continues firing an orientation engine through the contact.

These crashes are not fixed by the post-contact rest rule.

![Crash example, seed 1020](analysis/failure_analysis/episode_seed_1020.png)

## The rest rule

A small hand-written rule was added on top of the PPO policy.

If either landing leg is in contact with the terrain and the lander is nearly still:

- Horizontal velocity is below 0.1.
- Vertical velocity is below 0.1.
- Angular velocity is below 0.1.

The action is forced to no-op (`0`). The implementation is in `src/landing_rules.py`.

On the original evaluation seeds, this removed 38 of 39 V3 timeouts without increasing crashes.

Because the thresholds were selected after inspecting failures, the rule was also evaluated on 1,000 unseen seeds (`2000–2999`) using the NumPy backend.

| Configuration | Success | Crashes | Timeouts |
|---|---:|---:|---:|
| V3 PPO | 94.8% | 21 | 31 |
| V3 + rest rule | 97.9% | 21 | 0 |
| V4 PPO | 95.9% | 18 | 23 |
| V4 + rest rule | 97.0% | 18 | 12 |

The rule improves success on these unseen seeds as well.

V4's remaining timeouts differ from V3's. In the examined episodes, the lander is upright near the pad centre with almost zero velocity, but neither leg-contact flag is set. Therefore, the contact-based rule does not activate.

A separate rule based on being near the ground and nearly still removes some of these timeouts, but can also turn a few episodes into crashes. It was not adopted as the reported version to avoid further tuning against the same evaluation data.

## Reward shaping (inconclusive)

A potential-based reward-shaping wrapper (`src/custom_env.py`) was trained from scratch for 100k steps and achieved 3.2% success.

The original-reward agent at the same training budget achieved 0.1%.

An earlier comparison against the 200k-step V2 agent suggested a much larger difference, but that comparison used unequal training budgets. The results therefore do not establish that reward shaping helps or hurts. Neither 100k-step agent had learned to land reliably.

## Reproduce

### 1. Set up the environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Evaluate V3 and V4

Original PPO policies:

```powershell
python src\evaluate_models.py --models ppo_lunar_lander_v3_original ppo_lunar_lander_v4 --start 1000 --n 1000 --out eval_1000_none.csv
```

With the post-contact rest rule:

```powershell
python src\evaluate_models.py --models ppo_lunar_lander_v3_original ppo_lunar_lander_v4 --start 1000 --n 1000 --rule rest --out eval_1000_rest.csv
```

Held-out evaluation:

```powershell
python src\evaluate_models.py --models ppo_lunar_lander_v3_original ppo_lunar_lander_v4 --start 2000 --n 1000 --rule rest --out eval_heldout_rest.csv
```

The optional `--backend numpy` runs evaluation without PyTorch.

### 3. Generate a demo GIF

```powershell
python src\make_demo_gif.py --model ppo_lunar_lander_v4 --seed 1000 --out assets\v4_landing.gif
```

### 4. Continue training

The V4 training script continues from V3:

```powershell
python src\train_v4.py --base ppo_lunar_lander_v3_original --out ppo_lunar_lander_v4_experiment --steps 500000
```

The script is configured to avoid overwriting existing checkpoints.

## Limitations

- Only one training run was performed per checkpoint, so variability across independent training runs is not measured.
- V1 through V4 are continuations of one training run with default PPO settings and a single environment, not independent experiments.
- The rest rule is a hand-written controller layer, not a learned improvement.
- Its thresholds were selected after inspecting failures, although the rule was subsequently tested on unseen evaluation seeds.
- Failure analysis covers a limited number of episodes: six V3 timeouts, three V3 crashes, and a small number of V4 timeout episodes.
- Results depend on the pinned Gymnasium and Box2D versions.

## Project structure

```text
LunarLaunch/
├── README.md
├── requirements.txt
├── .gitignore
├── src/                 # Training, evaluation and shared modules
├── models/              # Trained PPO checkpoints
├── results/             # Evaluation CSVs and result summaries
├── analysis/            # Trajectories, diagnostics and plots
├── assets/              # Demo GIFs
└── archive/             # Earlier experiments
```

---

**LunarLaunch** explores how reinforcement learning agents learn to land, how their failures can be diagnosed, and how small rule-based interventions can improve practical outcomes.