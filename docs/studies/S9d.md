# Study S9d — S9's unsettled verdicts with 20 seeds, and two more centring strengths

Limitation L10.7, limitations Phase 10. Script: `scripts/study_s9d.py`. Numbers:
`S9d_results.json`. It follows [S9](S9.md), which trained PPO with seven settings on
`train_loop_01`, seeds 10–19, 10 M environment steps.

> **Status:** predictions written 2026-12-26, before any S9d run. Results (2026-12-27) follow below them: W2, R2, Y1, L1 and B2 hold on 20 seeds; B1 could not be judged.

## Why

Three of S9's verdicts stand on thin ground:

- **W2 and R2** (the centring penalty brings the driver closer to the centre, and cuts the apex
  less) were judged on only **5 pairs**: the other five `centring` seeds never finished a drive,
  so they had no line to measure. W2: +1.79 m [+1.06, +2.19]; R2: +0.70 m [+0.31, +2.32].
- **Y1** (γ 0.95 learns to finish later) held only just: +0.16 [+0.005, +0.60] on log10 steps.
- **L1** (PPO laps within fewer steps than the GA) was not settled: −0.83 [−1.88, +1.15].

Only one centring strength was tried (b = 0.01 per metre off-centre per step), and S9 found after
the runs that the penalty made standing still more likely. Two more strengths show whether the
effect grows with b.

## Design

- **New runs** (S9's own configs with only the seed changed, S9's tags, `"study": "S9d"`, 10 M
  environment steps on `train_loop_01`):
  - `centring` (b 0.01) and `gamma_095` on seeds 20–29 (20 runs);
  - `centring_0003` (b 0.003) and `centring_003` (b 0.03): S9's `default` with only
    `reward.centre_penalty` changed, on seeds 10–29 (40 runs).
- **Reused, not trained:**
  - S9's stored runs of `default`, `centring` and `gamma_095` on seeds 10–19, read from
    `S9_results.json` as S9 stored them;
  - S10's `ppo` runs on seeds 20–29 as `default`: S9's default config with only the seed and the
    tag changed (checked by the script);
  - the GA: S7's runs (seeds 10–19) and S8a's (20–29), each cut at 10 M environment steps as S9
    cut S7's.
- **The new runs' checkpoints** (the rule's and the last) are driven with their own noise by S9's
  drive function, 5 repeats of the exam's 50 starts, as S9 did.
- **Statistics.** S9's own: the paired median difference with a bootstrap 95 % interval (10,000
  resamples, seed 2026), at least 3 pairs; L1 unpaired, on log10 steps, "never" as 8.0.

## Predictions (written before any run)

| ID | Prediction | Holds when |
|---|---|---|
| W2 | The centring penalty brings the noisy driver closer to the centreline | paired off_centre, default − centring, on all 20 seeds: interval above 0 |
| R2 | The centring penalty cuts the apex less | paired e_in, default − centring, 20 seeds: interval above 0 |
| Y1 | γ 0.95 learns to finish later | paired log10 E_fin, gamma_095 − default, 20 seeds: interval above 0 |
| L1 | PPO laps within fewer environment steps than the GA | median log10 E_lap, PPO − GA, 20 seeds each, unpaired: interval below 0 |
| B1 | The distance from the centre falls as b grows (0.003 → 0.01 → 0.03) | Spearman's ρ of off_centre against b, per seed with all three measured; median ρ below 0, interval below 0 |
| B2 | Fewer seeds learn to finish as b grows | fewer of 20 seeds reach E_fin with b 0.03 than with b 0.003 |

W2, R2, Y1 and L1 are judged on all 20 seeds by S9's own rules. Seeds 20–29 alone are reported
beside them, and S9's verdicts on seeds 10–19 stay as S9 reported them.

- *Spearman's ρ, example.* A seed with off_centre 1.6, 1.1 and 0.4 m at b 0.003, 0.01 and 0.03
  ranks the distances 3, 2, 1 against the strengths 1, 2, 3: ρ = −1. A seed with 1.1, 1.6, 0.4
  gives ρ = −0.5.

**Estimated time.** S9's 70 runs took 4 h 49 min with 11 at once; 60 runs here, about
4–4.5 h (`centring` runs are the slowest, because standing cars end after 2 s and an update is
short), then about 15 min of analysis.

**Command.** `uv run python scripts/study_s9d.py --train --only-train --workers 11`, then
`uv run --with matplotlib python scripts/study_s9d.py --figures` (twice: the results file must be
the same bytes both times).

## Results (2026-12-27)

The 60 runs trained from 06:46 to 10:20 with 11 at once (3 h 34 min). The analysis ran twice
and gave the same bytes. The checks hold: S10's PPO runs differ from S9's default config only in
their tag (all 10 seeds), and the expert's line is S9's again.

| ID | 20 seeds | seeds 20–29 alone | S9 (seeds 10–19) |
|---|---|---|---|
| W2 off_centre, default − centring | **+1.79 m [+1.61, +2.04], 13 pairs: holds** | +1.81 [+1.61, +2.04], 8 pairs | +1.79 [+1.06, +2.19], 5 pairs |
| R2 e_in, default − centring | **+1.28 m [+0.70, +1.89], 13 pairs: holds** | +1.79 [+0.82, +2.39], 8 pairs | +0.70 [+0.31, +2.32], 5 pairs |
| Y1 log10 E_fin, γ 0.95 − default | **+0.26 [+0.15, +0.35], 20 pairs: holds** | +0.33 [+0.22, +0.50] | +0.16 [+0.005, +0.60] |
| L1 log10 E_lap, PPO − GA (unpaired medians) | **−0.85 [−1.18, −0.54]: holds** | −1.00 [−1.65, −0.54] | −0.83 [−1.88, +1.15], failed |
| B1 ρ of off_centre against b | **fails: untestable**, 1 seed of 20 has all three | | |
| B2 seeds reaching E_fin | **holds**: b 0.003 16, b 0.01 13, b 0.03 1 (default 18) | | |

- **S9's three narrow verdicts are confirmed, and the unsettled one is settled.** With twice the
  seeds, W2 and R2 rest on 13 pairs instead of 5, and their intervals are narrower and still well
  above 0. Y1, which S9's interval cleared 0 by only 0.005, now clears it by 0.15. On seeds 20–29
  alone all four hold too. **L1 now holds:** PPO's first lap needs a median 0.64 M environment
  steps, against 4.54 M for the GA (17 of 20 seeds each lap within 10 M), a factor of about 7.
- **B1 cannot be judged:** the strongest penalty, b 0.03, stopped 19 of 20 seeds from ever
  learning to finish, so their noisy driver never drove a lap whose distance from the centre
  could be measured. Only seed 23 has a distance at all three strengths (ρ −1). By the rule
  written first, B1 is not supported.
- **B2 holds, strongly:** the harder the penalty, the fewer seeds learn to finish: 16, 13, 1 of
  20 for b 0.003, 0.01, 0.03, against 18 without a penalty. At b 0.03 standing still is cheaper
  than wobbling off the centreline while learning to drive.
- **Post hoc, labelled as such:** between b 0.003 and b 0.01, on the 11 seeds where both noisy
  drivers finish, the weaker penalty drives further from the centre in 10 (median +1.19 m). So
  the direction B1 predicted shows between the two weaker strengths.
- **The price of centring (from S9, seen again):** the centred noisy driver finishes fewer of the
  exam's starts. Its median T over 20 seeds is 0.00, against 0.37 for the default and 0.77 for
  b 0.003. The exam's noise-free driver finishes everything (T 1.00) in all three.

**What it means.** The reward's design sets the line. A small centring penalty moves the noisy
driver about 1.8 m closer to the centreline and cuts the apex less, on 20 seeds now, not 5. It
also makes learning harder: the stronger the penalty, the fewer seeds learn at all, and at
b 0.03 almost none do. A shorter discount horizon (γ 0.95) learns to finish later. PPO finds its
first lap with about a seventh of the GA's experience on this loop.
