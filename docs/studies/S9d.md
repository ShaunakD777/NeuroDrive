# Study S9d — S9's unsettled verdicts with 20 seeds, and two more centring strengths

Limitation L10.7, limitations Phase 10. Script: `scripts/study_s9d.py`. Numbers:
`S9d_results.json`. It follows [S9](S9.md), which trained PPO with seven settings on
`train_loop_01`, seeds 10–19, 10 M environment steps.

> **Status:** predictions written 2026-12-26, before any S9d run. Results follow below them.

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
