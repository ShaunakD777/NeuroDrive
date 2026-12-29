# Final validation — Can every study be made again from its configs and seeds?

Task 12.6, ADR-097. Made with `scripts/reproduce.py`; every number below is in
[REPRODUCIBILITY_results.json](REPRODUCIBILITY_results.json).

## The answer in short

Yes, on this machine, number for number.

- **Inputs.** The tracks and the 40 generated roads came out unchanged. Three demonstration
  datasets recorded again are byte-identical to the stored ones, and all 15 datasets that
  study runs pinned still have their SHA-256.
- **Analyses.** All 20 analyses ran again (20 of 20 the same).
  That covers every study script from S1 to S12, S4's ten-seed variant, the S7 follow-up and
  `final_report.py --check`. S5b, S11 and S12 also drove all their test drives again. Not one
  number in a results file changed. The only thing that moved was S5b's record of how many seconds
  its drives took.
- **Retraining.** 79 arms were made again, the lowest seed of every arm of every study that
  trains plus the baselines in each study. Each trained run repeated the first quarter of its
  units. 79 of 79 are the same as the stored runs, in 1,876,017 numbers, 5,388 files and
  41.4 MB of arrays.

One condition turned up along the way: imitation's runs reproduce only with the same BLAS thread
count they were trained with. The weights do not depend on it, but the gradient-norm and loss
diagnostics move in their last bit. Section "Failure analysis" shows why.

## Question and predictions

**Question.** If someone takes this repository, its configs and its seeds, do they get the numbers
the study reports give?

This is **reproduction**: the same code, data and seeds give the same numbers. It is not
**replication**, where new seeds or a new setup reach the same conclusion. Every study already
replicates within itself, with 5 or 10 seeds per arm. Reproduction checks the bookkeeping, that
nothing unrecorded entered between a config and its result.

Written before the checks (the Brief, decisions D1–D4):

- **P1.** `make_tracks.py` and `make_generated_tracks.py` leave `tracks/` unchanged. The expert's
  default and wide datasets, and S10's GA teacher's dataset for seed 20, record again byte for
  byte.
- **P2.** Every analysis script, run again on the stored runs, writes the same results file. The
  drives S5b, S11 and S12 make again are the same, drive by drive.
- **P3.** A run trained again from its own `config.yaml` for its first K units equals the stored
  run's first K units. That covers every metrics number, every checkpoint and exam card, and every
  extra record. It holds because of the **prefix property**: unit k depends only on the seed and
  units 1 to k − 1, and no learner has a schedule tied to the total budget (checked in `learn/`:
  no annealing, decay or schedule reads `budget.units`).
- **Same** means bit-identical. JSON numbers must read back to the identical 64-bit float, and
  `.npz` files must have the same SHA-256 (or, where their bytes differ, the same arrays). Only
  clock fields are exempt, and they are listed (`TIMING_KEYS`: `wall_clock_s`, `drive_s`). So is
  an exam card's `policy.run`, which names the run folder.
- **If something differs** (D4): stop, find the first number that differs, and report it. No study
  is edited.

## Setup

- **Code:** commit `8da83c6` (task 12.5), plus this task's checker, which changes nothing the
  studies run.
- **Machine:** Windows 11 laptop on mains power, Python 3.12.10, NumPy 2.5.3 with OpenBLAS 0.3.34.
  Nothing else ran beside the checks.
- **Sample (D1):** for every arm of every study, the run with the lowest seed. It is trained again
  for the first quarter of its units, at least 3, with `nd train --config <run>/config.yaml
  --units K` (`--epochs K` for imitation) into `runs/.repro/`. Each baseline kind is made again
  once and compared with every study's copy. A hybrid's first stage and its datasets are copied
  into `runs/.repro/` first, so the second stage finds the pinned files it names.
- **Threads:** S6 to S11 trained with one BLAS thread per process (`OMP_NUM_THREADS=1` and its
  siblings), so they were made again that way. The S4, S5a and S5c scripts and the 9A.2 and 9B.4a
  pilot runs set no limit, so they were made again with the default thread count, and also once
  with one thread, for the record.

  > **Follow-up (2026-12-28):** since limitation L12.9 (ADR-143) every new run folder records its
  > threads in `meta.json`, and `scripts/reproduce.py` retrains a run with the setting its record
  > names; the list above still serves the runs made before. This record's numbers are unchanged.
- **Time:** about 7 hours of processor time for the retraining (70 runs, up to 11 at once; the
  first pass took 38 minutes), 136 minutes for the analyses one after another, and 15
  seconds for the inputs.

How to repeat it:

1. `uv run python scripts/reproduce.py --inputs --retrain --analyses --workers 11`. This takes
   about 3½ hours and needs the study runs in `runs/` and the datasets in `data/demos/`.
2. Without options, the script only compares what `runs/.repro/` already holds. `--studies S6,S9`
   limits it.

## Results

### P1: inputs

`make_tracks.py` and `make_generated_tracks.py` both exited 0. `git diff tracks/` stayed empty: the
6 track files and the 40 roads are unchanged.

| Dataset recorded again | Frames | Seconds | `dataset.npz` | meta.json | Same |
|---|---|---|---|---|---|
| `20261104-084617-expert-default` | 39,338 | 1.8 | identical | identical | yes |
| `20261110-111643-expert-wide` | 196,765 | 2.9 | identical | identical | yes |
| `20261216-074732-network-s10-s20` | 45,160 | 1.8 | identical | identical | yes |

The meta files are compared without their id, tag, creation time and commit, which name the
recording rather than describe it.

Every dataset a study run pinned still has the SHA-256 the run's `config.yaml` names. This is the
only check for the keyboard dataset, which a person drove and no script can record again.

| Pinned dataset | Runs that pin it | SHA-256 (first 8 digits) | Unchanged |
|---|---|---|---|
| `20261104-084617-expert-default` | 60 | `72f80712` | yes |
| `20261110-111643-expert-wide` | 10 | `6de303f8` | yes |
| `20261111-073610-keyboard-s5c` | 20 | `ad1e779f` | yes |
| `20261111-073613-expert-s5c-match` | 10 | `e8014ea7` | yes |
| `20261111-073617-expert-s5c-full` | 10 | `90b32852` | yes |
| `20261216-074732-network-s10-s20` | 1 | `c0d71547` | yes |
| `20261216-074920-network-s10-s21` | 1 | `21caf854` | yes |
| `20261216-074929-network-s10-s22` | 1 | `5257ca6f` | yes |
| `20261216-074954-network-s10-s23` | 1 | `2988ac08` | yes |
| `20261216-075035-network-s10-s24` | 1 | `7d095fba` | yes |
| `20261216-075050-network-s10-s25` | 1 | `933f7957` | yes |
| `20261216-075103-network-s10-s26` | 1 | `3e232e37` | yes |
| `20261216-075120-network-s10-s27` | 1 | `f0c2c354` | yes |
| `20261216-075122-network-s10-s28` | 1 | `da6c62a4` | yes |
| `20261216-075124-network-s10-s29` | 1 | `cf360efd` | yes |

### P2: analyses

Run one after another, in the order the studies read each other's results.

| Analysis | Command | Minutes | Results files changed | Drives cached | Same |
|---|---|---|---|---|---|
| S1 | `study_s1.py` | 2.1 | none | – | yes |
| S1b | `study_s1b.py` | 13.2 | none | – | yes |
| S2a | `study_s2a.py` | 26.1 | none | – | yes |
| S2b | `study_s2b.py` | 3.8 | none | – | yes |
| S3 | `study_s3.py` | 0.8 | none | – | yes |
| S4 | `study_s4.py` | 0.0 | none | – | yes |
| S4 seeds 0-9 | `study_s4.py --seeds 0-9` | 0.0 | none | – | yes |
| S5a | `study_s5a.py` | 0.0 | none | – | yes |
| S5b | `study_s5b.py --drive` | 11.5 | none (`drive_s` only) | 32 files, all identical but for `drive_s` | yes |
| S5c | `study_s5c.py` | 0.2 | none | – | yes |
| S6 | `study_s6.py` | 1.0 | none | – | yes |
| S7 | `study_s7.py` | 0.1 | none | – | yes |
| S7 follow-up | `study_s7_followup.py` | 0.2 | none | – | yes |
| S8a | `study_s8a.py` | 0.2 | none | – | yes |
| S8b | `study_s8b.py` | 0.2 | none | – | yes |
| S9 | `study_s9.py` | 15.8 | none | – | yes |
| S10 | `study_s10.py` | 0.3 | none | – | yes |
| S11 | `study_s11.py --drive-again` | 37.1 | none | 220 files, all identical | yes |
| S12 | `study_s12.py --drive-again` | 23.2 | none | 103 files, all identical | yes |
| FINAL | `final_report.py --check` | 0.0 | none | – | yes |

"Results files changed" means a `git diff` of `docs/studies/` that differs in more than clock
fields. S11 drove every network again on the 40 roads, and S12 every driver under changed sensors,
cars and starts; every cached drive file came out identical. S5b's 32 cache files and its results file differ only
in `drive_s`, the seconds each network's drives took, which depend on what else the machine was
doing (6 processes then, 11 now). Every step count, progress, crash and novelty value is identical.

`final_report.py --check` passed. Every table number of [FINAL](FINAL.md) is still where its study
put it.

### P3: retraining

Per study (baselines counted in every study that shows them, so the 3 baseline runs appear once per
study):

| Study | Arms | Of them baselines | Units made again | Numbers | Files | Same |
|---|---|---|---|---|---|---|
| S4 | 4 | 3 | 50 | 11,490 | 27 | 4 of 4 |
| S5a | 4 | 3 | 75 | 34,046 | 73 | 4 of 4 |
| S5c | 9 | 3 | 306 | 112,000 | 240 | 9 of 9 |
| S6 | 10 | 0 | 539 | 565,029 | 274 | 10 of 10 |
| S7 | 7 | 3 | 517 | 146,092 | 157 | 7 of 7 |
| S8a | 6 | 3 | 41 | 105,203 | 90 | 6 of 6 |
| S8b | 6 | 3 | 55 | 69,043 | 101 | 6 of 6 |
| S9 | 10 | 3 | 3,024 | 528,612 | 3,522 | 10 of 10 |
| S10 | 9 | 3 | 305 | 138,123 | 438 | 9 of 9 |
| S11 | 7 | 3 | 426 | 91,794 | 334 | 7 of 7 |
| 9A2-pilot | 5 | 0 | 78 | 55,731 | 104 | 5 of 5 |
| 9B4a-first | 2 | 0 | 12 | 18,854 | 28 | 2 of 2 |

Every arm:

| Study | Arm | Seed | Units made again | Threads | Numbers | Files | Same | Under one thread |
|---|---|---|---|---|---|---|---|---|
| S4 | `hand_neuron/baseline` | – | whole baseline | 1 | 941 | 3 | yes | – |
| S4 | `random_network/baseline` | 0 | whole baseline | 1 | 897 | 3 | yes | – |
| S4 | `random_search/s4` | 0 | 50 of 200 | default | 8,655 | 19 | yes | same |
| S4 | `scripted_expert/baseline` | – | whole baseline | 1 | 997 | 2 | yes | – |
| S5a | `hand_neuron/baseline` | – | whole baseline | 1 | 941 | 3 | yes | – |
| S5a | `imitation/s5a` | 0 | 75 of 300 | default | 31,211 | 65 | yes | 21 metrics lines differ |
| S5a | `random_network/baseline` | 0 | whole baseline | 1 | 897 | 3 | yes | – |
| S5a | `scripted_expert/baseline` | – | whole baseline | 1 | 997 | 2 | yes | – |
| S5c | `dagger/s5c-dh` | 0 | 3 of 10 | default | 3,657 | 9 | yes | 1 metrics lines differ |
| S5c | `dagger/s5c-dw` | 0 | 3 of 10 | default | 3,776 | 9 | yes | same |
| S5c | `hand_neuron/baseline` | – | whole baseline | 1 | 941 | 3 | yes | – |
| S5c | `imitation/s5c-cw` | 0 | 75 of 300 | default | 9,509 | 19 | yes | 14 metrics lines differ |
| S5c | `imitation/s5c-efull` | 0 | 75 of 300 | default | 31,043 | 65 | yes | 43 metrics lines differ |
| S5c | `imitation/s5c-ematch` | 0 | 75 of 300 | default | 31,351 | 65 | yes | 16 metrics lines differ |
| S5c | `imitation/s5c-human` | 0 | 75 of 300 | default | 29,829 | 65 | yes | 20 metrics lines differ |
| S5c | `random_network/baseline` | 0 | whole baseline | 1 | 897 | 3 | yes | – |
| S5c | `scripted_expert/baseline` | – | whole baseline | 1 | 997 | 2 | yes | – |
| S6 | `ga/s6-finish` | 0 | 9 of 36 | 1 | 45,308 | 20 | yes | – |
| S6 | `ga/s6-ga` | 0 | 10 of 40 | 1 | 60,258 | 31 | yes | – |
| S6 | `ga/s6-n100` | 0 | 7 of 25 | 1 | 72,582 | 18 | yes | – |
| S6 | `ga/s6-n20` | 0 | 32 of 125 | 1 | 70,742 | 58 | yes | – |
| S6 | `ga/s6-p005` | 0 | 9 of 36 | 1 | 42,744 | 21 | yes | – |
| S6 | `ga/s6-p01` | 0 | 13 of 49 | 1 | 89,518 | 29 | yes | – |
| S6 | `ga/s6-progress` | 0 | 9 of 36 | 1 | 45,308 | 20 | yes | – |
| S6 | `ga/s6-s002` | 0 | 9 of 35 | 1 | 45,308 | 21 | yes | – |
| S6 | `ga/s6-s02` | 0 | 14 of 54 | 1 | 76,713 | 29 | yes | – |
| S6 | `random_search/s6-rs` | 0 | 427 of 1707 | 1 | 16,548 | 27 | yes | – |
| S7 | `dagger/s7-dagger` | 10 | 3 of 10 | 1 | 3,761 | 9 | yes | – |
| S7 | `ga/s7-ga` | 10 | 13 of 52 | 1 | 88,485 | 42 | yes | – |
| S7 | `hand_neuron/baseline` | – | whole baseline | 1 | 941 | 3 | yes | – |
| S7 | `imitation/s7-imitation` | 10 | 75 of 300 | 1 | 31,661 | 65 | yes | – |
| S7 | `random_network/baseline` | 0 | whole baseline | 1 | 897 | 3 | yes | – |
| S7 | `random_search/s7-random_search` | 10 | 426 of 1702 | 1 | 19,350 | 33 | yes | – |
| S7 | `scripted_expert/baseline` | – | whole baseline | 1 | 997 | 2 | yes | – |
| S8a | `es/s8a-es` | 20 | 14 of 54 | 1 | 10,509 | 20 | yes | – |
| S8a | `es/s8a-es_lr02` | 20 | 14 of 54 | 1 | 9,612 | 18 | yes | – |
| S8a | `ga/s8a-ga` | 20 | 13 of 50 | 1 | 82,247 | 44 | yes | – |
| S8a | `hand_neuron/baseline` | – | whole baseline | 1 | 941 | 3 | yes | – |
| S8a | `random_network/baseline` | 0 | whole baseline | 1 | 897 | 3 | yes | – |
| S8a | `scripted_expert/baseline` | – | whole baseline | 1 | 997 | 2 | yes | – |
| S8b | `ga/s8b-ga_small` | 20 | 14 of 53 | 1 | 23,828 | 41 | yes | – |
| S8b | `hand_neuron/baseline` | – | whole baseline | 1 | 941 | 3 | yes | – |
| S8b | `neat/s8b-neat` | 20 | 20 of 77 | 1 | 22,289 | 27 | yes | – |
| S8b | `neat/s8b-neat_fixed` | 20 | 21 of 84 | 1 | 20,091 | 25 | yes | – |
| S8b | `random_network/baseline` | 0 | whole baseline | 1 | 897 | 3 | yes | – |
| S8b | `scripted_expert/baseline` | – | whole baseline | 1 | 997 | 2 | yes | – |
| S9 | `hand_neuron/baseline` | – | whole baseline | 1 | 941 | 3 | yes | – |
| S9 | `ppo/s9-centring` | 10 | 2081 of 8321 | 1 | 227,798 | 2113 | yes | – |
| S9 | `ppo/s9-default` | 10 | 81 of 324 | 1 | 42,673 | 159 | yes | – |
| S9 | `ppo/s9-entropy_0003` | 10 | 81 of 323 | 1 | 38,993 | 151 | yes | – |
| S9 | `ppo/s9-entropy_001` | 10 | 79 of 315 | 1 | 42,317 | 157 | yes | – |
| S9 | `ppo/s9-gamma_095` | 10 | 538 of 2152 | 1 | 84,126 | 604 | yes | – |
| S9 | `ppo/s9-gamma_0999` | 10 | 76 of 301 | 1 | 43,082 | 156 | yes | – |
| S9 | `ppo/s9-no_crash_penalty` | 10 | 88 of 349 | 1 | 46,788 | 174 | yes | – |
| S9 | `random_network/baseline` | 0 | whole baseline | 1 | 897 | 3 | yes | – |
| S9 | `scripted_expert/baseline` | – | whole baseline | 1 | 997 | 2 | yes | – |
| S10 | `ga/s10-imitation_ga` | 220 | 3 of 11 | 1 | 17,956 | 14 | yes | – |
| S10 | `hand_neuron/baseline` | – | whole baseline | 1 | 941 | 3 | yes | – |
| S10 | `imitation/s10-ga_student` | 120 | 25 of 100 | 1 | 7,771 | 17 | yes | – |
| S10 | `imitation/s10-imitation` | 20 | 75 of 300 | 1 | 31,257 | 65 | yes | – |
| S10 | `ppo/s10-ga_ppo` | 320 | 51 of 204 | 1 | 23,388 | 93 | yes | – |
| S10 | `ppo/s10-imitation_ppo` | 220 | 72 of 288 | 1 | 23,385 | 108 | yes | – |
| S10 | `ppo/s10-ppo` | 20 | 79 of 314 | 1 | 31,531 | 133 | yes | – |
| S10 | `random_network/baseline` | 0 | whole baseline | 1 | 897 | 3 | yes | – |
| S10 | `scripted_expert/baseline` | – | whole baseline | 1 | 997 | 2 | yes | – |
| S11 | `actor_critic/s11-actor_critic` | 20 | 190 of 760 | 1 | 43,356 | 248 | yes | – |
| S11 | `dagger/s11-dagger` | 20 | 3 of 10 | 1 | 3,739 | 9 | yes | – |
| S11 | `hand_neuron/baseline` | – | whole baseline | 1 | 941 | 3 | yes | – |
| S11 | `random_network/baseline` | 0 | whole baseline | 1 | 897 | 3 | yes | – |
| S11 | `random_search/s11-random_search` | 20 | 110 of 437 | 1 | 11,306 | 23 | yes | – |
| S11 | `reinforce/s11-reinforce` | 20 | 123 of 490 | 1 | 30,558 | 46 | yes | – |
| S11 | `scripted_expert/baseline` | – | whole baseline | 1 | 997 | 2 | yes | – |
| 9A2-pilot | `es/pilot-base` | 90 | 13 of 49 | default | 8,541 | 16 | yes | same |
| 9A2-pilot | `es/pilot-lr01` | 90 | 21 of 81 | default | 14,418 | 26 | yes | same |
| 9A2-pilot | `es/pilot-lr05` | 90 | 13 of 50 | default | 11,232 | 22 | yes | same |
| 9A2-pilot | `es/pilot-sig02` | 90 | 14 of 54 | default | 10,509 | 20 | yes | same |
| 9A2-pilot | `es/pilot-sig10` | 90 | 17 of 65 | default | 11,031 | 20 | yes | same |
| 9B4a-first | `neat/first` | 0 | 8 of 30 | default | 9,490 | 15 | yes | same |
| 9B4a-first | `neat/first-n150` | 0 | 4 of 15 | default | 9,364 | 13 | yes | same |

"Units" are generations for the GA, ES and NEAT, epochs for imitation, rounds for DAgger, policy
updates for REINFORCE, the actor-critic and PPO, and batches of 20 fresh networks for random search. Arms
with a budget in environment steps have different unit counts per arm, such as S6's N = 20 GA with
125 generations against N = 100 with 25.

## Failure analysis

Six arms did not match at first. That is the inspected failure of this study.

**What differed.** The first retraining ran every arm with one BLAS thread. Six arms differed:
S5a's imitation and five S5c arms (imitation with the human, the expert at full and matched size,
the hand-coarsened expert, and DAgger on the human's data). In every one of them:

- every checkpoint and every exam card was identical;
- only `metrics.jsonl` differed, in 1 to 43 lines;
- the first difference was the last digit of a diagnostic. For S5a, at epoch 3, the steering part
  of the validation loss was 0.0007275575422179123 stored and 0.0007275575422179122 made again.
  Those are two neighbouring 64-bit floats, a relative difference of about 1 in 10¹⁶.

**Why.** Floating-point addition is not associative. In Python, (0.1 + 0.2) + 0.3 gives
0.6000000000000001, but 0.1 + (0.2 + 0.3) gives 0.6. OpenBLAS splits a long dot product across its
threads, so each thread sums its share and the partial sums are added at the end. With one thread
the order is different, and so can be the last bit.

Imitation computes its diagnostics (gradient norm, training and validation loss by part) as matrix
products over the whole dataset, tens of thousands of frames (39,338 for S5a). That is long enough
for OpenBLAS to split.
Its weight updates use mini-batches of 256 frames. Their sums came out the same either way: the
weights were identical, and only the reported diagnostics moved.

**The test.** S5a, seed 0, was trained again for 4 epochs both ways:

- with the default thread count, the run matched the stored one in all 3,870 numbers;
- with one thread, the stored difference came back.

No code commit after those runs touched the imitation learner or the network maths in a way that
could explain it. The S7 imitation runs, made later with one thread, matched under one thread.

**What it means.** The studies were right to compare at the stored settings. The thread count is
part of the environment, like the NumPy version. S4, S5a and S5c ran with the default and S6 to S12
with one thread, and both were reproduced as they were made. With the S4, S5a and S5c arms trained
again at the default thread count, all 79 arms match. The one-thread outcome stays in the table
above. The run folder does not record the thread setting, and that is a gap (see the conclusion).

Two false alarms of the checker itself, found and fixed before this record:

- **Line endings.** On Windows the scripts write their results with CRLF line ends, which git
  stores as LF. `git status` lists such a file as changed, although `git diff` shows nothing. The
  check now uses `git diff`, so it compares content.
- **Clock times inside S5b's cache.** The first version compared cache files by their whole bytes.
  It now compares them array by array where the bytes differ, leaving out the listed clock arrays.

## Conclusion

| Prediction | Verdict |
|---|---|
| P1: inputs made again are identical | **supported** |
| P2: every analysis writes the same numbers | **supported** (S5b differs only in its clock field `drive_s`) |
| P3: retrained prefixes equal the stored runs | **supported** at the thread count each study used; under one thread, 6 imitation arms differ in the last bit of diagnostics, never in weights |

**Limits:**

- Only the lowest seed of each arm was trained again, and only its first quarter of units. The
  prefix property makes the rest the same code path, but those units were not rerun here.
- The check ran on the machine that made the runs. Another processor, operating system or
  NumPy/OpenBLAS build can change last bits the same way the thread count does, and over hundreds
  of generations a chaotic learner, such as the GA, can amplify one bit into a different run. On
  another machine expect **replication**, the same conclusions with somewhat different numbers,
  rather than reproduction.
- Figures were not compared. `uv run --with matplotlib` may fetch another matplotlib version, which
  draws the same numbers with different bytes.
- The keyboard dataset cannot be recorded again, so only its fingerprint was checked.
- The run folder does not record the BLAS thread count. A future version of the run-folder contract
  should store it in `meta.json`, as it stores the commit and the versions.

## What this teaches about AI

A learning result is a function of the code, the data, the seed and the arithmetic underneath. Fix
all four and a run made weeks apart is identical to the last bit, here in 1.9 million numbers. A
run is not "a training run that went well", it is a computation anyone can redo and check.

The fourth input is easy to forget. Even the order in which a processor adds numbers is part of the
experiment. It changed nothing that matters here, the weights and the driving, but it would have
broken a naive bit-for-bit claim. Saying exactly what is held fixed, and checking it, is what makes
a result trustworthy, more than any single good number.

## Follow-up: whole runs, other seeds, and the limitation studies (limitations L12.10 and L12.14)

*Predictions written 2026-12-29, before any of these runs.* Everything above is task 12.6's record and
stays unchanged. It left two gaps: only each arm's lowest seed was trained again, and only for its first
quarter of units; and the studies made since then, in the limitations phases, were never checked.

**What is made again** (`scripts/reproduce.py --limitations`):

- **Whole runs (`--whole`).** The 13 arms of S11: nine methods from scratch and four hybrids, each from
  the study that trained it. The lowest seed is trained again from its first to its last unit, the
  highest seed for its first quarter.
- **The limitation studies' runs (`--retrain`).** The lowest seed of every arm of the 26 studies since
  task 12.6 that trained or made baselines, for its first quarter of units.
- **Their analyses (`--analyses`).** Every study script from S1c to S13 again. Studies that need no
  stored run (S1c, S2c, S2d, S3b) compute every number again in a copy of the repository.

**One exception to the prefix property.** Two options added since task 12.6 read a run's total budget:
the shrinking noise and the growing crash fine of Study S9b. A run cut to a quarter of its budget would
follow another schedule. Those two arms start with their whole budget and are stopped after the quarter.

**Predictions:**

- **P4 (L12.10):** all 26 runs, 13 whole and 13 quarters of another seed, equal their stored runs in
  every number and every array.
- **P5 (L12.14):** every retrained arm of the limitation studies equals its stored run.
- **P6 (L12.14):** every analysis leaves its results file unchanged.

"Equal" is as strict as above. A difference is reported, not repaired in the study.

### Results (2026-12-29)

Full record: [REPRODUCIBILITY_limitations.json](REPRODUCIBILITY_limitations.json).

| What was made again | Compared | Equal | Numbers compared |
|---|---|---|---|
| S11's 13 arms, lowest seed, whole runs | 13 runs | 13 | 1,327,105 in both rows |
| S11's 13 arms, highest seed, first quarter | 13 runs | 13 | |
| The limitation studies' arms, first quarter | 148 arms | 148 (146 on the first pass) | 5,538,862 |
| The limitation studies' analyses | 52 commands | 52 (49 of 50 on the first pass) | every results file, whole |

- **P4 holds.** All 26 runs are equal. A whole run repeats to its last unit, so the first quarter was
  not a lucky part, and another seed repeats as well as the lowest.
- **P5 holds for the runs, after a repair of the check.** On the first pass two arms of S6c counted as
  different, each for one missing exam card. S6's ablation arms train without exams, and their study
  examines the chosen checkpoint afterwards. In these two that checkpoint is generation 5, inside the
  retrained quarter. The check now takes that exam on the retrained network too, and both cards are
  equal. Every number and every network had already been equal.
- **P6 fails strictly, by one file.** `S11f_results.json` changed in the 17th digit of a few averages.
  The cause is the one found above for imitation's diagnostics: the stored file was computed with the
  matrix library free to choose its threads, the check used one thread. Run twice with free threads it
  equals the stored file byte for byte, and on one thread it always gives the other version. No printed
  number or verdict of S11f is touched. The study stays as it is; the check now runs it as it was made.

**Two analyses were added after the first pass**, because the check's list had missed them: S5i part 2
and the first part of S1c. Both are
equal; in S1c's, two entries that hold dated folder names and a "file written" note are left out.

**What was not covered.** The limitation studies' stored test drives were read, not driven again. Everything ran on
the machine that made the originals; [REPLICATION.md](REPLICATION.md) (limitation L12.7) asks about
another platform.
