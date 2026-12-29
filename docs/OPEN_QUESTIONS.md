# Open questions

Questions that a finished phase's answers raised, kept for later. They are **not** tasks: nothing
here is planned or scheduled, and `docs/LIMITATIONS_CHECKLIST.md` does not list them. If one is
taken up, it becomes a task there (or a study) and its entry here gets a dated line that links to it.

## From limitations phase 10 (reinforcement learning), 2026-12-27

### Q10.1 — Does a stronger centring penalty pull the car steadily closer to the centre?
- **Why it matters:** [S9d](studies/S9d.md)'s prediction B1 asked whether PPO's line moves
  steadily toward the centreline as the centring penalty b grows (0.003, 0.01, 0.03). It could not
  be judged: at b 0.03, 19 of 20 seeds never learned to finish, so they drove no lap whose distance
  from the centre could be measured. Only seed 23 has all three (2.19, 0.59, 0.48 m, ρ −1).
- **What we know:** between the two weaker strengths, b 0.003 drives further from the centre than
  b 0.01 in 10 of the 11 seeds measured at both (median +1.19 m, post hoc). Learning gets harder
  as b grows: 18, 16, 13 and 1 of 20 seeds learn to finish with no penalty and b 0.003, 0.01,
  0.03 (B2).
- **What it would take:** an arm at b 0.02, which most seeds probably still learn with, and an arm
  whose centring penalty grows from 0 to 0.03 by 30 % of the budget, as limitation L10.2's crash
  fine does (a small `reward.centre_growth` option). Both on seeds 10–29: 40 runs, about 2.5 h
  with 11 at once.

## From limitations phase 7 (the genetic algorithm), 2026-12-25

Phase 7 found that the GA's default mutation was far too gentle: nudging 5 % of the genes by
σ = 0.4 instead of 2 % by σ = 0.05 (`configs/ga_tuned.yaml`) lifts its progress on the 40 unseen
test roads from 0.80 to 0.99 of two laps ([S6e](studies/S6e.md)). Most questions below follow from
that.

### Q7.1 — Do the earlier GA verdicts hold with the tuned GA?
- **Why it matters:** every comparison of the GA with another method used the default nudge:
  S7 (imitation), S8a (ES), S8b (NEAT), S9 (PPO), S10 (hybrids), S11 and S13 (unseen roads). Those
  verdicts may understate the GA, and some may turn round.
- **What we know:** on ten roads at 40 M steps the tuned GA reaches Q 0.987 on the test roads, the
  default GA 0.802 ([S6b](studies/S6b.md)). **Partly answered 2026-12-28 by [S11c](studies/S11c.md)**
  (limitation L12.1) for the unseen-roads comparison. Read within 10 M of experience by the
  validation rule, the tuned GA reaches Q 0.997 on 40 fresh roads, clearly ahead of the default GA
  (+0.199), and is not clearly apart from DAgger, S5e's best lesson or PPO there or on hairpins.
  The other verdicts (S7, S8a, S8b, S9, S10) were not repeated with it.
- **What it would take:** run the tuned GA as one more arm beside the default in a repeat of the
  main comparison, keeping `configs/ga.yaml` so the old studies stay reproducible. It fits limitation
  L8.1 (the main comparison again) and L9.1 (S8a and S8b again).

### Q7.2 — Does the GA beat random search at all, once both are set up well?
- **Why it matters:** this is the central question in its plainest form: is breeding worth more
  than guessing fresh networks and keeping the best?
- **What we know:** in [S6c](studies/S6c.md), on one road with the validation pick, random search
  had the highest Q of every arm (0.68, against 0.54 for the default GA). That was one row, not a
  test, and random search was never trained on ten roads.
- **What it would take:** random search and the tuned GA on the ten training roads, the same budget
  and seeds, both picked on the validation roads; prediction written first.

### Q7.3 — How strong can the mutation nudge get?
- **Why it matters:** σ = 0.4 was the largest value tried, so the best setting may lie beyond the
  grid.
- **What we know:** five of S6e's 14 settings tied at the ceiling of the validation score
  (V\* = 1.000), so the validation roads can no longer rank the best ones.
- **What it would take:** a grid past σ = 0.4, and a harder validation road set to separate the
  settings (a new road set, so an ADR, as ADR-105 for the current ones).

### Q7.4 — Does the strictness of selection matter once mutation is tuned?
- **Why it matters:** [S6d](studies/S6d.md) found that stricter parent choice makes the population
  alike sooner but does not change how the chosen network drives. It tested only the gentle
  default mutation, which sets how much diversity there is to lose.
- **What we know:** diversity halves after 4.5 generations with a tournament of 7 and after
  12.5 with a tournament of 2. Diversity was measured as a distance between weights, so two networks
  that drive alike with different weights count as different.
- **What it would take:** S6d's arms again with the tuned mutation, and a diversity measured on
  driving (how differently the networks steer from the same starts).

### Q7.5 — Does a score without the inside-line shortcut change which network is chosen?
- **Why it matters:** [S6b](studies/S6b.md) part 2 found the shortcut worth about 1 % of the
  distance and the corrected score (`fitness.formula: true_speed`) changed nothing, but in 8 of 10
  seeds both runs' validation pick was the same early network, from before the runs parted.
- **What it would take:** the same comparison on roads where the inside pays more, or with a later
  pick. The reinforcement-learning version, a reward for time instead of centreline progress, is
  already limitation L10.4.

### Tool notes (small, no question to answer)
- The ancestry walk's memory no longer grows with a run, but its time still does: 0.25 s for a line
  of 304 generations (limitation L7.8).
- In the Mutation view, the grey rings of biases taken from the second parent are faint, as the
  grey lines of such weights are, and easy to miss on a busy diagram (L7.8).
- After limitation L7.6's faster rays, the exams and the live view were not timed on their own.
- One browser step (racing generation 1 from start 3) failed once in six runs during L7.7 and not
  again.
