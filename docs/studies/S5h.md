# Study S5h — Clones that start moving, and the unexplained +30° weakness

Limitation L6.5. It builds on [S5b](S5b.md), whose networks and 300 shifted starts it uses again, and on
the clones of [S13](S13.md) and [S5e](S5e.md). Nothing is trained.

*Status: done 2026-12-21. Predictions written 2026-12-20, before any drive of this study (commit `9aa1dd9`).*

## The answer

1. **Starting in motion does not hurt the clones; it helps them.** On starts the expert can recover at both speeds, the
   early clones finish **13 points more** at 15 m/s than from rest (median of ten seeds +0.131, 95 % interval +0.036 to
   +0.160). My prediction said the opposite.
2. **The +30° weakness belongs to the network, and it is a car that never pulls away.** Turned 30° left and standing still,
   an early clone answers with the **brake** (−0.56) instead of the accelerator (+0.98 when turned right). It stays where
   it is from 89 % of those starts, on the loop and, more often still, on its mirror image.
3. **Clones taught on ten roads have no such gap** (+0.02 instead of +0.54). Clones taught with rescues finish at
   least 99.6 % of the recoverable starts, in every seed and all seven conditions.

## Question and predictions

**Question.** S5b moved and turned the starts of cloned drivers, always from rest, and left two things open.
1. What happens when the car is already moving? A push at speed leaves less time to recover.
2. Why did the clones fail when turned 30° to the **left** (median share finished 0.11) but mostly cope when
   turned 30° to the **right** (0.71)?

For the second question there are two explanations:
- **the network:** the teacher's loop bends mostly left, so the lesson holds few examples of steering right,
  and a car pointing left needs exactly that;
- **the road:** on a loop that bends left, a car pointing left heads for the inner edge.

Driving the same networks on the **mirror image** of the loop separates them. The network stays the same, the
road changes side.

**Starts.** S5b's 300: the exam's 10 starts on `train_loop_01`, each moved by 30 shifts (−4.5 to +3 m sideways,
−30° to +30° turned, left positive), at 0, 5, 10, 15 and 20 m/s; and the same shifts on `train_loop_01_mirror`
at 0 and 15 m/s. That track is held out: it is only driven here, never learned from. Two laps, 92 s.

**Networks**, ten seeds each, as their own studies chose them:

| Name | What it is |
|---|---|
| `early` | S5b's first network of each run that laps the loop (S5a, one road) |
| `late` | S5b's network with the lowest validation loss |
| `ten_roads` | S13's clones, taught on ten roads, five of them mirror images of the other five |
| `rescues` | S5e's clones of the lesson that is half rescues |

**Measures.** A start is *recoverable* if the scripted expert finishes from it on the same road at the same speed; only
those count.
- **C(θ)** is the share of the recoverable starts turned by θ that a network finishes.
- The **gap** is A = C(−30°) − C(+30°). A positive gap means weaker when turned left.
- With A_loop and A_mirror of the same network, **own = (A_loop + A_mirror) ÷ 2** is the part that stays when the road is
  mirrored, so it belongs to the network. **Road = (A_loop − A_mirror) ÷ 2** changes side with the road.

*Worked example.* C(−30°) = 0.71 and C(+30°) = 0.11 give A = +0.60. If the same network has A = +0.20 on the
mirrored loop, own = 0.40 and road = 0.20: two thirds of the gap belong to the network.

**Predictions** (from the limitations Phase 6 Brief, 2026-12-20):
- **P1:** at 15 m/s the early networks finish clearly fewer starts than from rest (paired by seed, on starts
  recoverable at both speeds; the bootstrap 95 % interval lies below 0).
- **P2:** on the mirrored loop, from rest, A stays positive in at least 8 of the 10 early networks: the
  network is the cause.
- **P3:** the ten-road clones have a clearly smaller gap A on the loop, from rest, than the early networks
  (unpaired, interval below 0).

**Known before the predictions were committed:** S5b's results, so also A on the loop from rest for `early`
and `late`. A timing check of the script also printed two counts: the expert finishes 222 of the 300
starts at 15 m/s, and the early network of seed 0 finishes 244 of 300 on the mirrored loop from rest. The
`late` and `rescues` networks are described without a prediction.

**The failure to inspect** (rule fixed before the drives): the early network that loses the most between rest and
15 m/s, at the mildest start it finishes from rest and crashes from at 15 m/s (|δ| ÷ 1.5 m + |θ| ÷ 15°, ties: the
lowest number), with the expert's answers beside it and the expert's own drive from the same start.

## Results

**Guard.** The 6,300 drives from rest on the loop equal S5b's stored ones, start for start. The expert recovers 290 of the
300 starts from rest, 222 at 15 m/s and 185 at 20 m/s (on the mirror 290 and 222).

### Moving starts

Share of the recoverable starts finished on the loop, median of ten seeds:

| Speed at the start | 0 m/s | 5 | 10 | 15 | 20 |
|---|---|---|---|---|---|
| `early` (one road) | 0.71 | 0.76 | 0.83 | 0.96 | 1.00 |
| `late` (one road) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `ten_roads` | 0.89 | 0.89 | 0.93 | 1.00 | 1.00 |
| `rescues` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

A higher speed also removes the hardest starts from the count, because the expert fails them too. So the fair comparison
uses only starts recoverable at both speeds:

| `early`, against rest on the same starts | Difference | 95 % interval |
|---|---|---|
| 5 m/s | +0.047 | +0.028 to +0.057 |
| 10 m/s | +0.097 | +0.039 to +0.118 |
| 15 m/s | **+0.131** | +0.036 to +0.160 |
| 15 m/s, mirrored loop | +0.171 | +0.068 to +0.216 |

![Share finished against the speed at the start](figures/S5h_speed.png)

**Why speed helps.** From rest, 22 % of the early clones' recoverable starts end with a car that never leaves its place, and
only 7 % with a crash. At 15 m/s the standing cars are down to 4 %. A moving car sees new inputs at every step; a standing
car sees the same ones for ever, so one wrong answer is final. The median gap A also shrinks with speed, from +0.54 to +0.19 at
15 m/s.

### The +30° weakness

| From rest, median of ten seeds | C(−30°) | C(+30°) | Gap A | Seeds with A > 0 |
|---|---|---|---|---|
| `early`, loop | 0.71 | 0.11 | +0.54 | 10 |
| `early`, mirrored loop | 0.62 | 0.05 | +0.50 | 8 |
| `ten_roads`, loop | 0.75 | 0.78 | +0.02 | 5 |
| `ten_roads`, mirrored loop | 0.78 | 0.75 | 0.00 | 4 |
| `rescues`, both | 1.00 | 1.00 | 0.00 | 0 |

The gap does not change side with the road. For the early clones the network's own part is **+0.54** and the road's part
−0.02.

![Share finished against the turn, on the loop and its mirror image](figures/S5h_heading.png)

### Looked at after the results (post hoc)

I expected the cause to be steering: the one-road lesson steers right (beyond 0.1) in only 0.3 % of its frames and left
in 11.5 %; the ten-road lesson has 6.8 % and 6.6 %. But the early clones' first **steering** answer is about equally strong on both sides
(+0.22 turned left, −0.19 turned right; the expert gives +0.52 and −0.56). The difference is in the **accelerator**:

| First throttle answer from rest | −30° | −15° | 0° | +15° | +30° |
|---|---|---|---|---|---|
| `early`, loop | +0.98 | +0.94 | +0.97 | +0.60 | **−0.56** |
| `early`, mirrored loop | +0.99 | +0.97 | +0.96 | +0.28 | **−0.70** |
| `ten_roads`, loop | +0.75 | +0.87 | +0.98 | +0.93 | +0.79 |
| Never leaves its place: `early`, loop | 0 % | 0 % | 0 % | 27 % | **89 %** |

**Where the brake may come from.** No frame of the one-road lesson is turned more than 7°, so at 30° the clone has to guess from
what it saw at small angles. There, a car pointing 2° to 5° left is usually in a left bend and the expert's throttle averages
0.39; pointing as much to the right it averages 0.67. The clone seems to have learned "pointing left means less
accelerator" and continues that line to 30°, where it has become "brake". In the ten-road lesson the two averages are
nearly equal (0.56 and 0.60), and the gap is gone. This fits everything measured here, but it was not tested by changing only
that.

### Predictions

- **P1 (fewer finishes at 15 m/s): fails, and the other way round.** +0.131, interval above 0.
- **P2 (the gap stays on the mirrored loop in at least 8 of 10): holds**, in exactly 8.
- **P3 (ten-road clones have a smaller gap): holds.** −0.52 (−0.66 to −0.29).

### The failure, replayed

No early network loses much between rest and 15 m/s. The largest loss is seed 6 (epoch 2), 2 points. Its mildest start
of that kind is 4.5 m right of the middle, half a metre from the edge, turned 15° left (exam start 1).

- **At 15 m/s** it crashes after 1.8 s and 32 m. It crosses the whole road. One second before the end it drives
  19.3 m/s, still pointing left, with the left edge close (ray 0.17). It steers −0.05, slightly left; the expert would
  steer +0.14, to the right.
- **From rest** the same network finishes both laps: it crosses slowly enough to turn in time.
- The expert finishes from the same moving start.

This is the failure I had expected to be common. It is the rare one.

## Conclusion

A clone's most frequent failure near its start is not a crash but a deadlock: at a standstill a wrong "brake" repeats
for ever. The one-road clone has it on one side only, because its lesson links "pointing left" with "slow down". Starting
in motion, learning from roads that bend both ways, or seeing rescues each removes it.

**What this does not show.** The four groups of networks also differ in how their checkpoint was chosen (`early`: the first
lap; `ten_roads` and `rescues`: the validation rule), so P3 does not isolate the lesson alone. One teacher, one network
size, one road and its mirror image. Higher speeds leave fewer recoverable starts.

## What this teaches about neural networks

- **A wrong answer matters most where nothing changes.** Moving cars get a second chance every thirtieth of a second.
- **Outside its examples a network continues the trend it learned**, even a trend that only came from the shape of the road.
- **The obvious explanation was the wrong one.** "Too few right turns" sounds like a steering fault. Looking at both
  outputs showed an accelerator fault.
