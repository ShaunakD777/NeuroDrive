# Study S5h — Clones that start moving, and the unexplained +30° weakness

Limitation L6.5. It builds on [S5b](S5b.md), whose networks and 300 shifted starts it uses again, and on
the clones of [S13](S13.md) and [S5e](S5e.md). Nothing is trained.

*Status: predictions written 2026-12-20, before any drive of this study.*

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
