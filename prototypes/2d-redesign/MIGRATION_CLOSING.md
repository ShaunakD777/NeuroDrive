# The migration's closing checks

`IMPLEMENTATION_ROADMAP.md` §5 lists six checks for when the whole migration is done. They were run
once, on 2026-11-30, as task M1 on the `visual-small` branch after R1, the last visual step. The
start is `1e27c85` (the phase-7 merge, the last commit before step S0); the end is
`visual-small` with M1's fixes.

| # | Check | Result |
|---|---|---|
| 1 | Standing checks, browser suite and `pytest`, unchanged in count | **Passed.** No test from the start is gone (by name, not only by count) |
| 2 | Every `UI_AUDIT.md` §4 function exercised by hand | **Passed** |
| 3 | The same scenario and seed recorded before and after: identical frames | **Passed.** 4 scenarios, every command and every frame identical |
| 4 | Prototype and app screenshots side by side, every difference intended | **Passed after 4 fixes**; 2 planned details were never built (listed) |
| 5 | `docs/ARCHITECTURE.md` §8 describes the shell as built | **Passed after corrections**; the world selector is built but unused (open) |
| 6 | The prototype kept or removed with an ADR | **Kept, frozen** (ADR-067) |

## 1. Tests: none lost

Every test was listed by name at the start and at the end (`pytest --collect-only`, `vitest list`,
`playwright test --list`), and every name at the start was looked for at the end.

| Suite | At the start | At the end | Start names missing at the end |
|---|---|---|---|
| Python | 2,113 | 2,116 | none (the 3 new: the atomic `meta.json` write and the two live-tick tests) |
| Web unit (Vitest) | 195 | 325 | none; one renamed in N1 (`diff.test.ts`, "names elites, copies and crossed children" gained ", with the parents' ranks (step N1)", and a test for unknown ranks was split off; the N1 report says so) |
| Browser (Playwright) | 79 | 96 | none (the 17 new: 15 of `small.spec.ts` (R1) and 2 in `smoke.spec.ts` for the breadcrumb and the theme switch (S1)) |

All of them passed at the end: Python 2,116 (one skipped without PyTorch), web unit 325, browser
96 with one worker, and every pre-commit hook.

## 2. The functions of `UI_AUDIT.md` §4

Every function is exercised by a browser spec except eight, which were checked by hand on the final
code at 1440 × 900 (all passed, no console errors): driving with W A S D (speed 9.06 m/s, steer
−1 with A held), choosing the Follow camera, the ray distances in the telemetry, the what-if
ghost's gap (0.8 m), the Network view's past banner and its Back to now, a raced car's fitness in
the telemetry (0.365), the server error banner (an error message injected into the live socket)
and the Training chart's metric picker (9 metrics). The phone and All-layout checks of R1 cover
the same list at 390 × 844 and in the All layout at 1440 × 900.

## 3. Same clicks, same messages

A Playwright script drove the app at `1e27c85` (old server and old web app, from a temporary
worktree) and the final app with the same clicks, found by the test ids the migration kept, and
recorded every message on `/ws/live` in both directions. Each scenario was paused and moved on
with the Step button, waiting for the step counter after every click, so the clock cannot make two
runs differ.

| Scenario | Commands sent | Frames compared | Other messages | Result |
|---|---|---|---|---|
| Random networks, 20 cars; car 3 selected at step 100; at step 200 a what-if on Steer (heading error 0.9), reset; one more step | 207 = 207 | steps 0–201, 73,717 values | scenario, network, explanation | identical |
| The expert, 200 steps | 202 = 202 | steps 0–200, 7,231 values | scenario | identical |
| A random-search checkpoint replayed with a start shift of −3 m and 15°, 200 steps | 202 = 202 | steps 0–200, 55,471 values | scenario, network | identical |
| Generation 2 of a GA run raced from start 1 with generation 1's ghost, 200 steps | 202 = 202 | steps 0–200, 129,640 values | scenario, network | identical |

Commands are compared field by field and in order; frames step by step, every field, exactly (no
tolerance). The only difference: in one recording the old app logged one `hello` instead of two.
Both apps run React's StrictMode in development, which opens a first socket and closes it at once;
whether that socket's `hello` arrives first is timing (the old app logged two in the other three
recordings). A planted fault proved the comparison works: with the new app's default seed changed
from none to 1, it reported the `load_scenario` command (`seed: null` vs `1`), all 202 steps of
frames, and the scenario, network and explanation messages.

## 4. Screenshots side by side

The app was put in the states of the prototype's `screenshots/live/` set (`live-check.mjs`, 16
images, the same GA run where it still exists), plus the three phone screens and the Split layout,
and each image was set beside the prototype's (the pairs are kept outside the repository). The
images of the recorded race show the same screens as the live ones and were matched to them.

**Faults found and fixed in M1:**

1. In the Split layout at 1440 px (a 674 px stage), the two top bars needed 652 px and had 650: the
   camera bar's "+" and the transport's speed menu wrapped onto lines of their own. Between 600 and
   700 px of stage the camera bar now shows icons only.
2. Looking back, the telemetry's step group ("Looking back: now is step n") was wider than the
   strip's last free space at 1440 px, so it wrapped onto a second row over the track. The line now
   wraps inside its group.
3. On a phone the Timeline's four stats stood one per row (a 360 px rule; the panel is about
   340 px). They go one per row only under 280 px now, two by two on a phone as designed.
4. The Network and Experiment headers had no question after their title, which S1 had left to N2
   and X2–X4. They show it now ("Why did it do that?", "How did it come to do that?"), and drop it
   under 600 px of view, as the Environment does.

**Differences that are intended**, with the step that chose them:

| Difference | Why |
|---|---|
| No "Notes" button and no Recorded / Live switch in the top bar | Prototype only (S1); the app has one source, the server |
| Three layouts (Page, Split, All) where the prototype has two | All is an existing function (`UI_AUDIT.md` §4) |
| The scenario fields can take a second header row | The app keeps every field labelled: Cars, Random start, Seed, Selected car (E3) |
| Transport bar with labelled Step and Reset and a Speed menu, not a 0.5×–8× segmented control | `select-speed` is a menu read by six specs (E3) |
| Speed as "10.9 m/s (39 km/h)", not a large km/h figure | Every `hud-*` text format is kept (E3) |
| No minimap in Whole track | The whole track is already on screen (E3) |
| The telemetry wraps onto two rows on a stage under about 1,000 px instead of hiding groups | The specs read the rays (`ray-k`) at their window size (E3) |
| Whole track drawn a little smaller | The camera keeps the track clear of the telemetry and legends (E3) |
| The drawer's stage is 4 : 3 | `UI_AUDIT.md` R3, a tall, mostly empty strip (R1) |
| The drawer for a driver without a network offers the neuron driver | The compact neuron view (N3) |
| No "Flow" in "Lines show" | Needs every layer's contributions from Python (F1) |
| On a phone the Network page shows the summary with the inspector under it | R1 (D1A); the inspector and what-if stay reachable on a phone |
| On a phone the scenario is folded behind a "Scenario" button and the legend behind a chip | R1 (D3A, choice c) |
| Experiment headers name the tool (Timeline, Training …) | X2–X4 |
| Compare opens with nothing ticked | X3's designed empty state |
| The Timeline offers Track, start shift and "Watch the expert" in its summary | Existing functions (`UI_AUDIT.md` §4) |
| Numbers rounded to three significant digits in the run summary (1.24, not 1.235) | X2 (`runSummary.ts`) |

**Planned but never built** (no step built them or recorded leaving them out):

- The camera bar's two toggles that hide the selected car's rays and its trail (`toggle-rays`,
  `toggle-trail`; `PRODUCTION_MAPPING.md` lists `showRays` and `showTrail` as new state in
  `EnvironmentView.tsx`).
- The Network view's origin line for the random-networks driver ("Car 43 = a random network:
  weights drawn from the seed, never trained"); the app shows it only for a GA race (lineage) and a
  replay (checkpoint).

Neither removes a function of `UI_AUDIT.md` §4. Whether to build them is open.

## 5. `docs/ARCHITECTURE.md` §8

Read against the code. §8.0 now also describes the view headers and M1's narrow rules; ADR-066's
count of spec files with a window line was corrected (nine, not eight). **Open:** the world
selector (`web/src/state/world.ts`, S2, ADR-063 D2) is built and tested, but no component imports
it. The plan had `Telemetry.tsx` (then `Hud.tsx`), `EnvironmentView.tsx`, `NetworkView.tsx` and
`WhatIfPanel.tsx` switch to it during E1–N3; none did, and no step recorded why. §8.1 now says so.
A later step either switches them or removes the module with an ADR.

## 6. The prototype

Kept whole and frozen as the design reference (ADR-067): F1 ("Lines show: Flow") and F2 (the exam
strip, roadmap task 8.1) exist only here.
