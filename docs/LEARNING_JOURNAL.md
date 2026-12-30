# NeuroDrive — Learning Journal

One entry per verified task (template in `WORKFLOW.md` §5). Newest at the bottom.
Claude Code drafts each entry; the user may edit or add notes in their own words.

---

### 2026-10-10 — Planning
- Concept: one environment, three feedback channels (teacher labels, episode summary, step reward).
- Key idea: loss, fitness and reward are different objectives; only the Driving Exam is compared
  across methods.
- Open question: which method will generalise best to held-out tracks, and why?

### 2026-10-10 — Task 0.1 Python project skeleton
- Concept: a package (importable folder), a virtual environment (private Python + libraries in
  `.venv/`), a lock file (exact versions of everything installed), a test runner, and an entry
  point that turns a function into the `nd` terminal command.
- Key equation(s) in words: none, plumbing task.
- What we observed: `uv sync` downloaded its own Python 3.12 even though the system has 3.11, and
  wrote `uv.lock`; pytest found and passed 1 test; `nd --help` lists the `version` subcommand.
- Surprise or difficulty: a Typer app with a single command collapses into that command, so a
  callback is needed to keep `nd` a group of subcommands. Ruff 0.17 also checks Python code
  blocks inside Markdown files.
- Open question: `pyproject.toml` says what we want, `uv.lock` says what we got — how strict
  should we be about upgrading the lock, given that results must stay reproducible?

### 2026-10-10 — Task 0.2 Seeded randomness module
- Concept: a pseudo-random generator follows a fixed recipe set by its seed; each sub-component
  gets its own named child stream so changing one never shifts another.
- Key equation(s) in words: child stream = f(master seed, family-tree position, name). It does
  not depend on how many numbers the parent has produced or on the order children are requested.
- What we observed: seed 42 gives 0.774, 0.439, 0.859 every time; seed 43 gives 0.652, 0.044,
  0.020; the child "init" of seed 42 gives 0.890, 0.832, 0.118 even after the parent has drawn
  1000 numbers. A planted `np.random.rand` in the source was caught by the scan test.
- Surprise or difficulty: asking twice for the same child name returns identical streams, by
  design; a component must keep its child, not re-ask. Also, one test I first wrote could not
  fail, so it was removed: a test must be able to fail to prove anything.
- Open question: when evolution runs many seeds in parallel processes, how will each worker
  get its generator without sharing state?

### 2026-10-11 — Task 0.3 Server skeleton
- Concept: REST is request and response; a WebSocket is a connection that stays open so the server
  can push messages (live driving needs this). A health endpoint answers "are you up, and which
  version?".
- Key equation(s) in words: none, plumbing task.
- What we observed: `nd serve` starts on port 8000; `/api/health` returns status ok and the
  version; a WebSocket client receives `hello` first, then gets back whatever it sends.
- Surprise or difficulty: the in-process test client never touches Uvicorn, so it would pass even
  if the real server could not accept WebSockets (plain Uvicorn needs a WebSocket library). We
  added `websockets` up front and confirmed with a real running server, not just the tests.
  Starlette also now deprecates `httpx` for its test client in favour of `httpx2`.
- Open question: when the web app on port 5173 starts calling REST on port 8000, should we allow
  that with CORS or hide the difference behind a Vite proxy?

### 2026-10-12 — Task 0.4 Web skeleton with three panels
- Concept: the UI is split into views that share one selection store (what the user picked); the
  TypeScript types are generated from the Python message models, so the two sides cannot drift.
- Key equation(s) in words: none, plumbing task.
- What we observed: three resizable panels and a badge that turns green only after the server's
  `hello` message arrives; stopping the Python server turns it red, restarting turns it green
  again within seconds (reconnect every 2 seconds).
- Surprise or difficulty: the first generated types were wrong in two ways (a field named
  `version` produced two clashing type names, and fields with defaults came out optional). Both
  were fixed on the Python side (a shared base model, and dropping per-field titles). Several
  tools had new major versions (TypeScript 7, Vite 8, react-resizable-panels 4), so I read their
  installed APIs instead of relying on memory. React's development mode opens each socket twice
  on purpose (it mounts, unmounts and remounts to expose cleanup bugs), which is why the server
  log shows two connections per page load.
- Open question: when the generated types are committed, what is the cheapest check that stops
  them going stale when someone edits `schemas.py`? (Task 0.6's CI is a natural place.)

### 2026-10-12 — Task 0.5 Docs and conventions check
- Concept: documentation is a contract that goes stale; test it the way you test code, by
  running every documented command and comparing every described file with the real tree.
- Key equation(s) in words: none, plumbing task.
- What we observed: every §6 command that exists today runs (`uv sync`, pytest, ruff, `nd serve`,
  `npm install`/`dev`/`test`/`e2e`/`gen:types`); the Vite proxy forwards `/api/health` to the
  server; `nd train`, `sweep`, `exam`, `db` correctly do not exist yet.
- Surprise or difficulty: (1) running `npm install` as documented modified a committed file,
  `web/package-lock.json`, because I had changed the web version after creating it in 0.4;
  fixed here. (2) `uv run pre-commit` fails on this machine: Windows Application Control blocks
  the `pre-commit.exe` launcher ("Permission denied"), although the Python package itself is
  fine (`python -m pre_commit --version` works). This affects task 0.6, which installs git hooks.
  (3) `.env.example` lists `ND_SERVER_PORT` and `ND_RUNS_DIR`, but nothing reads them yet.
  (4) README still says "Planning complete" and does not mention installing uv or Node.
- Open question: for 0.6, how should git hooks run on a machine that blocks the `.exe` launcher?
  Options are using `python -m pre_commit` in the documented commands, asking for the launcher
  to be allowed, or relying on CI for the checks.

### 2026-10-12 — Task 0.4b Views as pages, with a companion drawer and a layout switch
- Concept: client-side routing (the address hash names the page, and changing it never reloads
  the document) and focus + context (one large view plus a compact linked view in a drawer).
- Key equation(s) in words: none, plumbing task.
- What we observed: the app opens at `#/environment`; tabs and the back button switch pages;
  Split and All work and the choice survives a reload. Switching pages kept the same document
  (a marker set on the window survived) and opened no new WebSocket, which is the proof that the
  selection store and the live connection survive page changes.
- Surprise or difficulty: layout got its own store rather than joining the selection store,
  because "how the screen is arranged" and "what the user picked" change for different reasons.
  Saved settings are validated on load, so a stale or hand-edited value falls back to defaults
  instead of breaking the page.
- Open question: on a phone-width screen the open drawer is cramped; should it start closed there,
  or slide over the page instead of sitting beside it?

### 2026-10-12 — Task 0.6 Version control safety net
- Concept: a pre-commit hook is a gate git runs before recording a commit; secret scanning looks
  for key-shaped text; CI re-runs every check on a fresh machine for every push; pinning versions
  keeps checks stable over time.
- Key equation(s) in words: none, plumbing task.
- What we observed: a random GitHub-token-shaped string was caught by gitleaks (rule
  `github-pat`); a real `git commit` of a fake private key was refused by `detect-private-key` and
  gitleaks, and HEAD did not move. A full-history gitleaks scan of all 9 commits found no leaks.
  Every command CI runs passed locally.
- Surprise or difficulty: Smart App Control blocked the `pre-commit.exe` launcher but none of the
  hooks: the installed git hook calls Python directly, and even the gitleaks program that
  pre-commit built from source (downloading Go by itself) was allowed to run. Ruff runs through
  `uv run` so the hook and CI use one ruff version.
- Open question: should the Playwright smoke test also run in CI, given it needs a browser
  download and both servers?

### 2026-10-12 — Phase 0 complete (tag `phase-0`)
- What was built: a uv-managed Python package (`nd` CLI); seeded, name-keyed random streams with a
  guard against global randomness; a FastAPI server with a health check and a live WebSocket
  (api v1.1); a React + TypeScript viewer with three views as pages (companion drawer, Split and
  All layouts) and a live connection badge; TypeScript types generated from the Python models;
  commit hooks (gitleaks, key detection, large files, ruff) and CI (Python, web, type drift,
  full-history secret scan). 21 Python tests, 14 web unit tests, 6 browser tests.
- What was learned: reproducibility starts before any maths (lock files, seeds, pinned tools);
  tests only prove what they check (an in-process test client never touches the real server, and
  a test that cannot fail proves nothing); documentation drifts unless it is run like code;
  security tooling must be checked by planting a fake secret, not assumed.
- Decisions: ADR-015 (dev proxy), ADR-016 (api v1.1), ADR-017 (views as pages).
- Open questions: run the Playwright smoke test in CI? How strictly to upgrade lock files? Should
  the companion drawer start closed on narrow screens?

### 2026-10-13 — Task 1.1 Activations and the single neuron
- Concept: a neuron is a weighted sum plus a bias, squashed by an activation function; the
  activation alone fixes the range of possible outputs.
- Key equation(s) in words: z is each input times its weight, added up, plus the bias; the output
  is f of z. tanh gives −1..1, sigmoid 0..1, ReLU 0 upwards, linear anything.
- What we observed: inputs [2, 1], weights [0.5, −1], bias 0.2 give z = 0.2 and tanh 0.19738,
  sigmoid 0.54983, ReLU 0.2. Random sigmoid neurons with huge weights never produced a negative
  output, previewing the Milestone 1 sigmoid failure.
- Surprise or difficulty: the obvious sigmoid formula overflows for very negative sums, so it is
  computed from e^(−|z|) instead; a test at ±1000 with warnings turned into errors guards this.
- Open question: when do we need the derivatives (Phase 3), and will names alone stay enough once
  networks mix activations per layer?

### 2026-10-13 — Task 1.2 Track model
- Concept: a road is a centreline plus a width; arc length s is the distance along it, the tangent
  its direction, and the edges are the centreline pushed sideways by half the width along the
  left normal. Projecting a point gives s (how far along) and e (how far to the left).
- Key equation(s) in words: left edge = centreline point + (w/2) times the left normal; e is the
  sideways distance from the nearest centreline point, positive on the left.
- What we observed: a 50 m radius circular road has length 314.14 m (true 314.16 m); a point 3 m
  inside gives e = +3.00 and 3 m outside gives −3.00. train_loop_01 is a 731 m kidney-shaped loop
  whose tightest bend has a 22.5 m radius.
- Surprise or difficulty: my first corner points made a 15 m bend and the "wider than the bend"
  test I first wrote did not fire, because a circle whose half-width exceeds its radius just
  flips into a smaller circle without crossing itself. So the loader now also checks the bend
  radius against half the width, and a dumbbell-shaped road shows the edge-crossing check works.
- Open question: is a 22.5 m minimum radius gentle enough for a one-neuron driver at the speeds
  task 1.3 will allow?

### 2026-10-15 — Task 1.3 Car physics (batched)
- Concept: a kinematic bicycle car stepped in fixed slices of 1/30 s: speed first, then heading
  with the new speed, then position with the new heading. A grip limit caps how sharply the car
  can turn at speed.
- Key equation(s) in words: speed gains throttle acceleration and loses drag times speed; the
  heading turns by speed times curvature times dt, where curvature is the steering's wish
  (tangent of the wheel angle over the wheelbase) but never more than 9 divided by speed squared.
- What we observed: from 10 m/s with full throttle and full right steer one step gives speed
  10.2333 and heading change −0.029316 rad (the grip limit decides); at 4 m/s the steering does.
  Full throttle reaches 30 m/s in 4.7 s. A batch of three cars matched three single-car runs
  exactly, bit for bit.
- Surprise or difficulty: at 30 m/s even full lock turns only about 0.3 rad per second, a turn
  radius of 100 m, so the car cannot follow the train loop's bends at top speed; the throttle will
  matter a lot. The contract's starting parameters needed no tuning.
- Open question: will a fixed throttle (task 1.9) be slow enough to stay inside the grip limit on
  the 22.5 m bends?

### 2026-10-15 — Task 1.4 Raycast sensors
- Concept: a sensor reading is the distance along a ray to the first wall, divided by 50 m so it
  lies in 0..1; the ray-versus-segment maths solves for the distance t along the ray and the
  position u along the wall.
- Key equation(s) in words: t is cross(wall start minus car, wall vector) divided by
  cross(ray direction, wall vector); u is cross(wall start minus car, ray direction) over the
  same denominator; a hit needs t at least 0 and u between 0 and 1; a zero denominator means the
  ray is parallel to the wall.
- What we observed: a wall 10 m ahead gives centre 0.2, +-30 degrees 0.2309 (10 / cos 30 = 11.55 m)
  and +-60 degrees 0.4 (20 m). At the start of train_loop_01 the side rays read about 7 m
  (6 / sin 60 = 6.93 m) and the centre ray sees nothing (0.95). Batched and scalar versions
  agreed to 1e-9 on 60 track cases and 150 random-wall cases. Breaking the code on purpose (letting
  rays hit behind the car, or shrinking the allowed range along a wall) made the tests fail.
- Surprise or difficulty: a ray aimed exactly at the shared corner of two walls can slip between
  them through rounding, so u gets a 1e-9 slack; the corner test fails without it. 100 cars take
  about 21 ms per call, fine for live driving, a likely bottleneck for populations later (ADR-013).
- Open question: should rays be tested against only nearby wall segments rather than all 1462?

### 2026-10-15 — Task 1.5 Progress, crash and termination
- Concept: progress is the running total of how far the car's arc-length position changes each
  step, wrapped so crossing the start line is not a jump; the episode ends on a crash, finish,
  stall or time limit, and finished cars freeze while the others carry on.
- Key equation(s) in words: ds is the new arc length minus the old one, shifted by whole loop
  lengths into the range minus half to plus half a lap; P adds up ds; laps is floor(P / L); a crash
  is |e| greater than half the road width minus the car's half-width (5 m here).
- What we observed: a simple scripted driver (steer from heading error and lateral offset, hold
  10 m/s) laps train_loop_01 in 76 s with P = 731.02 m against a 730.74 m loop; driving
  backwards gives negative P; a stopped car stalls at exactly step 60 (2 s). With the wrap rule
  removed, three lap tests failed at once, so they do guard it.
- Surprise or difficulty: my first lap test timed out because 8 m/s for 60 s covers only 480 m,
  less than the 731 m loop; the default 60 s limit is tight for slow hand-tuned drivers, a point
  for task 1.10. A car exactly at a segment joint is equally near two segments, so windowed and
  global searches may pick different neighbours there; arc length and offset still agree.
- Open question: should reset accept a seeded random start offset (the Driving Exam uses fixed
  starts, but training may want variety), and which seed would it use?

### 2026-10-15 — Task 1.5 follow-up: 2 laps, 90 s, seeded random starts
- Concept: episode rules and start positions are choices, so they live in config and in a seeded
  generator passed in by the caller, never in hidden global state.
- What we observed: defaults are now 2 laps and a 90 s limit (matching the Driving Exam). `reset`
  can draw random start positions along the loop, sideways offsets and heading offsets from a
  seeded generator: the same seed gives the same starts, a different seed differs, and without
  randomness the generator is not used at all.
- Surprise or difficulty: the repo's guard test bans the text "np.random" everywhere except
  `core/rng.py`, even in type hints, so `core/rng.py` now exports a type alias `Rng` for hints.
- Open question: should training use random starts by default while exams keep fixed ones?

### 2026-10-15 — Task 1.6 Policies, episode runner and recording
- Concept: a policy is a function from observation to action; an episode is a policy run in a
  world; a recording stores the start and the actions, so the drive can be reproduced exactly.
- Key equation(s) in words: the observation is five ray readings, speed divided by top speed, and
  the heading error (car heading minus road heading, wrapped into minus pi to plus pi) divided
  by pi.
- What we observed: a tiny hand-made driver that sees only the observation (steer away from the
  nearer wall and towards the road direction) drives 369 m of train_loop_01 before clipping a
  wall; its 625-step recording is about 99 KB; saving, loading and replaying it gave identical
  arrays, and so did a four-car run from seeded random starts.
- Surprise or difficulty: a replay needs the start the world actually used after random draws, so
  `World` now keeps `start`; and a recording needs one more frame of state than of actions (T + 1
  against T), a classic off-by-one worth writing down.
- Open question: should the network view's per-step ForwardTrace live inside the same file or in
  a companion file once Phase 2 adds it?

### 2026-10-15 — Task 1.7 Live session over WebSocket
- Concept: a simulation loop that keeps running on a clock while commands arrive at any moment;
  the clock decides how many fixed physics steps are due, the speed factor scales that number, and
  a frame is sent once max(1, speed) steps are due.
- Key equation(s) in words: steps due per real second is 30 times the speed; frames per second is
  the smaller of 30 and 30 times the speed.
- What we observed: with a hand-driven clock, speeds 0.5, 1, 2 and 8 all advanced 30 times speed
  steps per second with at most 30 frames per second; against the real server, 2 seconds at
  speed 1 gave 60 frames and 60 steps, and speed 4 gave about 118 steps in a second. Planting two
  bugs (removing the frame limit, ignoring set_speed) made five tests fail.
- Surprise or difficulty: on Windows the timer rounds a 1/60 s sleep up to about 31 ms, which
  halved the frame rate to 16 per second until the loop's tick was shortened and frames were tied
  to due steps instead of to the gap since the last frame. Also, a constant-throttle car drives
  straight off the curving road within about 7 s, so speed tests must stay short.
- Open question: when 1.8 draws these frames, will 30 per second look smooth enough, or should
  the browser interpolate between frames?

### 2026-10-16 — Task 1.8 Environment view v1
- Concept: the browser only displays and sends commands. World metres become screen pixels with a
  scale and a flipped y axis; a camera either follows the car or fits the whole track; rays are
  drawn from the server's distances, never recomputed in the browser.
- Key equation(s) in words: screen x is half the canvas width plus (world x minus camera x) times
  pixels-per-metre; screen y is half the height minus (world y minus camera y) times pixels-per-metre.
- What we observed: with a centre at (10, 5) and 2 pixels per metre on a 200 by 100 canvas, world
  (11, 6) lands at pixel (102, 48). Holding the up arrow for 1.8 s at 1x took the car to 13 m/s
  with side rays reading 6 to 9 m; driving straight at 8x crashed it, the banner said "Crashed: the
  car left the road", the nearest ray read under 6 m, and Reset cleared it.
- Surprise or difficulty: after choosing a speed from the dropdown the menu kept keyboard focus,
  so the arrow keys changed the menu instead of driving; the menus now release focus. On a phone
  the companion drawer takes nearly half the width; the view scrolls, but the drawer should
  probably start closed on narrow screens (an old open question from task 0.4b).
- Open question: will the 30 frames per second look smooth enough, or should the browser
  interpolate between frames? Also, a manual lap of the track is still for the user to try.

### 2026-10-16 — Task 1.8 follow-up: scenario controls in the UI
- Concept: a feature the server supports but the UI cannot reach is invisible; the controls now
  cover everything `load_scenario` and `select_car` can do: driver, number of cars, random start
  with a seed, and the selected car.
- What we observed: 12 cars with seed 1 spread around the loop; the same seed gave the same start
  again, a different seed gave a different one; the constant driver moves with no keys held; a bad
  number (500 cars, an empty box) is never sent, the box shows the real value again.
- Surprise or difficulty: the check box and the numbers show what the *server* loaded, so a click
  changes them only after the server answers; a test that expected an instant tick failed until it
  waited. A first full browser-test run once failed 7 tests and could not be reproduced in three
  reruns (15 of 15 passed each time); worth watching.
- Open question: should the number of cars be capped lower in the UI than the server's 100?

### 2026-10-16 — Task 1.9 Neuron policy and Neuron view
- Concept: a neuron as a tiny controller. It reads two ray distances, scales each by a weight,
  adds a bias, and the activation turns the total into a steering command. The weights are the
  behaviour: change a number and the car drives differently.
- Key equation(s) in words: z is the left weight times the left ray, plus the right weight times
  the right ray, plus the bias; the steering is the activation of z; positive turns right. A wall
  close on the left means a small left reading, so a useful left weight is negative and the right
  one positive.
- What we observed: with weights −4 and +4 and bias 0.1, a close left wall (0.2 and 0.5) gives
  z = 1.3 and tanh 0.8617 (hard right); a close right wall gives z = −1.1 and tanh −0.8005 (hard
  left); the same inputs through sigmoid give 0.7858 and 0.2497, which both steer right. Weights
  of ±4 to ±24 kept the car on the road for the whole 90 s; all zeros crashed after 9.8 s and
  swapping the signs crashed too.
- Surprise or difficulty: the weights that work are large (about ±8) because a ray reading changes
  only about 0.05 for a metre of sideways drift. The generated TypeScript types also needed the
  schema exporter to strip field titles from nested models, otherwise they came out as clashing
  aliases.
- Open question: with a throttle of 0.15 the car settles near 12 m/s and covers about 1.3 laps in
  90 s, so a 2-lap finish needs a higher throttle; how fast can a hand-tuned neuron safely go?

### 2026-10-16 — Task 1.10 Milestone 1 experiments (study S1)
- Concept: hand-tuning as "the human is the learning algorithm". A good controller needs the right
  *sign* pattern first, a big enough size second, and an output whose range can express the answer.
- Key equation(s) in words: z is the left weight times the left ray, plus the right weight times the
  right ray, plus the bias; steer is the activation of z. A wall close on the left makes the left
  reading small; to turn right the left weight must be negative (a small value removes less from the
  sum than a big one) and the right weight positive, so the weights need opposite signs.
- What we observed: weights −12 and +12, bias 0, tanh, throttle 0.24 finish the exam's 2 laps in
  86.3 s from all 10 exam-like starts and all 10 seeded random starts; the lap was recorded and
  replayed identically. Flipping the signs crashes in 3.6 s (the car steers towards the nearer
  wall, which makes it nearer, positive feedback). 108 sigmoid settings never finished and never
  once steered below zero.
- Why sigmoid only ever steers one way: its output is always between 0 and 1, so the steering
  command is never negative, and negative means left. At the crash the sigmoid neuron's sum was
  −5.4, a clear "go left", and sigmoid turned that into +0.005, "straight". With bias 0 it is worse:
  sigmoid(0) = 0.5, so on a straight road the car is pulled half-right all the time. The weights
  cannot fix this; only the output range (tanh, from −1 to +1) can.
- Surprise or difficulty: the usable throttle window is tiny, 0.23 to 0.25 (about 18.4 to 20 m/s):
  slower misses the 90 s limit, faster cannot take the bends, and a neuron with a fixed throttle
  cannot brake. Weight size hardly matters once it is 4 to 8 or more. The study took 16 minutes to
  run, which is a cue to batch cars or speed up the sensors before the learning phases.
- Open question: would a sigmoid neuron do better on a clockwise (mirrored) track, and is a second
  neuron for the throttle enough to widen the throttle window?

### 2026-10-18 — Task 1.9 follow-up: the neuron keeps its settings
- What changed: Reset already kept the weights; a scenario change (more cars, a random start,
  another track, another driver) built a fresh all-zero neuron. Now a live session keeps one neuron
  for its whole life, and the browser sends the last settings back after a reconnect (ADR-020).
- What we observed: weights −12/+12, bias 0.1, throttle 0.24 and sigmoid survived Reset, 3 cars, a
  random start and a detour through the keyboard driver, in the server tests and in the browser.
- Surprise or difficulty: the browser test first failed because Playwright reused an `nd serve`
  that had been started before the change; a running server keeps running the old code until it
  is restarted.

### 2026-10-18 — Task 1.11 Half-size Monza, both directions
- Concept: a real circuit, traced point by point from a map, scaled to half of Monza's 5,793 m. The
  same road becomes two tracks: clockwise (Monza's racing direction, a training track) and
  counter-clockwise (held out, never trained or tuned on).
- Key equation(s) in words: the scale is half the real length divided by the traced outline's
  length in pixels (1.65 m per pixel); y is flipped because image rows count downwards; driving the
  other way is the same corner points in reverse order, starting from the same start line.
- What we observed: 2,900 m a lap in both directions; long straights, three chicanes, the two
  Lesmos and the Parabolica. The first trace had a 6.1 m bend at the T1 chicane, which left the
  inside edge almost a point, so the chicane was drawn slightly wider: tightest bend now 11.3 m.
- Surprise or difficulty: a track four times longer made the edge check compare 8 million pairs of
  segments (2.4 s and 280 MB per load); comparing only segments whose boxes overlap brought it to
  0.05 s. The track list then still built every track just to read its split, which delayed the
  web page's first frame by over 5 s; it now reads only that field.
- Open question: what time limit should a 2.9 km track have (task 1.12)?

### 2026-10-18 — Task 1.12 Study S1b: the hand-wired neuron on Monza, both directions
- Concept: transfer (a controller used on a track it was not tuned on); the same road driven both
  ways; a per-track time limit; a spatial grid that makes the sensors faster without changing a
  single reading.
- Key equation(s) in words: the time limit is 2 laps times the lap length, divided by 16 m/s,
  rounded up (2 × 2,900.3 / 16 = 362.5, so 363 s). The fastest speed through a bend of radius r
  is √(9 · r), since the tyres allow 9 m/s² sideways: a 17.5 m bend allows √157.5 ≈ 12.5 m/s. A
  fixed throttle u settles at 80 · u m/s, so 0.24 means about 19 m/s.
- What we observed: no fixed throttle finished 2 laps on Monza in either direction. Up to
  throttle 0.19 (clockwise) or 0.1825 (counter-clockwise) the car survives but runs out of time
  (it would need 392 s or 408 s); above that it crashes in a chicane. The S1 baseline crashes in
  the first tight bend every time. Flipped signs and zero weights still crash, so the sign logic
  transfers; only the throttle does not.
- Surprise or difficulty: at throttle 0.1925 the car survives lap 1 and crashes on lap 2 at the
  same chicane, because on lap 1 it was still accelerating (15.2 m/s) and on lap 2 it was at its
  steady 15.4 m/s: 0.2 m/s decided it. Also, throttle 0.13 fails the stall rule before it moves
  2 m. Sigmoid gained almost nothing from a clockwise track.
- Open question: a network that sets its own throttle (Phase 2) could brake for the chicanes; how
  will learning find that?

### 2026-10-18 — Phase 1 complete (tag `phase-1`)
- What was built: activations and a single neuron (`core`); the track model (smooth centreline,
  edges, projection) with `train_loop_01` and half-size Monza clockwise (train) and
  counter-clockwise (held out); batched kinematic-bicycle physics with a grip limit; five raycast
  sensors with a wall grid; progress, crash, stall, finish and a per-track time limit; policies
  (constant, keyboard, neuron), an episode runner and recordings that replay bit for bit; a live
  WebSocket session (api v1.3); the Environment view (canvas, HUD, controls, car selection) and
  the Neuron view (inputs, weights, sum, activation curve, steering dial, live sliders). Studies S1
  and S1b with figures and raw results. 234 Python tests, 58 web unit tests, 26 browser tests.
- What was learned: weights are behaviour, and a sign flip turns a driver into a wall-seeker; an
  output's range decides what behaviour is even possible (sigmoid cannot steer left); a working
  controller can sit in a very narrow window (S1: throttle 0.23 to 0.25), and that window does not
  transfer (S1b: on Monza no fixed throttle is both safe and fast enough); determinism makes every
  result reproducible and every bug repeatable; a speed-up is only trusted when a test proves it
  gives exactly the same numbers.
- Decisions: ADR-018 to ADR-019 (live protocol v1.2 and v1.3), ADR-020 (the neuron keeps its
  settings for the session), ADR-021 (detect-secrets locally, gitleaks in CI), ADR-022
  (per-track time limit).
- Open questions: how will a network that also sets the throttle learn to brake for chicanes?
  Should the Playwright tests run in CI? Phone layout (deferred by the user).

### 2026-10-19 — Task 2.1 Network spec and parameters
- Concept: a layer is a weight matrix (one row per neuron, one column per input) plus a bias
  vector; a network is a list of layers; all its numbers laid end to end are the genome.
- Key equation(s) in words: a layer with n_in inputs and n_out neurons owns n_out times n_in
  weights plus n_out biases. For [7,16,16,2]: 128 + 272 + 34 = 434. Flat order: each weight matrix
  row by row, then that layer's biases, layer after layer.
- What we observed: the hand example [2,2,1] flattens to 1 to 9 in order; flatten then unflatten
  and save then load both return the same numbers bit for bit; 266 tests pass.
- Surprise or difficulty: NumPy adds ".npz" to a file name you give it, so saving through an open
  file keeps checkpoint names exactly as chosen.
- Open question: how big must the initial random weights be so the 2 outputs do not saturate
  (task 2.4)?

### 2026-10-19 — Task 2.2 Forward pass with trace
- Concept: forward propagation, layer by layer, keeping every intermediate value in a trace.
- Key equation(s) in words: the weighted sums z are the weight matrix times the previous layer's
  outputs plus the bias; the outputs a are the activation applied to z; a_0 is the observation.
  For a batch the code computes A times W-transposed plus b, all rows at once.
- What we observed: the hand 2-2-1 example gives z1 = [-1.5, 1.5], a1 = [-0.9051, 0.9051] and
  output -0.8051; a batch of 20 matches one-at-a-time passes to 1e-9.
- Surprise or difficulty: rows of a batch are stored as rows, so the matrix is transposed; the
  maths in the docs is written for a single column vector.
- Open question: does a batch give bit-identical results to single passes? Here only to 1e-9.

### 2026-10-19 — Task 2.3 Population forward pass
- Concept: stacked weights. N networks of one shape keep each layer as one array with a leading
  network index, so one batched matrix product runs every network on its own car.
- Key equation(s) in words: for car i, the weighted sums are network i's weight matrix times car
  i's previous outputs plus network i's bias; then the activation. The same as one network, with
  an extra index.
- What we observed: 20 different random networks on 20 different observations match 20 separate
  single passes to 1e-9; a hand example where the two networks give 3 and 1.5 (network 0 alone
  would have given 8 for the second car).
- Surprise or difficulty: a matrix-vector product per car is written as a matrix times a column
  of height n_in, then the spare dimension is dropped.
- Open question: how fast is this for hundreds of cars (Phase 7 performance check)?

### 2026-10-19 — Task 2.4 Initialisation
- Concept: weights start random so that neurons differ (symmetry breaking), and the scale of the
  start matters: Xavier picks it from the layer sizes.
- Key equation(s) in words: Xavier draws each weight evenly from minus a to plus a, where a is
  the square root of 6 divided by (inputs plus neurons). The variance is then 2 divided by
  (inputs plus neurons). For a 16 to 16 layer: a = 0.4330, variance 0.0625.
- What we observed: the demo shows zero weights give outputs (0, 0) for every input, and equal
  weights of 0.1 give 16 identical hidden neurons (spread 0.0000) with steer equal to throttle;
  Xavier weights give spread 0.36 and 0.28 and different outputs. 200 random default networks
  almost never hit the +-1 walls.
- Surprise or difficulty: equal non-zero weights are as bad as zeros for symmetry, but harder to
  notice, because the network does react to its input.
- Open question: Phase 3 should show that the gradients stay identical too, so learning cannot
  separate symmetric neurons.

### 2026-10-19 — Task 2.5 Freeze the observation/action contract v1
- Concept: every method must see the same 7 inputs and act through the same 2 outputs, otherwise
  a difference in driving might come from the inputs and not from the learning algorithm.
- Key equation(s) in words: the five rays are distance divided by 50 m, far-left to far-right;
  speed is v divided by v_max; heading error is the wrapped angle between the car and the road
  divided by pi, so it lies in (-1, 1] and facing backwards is +1 from either side. Positive steer
  turns right; throttle +1 accelerates and -1 brakes; anything outside [-1, 1] is clipped.
- What we observed: nothing needed to change in the behaviour; the contract was already what the
  docs say. Three deliberately planted bugs (reversed ray order, heading error divided by 2 pi,
  steer sign flipped) were each caught by the new test.
- Surprise or difficulty: the observation range for the heading error excludes -1, because the
  angle wrap puts the seam at +pi; the test pins this so nobody expects a -1.
- Open question: o7 uses track knowledge (the road direction); is that a fair input once methods
  are compared in Phase 8?

### 2026-10-19 — Task 2.6 MLP and Population policies, multi-car scenarios
- Concept: one brain per car. A policy that wraps a network turns the 7 observations into the 2
  actions; a population policy gives car i network i, all in one batched calculation.
- Key equation(s) in words: the action of car i is the output of network i on observation i
  (the forward pass of task 2.2); the world only clips it to [-1, 1].
- What we observed: with seed 0, all 20 random brains choose different first actions, but 14 of
  them brake from the start and never move (a car at speed 0 that brakes stays at 0, so it stalls)
  and the other 6 crash within seconds. Seeds 1 and 2 are similar: random brains are very poor
  drivers, and the best one covered about 96 m of a 731 m lap.
- Surprise or difficulty: most random cars do nothing at all, not something wild. The stall comes
  from the throttle output being negative for about half of random networks. Also, a seed in the
  live scenario changes both the brains and the starts, so a test of the brains has to look at the
  networks directly. A planted bug (the seed ignored for the brains) slipped through until it did.
- Open question: will a fitness that rewards progress be enough to get evolution out of the
  "braking at zero speed" trap in Phase 7?
- Also done: the observation code duplicated in the episode runner and the live session is now one
  function (`observe`), and the runner no longer casts the rays twice per step; the action contract
  has named constants like the observation.

### 2026-10-19 — Task 2.7 Network view v1
- Concept: reading a network diagram. Each column is a layer, each line one entry of a weight
  matrix, each circle one value of the forward trace. Line colour is the weight's sign, thickness
  its size; a circle's fill is the neuron's activation right now.
- Key equation(s) in words: nothing new; the picture shows z (weights times the previous layer's
  values plus the bias) and a (the activation of z) from task 2.2. In the browser, hovering the
  steer output of car 5 read z = 0.5383 and tanh(z) = 0.4917, and tanh(0.5383) is 0.4917.
- What we observed: with 400 lines the diagram stays readable because weak weights are drawn faint
  and strong ones thick and on top; hovering one neuron dims everything unrelated, so its incoming
  and outgoing connections stand out. The input circles equal the rays divided by 50, and the
  numbers change as the car moves.
- Surprise or difficulty: the trace kept by the last `act` call belongs to the step before the
  frame being drawn (the world moves after the policy decides), so a frame needs a trace computed
  for its own observation, otherwise the input circles lag one step behind the rays. A test
  that compares them for exact equality caught the lag when I planted it.
- Open question: with 16 neurons per layer it is hard to say what any one hidden neuron means;
  will the contribution view (task 2.9) make a decision easier to read than the diagram alone?

### 2026-10-19 — Task 2.8 Selection linking (and a compact network for the drawer)
- Concept: one shared selection drives every view. The car, neuron and weight the user points at
  live in one store; the track, the full diagram and the drawer all read it and all change it.
- Key equation(s) in words: none (plumbing). The only rule is a mapping: input k of the
  observation, for k from 0 to 4, is ray k, so selecting it (or a weight leaving it) emphasises
  that ray on the track; speed and heading error have no ray.
- What we observed: clicking a car on the track switches the diagram to that car's weights; the
  same steer neuron selected on car 1 stays selected on car 2 and shows car 2's own values
  (z = 0.2097 on one car, for example); a cell clicked in the drawer is outlined in the full
  diagram and the other way round.
- Surprise or difficulty: two sources of truth fight unless one wins: the server decides which
  car's details it sends, so the store copies the server's choice from every frame, and only an
  explicit action (`selectCar`) sends the command, so following the server never echoes back.
  Also, after a click the mouse is still over the circle, so the readout has to say "Selected"
  whenever the thing shown is the selection, hovered or not.
- Design note: the drawer's compact network was unreadable as a shrunken 41-circle diagram, so
  it is now a summary for a narrow column: input bars, a strip of 16 coloured cells per hidden
  layer, and big output bars with words such as "right" and "accelerating".
- Open question: with the output neuron selected, which inputs matter most? That is task 2.9
  (contributions and sensitivity).

### 2026-10-19 — Task 2.9 Explain: contributions and sensitivity (finite differences)
- Concept: two ways to ask why a network output what it did. Contributions say who pushed this
  neuron and how hard, right now (a receipt for z). Sensitivity says how much the output would
  move if one input changed a little (a slope).
- Key equation(s) in words: contribution of input i to neuron j = weight from i to j times the
  value of i; the contributions plus the bias add up to z. Sensitivity of output m to input k =
  (output with input k nudged up by h, minus output with it nudged down by h) divided by 2h.
- What we observed: in the 2-2-1 example the hidden neuron's receipt is 0.5 and -2 (total -1.5),
  the output's is -1.810297 and +0.905148 plus a bias of 0.1 (z = -0.805148). The output's
  sensitivity is +0.361413 to input 0 and -0.361413 to input 1, matching the chain rule by hand
  to 1.8e-9. Over 200 random networks the receipts matched z - b to within 8.9e-16 (40 % of
  neurons bit for bit; the rest only differ because the forward pass adds in another order).
  When the hidden neurons are pushed into saturation (huge weights), every sensitivity falls
  below 1e-6: the inputs can no longer reach the output.
- Surprise or difficulty: contributions and sensitivity can disagree. A large contribution
  through a saturated neuron has almost no sensitivity, because a saturated tanh is flat: the
  input matters to the current value but a small change would not move it.
- Open question: Phase 3 computes the same slopes exactly with backpropagation; will the two
  agree to 1e-8 on every driving network, including ReLU ones with kinks?

### 2026-10-19 — Task 2.10 Output inspector v1 and what-if
- Concept: explaining one decision. The inspector shows the value in words, the receipt of
  contributions that made it, and the sensitivity to each input; the what-if panel lets you test
  the sensitivity's prediction against the network's real answer.
- Key equation(s) in words: predicted output = output now + sum over inputs of (sensitivity times
  the change in that input). It is a straight-line guess from the slope; the what-if value is the
  network's real answer for the changed inputs.
- What we observed: car 5 (seed-0 random brain, step 12) steers 0.492 ("right"); its biggest
  contributions come from hidden-2 neurons 9 and 7 (+0.189, +0.154). Moving the far-left ray from
  0.14 to 0.24 gave steer 0.496 against a predicted 0.497: the straight line is very good for a
  small nudge. Every one of its five ray sensitivities is positive (+0.05 to +0.38): a longer ray
  in any direction pushes it to steer right. A wall-avoiding driver needs opposite signs for the
  left and right rays (like S1's hand neuron), so this random brain cannot be a good driver.
- Surprise or difficulty: a question about a moving car is stale 30 times a second, so what-if is
  allowed only while paused, and both the sliders and the answer are dropped on the next step.
  Choosing where the computation lives (frame, command or REST) was a real design decision
  (ADR-025), because a live network has no address outside its session.
- Open question: in study S2a, do the circling cars show same-sign ray sensitivities and the
  crashing cars tiny ones (saturation)?

### 2026-10-19 — Task 2.10 follow-up: the what-if ghost car and choosing a car on the Network page
- Concept: a what-if is easier to judge when you see where it leads. The ghost car shows where
  the selected car would be in 2 s if it held the what-if action, next to a dashed path for
  holding its real action. Both come from the same car physics as the simulation.
- Key equation(s) in words: none new; the car model of task 1.3 is stepped 60 times with a fixed
  steer and throttle, once for each action.
- What we observed: car 5 at step 20 (about 2 m/s) with the +30 degree ray set to 0.9 and the
  heading error to -0.9: steer drops from 0.464 to 0.204 and throttle from 0.345 to 0.147, and
  the ghost ends 3.5 m from where the real action would take it. With a 1 s look-ahead the
  ghost was hidden under the slow car, so the look-ahead is 2 s.
- Surprise or difficulty: asking "what if nothing changes" did not return exactly the car's real
  action, for two reasons: the browser's copy of the observation is rounded to 4 decimals, and
  the real action came from the population's batched forward pass while the what-if used a
  single-network pass (different summation order, last-bit differences that 60 physics steps
  can push across a rounding boundary). Sending only the changed inputs and using one function
  for both fixed it: no change now gives bit-identical actions and paths.
- Open question: would a closed-loop ghost (the network deciding at every step) teach more
  than a held action once a network can actually drive?

### 2026-10-20 — Task 2.11: decision trail and looking back
- Concept: one frame shows one decision; a trail shows the sequence. Colouring the trail by the
  selected output turns "how did it steer all the way to the wall?" into a picture, and looking
  back at a step shows what the network saw and computed at that moment.
- Key equation(s) in words: none new. The weights never change while driving, so the trace at step
  t is just the forward pass on the observation stored for step t; recomputed by the same
  function, it equals the live one bit for bit.
- What we observed: seed 1, car 12 drives 311 steps (about 78 m, up to 12.8 m/s) almost straight
  (largest |steer| 0.38, mostly about 0.02 to 0.05) and leaves the road in a bend. At its last step
  the +60 degree ray reads 0.022 (wall 1.1 m away on the left), yet it steers -0.021, slightly
  towards the wall: its sensitivity to that ray is only -0.004, while to the -30 degree ray it is
  +1.25. This random brain listens to the wrong ray. Looking back costs about 0.2 ms per step;
  60 s of 20 cars take 3.8 MB on the server.
- Surprise or difficulty: random brains are slow, so their trails bunch up under the car at normal
  zoom; a click near the car could mean the car or a recent trail point, so the nearer of the two
  wins. On Windows `Trail.tsx` and `trail.ts` count as the same file name, so the helpers became
  `trailLayout.ts`.
- Open question: when trained networks drive whole laps, will 60 s of trail be enough to find the
  moment a run went wrong, or will Phase 5's replays take over that job?

### 2026-10-20 — Task 2.11 follow-up: an honest HUD while looking back
- Concept: every number on screen should describe the same moment. While looking back, the HUD
  now shows the earlier step's speed, status, progress, rays and the action chosen there.
- What we observed: a test that read the HUD at step 2 live and again while looking back at step 2
  got identical numbers, except steer and throttle: live, the HUD shows the last action *applied*
  (chosen one step earlier), while looking back it shows the action *chosen* at that step, which
  is the value the live HUD showed one step later.
- Surprise or difficulty: the first browser run failed on progress only, because Playwright reused
  an `nd serve` still running the previous API version (v1.8), which did not send progress yet.

### 2026-10-20 — Task 2.12: Study S2a, random brains
- Concept: an untrained network's behaviour is set entirely by its random weights; the explain
  tools (receipts, sensitivity, the decision trail) can read those accidental rules off it.
- Key equation(s) in words: the change in an output between two moments is about the sum, over
  the inputs, of sensitivity times the input's change (the what-if prediction, read backwards);
  the tightest circle at full lock is 2 x wheelbase / tan(max wheel angle) = 9.15 m across.
- What we observed: of 2,000 random brains, 72 % stall (956 of the 962 that never move brake at
  step 0: the first throttle is a coin flip, positive 52 % of the time), 28 % crash, 13 drive the
  full 92 s too slowly and one finishes (seed 10, car 11). Crashers' wiring signs match four coin
  flips; long drivers are the lucky well-wired ones. No brain circles: untrained tanh outputs stay
  moderate and a full-lock circle would not fit on the road anyway.
- Surprise or difficulty: the expected "circling car" never appeared in 4,000 tries, so the study
  explains a self-stopper instead. Many "stalled" cars were still speeding up when the 2 m in 2 s
  check ended them. And steering chatter turned out to come from rays grazing the tips of walls: a
  0.3 degree turn flips a reading between 47 m and 16 m.
- Open question: will learned networks learn to ignore grazing rays, or will the sensors need
  smoothing before learning works well?

### 2026-10-20 — Task 2.12 follow-up: random brains on Monza and in other shapes
- Concept: does a harder track or a different network shape change what random brains do?
- Key equation(s) in words: Xavier draws a weight with variance 2 / (n_in + n_out), so a first
  layer with many neurons gets small weights; its neurons' sums of the 7 inputs are then small, and
  the whole network's outputs are gentler (for 64 first-layer neurons the typical sum is about a
  third of a no-hidden-layer network's).
- What we observed: on Monza the shares of stalls and crashes are the same as on the loop, since
  random brains fail in their first few metres. Three of 6,000 app-shaped brains finished Monza,
  something no fixed-throttle neuron managed in S1b, by easing off the throttle when the centre ray
  shortened. The brains that last are largely the same on every track. Wider networks steer more
  gently, stall more and crash less; depth alone changes little; no shape circles.
- Surprise or difficulty: two quick claims in the first draft of the report ("every turn under 90
  degrees", "no brain ever near full lock") were wrong once all 36,000 brains were in; checking
  every claim against the results file caught them. The one brain that held full lock was too slow
  to get anywhere before the stall rule ended it.
- Open question: will a learning method find the "ease off when the road ahead shortens" rule on
  purpose, and will it transfer across tracks the way the lucky brains' rules did?

### 2026-10-22 — Phase 2 complete (tag `phase-2`)
- What was built: in `core/nn`, the network spec and flat genome ([7,16,16,2] = 434 numbers,
  `.npz` files), the forward pass with a full trace, the population forward pass (N networks in
  one batched step) and initialisation (zeros, uniform, Xavier); the observation/action contract
  v1 frozen (ADR-005); MLP and population policies and the "20 random networks" scenario; in
  `explain/`, contributions and finite-difference sensitivity; the live Network view (diagram,
  legend, hover readouts) and its compact drawer version; one shared selection across the views;
  the output inspector with what-if and a what-if ghost car; the decision trail with looking back
  at any step of the last 60 s, the HUD included; study S2a (36,000 random brains over 3 tracks and
  6 shapes) with view screenshots. Live API v1.4 to v1.9. 424 Python tests, 114 web unit tests,
  54 browser tests.
- What was learned: a network is matrices, and its forward pass is a few matrix products whose
  every intermediate value can be kept and shown; zero initialisation makes every hidden neuron
  identical, while Xavier keeps signals a sensible size and sets how gentle a random network is;
  a decision can be explained exactly (contributions add up to z) and locally (sensitivity, the
  straight-line what-if, read forwards or backwards); untrained networks are coin flips (72 %
  stall, 28 % crash, wiring signs like coin flips) and the rare survivors are lucky, well-wired
  brains whose luck can even carry them round Monza; a smooth network fed a jumpy input (a ray
  grazing a wall tip) makes jumpy decisions; Python stays the only source of numbers, so every
  value in the browser can be traced back and re-checked.
- Decisions: ADR-023 (random-networks driver, api v1.4), ADR-024 (network message and trace,
  v1.5), ADR-025 (selected.explain and what-if, v1.6; REST explain/forward deferred to Phase 5),
  ADR-026 (ghost car, overrides-only what-if, v1.7), ADR-027 (decision trail and looking back,
  v1.8), ADR-028 (the HUD shows the step looked at, v1.9).
- Fixed at the end: quick clicks on the Network page's ‹ › lost a click when the server had not
  answered yet; the selection store now remembers the pending request.
- Open questions: will learned networks learn to ignore grazing rays, or do the sensors need
  smoothing? Will a learning method find "ease off when the road ahead shortens" on purpose? Leaky
  ReLU and other activations (deferred by the user); Playwright in CI; the phone layout.

### 2026-10-22 — Task 3.1 Loss functions
- Concept: a loss turns a whole batch of predictions into one "how wrong" number; its derivative
  with respect to each prediction says which way and how hard to push that prediction. That array
  is where backpropagation will start.
- Key equation(s) in words: with residual r = prediction − target and M = number of entries,
  MSE = average of r², derivative 2r / M; Huber = average of ½r² (when |r| ≤ δ) or δ(|r| − ½δ)
  (when |r| > δ), derivative = r capped at ±δ, divided by M.
- What we observed: for ŷ = [2, 0, 3], y = [1, 0, 0], MSE is 3.3333 and Huber is 1.0. Under MSE
  the miss of 3 pushes 3 times harder than the miss of 1; under Huber both push equally. With a
  miss of 100 next to one of 0.2, MSE pushes the outlier 500 times harder, Huber only 5 times.
  Doubling the batch with copies leaves the loss unchanged and halves each entry's gradient
  (because of the 1/M).
- Surprise or difficulty: the first finite-difference test drew random misses and, for one seed,
  none fell below δ = 0.5, so Huber's squared piece was never tested; the test now spreads the
  misses evenly over −4…4. Also, Windows Application Control started blocking the `pytest.exe`
  launcher; `uv run python -m pytest` works.
- Open question: Huber's derivative never exceeds δ / M. Will that make imitation learning steadier
  when the expert's labels are noisy, or just slower when the network is far off?

### 2026-10-22 — Task 3.2 Activation derivatives
- Concept: an activation's derivative f′(z) is the gear ratio between a neuron's weighted sum and its
  output. Backprop multiplies by it at every neuron, so where it is near 0 (saturation) the
  learning signal is almost switched off.
- Key equation(s) in words: tanh′(z) = 1 − tanh(z)²; sigmoid′(z) = s(1 − s) with s = sigmoid(z);
  ReLU′ = 1 for positive z, 0 for negative (and 0 at the corner by convention); linear′ = 1.
- What we observed: at z = 0 the slopes are 1 (tanh), 0.25 (sigmoid), 0 (ReLU, by convention)
  and 1 (linear); at z = 2 tanh's has dropped to 0.0707 and sigmoid's to 0.105. tanh′(5) is under
  0.0002. Through 5 sigmoid layers the factor is at most 0.25⁵ ≈ 0.001 — a first hint of
  vanishing gradients (study S2b, task 3.9).
- Surprise or difficulty: the finite-difference estimate of ReLU's slope at exactly 0 is 0.5 (half
  of each side), which matches neither convention; the test skips points near the corner. A
  planted "relu′(0) = 1" bug was therefore caught only by the hand-value test.
- Open question: how often do ReLU neurons in the driving networks sit at z < 0 for every
  observation ("dead" neurons that can never learn)?

### 2026-10-22 — Task 3.3 Backprop for one neuron
- Concept: backpropagation is the chain rule walked backwards. The loss's push on the output (the
  upstream gradient g) times the activation's slope gives the error signal δ = ∂L/∂z; every other
  gradient of the neuron is δ times one more factor.
- Key equation(s) in words: δ = g · f′(z); weight gradient = δ times that weight's input; bias
  gradient = δ; input gradient = δ times that input's weight. For a batch, weight and bias
  gradients are summed over examples (the 1/M is already inside g).
- What we observed: for the tanh neuron w = [0.5, −1], b = 0.5 on x = [2, 1] with target 1, the
  output 0.462 is too low, δ = −0.846, and every weight and bias gradient is negative ("raise me").
  One step at learning rate 0.1 drops the loss from 0.289 to 0.055. A saturated neuron (z = 10)
  passes back almost nothing (gradients below 1e-7).
- Surprise or difficulty: the input gradient uses the weights and the weight gradient uses the
  inputs; swapping them is an easy mistake and broke 55 of 72 tests. Leaving out f′ still passed
  every linear-activation test, because there f′ = 1.
- Open question: the input gradient δ · w is the neuron's sensitivity to its inputs; will it
  match the finite-difference sensitivity of task 2.9 for whole networks (task 3.6)?

### 2026-10-24 — Task 3.4 Backprop for the full MLP
- Concept: backprop through a network is the one-neuron step of task 3.3 repeated layer by layer
  from the top down. What a layer pushes onto its inputs is exactly the upstream gradient of the
  layer below, and a neuron feeding several others receives the sum of their pushes.
- Key equation(s) in words: per layer, error signals Δ = G ⊙ f′(Z); weight gradient = Δ transposed
  times the layer's inputs (summed over the batch); bias gradient = column sums of Δ; push down
  G = Δ W. The last push is the gradient for the network's inputs.
- What we observed: on the 2-2-1 example (x = [1, 2], target 0) the gradient for the inputs,
  [−0.582, +0.582], equals the loss's push g = −1.610 times task 2.9's finite-difference
  sensitivity [0.361, −0.361]: the same quantity, now exact and from one backward pass. One step
  at learning rate 0.1 on all nine parameters drops the loss from 0.648 to 0.035. All 192
  finite-difference cases agree to 1e-5.
- Surprise or difficulty: two plausible bugs (forgetting f′, or passing G down instead of Δ) still
  pass about half the tests, every case where the layer is linear and f′ = 1. Mixed activations
  in the tests are what catch them.
- Open question: in the [7, 16, 16, 2] driving network with tanh everywhere, how much smaller is
  Δ in the first layer than in the last on real observations (task 3.9, vanishing gradients)?

### 2026-10-24 — Task 3.5 Gradient checker
- Concept: backprop is checked against finite differences, which use only the forward pass:
  nudge one parameter up and down by h, rerun, and divide the loss change by 2h. Agreement to
  many digits on hundreds of random networks is strong evidence that backprop is right.
- Key equation(s) in words: central difference n_k = (L(θ_k + h) − L(θ_k − h)) / 2h; relative
  error r = length of (b − n) divided by (length of b + length of n); pass when r < 1e-6.
- What we observed: all 240 sweep cases (every hidden × output activation, 5 architectures, 3
  seeds) pass, typically r ≈ 4e-11. The worst, 3.2e-7, is a saturated tanh output whose gradients
  are tiny (norm 4e-4): there the rounding noise of the estimate is large compared with the
  gradient. A smaller h made it worse (3.4e-6 at h = 1e-6, 3.2e-5 at 1e-7), the h trade-off in
  action. A 1 % error in one layer's gradient gives r ≈ 1e-3 and the checker names the layer.
- Surprise or difficulty: a planted "average the bias gradient instead of summing it" bug passed
  17 tests, all with a single example, where mean and sum are equal; batches are essential in
  gradient tests.
- Open question: the sweep uses unit-variance weights, harsher than Xavier; should the training
  code (3.7) run a quick gradient check on its first batch as a safety net?

### 2026-10-24 — Task 3.6 Sensitivity via backprop
- Concept: the sensitivity table is the network's Jacobian. Backprop gives the input gradient of
  whatever number its upstream gradient points at; pointing it at one output (G = 1 there, 0
  elsewhere) gives that output's row. Two copies of the observation with G = the identity give
  steer's and throttle's rows in one backward pass.
- Key equation(s) in words: row m of J = backprop's input gradient with G = e_m; for a hidden
  layer, the same on the network cut off after that layer; the loss's input gradient (task 3.4) is
  g times this table.
- What we observed: the exact and the measured tables agree to a median of 1.4e-12 and at worst
  3.9e-9 over 720 tables (every layer, every activation pair); the hand example's finite-difference
  values were off by about 1e-9, their truncation error. At a ReLU corner the two genuinely differ
  (0 vs 0.5). The Network view's numbers do not change at 4 decimals.
- Surprise or difficulty: the first agreement test refused ReLU networks whose weighted sums were
  exactly 0 (zero biases, all inputs from switched-off ReLUs), although nothing could cross a
  corner there; the right condition is "no nudge switches a ReLU on or off". And the exact version
  is not faster for 7 inputs (84 µs vs 50 µs): finite differences cost grows with the number of
  inputs, backprop's with the number of outputs.
- Open question: in the edge glow of task 3.8, should edges glow by the loss gradient (learning)
  or by this sensitivity (explaining), or should the view offer both?

### 2026-10-24 — Task 3.7 Toy tasks and plain gradient descent
- Concept: gradient descent walks downhill on the loss: every epoch, compute ∂L/∂θ by backprop
  and move every parameter a small step η against it. The learner owns that rule; the runner owns
  the loop and the record on disk (the run folder), so later methods plug into the same frame.
- Key equation(s) in words: θ ← θ − η · ∂L/∂θ, once per pass over the whole toy dataset.
- What we observed: the hand example (one linear neuron, x = [0, 1, 2], y = [1, 3, 5], η = 0.1)
  goes loss 11.67 → 3.21 → 0.90 exactly as computed by hand. The line task recovers slope 2 and
  intercept −0.5 to machine precision; XOR (2-4-1, tanh/sigmoid) goes from 0.263 to 0.0002 on every
  seed tried; sine reaches 0.0034. A too-large step (η = 50 on sine) makes the loss explode to
  1e301 in 50 epochs and the run is stopped as diverged, with the last finite network kept.
- Surprise or difficulty: on sine a *bigger* learning rate gave a *worse* result: η = 0.1 ended
  at 0.019 against 0.0034 for 0.05, and η = 0.2 diverged after 444 epochs; steps that are too
  large bounce across the valley instead of settling. In the prototype, XOR with a linear output diverged to NaN for
  every seed at η = 1 and 2 (4 of 10 seeds at η = 0.5), while a sigmoid output never did; likely
  because the sigmoid's slope (at most 0.25) shrinks every step through it.
- Open question: XOR is solved by every seed with 4 hidden neurons; with only 2 (the textbook
  minimum) how many seeds get stuck, and does the activation matter (study S2b, task 3.9)?

### 2026-10-25 — Task 3.7 follow-up: the driving network copies the hand neuron
- Concept: the same gradient descent that solved XOR, applied to our real driving network with
  a teacher's actions as targets (a preview of imitation learning, Phase 6). The only driver we
  have is the hand-wired neuron of S1, so it is the teacher (`scripts/copy_the_neuron.py`).
- Key equation(s) in words: minimise the mean squared gap between the network's (steer, throttle)
  and the teacher's on every observation the teacher saw; θ ← θ − η ∂L/∂θ with η = 0.5.
- What we observed: 51,743 examples from 20 teacher drives; loss 0.413 → 0.023 (epoch 10) →
  0.0092 (100) → 0.0083 (2,000), with held-out drives tracking it (0.0080), so no memorising.
  At epochs 1 and 10 the student stalls at the start (throttle not yet near 0.24, the S2a
  problem); from epoch 100 on it finishes all 20 drives, like the teacher, although its steering
  is off by 0.07–0.10 on average.
- Surprise or difficulty: the loss stops at about 0.008 and wobbles (0.0083 → 0.0089 → 0.0083),
  and the steering error even grows from 0.065 to 0.10 after epoch 500: a fixed step struggles
  with the teacher's steep steering (weight 12). Driving is forgiving: imperfect copies still lap.
- Open question: the student never leaves the teacher's paths here; what happens on a track where
  a small error takes it somewhere the teacher never went (distribution shift, Phase 6)?

### 2026-10-25 — Task 3.8 Toy lab in the Experiment view
- Concept: watching learning happen, three ways at once: the learning curve says how much the
  network improves, the prediction plot says what it has learned, and the gradient glow says
  where the next step will change it. Every number is computed in Python from the run folder
  (the same forward, backward and loss as training); the browser only draws.
- Key equation(s) in words: glow of a weight = |dL/dw| at that checkpoint divided by the largest
  |dL/dw| of the checkpoint; edge colour = the direction of the next step, −dL/dw; predictions =
  the checkpoint's network on a grid of inputs.
- What we observed: sine (1-16-1) goes from a flat line (loss 1.89) to a curve through the data
  (0.0097) in 300 epochs; at epoch 5 it is a single rising S, and the wave's two bends appear
  later. XOR's map turns from a nearly uniform grey-blue (every output near 0.5) to two blue
  diagonal bands around the 1-corners, with the grey decision boundary between; its learning curve
  is flat for about 50 epochs, then falls from about 0.25 to 0.0008. Late in training the largest
  gradient is tiny (6e-4 for XOR at epoch 1000), and for XOR the brightest edges sit next to the
  output.
- Surprise or difficulty: a flaky browser test exposed a real race (the previous run's slider
  stayed usable while a new run loaded). Mid-task, Windows Smart App Control began refusing two
  of Python's own asyncio DLLs in uv's downloaded Python, which stopped pytest and the server;
  python.org's signed Python 3.12.10 fixed it, Python 3.15 could not install PyYAML (no wheels).
- Open question: in study S2b (task 3.9), will sigmoid networks show dim glow in the first layer
  (vanishing gradients) while tanh and ReLU light it up?

### 2026-10-25 — Task 3.9 Study S2b: activations and vanishing gradients
- Concept: backprop multiplies the learning signal by each layer's activation slope, so the
  activation decides whether the signal reaches the first layers. Sigmoid's slope is at most 0.25;
  tanh's and ReLU's are 1 at best; ReLU's is 0 when the neuron is off.
- Key equation(s) in words: ρ = gradient size of the first weight layer divided by that of the
  output layer, at epoch 1; for sigmoid it shrinks by about 1 / 0.25 = 4 per extra layer.
- What we observed: 960 runs (Study S2b). ρ for sigmoid fell 4.7-fold (sine) and 4.4-fold (XOR)
  per extra layer, to 0.0008 at five layers; tanh, ReLU and linear stayed between 0.75 and 2.
  Deep sigmoid networks learned to predict the average (XOR loss 0.25) within 5 epochs and sat on
  that plateau for the rest of the 3,000; giving them their best learning rate did not help at
  depth 5. ReLU fitted sine 8–16 times better than tanh; on XOR the two were indistinguishable.
  ReLU's failures were all-or-nothing: in the stuck XOR run the whole last hidden layer died, the
  output became a constant 0.5 and every gradient was exactly zero. Linear hidden layers never
  beat the best straight line.
- Surprise or difficulty: saturation was not the cause of sigmoid's vanishing gradients (0 % of
  neurons saturated at the start); the 0.25 slope ceiling alone was enough. And a dead ReLU in a
  deeper layer can come back to life when the layers below it change, while one in the first
  layer cannot. In the toy lab the two failures look opposite: sigmoid's glow fades towards the
  inputs, a tanh run's glow is brightest at the inputs, and the dead ReLU network is dark.
- Open question: would He initialisation or a larger learning rate rescue deep sigmoid and ReLU
  networks, and do the [7, 16, 16, 2] driving networks of Phase 6 show any of these failures?

### 2026-10-26 — Phase 3 complete (tag `phase-3`)
- What was built: in `core`, MSE and Huber losses and the four activation derivatives; backprop
  for one neuron and for the full batched multilayer network (gradients for every weight, every
  bias and the inputs); a gradient checker that compares backprop with central differences;
  `explain` sensitivity switched to backprop, with finite differences kept as the test oracle;
  toy tasks (line, sine, XOR, two spirals), plain gradient descent, learner v0 and run folder v0;
  the toy lab in the Experiment view (loss curve, prediction plot, edge glow by gradient size)
  with six read-only run endpoints; study S2b (960 runs); a side experiment in which the driving
  network copies the hand-wired neuron by gradient descent. API v1.10. 1,261 Python tests, 129
  web unit tests, 57 browser tests.
- What was learned: the loss says how wrong the network is, and the derivative says which way to
  nudge each number; backprop is the chain rule applied layer by layer from the output back, so a
  gradient is a sensitivity that is multiplied by an activation slope at every layer; the gradient
  check is what makes such a long chain of signs and indices trustworthy (worst relative error
  3.2e-7 over 240 networks, median 4e-11); a batch gradient is the sum of the single-example
  gradients; the activation decides whether the learning signal reaches the first layers: sigmoid's
  slope ceiling of 0.25 shrinks the first layer's gradient about 4.5-fold per layer (deep sigmoid
  networks solve 0 of 10), tanh and ReLU keep it near 1, and ReLU can fail all at once when a whole
  layer dies; XOR is solved (loss below 0.01 for seeds 0–4).
- Decisions: ADR-029 (task notes kept as local files), ADR-030 (learner v0 and run folder v0),
  ADR-031 (one-task toy lab and the run endpoints, api v1.10).
- Fixed at the end: a race in the toy lab (the old run's slider shown while a new run loads),
  found by a flaky browser test.
- Environment: Windows Smart App Control blocked uv's Python and several launcher .exe files, so
  the virtual environment now uses python.org 3.12.10 and the server starts with
  `python -m neurodrive serve`.
- Open questions: would He initialisation or a larger learning rate rescue deep sigmoid and ReLU
  networks? Does the [7, 16, 16, 2] driving network show any of these failures in Phase 6? Plain
  gradient descent is slow on the plateau, so do momentum and Adam (Phase 4) change that? Whether
  the user can do backprop on a 2-2-1 network on paper is for the user to confirm; the hand 2-2-1
  example is in the task 3.4 notes.

### 2026-10-26 — Task 4.1 Minibatching and splits
- Concept: an epoch is one pass through the training data; a minibatch is a small group of
  examples used for one learning step; a validation set is held back so its loss can reveal
  memorising instead of learning.
- Key equation(s) in words: batches per epoch K = ceil(N / B); validation size = round(f x N).
- What we observed: 10 numbered examples with B = 4 are dealt as 4, 4, 2 in a new order each epoch
  (for example [4, 6, 2, 7] [3, 5, 9, 0] [8, 1], then [2, 9, 3, 6] [0, 4, 8, 7] [5, 1]); every
  number appears once per epoch; the same seed repeats the orders exactly; f = 0.3 gives 7 training
  and 3 validation examples.
- Surprise or difficulty: none; the care went into rejecting settings that silently misbehave
  (a fraction that rounds to zero validation examples, a batch size of zero).
- Open question: with a small batch the gradient is noisy; does that noise help or hurt on the
  sine task once optimizers arrive (4.2 onwards)?

### 2026-10-26 — Task 4.2 Optimizer contract and SGD
- Concept: an optimizer is the rule that turns a gradient into a parameter change; SGD moves each
  parameter against its gradient by a fixed fraction, the learning rate.
- Key equation(s) in words: new value = old value minus learning rate times gradient.
- What we observed: on the bowl (w - 3)^2 from w = 0 with learning rate 0.1 the walk is 0.6, 1.08,
  1.464, ... and the distance to 3 shrinks by a factor 0.8 each step (1 minus twice the rate); with
  rate 1.1 the factor is -1.2, so the walk overshoots and the error grows.
- Surprise or difficulty: none; the useful discovery is that for a bowl the stability limit is
  exactly rate 1 (factor of size 1), which gives a first rule of thumb for "too high".
- Open question: real losses are not bowls, so where is the too-high threshold for the sine
  network, and does Adam (4.5) move it?

### 2026-10-26 — Task 4.3 Momentum
- Concept: momentum keeps a velocity per parameter, a decaying sum of past gradients, and steps by
  the learning rate times that velocity, like a heavy ball rolling downhill.
- Key equation(s) in words: new velocity = beta times old velocity plus gradient; new parameter =
  old parameter minus learning rate times new velocity. With beta 0 it is plain SGD.
- What we observed: on the bowl (w - 3)^2 the walk is 0.6, 1.62, 2.814 (SGD: 0.6, 1.08), overshoots
  3 and settles; in a narrow valley (one steep and one shallow direction) 100 steps leave momentum
  0.0012 from the minimum and SGD 0.405.
- Surprise or difficulty: settling is slow (the wobble shrinks about 5 percent per step), so my own
  test needed 400 steps rather than 200 to get within 1e-6.
- Open question: when does the overshoot hurt more than the speed-up helps (large beta with a large
  learning rate), and does Adam's normalisation make the choice less delicate?

### 2026-10-31 — Task 4.4 RMSProp
- Concept: RMSProp gives every parameter its own step size by dividing its gradient by the root
  mean square of its recent gradients (an exponential moving average of g squared).
- Key equation(s) in words: s = rho times old s plus (1 - rho) times gradient squared; new
  parameter = old parameter minus learning rate times gradient over (square root of s plus eps).
- What we observed: gradients 10 and 0.1 both give a first step of 0.3162 (= 0.1 / sqrt(0.1));
  the bowl walk is 0.31623, 0.53318, 0.70823; multiplying the loss by 1000 leaves the 50-step walk
  unchanged to nine digits while SGD's steps grow 1000-fold; in the narrow valley RMSProp ends
  0.124 from the minimum (SGD 0.405) with both directions at 0.0876, moving at the same pace.
- Surprise or difficulty: two of my test expectations were wrong. eps is not negligible for a
  gradient of 1e-4 (it shortens the step by 3 parts in 10,000), and with a fixed learning rate
  RMSProp hovers about one step size from the minimum instead of settling, because its steps do not
  shrink as the gradient does.
- Open question: does Adam's bias correction remove the oversized first steps, and does its
  momentum part reduce the hovering?

### 2026-10-31 — Task 4.5 Adam
- Concept: Adam keeps a running average of the gradient (direction, like momentum) and of the
  squared gradient (size, like RMSProp), steps by their ratio, and corrects both for starting at 0.
- Key equation(s) in words: m = beta1 m + (1 - beta1) g; v = beta2 v + (1 - beta2) g squared;
  m-hat = m / (1 - beta1^t), v-hat = v / (1 - beta2^t); new parameter = old minus learning rate
  times m-hat over (square root of v-hat plus eps).
- What we observed: the bowl walk is 0.1, 0.19990, 0.29962, about one learning rate per step from
  the very first; without the correction step 1 would be 3.16 times too long. In the narrow valley
  after 100 steps: SGD 0.405, Momentum 0.0012, RMSProp 0.124, Adam (0.01) 0.317, Adam (0.05) 0.006.
- Surprise or difficulty: Adam with the same learning rate was slower than RMSProp in the valley,
  because its learning rate is almost literally its step length; comparing optimizers at one shared
  learning rate is unfair, so each needs its own tuned value.
- Open question: on the sine task, which optimizer wins when each gets its best learning rate, and
  how wide is each one's range of learning rates that work (Study S3)?

### 2026-10-31 — Task 4.6a Toy learner on the optimizers (split from 4.6, ADR-032)
- Concept: an epoch is now K = ceil(N / B) optimizer steps, one per minibatch, with any of the four
  optimizers; a held-back validation set gives a second loss that can reveal overfitting.
- Key equation(s) in words: steps per epoch = training examples divided by batch size, rounded up;
  each step uses the batch's gradient, an estimate of the full gradient.
- What we observed: the defaults reproduce Phase 3 networks bit for bit; on sine after 1000 epochs
  (from 1.888) SGD reaches 0.0056, Momentum 0.00081, RMSProp 0.0064 and Adam 0.00014, Adam starting
  slower but ending 40 times lower than SGD; with batch 16 and a quarter held back, validation loss
  tracks training loss (0.0031 against 0.0016 at epoch 300), so no overfitting here.
- Surprise or difficulty: keeping Phase 3 bit-identical needed the full batch not to be shuffled,
  because adding the same numbers in another order changes the last bits of a floating-point sum.
- Open question: what does an overfitting run look like on these tasks (a big network, few points),
  and how early does validation loss turn upward?

### 2026-10-31 — Task 4.6b Config system and `nd train` (ADR-032)
- Concept: a config file is the written recipe of a run; validation refuses a bad recipe before
  any work starts; the run folder keeps the resolved recipe, every default written out.
- Key equation(s) in words: none, plumbing task.
- What we observed: `nd train --config configs/toy_sine.yaml` took sine from 1.888 to 0.00341 in
  3000 epochs; changing two lines to Adam with learning rate 0.01 reached 0.0000042, about 800
  times lower; a file with `learning_rat` and `tahn` was refused with three named problems and no
  run folder. The browser tests now train their runs with `nd train` too.
- Surprise or difficulty: storing the nested form in run folders would have crashed the toy lab's
  summary line, which read the old flat fields; caught while checking what reads `config.yaml`,
  fixed with a display helper that reads both forms.
- Open question: which settings deserve a command-line override (today seed, tag, epochs), and
  which should always be changed in a copied file so the change is recorded?

### 2026-10-31 — Task 4.7a Statistics and `nd sweep` (split from 4.7, ADR-033)
- Concept: one run is one roll of the dice, so results are summarised over seeds: the median (not
  dragged by one wild seed), the IQR (spread of the middle half) and a bootstrap interval (how much
  the median moves when the seeds are re-drawn with replacement).
- Key equation(s) in words: percentile position = (n - 1) times p / 100, interpolating between
  neighbours; a diverged run counts as infinity.
- What we observed: SGD on sine, 300 epochs, seeds 0-4: median final loss 0.00996 [IQR 0.00974 to
  0.01222]; Adam (0.01): 0.00508 [0.00264 to 0.00861]; paired bootstrap of the difference 0.0049
  with 95 % interval [0.0011, 0.0110], which excludes 0, although Adam's seeds spread widely.
- Surprise or difficulty: with an odd number of seeds every bootstrap median is one of the data
  values, so the interval's ends are always actual results and do not change with the bootstrap
  seed; my test had wrongly expected them to.
- Open question: how many seeds does it take before the Adam interval is narrow enough to rank
  optimizers that are closer together than SGD and Adam?

### 2026-10-31 — Task 4.7b Compare-runs view (ADR-033)
- Concept: a curve band, Q1 to Q3 of the seeds at every epoch around the median line, shows whether
  a gap between two methods is bigger than the spread between seeds.
- Key equation(s) in words: per epoch, median and quartiles across runs (4.7a); a diverged run is
  infinity, which the server sends as null and the chart draws at the top edge.
- What we observed: SGD and Adam on sine (5 seeds, 300 epochs) overlap until about epoch 30, then
  Adam's median falls below SGD's while its band widens (one seed at 0.0012, one at 0.0094); the
  view's table shows the same medians and IQRs that `nd sweep` printed.
- Surprise or difficulty: a component called `Charts.tsx` next to `charts.ts` is the same file name
  to Windows, so TypeScript refused it; it became `CompareChart.tsx`. The phone-width screenshot
  showed a clipped tab switch that the tests could not see.
- Open question: Adam's band is much wider than SGD's at the end; is Adam less reliable across
  seeds, or just further along a curve that SGD has not reached yet (Study S3 can run longer)?
- Follow-up (same day, after the user's screenshot): the hover text smeared on a large screen
  because SVG text and its outline are stretched with the chart (about 1.9 times at 1917 px); the
  read-out is now an HTML box. Validation loss only exists for runs that hold examples back, and no
  shipped config did; `configs/toy_sine_val.yaml` does (final validation loss median 0.00677 over 5
  seeds at 1000 epochs).

### 2026-10-31 — Task 4.10 Environment view: mouse pan and zoom (added at the user's request)
- Concept: the camera (a world point at the canvas centre and a scale in pixels per metre); zooming
  around the cursor keeps the point under the mouse fixed; panning moves the centre against the drag.
- Key equation(s) in words: new centre = point under the cursor minus the cursor's offset from the
  canvas centre divided by the new scale; pan: centre minus drag divided by scale (y flipped).
- What we observed: the worked example gives centre (12.5, 0) at scale 4 with 25 m still under the
  cursor; in the browser the point under the cursor moved by less than a pixel; a click had to move
  from pointer press to pointer release so that a press can still turn into a drag.
- Surprise or difficulty: the browser tests caught a real bug (+ in free mode did not redraw because
  the mode did not change), and three of my own test mistakes (reading the camera before the first
  frame, and zooming the car off the canvas before clicking it).
- Open question: should the free view be remembered per page, and should the drawer and the full view
  share one camera?

### 2026-10-31 — Task 4.8 Study S3: optimizers and learning rates
- Concept: the learning rate decides stability (an edge above which training blows up); optimizers
  decide how each weight's step is sized; a fair comparison tunes each method on some seeds and
  reports on fresh ones; overfitting shows as validation loss turning up while training loss falls.
- Key equation(s) in words: gradient descent is stable along a direction of curvature lambda while
  learning rate times lambda is below 2; with momentum while it is below 2 times (1 + beta).
- What we observed: SGD and Momentum on sine blow up between learning rates 0.1 and 0.3; RMSProp and
  Adam never overflow, but RMSProp ends at a loss of 392 at rate 3; at their best rates on fresh seeds
  Adam ends about 580 times lower than SGD, Momentum is fastest to 0.01; a big network on 48 noisy
  points has its best validation loss near epoch 500 and ends 2.5 times worse, yet its best point beats
  the small network's best.
- Surprise or difficulty: Momentum's edge was not 10 times lower than SGD's, as I predicted, but the
  same on the grid and in theory about twice as high; the only unsolved run spiked in its last 20
  epochs; and the study exposed three bugs in the Compare-runs view (a crash on large runs, labels
  that ran ahead of the data, identical truncated names).
- Open question: would a learning-rate schedule (or keeping the best checkpoint) remove the late
  spikes near the edge, and is RMSProp's best rate below the grid?

### 2026-10-31 — Task 4.9 PyTorch reference cross-check
- Concept: an independent reference (PyTorch's automatic differentiation and torch.optim) checks
  our hand-written backprop and optimizers exactly, including conventions a finite-difference
  check cannot see (the 1/M of MSE, the 1/2 in Huber, where epsilon sits); a negative control (a
  deliberately wrong optimizer) proves the check can fail.
- Key equation(s) in words: a number passes when the gap between ours and PyTorch's is at most
  1e-12 plus 1e-10 times PyTorch's value; float64 rounding alone is about 1e-16.
- What we observed: all 96 gradient cases, 8 optimizer cases and 8 training runs agree to
  1e-14 or better; Adam without bias correction is off by 0.64 and RMSProp with epsilon inside the
  square root by 0.03, so both are caught.
- Surprise or difficulty: RMSProp training drifted 1e-6 to 1e-5 from PyTorch after about 40
  epochs, yet our own RMSProp drifts as far from itself when only the rounding order changes. Its
  steps become about lr times the sign of the gradient, so the last digit of a near-zero gradient
  decides which way a step goes; rounding gets amplified, not the maths changed.
- Open question: does that sensitivity matter for reproducibility across machines (different
  BLAS libraries round differently), and would Phase 6 want Adam rather than RMSProp because of it?

### 2026-11-01 — Phase 4 complete (tag `phase-4`)
- What was built: in `learn/supervised`, seeded minibatching and train/validation splits; in
  `core/optim`, a functional optimizer contract with SGD, Momentum (PyTorch style), RMSProp and
  Adam and a registry; the toy learner with optimizers, minibatches and a validation loss; config
  file v1 (nested, validated by Pydantic, resolved copies stored in run folders) with `nd train`;
  `experiment/stats.py` (percentiles, curve bands, seeded bootstrap intervals) and `nd sweep`;
  the "Compare runs" tab (`GET /api/runs/compare`, api v1.11) with median curves, IQR bands, a
  run table and training or validation loss; mouse pan and zoom in the Environment view (task
  4.10, added at the user's request); study S3 (220 runs) with the new toy task `noisy_sine`;
  a PyTorch cross-check in `reference/` and a guard that keeps ML frameworks out of `src/`.
  1,513 Python tests (plus 9 PyTorch tests run on demand), 143 web unit tests, 64 browser tests.
- What was learned: an optimizer is a rule for turning a gradient into a step; momentum adds a
  memory of past steps, RMSProp gives every weight its own step size, Adam combines both and
  corrects their start-up bias; the learning rate sets an edge of stability (gradient descent
  stays stable along a direction of curvature lambda while lr times lambda is below 2, with
  momentum below 2 times (1 + beta)): on sine SGD and Momentum blow up between 0.1 and 0.3, while
  RMSProp and Adam never overflow but stop improving; a fair comparison tunes each method on some
  seeds and reports on fresh ones (Adam ended about 580 times lower than SGD, paired bootstrap
  interval excluding 0); a big network on few noisy points overfits (validation loss lowest near
  epoch 500, then 2.5 times worse), which is what early stopping is for; and our gradients and
  optimizers agree with PyTorch to about 1e-14, while RMSProp amplifies rounding differences.
- Decisions: ADR-032 (config v1, resolved configs in run folders, `nd train` replaces the toy
  script, task 4.6 split), ADR-033 (sweeps as run folders with a `sweep` id, statistics in Python,
  the Compare-runs tab, task 4.7 split). No learning-rate schedule (the user's choice in 4.5).
- Fixed along the way: a Prettier run that re-wrapped working web files (undone; no formatter is
  run on existing web files), blurry hover text in the compare chart (now an HTML box), and three
  Compare-runs bugs found by study S3 (a stack overflow on large runs, labels ahead of the data,
  clipped end labels).
- Open questions: would a learning-rate schedule or keeping the best checkpoint remove the late
  spikes near the edge? Is RMSProp's best rate below the grid? Which optimizer and rate should
  imitation learning (Phase 6) start from, Adam at 0.01 as on sine? Does RMSProp's rounding
  sensitivity matter across machines? Whether the user can predict too-high learning-rate
  behaviour (this phase's last criterion) is for the user to confirm; the evidence is in S3.

### 2026-11-02 — Task 5.1 Track set
- Concept: a held-out test checks whether a learner learned driving or memorised one road. Each
  held-out track changes something specific: tighter hairpins (slow down more), a long sweeper (hold
  one small steering angle), the mirrored loop (every bend turns the other way, same order) and
  Monza counter-clockwise (long distances, braking from top speed; the user's choice, ADR-034).
- Key equation(s) in words: the grip speed of a bend is the square root of grip limit times radius
  (13 m hairpin: √117 = 10.8 m/s); the ideal lap time adds distance over speed along the fastest
  profile that respects grip, acceleration and braking; a track counts as drivable if two ideal
  laps take at most 0.75 of the time limit. Mirroring (x, y) → (−x, y) turns a heading h into
  π − h and flips the sign of every turn. Closing a loop built from pieces is two linear equations
  in two open straight lengths.
- What we observed: ratios 0.61 (Monza) to 0.68 (hairpins); the S1 hand neuron finishes the
  mirrored loop 10/10 in exactly the loop's 86.23 s, because its weights are symmetric (−12 left,
  +12 right, bias 0), but crashes on all 10 starts of the hairpin track and the sweeper: its fixed
  throttle settles near 19 m/s, faster than the 10.8 m/s (13 m) and 16.4 m/s (30 m) grip speeds.
  It drives the 70 m sweeper itself (grip 25 m/s) and crashes in the 30 m bend after it.
- Surprise or difficulty: reflecting in the x-axis instead of the y-axis is not a bug: it is the
  same road turned by 180°, which a car cannot tell apart. Reversing the loop is the real look-alike
  bug: same length, same total turn, but the bends come in the opposite order; only the turn
  sequence test catches it. Measured on 1 m samples, the hairpins look tighter (9.4 m) than they are
  (13 m), so bends are judged by their median radius.
- Open question: does the scripted expert (5.3) lap every track, especially the hairpins and
  Monza's chicanes, inside the time limit? Will a learner trained only on the short loop ever learn
  to brake from 30 m/s, or will Monza need training on `monza_cw`?

### 2026-11-02 — Task 5.2 Driving metrics
- Concept: a metric is a precise rule that turns a drive into one number; the rules must say
  exactly what counts (only the steps a car took before its episode ended) and what happens in odd
  cases (driving backwards scores 0, a cut-short recording reports "running").
- Key equation(s) in words: lap k ends at the first moment progress reaches k laps, found by linear
  interpolation between the two frames around it, t = (j − 1 + (target − P before) ÷ (P after −
  P before)) × dt; mean speed is the average of the speeds after each step, which equals distance
  driven ÷ time driven because the car moves by its new speed; smoothness is the average absolute
  change in steering per step.
- What we observed: the worked example gives 3.333 s for both laps where whole frames would say
  3.5 s; Study S1's neuron finishes the training loop in 86.27 s with laps of 48.00 s (from rest)
  and 38.23 s, mean speed 16.98 m/s and smoothness 0.0038; a flat-out straight-ahead car crashes
  after 42 m and 3.43 s.
- Surprise or difficulty: a recording keeps every action a policy returns, also for cars that have
  stopped, so a metric that forgets to cut at the car's own end looks plausible and is wrong (the
  planted bug gave smoothness 1.615 instead of 0.25). Only a hand-made recording caught it: in the
  real test drives the leftover actions were either constant or absent.
- Open question: is mean absolute steering change the right smoothness for comparing methods, or
  will RL policies with noisy-but-harmless steering look worse than they drive?

### 2026-11-02 — Task 5.3 Scripted expert
- Concept: a teacher with privileged information. The expert drives from its exact place on the
  centreline and the bends ahead, which the network never sees; imitation (Phase 6) will show what
  a student can and cannot copy from it.
- Key equation(s) in words: pure pursuit steers along the circle that leaves the car in its
  current direction and passes through a point 8 m + 0.5 s × speed ahead, with curvature
  2 sin(angle to the point) ÷ distance to it; the wheel angle is atan(curvature × wheelbase). The
  speed profile is the square root of (0.8 × grip × radius) in each bend, lowered before it so
  that braking at 11.2 m/s² is enough; throttle is 0.5 × (target speed − speed).
- What we observed: it finishes all 60 exam starts (6 tracks × 10) with no crash; its slowest
  finishes use 0.63 (Monza) to 0.74 (sweeper) of the time limit and are 4.5–10 % slower than the
  ideal laps of task 5.1; it never strays more than 2.23 m from the centreline (on the hairpins);
  loop and mirror give identical times; it still finished every start with full grip and full
  braking, a 4× stiffer speed control or half the look-ahead.
- Surprise or difficulty: the first prototype worked at once, so the risk was in the tests, not
  the driver: a braking-distance test assumed the car brakes straight to the hairpin's slowest
  point, but the averaged curvature tightens gradually and braking starts 39 m before it, not
  36 m. The fix tests the planned deceleration itself.
- Open question: the expert is bound to one world because the Policy protocol passes only the
  observations; will DAgger (6.6), which labels the student's states, want the expert to label a
  state without a world?
- Follow-up (2026-11-02, user request): the expert is now a live driver in the app (ADR-035, api
  v1.12). Discussed whether to give it a racing line: kept on the centreline for now, so that
  whether evolution or RL discovers corner cutting on its own stays an open, measurable question.

### 2026-11-02 — Task 5.4 Driving Exam v1
- Concept: a standardised test. Every driver takes the same fixed exam (5 tracks, 10 starts each,
  2 laps, per-track time limits) and is marked on the same sheet; changing the exam means a new
  version, so old and new cards are never mixed. A card is trustworthy because it is deterministic
  and because every number on it can be recomputed from a recorded drive.
- Key equation(s) in words: start i sits at fraction 0, 0.2, 0.4, 0.6 or 0.8 of the lap, centred
  or 1.5 m to the left; the held-out summary pools all 40 held-out episodes, which weighs every
  held-out track equally because each has 10 (completion 1, 0, 0.5, 1 pools to 25 / 40 = 0.625).
- What we observed: the expert completes all 50 episodes (best laps 32.0 s on the loop, 114.1 s on
  Monza; 11.9 s of computing for 172,809 car-steps); Study S1's neuron completes the loop and the
  mirror but crashes on every hairpin, sweeper and Monza start (held-out completion 0.25, crash rate
  0.75); a random network stalls on every start.
- Surprise or difficulty: a network's output for the same car differs by about 2e-16 between a
  batch of 10 and a batch of 1 (the matrix routines add in another order), so "the exam matches a
  recording" holds only when the recording is made exactly as the exam drives: 10 cars, in start
  order. The exam fixes that layout.
- Open question: the exam cost about 12 s for the expert; with checkpoints examined on a schedule
  (5.5), how often can a run afford it, and should early checkpoints of bad drivers (which end fast)
  be examined more often than good ones?
- Follow-up (2026-11-02, user decision, ADR-036): the held-out summary no longer pools lap times;
  it lists each held-out track's median best lap, because lap times compare only within a track
  (the pooled 52.9 s sat between a 38 s and a 67 s track and described neither).

### 2026-11-02 — Task 5.5 Learner contract v1 + Runner
- Concept: checkpoint and resume. Continuing a run exactly needs the whole learner state, not
  just the weights: counters and, above all, the random generator's state, or the "random" draws
  after the restart differ and the run quietly becomes another experiment. Budgets (units,
  environment steps, wall-clock seconds) decide when a run stops, so methods compare at equal cost.
- Key equation(s) in words: a run stops after the first unit whose running total reaches a limit
  (300 steps a unit and a 1,000-step limit stop after unit 4, at 1,200); within a unit the order
  is train, metrics line, checkpoint and exam, state last, so on resume everything after the
  state's unit is cut away and recomputed with the same random numbers.
- What we observed: a 12-unit test run killed in another process at four different moments
  (mid unit 7, after unit 7's metrics but before its state, in the middle of writing the state,
  mid unit 1) and then resumed gave exactly the uninterrupted run's metrics, checkpoints, exam
  cards and final generator state. Forgetting the generator broke 3 of the 4; forgetting the
  cut-back broke the 2 that had written a line after the last state. For a trivial learner the
  exams cost 2.2 s against 0.03 s of training, which is why exam time is kept off the clock.
- Surprise or difficulty: the kill "in unit 1, before any state" resumes correctly with a fresh
  learner, because a freshly built learner with the same seed is the unit-0 state; and a rename
  is all-or-nothing, so a state file is never seen half-written.
- Open question: for real methods (random search in 5.7, GA in Phase 7) a unit can take minutes;
  is one saved state per unit still cheap when the state is a whole population?

### 2026-11-02 — Task 5.5b SQLite mirror
- Concept: relational tables and a mirror. The run folders stay the master copy; the database is
  a copy in tables (one row per fact, picked out by a primary key) so that a question across many
  runs is one SQL query. Because the folders are written first and the database can always be
  rebuilt from them, a database problem never costs a training run.
- Key equation(s) in words: the SQL median uses the same rule as `stats.percentile`: sort the n
  values, h = (n − 1) × 0.5, median = v[floor h] + (h − floor h) × (v[ceil h] − v[floor h]);
  0.02, 0.05, 0.03, 0.08 give 0.03 + 0.5 × 0.02 = 0.04, and five seeds' final held-out progress
  gives exactly the value computed from the exam cards on disk.
- What we observed: the database written unit by unit equals one rebuilt from the folders, also
  after deleting the file and after runs killed at five moments and resumed. The fifth moment
  (between a unit's folder writes and its database rows) was added because a planted bug, "no
  re-copy on resume", passed the four older kill tests: with the database written after the
  state it can only fall behind, never get ahead. A copy of the 84 Phase 3–4 folders rebuilt into
  2.38 million metrics rows; one query then listed every sweep's final losses.
- Surprise or difficulty: the existing tests found three things: toy metrics contain lists
  (`grad_norm` per layer), checkpoint 0 is saved twice after a kill in unit 1, and the wall-clock
  stop compared the limit with the clock after the unit's checkpoint and state writes instead of
  the recorded time, so a run could stop "for wall_clock" after a line that was still below the
  limit. The stop rule now reads the recorded time, like the step totals.
- Open question: storing every metric value as its own row makes the database 2.5 times the size
  of the folders and adds 0.45 ms per unit; for millisecond toy epochs that is a quarter of the
  time. Should fast learners mirror every N units, or summary metrics only?

### 2026-11-02 — Task 5.6 Baselines
- Concept: baselines as controls. A learned method's exam score only means something between a
  floor (an untrained random network: no learning at all) and a ceiling (the scripted expert,
  which reads the track), and next to the cheap human solution (the hand-wired neuron).
- Key equation(s) in words: the neuron steers tanh(−12 · d_left + 12 · d_right); a wall close on
  the left (d_left 0.3, d_right 0.5) gives z = 2.4 and steer 0.984, hard right. Random networks
  are summarised across seeds by the median and IQR, never by one seed.
- What we observed: the expert completes every start of every exam track; the neuron completes
  the training loop and its mirror image and nothing else (held-out completion 0.25); the ten
  random networks complete nothing, and five of them stall on all 50 starts. Three of those
  (seeds 3, 4, 8) output a negative throttle even when every ray reads "open"; the other two
  (seeds 7, 9) give a positive open-road throttle, so their stall comes from what the rays see at
  the real starts. Held-out progress of the random networks: median 0.000 [IQR 0.000 to 0.002].
- Surprise or difficulty: two of the three baselines are not networks, so a "run" had to become
  something that can exist without a checkpoint; the config is then the complete description of
  the policy. Also, the browser tests ran once against a server the user had open on port 8000
  (their ports are fixed in the configs); the verification was then repeated on separate ports.
- Open question: random search (5.7) starts from these random networks; how many tries does it
  need before the first one even moves off the line?
- Follow-up (2026-11-02, user request): the hand-wired neuron now has a checkpoint. It is the
  same neuron written as a 7 → 2 network: one row for steering (−12 and +12 on the two side rays)
  and one for throttle (no weights, bias atanh(0.24), so tanh gives exactly 0.24). The matrix
  product adds its seven terms in a different order from the neuron's two-term sum, so the two
  disagree in the last bit (9e-16); over the whole exam that never changes an outcome and only
  moves numbers beyond the 12th digit. The expert stays without a checkpoint: it is not a network.
  Two browser tests that failed now and then were reading the screen before the server's reply
  (or the redrawn view) had arrived; they now wait for it.

### 2026-11-02 — Task 5.7 Random search learner
- Concept: gradient-free learning and the null model. Random search uses nothing but a score per
  network and selection: each unit draws 20 fresh random networks, scores them on the training
  track and keeps the best one so far. Every smarter search must beat it at an equal budget.
- Key equation(s) in words: per start, fitness f = progress (as a share of 2 laps, up to 1) plus,
  for a finisher, the share of the time limit left over; a network's fitness is the mean over
  the 10 exam starts of the training track. Two starts, one finishing at 69 s of 92 s (1.25) and
  one crashing at 30 % (0.30), give 0.775. With a fixed evaluation, the best so far can only rise.
- What we observed: 2,000 networks (100 units) found a network finishing 6 of 10 training starts
  (unit 23, fitness 0.865) and then a better-scoring one (unit 51, 0.893) that never finishes: it
  drives at 12–14 m/s, crashes almost nowhere, and runs out of time at about 89 % of two laps on
  every start. Selection preferred safe and slow to fast and fragile, because steady progress on
  all 10 starts outweighs 6 finishes with a small time bonus. On the held-out tracks the slow
  driver reaches 81 % progress (the hand-wired neuron 23 %) but completes nothing (the neuron 25 %).
- Surprise or difficulty: most of the time went into the sensors of cars that had already
  stopped; computing them only for running cars made a unit 9× faster with identical results.
- Open question: is "safe but too slow" a fitness exploit? A stronger time bonus, or completion
  counted separately, might change which networks win; Study S4 (5.10) and S6 (Phase 7) can test it.

### 2026-11-02 — Task 5.8 Run launching and progress streaming
- Concept: training as a separate process that only writes files, and a server that follows those
  files by polling and pushes what is new over a WebSocket. Nothing about the learner is known to
  the watcher; it reads the run folder contract, so terminal runs and every later method show up too.
- Key equation(s) in words: tailing a growing file. With o the bytes already read and n the file's
  size now, read the bytes from o to n, keep everything up to the last newline, and move o forward
  by exactly that much: two 40-byte lines give o = 80; a third line with only 25 of its 40 bytes
  written leaves o at 80 (nothing sent); once it is complete, o = 120. The browser learns of a line
  at most one poll (0.5 s) after it is written.
- What we observed: a launch answers in about 0.7 s (the time for the new process to create its
  folder); a 2,000-epoch toy XOR run streams in batches of about 340 lines per poll; a random-search
  run adds one point every 3–7 s (the exams of better networks take longer). A run launched from
  the app equals the same run trained directly, folder for folder. Killing the server mid-run left
  the training running; it finished all 6 units with its exam cards, and a restarted server sees it.
- Surprise or difficulty: the first launch log held an absolute path with the user name in it,
  because the server passed an absolute runs folder; the process now runs in the runs folder's
  parent and is given the folder's name only. Resuming a failed run that a browser was already
  showing would have doubled its lines, so a run whose tracking starts always gets its whole
  history sent again. On a phone the third Experiment tab no longer fitted beside the drawer.
- Open question: when 4 runs train at once, how much does each slow down? A parallel sweep for
  Study S4 (5.10) would need that number.
- Follow-up (2026-11-02, user report): the hover read-outs of the new Training chart and of the
  toy lab's loss chart and prediction plot were still SVG text with a light outline, which smears
  when the browser scales the chart up (about 2× on a 1917 px screen); "Compare runs" had already
  switched to an HTML box in task 4.7b. All three now use that box (`ChartHover.tsx`), which keeps
  its own text size and stays sharp.

### 2026-11-02 — Task 5.9 Replay endpoint and run timeline
- Concept: replay by re-simulation. A drive is not stored as a film; it is computed again from what
  fully decides it (network, track, start positions, fixed time step), so the replay of a
  checkpoint is its exam drive, to the last digit. And a weight diff: what learning changed, weight
  by weight, between two checkpoints.
- Key equation(s) in words: change of a weight = new value − old value; drawn as change ÷ (largest
  change in the network), blue up, orange down, unchanged not drawn ([0.5, −1, 2] → [0.75, −1, 1]:
  changes [0.25, 0, −1], drawn at [0.25, 0, 1]). New bests in random search: unit k beats all k − 1
  earlier independent units with probability 1 ÷ k, so n units give H_n = 1 + 1/2 + … + 1/n new bests
  on average (H_50 = 4.50; the user's 50-unit run had 6).
- What we observed: every checkpoint of a test run, replayed on the training loop and on the
  hairpins, ended car for car exactly as its exam card says. Between two different random-search
  bests every line of the diagram changes (largest change 0.97 in the e2e run); between equal bests
  nothing does: random search has no continuity from one best to the next, which later methods
  (GA, gradient descent) will.
- Surprise or difficulty: the planned design (a recording sent to the browser and a separate replay
  mode) would have doubled every view's data path; loading the checkpoint as one more live driver
  gave the timeline every existing tool (inspector, what-if, trail) for free. The first test run
  improved only at unit 1, which is on the schedule anyway, so the new-best rule went untested
  until the fixture used a seed with improvements at units 3 and 4.
- Open question: random search's diffs are all-or-nothing. What will a GA's diffs look like: a few
  strong lines (mutations), or a blend of two parents (crossover)?

### 2026-11-02 — Task 5.10 Study S4: random search vs baselines
- Concept: comparing at an equal budget, and selection overfitting. A learner is judged by the
  exam score of what it holds after B environment steps, at many values of B, against fixed
  baselines. Choosing the best of many candidates on one fixed test partly chooses what suits that
  test, so its score there can rise while its score elsewhere falls; only a held-out test shows it.
  Also the `study` field in meta.json and a `studies` table in the database (db v2) that is derived
  from the runs and holds nothing new.
- Key equation(s) in words: S(B) = the exam card of the unit that found the best network held
  after the last unit whose step total is at most B (steps 140k, 160k, 185k, 205k after units
  6–9 and best unit 7 after unit 8: at B = 200k the card of unit 7). B* = the first budget at which
  the median over seeds is above a baseline. Grip limit: tightest circle radius = v² / a_lat
  (17.4² / 9 = 33.6 m, more than a 30 m bend).
- What we observed: 5 seeds × 4,000 networks (4.5 M steps each, 21 minutes in parallel). Random
  search beats random networks from its first unit (held-out progress, paired difference +0.235).
  Its median held-out progress passed the hand-wired neuron at 0.78 M steps, reached 0.813 at
  1.7–3.0 M, then fell back to 0.236 (neuron 0.234): three seeds found networks that finish all 10
  training starts (fitness above 1 thanks to the time bonus) and drive the held-out tracks almost
  exactly like the neuron, master of the loop, crashing elsewhere. The two seeds still holding
  slow, safe networks generalise far better (0.81 and 0.99; seed 1 finishes Monza and the mirror).
  No network ever brakes: all are cruise controllers (speed 80 × throttle) that only lift off.
- Surprise or difficulty: more budget made the held-out result worse; "at what budget" has no
  single answer when the fitness rewards the wrong thing. The failure case (seed 3, unit 160 on
  the sweeper) crashes at the same metre on all 10 starts, 3 m/s too fast for a 30 m bend; the
  unit-60 network it replaced, 3 m/s slower, never crashes there. Writing files with Python's
  `write_text` on Windows turned every line ending into CRLF; the patched files had to be
  converted back.
- Open question: would a fitness that rewards margin (or is measured on more varied roads) keep
  the slow, general drivers? And does the GA, which builds on its best networks instead of
  starting afresh, fall into the same trap sooner? Study S6.
- Follow-up 2026-11-03 (10 seeds, each timed alone): seeds 5-9 changed the answer. With 10 seeds
  the median held-out progress beats the neuron only between 0.24 M and 0.95 M steps (peak 0.354,
  not 0.813) and ends at 0.173, below the neuron's 0.234, so H2 no longer holds. The first five
  seeds happened to include both of the two seeds (0 and 1) whose final network generalises: a
  small sample flattered the method. Six of ten seeds end on finishers; two slow seeds (6, 8) are
  slow but not safe (they fail on the mirror and Monza), so slowness alone is not the reason seeds
  0 and 1 generalise. Timing: alone a seed trains at about 12,400 steps/s (6 minutes for 4.5 M
  steps); five side by side ran at about 4,900 each, slower per seed but about twice the total
  throughput. Every seed retrained alone gave identical files, so parallel running changes only
  the clock, and the clock also moved with other load on the machine (seeds 5-8's first times).

### 2026-11-03 — Phase 5 complete (tag `phase-5`)
- What was built: a track set (the training loop, its mirror and three held-out tracks); driving
  metrics per car (`experiment/metrics.py`); a scripted pure-pursuit expert (`env/experts.py`);
  the Driving Exam v1 (`experiment/exam.py`: 10 starts per track, 2 laps, one exam card per
  checkpoint); learner contract v1 and runner v1 with budgets, exams at checkpoints and exact
  resume; the SQLite mirror of the run folders (db v2, rebuildable, never stops a run); baselines
  as run folders (random networks, a hand-wired neuron, the expert); random search as the first
  driving learner; training runs launched, followed and stopped from the app (`/ws/runs`); a run
  timeline that replays any checkpoint as a live driver in every view, with weight diffs; and
  study S4. 1,687 Python tests (one PyTorch test skipped without PyTorch), 156 web unit tests,
  70 browser tests.
- What was learned: a yardstick must be fixed before the thing it measures (same starts, same
  tracks, held-out tracks the learner never sees); a learner is compared at equal budget, in
  environment steps, against baselines that cost nothing; the score a learner optimises
  (fitness on the training starts) and the score that matters (held-out progress) can drift
  apart, which is selection overfitting; and a median over five seeds can flatter a method that
  ten seeds do not (S4: with 10 seeds random search beats the hand-wired neuron on held-out
  tracks only briefly, between 0.24 M and 0.95 M steps, and ends below it).
- Decisions: ADR-034 to ADR-043 (track set; the expert as a live driver; lap times per track;
  learner, run folder and runner v1; the mirror as built; baseline runs; random search; launching
  and streaming runs; replaying checkpoints; studies in the run folders and db v2).
- Fixed along the way: CRLF line endings after writing files from Python on Windows; hover text
  on the Training and loss charts (now sharp HTML boxes). During this phase's closing checks one
  browser test (neuron view, random-start checkbox) failed once in a full run and passed alone
  and in the next full run; treated as a timing flake, not investigated further.
- Open questions: would a fitness that rewards margin, or a wider set of training starts, keep
  the slow, general drivers that random search found early? Does the genetic algorithm (Phase 7),
  which builds on its best networks, fall into the same trap sooner? What causes the neuron-view
  browser test to fail once in a while?

### 2026-11-04 — Task 6.1a Demonstration recorder
- Concept: behavioural cloning starts with a dataset of (observation, label) pairs, where the label
  is what the teacher did in that exact moment. A demonstration frame is one such row, one car at
  one step while it was still driving, and frames are the budget currency of imitation. The
  teacher (the scripted expert) drives using privileged state; the dataset keeps only the seven
  numbers the student will see, with positions beside them for drawing only.
- Key equation(s) in words: F = n_1 + … + n_N, where n_i is the number of steps car i drove before
  its episode ended (car A crashing after 3 steps and car B finishing after 5 give 8 frames, not
  the 10 actions the runner logged). q = the share of labels with |steer| < 0.1 (steers 0.02,
  −0.05, 0.4, 0.01, −0.6 give 3/5 = 0.6).
- What we observed: the expert on `train_loop_01` from the exam's 10 starts plus 10 seeded random
  starts finishes all 20 drives: 39,338 frames (4.7 MB, 15 s). 88 % of the frames steer nearly
  straight, and the largest steering label is only ±0.29: the expert never needs a sharp
  correction, because it never leaves the centreline. The random starts were all within ±1 m and
  ±0.1 rad, so even they barely leave the expert's usual path. Replaying any episode alone from its
  stored start with its stored labels reproduces the stored observations bit for bit.
- Surprise or difficulty: the planted "keep the frozen frames" bug was not caught by the budget
  test, because the budget and the per-episode counts came from the same counter. It was caught by
  the tests that compare against something independent (a separate expert drive and a replay).
  A check that only compares a program with itself proves little.
- Open question: with 88 % straight frames and no recovery examples, will a cloned network learn
  to steer back from the edge at all (Study S5b)? Would random starts with larger offsets help
  plain cloning, or is that the job of DAgger?

### 2026-11-04 — Task 6.2 Dataset inspector
- Concept: a dataset is only as useful as what it covers. A histogram over an input's *whole*
  range shows the situations the teacher produced often (tall bars) and the ones it never produced
  (empty bins); the covered range c = (max − min) / (hi − lo) turns that into one number per input.
  Seeing the dataset before training tells you where a cloned network will have to guess.
- Key equation(s) in words: count_b = the number of frames whose value lies in bin b, an interval
  of width w = (hi − lo) / 20 (the last bin also takes hi, so the counts add up to the frames);
  c = (largest value − smallest value) / (hi − lo); the map keeps every k-th frame,
  k = ⌈F / 4000⌉ (39,338 frames → k = 10, 3,934 points).
- What we observed: on the 6.1a expert dataset, 99.6 % of the steering labels fall in three bins
  around 0 (−0.2 to 0.1), and steering covers only 28 % of its range. The far rays cover 6.5 %
  (0.10 to 0.17: the walls are always about the same distance away), the heading error 3.4 %
  (−0.038 to 0.031: the car always points along the road), while speed (98 %) and throttle (91 %)
  vary widely. On the 12 m wide road the expert stays within ±1.5 m of the centreline. On the map
  the bends show up as orange (left) and blue (right) bands and the straights as grey.
- Surprise or difficulty: on a fixed −1..+1 colour scale the map was almost all grey, because the
  expert's hardest steering is only ±0.29; the map now colours on the dataset's own ±largest
  |label| and says so in its legend. The covered range can also flatter a dataset: the left ray
  "covers 83 %" only because 1,154 frames read exactly 1.0 (nothing in range), while only 58 lie
  between 0.5 and 1. Min-to-max says how far the values reach, not how densely they fill it.
- Open question: should coverage count only bins that hold some minimum number of frames, so a
  handful of outliers cannot make an input look well covered? And which observations will the
  cloned network get wrong first once it drifts off the centreline (Study S5b)?

### 2026-11-04 — Task 6.2 follow-up: dense coverage and a dataset comparator
- Concept: *reaching* part of a range is not the same as *filling* it. Training minimises the
  average error over all frames, so a stretch of the range that holds 0.3 % of the frames carries
  0.3 % of the loss and can be fitted badly without the loss noticing. The dense coverage counts
  only the stretches with enough frames; comparing two datasets bin by bin shows what one adds to
  the other.
- Key equation(s) in words: a bin is dense when it holds at least τ = 1 % of the frames;
  d = (the summed length of the dense bins, each clipped to [min, max]) / (hi − lo), so d never
  exceeds the reach c. Worked example: [0.1, 0.15, 0.2, 0.3, 0.9] in 4 bins with τ = 0.3 reach
  c = 0.8 but are dense only over [0.1, 0.25], d = 0.15. Comparing: each bar is count / F of its
  own dataset, so sizes do not matter.
- What we observed: on the 6.1a expert dataset the left ray reaches 83 % but is dense over 30 %,
  the right ray 45 % against 15 %, speed 98 % against 53 % (the start-up frames: 120 per bin from
  20 drives, 0.3 % of the data), steer 28 % against 15 %. Compared with the dataset from the exam
  starts alone, the 10 random starts double the right ray's reach (21 % → 45 %) but leave its
  dense part the same, 15 %: the off-centre frames they add are too few to learn from.
- Surprise or difficulty: whole bins overstate a narrow quantity. The heading error spans only
  0.069 but straddles 0, so it touches two bins of width 0.1; counted whole they would claim
  10 % dense against 3.4 % reached. Clipping each dense bin to [min, max] fixes it, and the planted
  bug without the clipping failed 5 tests.
- Open question: is 1 % the right line? It is a judgement about what training "feels"; Study S5b
  can test it by checking whether the cloned network's errors grow where the dataset stops being
  dense, or already where it stops reaching.

### 2026-11-04 — Task 6.3 Imitation learner
- Concept: behavioural cloning is plain supervised learning on a teacher's driving: the inputs are
  the 7 sensor readings it saw and the targets its (steer, throttle). The loss only measures how
  well the network copies the teacher on the teacher's own frames; driving then puts the network
  in states of its own making, where small errors can carry it to places the data never covered.
  Validation holds back whole drives, because frames 1/30 s apart are near-copies (data leakage).
- Key equation(s) in words: L = (1 / 2N) · Σ over frames and both outputs of (output − label)²,
  so L = (L_steer + L_throttle) / 2. Worked example: labels (0.1, 1.0), (−0.2, 0.5), outputs
  (0.0, 0.8), (−0.2, 0.9) give L = 0.21 / 4 = 0.0525, L_steer = 0.005, L_throttle = 0.1. One epoch is
  ⌈N / B⌉ Adam steps: ⌈31,455 / 256⌉ = 123. Held back: round(0.2 · 20) = 4 whole episodes.
- What we observed: the real `configs/imitation.yaml` run (seed 0, 100 epochs, an exam after
  each) brought the training loss from 0.110 to 0.0070 and the validation loss with it (0.0070:
  the held-back drives were on the same track, so they were nearly as easy). The network lapped
  its training track from all 10 starts after a single epoch, and at epoch 2 also finished 3 of
  the 4 held-out tracks; but as the loss kept falling the driving got worse: full laps in 36 of
  the first 45 epochs and only 12 of the last 55, and the epoch-100 network, the best by loss,
  crashes from every start of its own training track 10-33 s in, at normal speed. The loss is
  dominated by throttle late on (0.014 against 0.00015 for steer).
- Surprise or difficulty: my scratch trial (another split, another seed) kept lapping the training
  track to epoch 300, so I predicted that in the Brief; this run did not. One run is one seed: 6.4
  must look at several before saying how often this happens. Also, the exam is 45 times the cost
  of training (424 s against 9.6 s), so how often to examine is now the main cost of a run.
- Open question: what does the late network do wrong where the early one did not, given that its
  steering loss is lower? Study S5a (6.4) asks whether lower validation loss ever means better
  driving across seeds; S5b (6.5) opens a crash in the Network view to find out.

### 2026-11-04 — Task 6.4 Study S5a: loss vs driving
- Concept: a training loss is a proxy for what we want. Whether it is a good proxy can be measured:
  of every two checkpoints, how often is the lower-loss one also the better driver (pairwise
  agreement; 1 = perfect, 0.5 = coin flip, below 0.5 = the wrong way round). And a checkpoint must
  be chosen without the held-out tracks: the last one, the lowest loss, or the training-track exam.
- Key equation(s) in words: A = agree / (agree + disagree) over the pairs whose losses and scores
  differ. Worked example: losses 0.10, 0.08, 0.05, 0.03 with progress 0.6, 0.8, 0.3, 0.3 give 1
  agreeing pair, 4 disagreeing, 1 left out: A = 0.2. The training-exam rule keeps the epochs that
  finish most training starts and, among them, the lowest loss.
- What we observed: 10 seeds x 300 epochs. The validation loss fell 28-fold (0.117 to 0.0042) in
  every seed, almost all of it throttle; the held-out driving peaked at about 0.75 median progress
  over epochs 3-15 and then collapsed to about 0.10, below the hand-wired neuron. Median agreement
  0.36 (interval 0.21-0.44): the loss ranks checkpoints the wrong way round. Every seed laps the
  training loop by epoch 5 (the phase goal), but the lowest-loss networks mostly do not. The rules:
  last 0.104, lowest loss 0.105, training exam 0.129 (+0.025, interval excludes 0), and, post hoc,
  the earliest full lap 0.711. Seed 0's lowest-loss network crashes on its own training track
  at 30 m/s after the left ray opens to 1.0; the expert brakes there at 22 m/s, and its data holds
  not one frame with that view at high speed.
- Surprise or difficulty: the pre-registered training-exam rule barely helped, because its
  tie-break (lowest loss) drags it to late epochs. The rule that worked was the one we did not
  choose (earliest lap, D3 option B): it must be tested on new seeds before being trusted. Also, a
  claim I read off the scatter plot by eye was wrong (8 high-progress points do have low loss);
  counting fixed it.
- Open question: why do the late networks drive faster on the approach while copying the
  expert's throttle better on its own frames? Study S5b (6.5) inspects it; DAgger (6.6) adds
  expert labels for the states the student itself reaches.

### 2026-11-10 — Task 6.5 Study S5b: failure study
- Concept: distribution shift made measurable. Start S5a's clones from shifted starts the teacher
  never used (the exam's starts on the training loop moved sideways and turned), count only the
  starts the expert recovers from, and ask two questions of every state the clone drives through:
  how far is it from the nearest demonstration frame (novelty), and how far is the clone's action
  from the expert's label for that very state (on-policy error)?
- Key equation(s) in words: novelty d(o) = the distance in the 7 inputs to the nearest dataset
  frame; novel when d > tau, the 99th percentile of each dataset frame's distance to the nearest
  frame of another expert drive (tau = 0.042). Worked example: frames (0.98, 0.3), (0.5, 1.0),
  (0.7, 0.3) and the state (0.98, 1.0) give d = 0.48, although each value occurs alone. On-policy
  error L_on = (1 / 2T) sum of squared differences from the expert's labels on the clone's own
  states (example: 2.37 / 6 = 0.395), the validation loss's formula on the learner's states.
- What we observed: 32 drivers x 300 starts, the expert recovers from 290. Early clones
  (epochs 1-5) finish 0.70 of them (1.0 from the exam's own starts; difference -0.30, interval
  -0.38 to -0.27); late clones 0.00 (4 seeds 0.43-0.56); the hand-wired neuron 1.00. Every crash
  is from a novel state, but early clones crash within 2 s of the start (median 1.2 s), still in
  the shifted pose, while late clones crash after a recovery (median 8.6 s) at top speed as their
  novelty climbs. Late minus early on-policy error: -0.12 on familiar states, +0.26 on novel
  states (H4): longer training makes a better copy where the expert drove and a worse guesser
  elsewhere. H3 failed in 3 seeds: early clones are poor at the throttle everywhere. The inspected
  early crash steers -0.26 where the expert steers -0.72, almost exactly the label of the nearest
  frame (a car at rest on the centreline, -0.245); its steer barely reacts to the heading-error
  input (+0.06), because the expert's data never varied it.
- Surprise or difficulty: H2's "every crash is from a novel state" is close to true by
  construction for the early clones, and early clones spend 54 % of their steps in novel states on
  drives they finish, so novelty is necessary but not sufficient. The tight tau comes from the
  expert's 20 drives being nearly copies of each other (median distance 0.000007). Also, the grid
  counts central offsets twice (starts 5-9 of one shift are starts 0-4 of the next), noticed only
  after the Brief; a distinct-pose count gives the same answers. Two heredoc edits failed on
  backslashes and quotes; the Edit tool was safer.
- Open question: why do all networks fail when turned 30 degrees left, from almost every offset,
  but not 30 degrees right? Does DAgger (6.6), whose expert labels are exactly this study's
  on-policy labels, raise the shifted-start completion and teach the heading-error input?

### 2026-11-10 — Task 6.6 DAgger
- Concept: DAgger (Dataset Aggregation). Round 1 is behavioural cloning; in every later round the
  network drives from fresh random starts, the scripted expert labels every state it reached
  ("what would you do here?"), the labelled frames are added to everything collected so far, and
  the network trains on all of it again. Every label is a teacher query, the budget currency no
  learner had spent before.
- Key equation(s) in words: the round's frames M = the steps each car drove while still running,
  summed over the cars; each frame is one environment step and one teacher query (3 + 5 = 8).
  The on-policy error is the mean squared difference between what the network did and the
  expert's label, over those frames and both outputs (2.37 / 6 = 0.395). Cloning's mistakes can
  grow like T²ε over a drive of T steps, DAgger's like Tε (Ross et al.).
- What we observed: with the dataset's narrow starts (±1 m, ±0.1 rad), seeds 0-4, 10 rounds of
  30 epochs, the on-policy error fell tenfold (0.13-0.21 in round 2 to 0.009-0.039 in round 10)
  and the network still lapped the training loop after 300 epochs in every seed, where S5a's
  epoch-300 clones mostly did not. But it finished only 0.543 of S5b's shifted starts (V1, V2
  not supported): good near its own starts, worse than S5a's early clones when turned 30°. Its
  data covered 4.5 % of the heading-error range, hardly more than the expert's 3.4 %. In the
  follow-up (ADR-050) wider collection starts (±3 m, ±20°) raised it to 0.836 (W1 supported).
  Cloning on expert demonstrations from the same wide starts reached 0.764 with a far wider
  spread; DAgger-wide beat it in 3 of 5 seeds (W2 not supported). One DAgger-wide seed collapsed
  in its very last round (W3 not supported).
- Surprise or difficulty: I predicted the narrow DAgger data would cover much more of the heading
  error than the expert's; it did not, because a network that drives well never makes large
  heading mistakes. DAgger corrects the shift the learner causes itself, not shifts that come
  from outside. Most of the gain in the follow-up came from the width of the starts, which the
  wide clone shares. DAgger's own contribution was reliability: no flicker between checkpoints.
- Open question: with 10 seeds and the held-out tracks, does DAgger beat cloning from the same
  starts, at the same number of teacher labels? And which checkpoint should be kept, when the
  last round can collapse? Both are for Study S5c (6.7).

### 2026-11-11 — Task 6.1b Keyboard demonstrations
- Concept: a second kind of teacher. The live session already observes, acts and steps; the
  recorder is a passenger in that loop that writes down, for every step in which the car is
  running, the observation the car saw and the (clipped) action it was given. Frames are the
  budget currency exactly as for the expert (ADR-044).
- Key equation(s) in words: F = n_1 + ... + n_k, the sum over recorded drives of the steps the
  car drove (a crash after 3 steps plus a drive stopped after 5 gives 8); q, the share of nearly
  straight steering labels, shows how coarse the data is (steers 0, 0, +1, 0, -1 give 3/5).
- What we observed: the recorded rows equal the session's own decision memory bit for bit, and
  each drive replayed alone from its stored start with its stored labels passes through the
  stored observations bit for bit. Planted bugs (no clipping; observation read after the step)
  failed one test each. In the browser, Record, hold the up arrow, Save puts a `keyboard`
  dataset in the Datasets tab.
- Surprise or difficulty: the real design questions were not about code but about meaning: a
  recording needs a replayable start (so it must begin at step 0), and keys drive every car at
  once (so recording is limited to one car). Writing a file from a browser click is also new,
  so the server builds the file name and only validates the tag.
- Open question: how different will a clone of these nine-valued labels be from the expert's
  clone, and does DAgger help a human teacher more or less? That is Study S5c (6.7).

### 2026-11-11 — Task 6.7 Study S5c: teachers, DAgger
- Concept: a controlled comparison needs the same starts and the same amount of data. The
  scripted expert drove from the 22 starting poses the person had driven and kept as many
  frames per drive as the person (a matched dataset); DAgger and a plain clone were compared at
  about equal numbers of expert labels (the clone's 196,765 frames against DAgger's 39,338
  demonstrations plus about 164,000 teacher queries, a ratio of 0.97).
- Key equation(s) in words: for each seed, the difference of the two arms' held-out progress;
  the study reports the median of those 10 differences and a bootstrap interval; an interval
  that contains 0 means no clear difference.
- What we observed: the person's labels are bang-bang (three distinct steering values, 75 % at
  full lock, 60 times the expert's step-to-step steering change), and a clone of them never lapped the training
  loop in any of 10 seeds and scored 0.08 on the held-out tracks, below the hand-wired neuron.
  The matched expert clone beat it in every seed (median +0.42, interval excluding 0) but was
  bimodal (5 seeds at 0.7 or more, 5 at 0.10-0.25). DAgger-wide was not clearly better than a
  wide clone (+0.11, interval -0.12 to +0.45); and DAgger on the person's data lifted the clone
  from 0.08 to 0.23 and made it lap the training loop in 9 of 10 seeds.
- Surprise or difficulty: the pre-registered checkpoint rule (the lowest validation loss among
  the checkpoints that lap the training loop best) picked late epochs for the big datasets, and
  the wide clone scored 0.12 with it and 0.75 with the post hoc earliest-lap rule. The choice
  of epoch moved the result six-fold, more than the choice of method, so two of my hypotheses
  (T3, D-1) were decided by the tie-break. Also found while writing the Brief: one recording
  session has one start, which I had told the user wrongly; `nd demo-merge` fixed it.
- Open question: would a smoother human demonstration (a gamepad, or a filtered keyboard) lift
  the human clone, and does an early-epoch rule chosen before looking make DAgger's advantage
  appear or vanish? Phase 8 will compare imitation with evolution; which checkpoint rule to use
  for imitation there is still open.

### 2026-11-11 — Phase 6 complete (tag `phase-6`)
- What was built: demonstration datasets (dataset v1) recorded from the scripted expert, from a
  DAgger run's collected frames, or from the keyboard in the live session (api v1.20); a dataset
  inspector with coverage, comparison and a track map; the imitation learner (behavioural cloning
  with validation loss and an exam at every checkpoint); DAgger with teacher queries counted in
  the budget and configurable collection starts; replays from shifted starts; `nd demo-merge` and
  expert recording from another dataset's starts; and studies S5a, S5b and S5c with the 6.6
  follow-up. 1,859 Python tests (one skipped without PyTorch) and 171 web unit tests passed at
  the closing check; the browser tests were not re-run for this closing check.
- What was learned: a low imitation loss is not good driving (S5a: the loss fell 28-fold while
  held-out progress collapsed from about 0.75 to about 0.10; the loss ranks checkpoints the wrong
  way round); every clone fails from states the teacher never visited (S5b: early clones finish
  0.70 of shifted starts, late clones 0.00); DAgger corrects the shift the learner causes itself
  and is more reliable than cloning, but most of its gain in the follow-up came from wider
  collection starts, and against a wide clone at about equal labels it was not clearly better on
  the held-out tracks (S5c: +0.11, interval -0.12 to +0.45); a keyboard teacher gave a clone that
  never lapped the training loop, worse than a matched expert clone in every seed; and the epoch
  you read can matter more than the method, so the stopping rule must be fixed in advance.
- Decisions: ADR-044 to ADR-052 (datasets; inspector; dense coverage; imitation learner and
  pinned datasets; shifted-start replays; DAgger; wide collection starts; keyboard recording;
  merging and matched teacher comparison).
- Fixed along the way: a Windows file-lock error that killed one study run (resumed with
  `nd resume`); several report claims corrected after checking them against the data.
- Open questions: would a smoother human teacher lift the human clone? Does an early-epoch rule
  chosen before looking make DAgger's advantage appear or vanish (T3 and D-1 were decided by the
  pre-registered tie-break)? Which checkpoint rule should imitation use when Phase 8 compares it
  with evolution?

### 2026-11-11 — Task 7.0 Performance check
- Concept: profiling (measure before optimising); the hot loop; worst case versus typical case;
  Amdahl's law; timing noise on a processor with performance and efficiency cores.
- Key equation(s) in words: the budget per step is the wall-clock target divided by the steps,
  5 s / 1,800 = 2.78 ms (55.6 us per car-step for 50 cars); the sensors do cars x rays x
  candidate walls = 50 x 5 x 422 = 105,500 ray-wall checks per step; speeding up a part with
  share p by s makes the whole 1 / ((1 - p) + p / s) faster, so with the sensors at p = 0.87
  even infinitely fast rays give at most 7.8x.
- What we observed: the worst-case generation (every car alive for the full 60 s, steered by
  recorded expert actions while the sensors and 50 networks are still computed) misses the 5 s
  target: 6.74 s median on a performance core (3.74 ms per step), 10.3 s on an efficiency core.
  The ray sensors take 87 %, the world step 10 %, the 50 networks only 2.4 %. A typical early
  generation of random networks costs 0.78 s because they crash or stall within seconds, so a
  generation gets more expensive as evolution succeeds. The cost per car-step is lowest at
  10-50 cars (about 65 us) and rises to 88 us at 500 cars, where each temporary array of the ray
  test is 8 MB and no longer fits in the processor's cache. Prototypes kept all 450,000 readings
  identical bit for bit: per-direction wall lists made the sensors 2.2-6.6x faster, smaller
  cells 1.3-1.8x, and removing the padding did nothing (the gathering cost what it saved).
- Surprise or difficulty: the same run took anywhere from 4.85 s to 10.6 s; Windows moves the
  process between the i5-13420H's performance and efficiency cores, and the run under cProfile
  was once faster than the plain runs. Pinning the process to one core made the repeats steady.
  Numba could not even be imported: Smart App Control blocks its compiled library, as it blocks
  `nd.exe` and `pre-commit.exe` on this machine.
- Open question: which optimisation (per-direction wall lists, a process pool, accepting it until
  the performance pass), and how many starts per network should 7.2 evaluate, given that 10
  starts make a generation about 10x more expensive?

### 2026-11-11 — Task 7.0b Per-direction wall lists for the ray sensors
- Concept: broad phase and narrow phase; conservative culling (keep too much, never too
  little, so the exact step gives exactly the same answer); the separating axis test; the
  Minkowski sum of a grid cell and a ray direction's wedge; ragged lists instead of padding.
- Key equation(s) in words: a ray of direction phi belongs to bin floor(phi / 22.5 degrees); the
  region a bin's rays reach from a cell is the square plus a 50 m wedge, its arc enclosed by two
  tangent lines that meet 50 / cos(11.25 degrees) = 50.98 m out; a wall stays on the list unless
  its shadow and the region's shadow on some axis are more than 1e-6 m apart.
- What we observed: every reading stayed bit-for-bit the full search's on every track, on rays
  exactly on bin edges, on cars exactly on cell corners and on walls 49-50 m away seen from cell
  corners; the full suite (exact exam cards, replays, study guards) passed unchanged. The worst
  case fell from 6.74 s to 1.71 s on a performance core and from 10.3 s to 3.95 s on an
  efficiency core, inside the 5 s target on both. The first version, padding every ray to the
  longest list of the step, reached only 3.47 and 6.06 s; testing each ray's own walls in one
  flat array (45 walls on average instead of up to 123) gave the rest.
- Surprise or difficulty: the prototype promised 3.4x faster rays, but its baseline had been
  measured slow in the same noisy run; the real first gain was 2.2x, and the efficiency core
  still missed. A planted bug that cut the wedge's arc off passed every random test: the lost
  sliver is at most 0.24 m deep, at the end of a 50 m ray, seen from the cell's outermost corner.
  Only a test aimed at exactly that place (walls 49-50 m away from cars on cell corners) caught
  it. The two rounding safeguards (1e-6 m, 1e-9 rad) cover each other, so removing either alone
  is not caught by any test.
- Open question: the world step (projection onto the centreline) is now a quarter of the time;
  is a generation with 10 starts per network (500 cars, about 16 s in the worst case over 60 s) fast
  enough for 7.2?

### 2026-11-11 — Task 7.1 Genome ↔ network
- Concept: genome and gene; genotype (the list evolution changes) and phenotype (the network that
  drives); the gene map; permutation symmetry, the first sign of why crossover is awkward.
- Key equation(s) in words: with s_l the first gene of layer l, the weight from input m into
  neuron j of layer l is gene s_l + j x n_in + m and its bias is gene s_l + n_out x n_in + j;
  back again, k = i - s_l gives row k // n_in and column k % n_in while k < n_out x n_in.
- What we observed: in the default network gene 37 is W0[5,2] (the straight-ahead ray into hidden
  neuron 5), gene 400 W2[0,0] and gene 433 the throttle bias b2[1]; changing any one gene changes
  exactly the one parameter at its address, for five network shapes. In the tiny 2-2-1 network the
  genome (0.5, -1, 0, 1, 0, 0, 1, 2, 0) outputs 0.9093 on (2, 1); setting gene 3 to 0.5 gives
  0.7279; swapping the hidden neurons changes 6 of the 9 genes and the output stays 0.9093; a
  child taking six genes from one and three from the other outputs 0.6420, like neither parent.
  In the default network such a swap moves 48 genes and changes no output.
- Surprise or difficulty: most of the conversion already existed (tasks 2.1 and 2.3), so the
  task became the meaning of the genes. A planted column-by-column reading of the weights failed
  11 tests but not the named-genes test: 37 = 5 x 7 + 2 = 2 x 16 + 5, so gene 37 decodes to W0[5,2]
  in both orders by coincidence.
- Open question: how often does uniform crossover of two good drivers make a bad child in
  practice, and does it matter once the population descends from one ancestor (7.4, 7.9)?

### 2026-11-11 — Task 7.2 Fitness v1 + population evaluation
- Concept: fitness as evolution's only view of good driving; batched evaluation of a whole
  generation in one world; a stable ranking; why only the order of the fitness values matters to
  tournament and rank selection.
- Key equation(s) in words: per start f = p + c x (1 - t / T) (progress share, plus time left over
  for a finisher); F = the mean over the 10 starts; ranking = a stable sort of F, largest first.
  On one start the planned Fitness v1 (P + 200 laps + (T - t)) orders cars exactly as f does;
  over several starts they differ: a network finishing once at 60 s and missing at 99 % scores
  1.169 under f and beats a steady 90 s finisher (1.022), but loses under v1 (1,770.5 vs 1,864).
- What we observed: the ranking from one batched world matched the ranking from each network's
  own exam episodes exactly. In a family of the hand-wired neuron and seven noisy copies, a copy
  with noise 0.3 drove faster than the neuron and ranked first (1.173 vs 1.063); a copy with
  noise 0.02 reached the end of every drive but too slowly, finishing none (0.997); noise 0.05
  already crashed at once (0.058), so the ranking did not follow the noise level. Of 50 fresh
  random networks, 20 scored exactly 0 (they never move and stall), and the best scored 0.17.
- Surprise or difficulty: my reordering test assumed there would be no ties; random networks
  that never move tie at exactly 0, and a stable ranking puts tied networks in index order, so
  the order among them follows the rows. Selection (7.3) must not let the index decide.
- Open question: with a third of the first generation tied at 0, how much does tie-breaking
  matter for the first generations of selection?

### 2026-11-12 — Task 7.3 Selection operators
- Concept: selection turns fitness into parents and is the only place where "better" becomes
  "more children"; selection pressure (the expected copies of the best); tournament selection;
  linear rank selection; stochastic universal sampling; fair treatment of ties.
- Key equation(s) in words: a tournament of k draws with replacement is won by the network at
  place r with probability ((N - r) / N)^k - ((N - r - 1) / N)^k, and a tied fitness level shares
  (m_le / N)^k - (m_lt / N)^k equally; linear ranking gives place r an expected
  e(r) = s - 2 (s - 1) r / (N - 1) copies, tied places sharing their mean; SUS gives every network
  floor(n p) or ceil(n p) copies.
- What we observed: for F = (0.3, 1.2, 0.3, 1.9) a tournament of 2 gives (0.125, 0.3125, 0.125,
  0.4375) and rank selection at s = 1.5 gives (0.1667, 0.2917, 0.1667, 0.375), equal to
  brute-force enumeration of every draw and of every tie order. In a 50-network generation like
  7.2's (20 at exactly 0) the best gets 2.94 expected copies with k = 3 and 1.5 with s = 1.5, but
  the 20 stalled networks together get 3.2 of the 50 parents with tournaments and 13.9 with rank
  selection: linear ranking keeps far more of the useless networks.
- Surprise or difficulty: a planted bug that gave tournament ties to the lowest index failed only
  one test at first, because brute-force enumeration used the same first-drawn rule as the code;
  a direct test (three tied best networks at rows 0, 4, 8 must win equally often) was added.
- Open question: is s = 1.5 too gentle for the first generations, where most networks are tied
  at 0, and does the tournament's stronger pressure cost diversity later (7.7, 7.9)?

### 2026-11-13 — Task 7.4 Mutation and crossover
- Concept: variation operators make the new genomes; selection only decides who gets children. Gaussian mutation changes each gene with probability p (rate: how many genes) by a normal amount of standard deviation σ (strength: how far). Uniform crossover takes every gene from one parent or the other by a fair coin; with probability 1 − c a child is just a copy of its first parent.
- Key equation(s) in words: the child gene is the parent gene plus σ times a standard normal number when its uniform draw is below p, otherwise the parent gene itself; a crossed child gene is parent a's when its coin is below 0.5, otherwise parent b's. At p = 0.05 a default child has 21.7 of its 434 genes changed on average, each by 0.08 in size at σ = 0.1.
- What we observed: the statistics match the formulas (fraction 0.04984, standard deviation of the changes 0.10001, Kolmogorov–Smirnov distance 0.0024 of an allowed 0.0094, 217.0 genes from each parent, neighbouring genes from the same parent 50.0 % of the time). A network crossed with itself comes back unchanged; crossed with its renumbered twin, which drives identically (F = 1.293), it gave 20 children that never finished (median F 0.022). Permutation symmetry is not a footnote: it destroys every child.
- Surprise or difficulty: mutation at the defaults (p = 0.05, σ = 0.1) also broke the trained imitation driver (median 0.35 of 20 mutants, against 1.29), although its weights average 1.5 in size. Only few changes (p = 0.01: median 1.292, 8 of 20 better than the parent) or tiny ones (σ = 0.01) kept it driving. A good driver sits on a narrow ridge, and the right amount of mutation depends on where the population is.
- Open question: will a GA started from random networks (genomes 8 times shorter) want stronger mutation early and weaker later, and does crossover ever help when the parents are unrelated, or only when they are close relatives that share a neuron numbering?

### 2026-11-13 — Task 7.5 Elitism and the generation loop
- Concept: a genetic algorithm is a loop over generations (score, choose parents, make children, replace); elitism copies the best E networks unchanged into the next generation, so the best driver found so far can never be lost. Diversity, the mean distance between the genomes, shows how spread out the population still is.
- Key equation(s) in words: the next generation is the best E rows in ranking order, then N − E children of 2(N − E) selected parents, crossed and mutated; because the evaluation is fixed and deterministic, an elite scores exactly what it scored before (elite drift 0), so the best of generation g + 1 is at least the best of generation g.
- What we observed: elite drift was exactly 0 in all 29 checks of a 30-generation run of `configs/ga.yaml` (N = 50, E = 2, k = 3, c = 0.5, p = 0.02, σ = 0.05); best fitness 0.36 → 1.27 and never fell; the champion lapped all 10 training-loop starts from generation 18 (39 s, then 31.9 s by generation 29). Held-out driving rose until about generation 9 and then collapsed (no held-out lap and crash rate 1.0 at generation 30): the GA learned its training loop by heart. Diversity fell from 7.6 to 0.6 in six generations. On a trivial quadratic fitness, no elite plus strong mutation made the best worse in 23 of 59 generations, E = 2 in none.
- Surprise or difficulty: the population's mean fitness fell late in the run (1.11 → 0.95) while the champion kept improving: only the elite is guaranteed. And at about 4.5 M environment steps this one GA seed (best 0.60) was behind S4's random search (0.89–1.14), because networks that survive longer cost more steps each.
- Open question: is the diversity collapse a cause of the held-out overfitting, and would gentler selection, stronger mutation or fitness on more training starts and tracks keep held-out driving (Study S6, task 7.9)?

### 2026-11-13 — Task 7.6 Population mode in the Environment view
- Concept: a GA generation can be watched as a race. All N networks start from one evaluation start, each coloured by the GA's fitness rank (5 bands, best fifth strongest), with an earlier generation's champion as a see-through ghost. A race repeats exactly the drives the GA scored, because cars never interact and every per-car calculation (sensors, the car's own network, the physics) uses only that car's numbers. To make past generations available, every scored genome matrix is saved (`extra/generations/unit_<g>.npz`, about 0.17 MB each).
- Key equation(s) in words: colour position q = r / (N − 1) for place r (0 = best), band = min(4, floor(5q)); a car's fitness on the raced start is f = p + c (1 − t/T), with t the step it finished at times dt (generation 30's champion: t = 67.4 s, T = 92 s, f = 1.267391, the GA's own number).
- What we observed: retraining `configs/ga.yaml` for 30 generations with seed 0 gave a `population.jsonl` identical to task 7.5's (saving the genomes changes nothing). Raced from start 1, generation 1 ends 31 stalled, 18 crashed, 1 out of time; generation 10 has 48 of 50 still driving at the time limit; in generation 30, 32 finish and 18 crash. With the ghost at the previous generation it sat exactly on car 1 for the whole race (elitism you can see); generation 5's champion as the ghost was beaten by 44 of generation 30's 50 networks.
- Surprise or difficulty: fitness rank and race position almost never disagreed. The rank-1 network won all 10 starts in every generation checked (1–6, 10, 20, 30), and only 2–3 % of pairs of networks swapped order between their overall rank and one start. On one training loop the 10 starts are nearly the same test, which fits the held-out overfitting seen in 7.5. Also, the legend box first swallowed clicks on cars under it.
- Open question: on several training tracks, or held-out ones, would rank and race diverge, and would a GA whose fitness uses more varied starts keep more diversity (Study S6)?

### 2026-11-14 — Task 7.7 Evolution charts
- Concept: a generation is a distribution, not a number. The evolution panel (Timeline tab, GA runs) shows the best, median, mean and worst fitness, the whole fitness distribution as a heat map (a column per generation, a cell per band of 0.05, shaded by the share of the generation in it), one generation's histogram, and the diversity D. Convergence is the networks becoming near-copies: the spread narrows and D falls.
- Key equation(s) in words: band k holds the networks with k·w ≤ F < (k + 1)·w, w = 0.05; the quartiles are the 25th and 75th percentiles by linear interpolation at positions 0.25·(N − 1) and 0.75·(N − 1). Fitness (0, 0, 0.12, 0.31, 1.27) gives mean 0.34 but median 0.12, and counts 2, 1, 1, 1 in bands 0, 2, 6 and 25.
- What we observed: on 7.6's 30-generation run (seed 0), generation 1 has 48 of 50 networks in the bottom band (median 0.0009, best 0.36); by generation 6 most of the lump has moved up to 0.25–0.55 and D has fallen from 7.6 to 0.62; generation 10 is one lump around 0.6 (median 0.61); in generations 18–23 only 3 to 6 networks are below 0.8. Then a lower lump grows back: in generation 30, 32 networks are at 1.15–1.30 (they lap every start) and 18 at 0.2–0.6 (they crash somewhere), so the mean (0.95) sits below the median (1.23). The worst network never scored above 0.41 (generation 26): there are always mutants that crash early.
- Surprise or difficulty: early on the mean is far above the median (one good network among many at 0); late it is far below (a crashing minority). The mean alone would have looked like a steady population. Also a floating-point trap: 0.15 / 0.05 is 2.9999999999999996, so "round F / w down" puts 0.15 in the wrong band; the band is found by searching the stored edges instead.
- Open question: why does the lower lump grow back after generation 23 while D stays near 0.6: is it the mutation strength (σ = 0.05 breaks a converged driver this often), and would a gentler mutation or more elites move more of the population up (Study S6)?

### 2026-11-14 — Task 7.7 follow-up: one start at a time (ADR-059)
- Built: every GA generation now keeps how each of its N networks drove from each of the S starts (f, outcome, progress, finish time; +13 KB per generation), and the evolution panel shows it: a start picker that redraws the charts with f on one start, a starts × generations map shaded by the share that finished, and the chosen generation's outcome grid whose cells race that start with that car selected (api v1.24).
- Learned: an average over tests (F over 10 starts) can hide which tests fail, so the useful question is whether it does in a given run. The same seed retrained gave a run identical to 7.6's, so the new view describes the run already studied.
- Observed: the starts are learned almost together, starts 4 and 9 first (generation 15), starts 2 and 7 last (18); half the population finishes each start by generation 19 or 20. Specialists (some starts finished, others not) exist only during that change, at most 13 of 50 in generation 18, and their failures are timeouts (too slow), not crashes. By generation 30 there are none: 32 networks finish all 10 starts and 18 crash on all 10, 12 of them at the same point a third of the way round the lap. So the lower lump of 7.7 is not specialists but networks broken at one bend. The 1.5 m sideways offset hardly matters: starts k and k + 5 look alike.
- Caught by a planted bug: a test of the saved outcomes passed with the outcomes stored one start over, because in its small run every start ended the same way. A test needs data in which the mistake it guards against would show.
- Open question: is the bend at 34 % of the lap what mutation breaks in the converged population (S6 can compare mutation strengths with this map)?

### 2026-11-14 — Task 7.8: lineage and mutation diff (ADR-060)
- Built: every GA generation now records how each of its networks came about (`extra/lineage.jsonl`: random, an elite copy of row r, or a child of rows a and b with the genes from b and the mutated genes), the champion's line of descent in the Evolution panel (each marker races that ancestor), and in population mode a banner with the selected car's origin and "Colour lines by mutation since the parent" in the Network view (api v1.25).
- Learned: a child's family history needs two parents, but a readable ancestry needs one: the *main parent*, the one that gave more genes. And a mutation diff must compare each gene with the parent it came from, not with the main parent, or crossover looks like mutation (0.6 − 0.2 = 0.4 instead of the real nudge 0.6 − 0.5 = 0.1).
- Key equation(s) in words: main parent = a when P − |B| ≥ |B|, else b; the nudge of a mutated gene k is δ_k = x_k − y_k, y_k the value it inherited from its source parent; every unmutated gene has x_k = y_k exactly; the diagram draws δ_k / max |δ|.
- What we observed: retraining 7.6's run with lineage gave an identical `population.jsonl` (recording changes nothing). 1,392 children in 29 generations, 713 crossed (c = 0.5), 8.76 mutated genes per child (P·p = 8.68). Generation 30's champion (F 1.265) goes back through 5 elite copies, 15 crossed and 9 uncrossed children, 213 mutated genes, to row 33 of generation 1, the first generation's best. Its ancestors were often not their generation's best: rank 16 in generations 6 and 8, rank 21 in 15, rank 24 in 19. Every one of the 22 new bests came from a child (15 crossed, 7 not); 7 of the 29 champions were the kept elite. On the line, a crossed child sits 0.26–0.57 from its main parent (one at 0.11, in generation 28, whose two parents were nearly alike), an uncrossed one 0.06–0.21.
- Surprise or difficulty: the line of descent does not follow the elites. The best network of a generation is often not the one whose children win later; a mid-ranked parent with the right genes does. So "elitism keeps the best" protects the *score* but the *line* to the final champion runs through ordinary networks, which is what selection pressure that is not too strong (tournaments of 3) allows.
- Open question: would a stronger selection (larger tournaments) or more elites make the champion's line run through the top ranks, and would that be better or worse for the final fitness (Study S6)?

### 2026-11-16 — Task 7.9: Study S6, the GA against random search, its sweeps, fitness ablations and the racing line (ADR-062)
- Built: a `fitness.formula` setting (`time_bonus` f = p + c(1 − t/T), the default; `finish_bonus` f = p + c; `progress` f = p) for random search, the GA and the live race; `experiment/racing_line.py`, which finds a track's bends (radius under 50 m) from the signed centreline curvature and reads the inside offset at every apex and the outside offsets 20 m before and after; `scripts/study_s6.py`: 10 arms, 60 runs of 40 M environment steps each, trained 11 at a time in 4 h 35 min, analysed into `docs/studies/S6.md`.
- Learned: an *ablation* takes one piece away to see what it was doing; *equal budgets* must be counted in the currency that costs (environment steps), or a bigger population simply gets more driving; a fitness with a *ceiling* (every finisher scores the same maximum) stops selection the moment the ceiling is reached.
- Key equation(s) in words: per start f = p + c(1 − t/T): two finishers at 69 s and 90 s of a 92 s limit score 1.25 and 1.02; with f = p + c both score 2.0 and the GA can no longer tell them apart. Inside offset e_in = sign(κ)·e at the apex: 1.2 m left at a left apex is +1.2 (cutting), 0.8 m left at a right apex is −0.8. Paired difference: per seed d_k = A_k − B_k, the median and a bootstrap 95 % interval over seeds.
- What we observed: every one of the 60 chosen networks laps all 10 training starts, random search included (34,340 networks per run at 40 M steps; S4's 4.5 M had never been enough), so G1 (T(GA) > T(RS)) and G2 failed; the GA only laps 2.1 s faster [0.4, 3.6]. Diversity rises with p and σ (M1), but strong mutation (σ 0.2) gave the *best* fitness and laps and σ 0.02 the worst (M2 reversed). Without the time bonus laps are 6.9 s slower (F1). Finish-bonus and progress-only runs chose the identical network in every seed: all three formulas are f = p until a car first finishes, so with the same seed the populations are identical until generations 10–19, and both alternatives freeze at the first full finisher. No racing line: most networks keep one side of the road all lap, and the left (inside of the anticlockwise loop) side is fastest because progress is measured along the centreline (22 networks, median lap 31.3 s, against 34.1 s on the right): the documented fitness exploit. 41 of 60 networks finish no held-out drive at all; the first checkpoint that laps every training start generalises better than the faster chosen one (+0.046 held-out progress).
- Surprise or difficulty: the scripted expert, believed to follow the centreline, cuts every apex by about 0.6 m: pure pursuit aims at a point on the centreline ahead and so drives the chord. The test found it before any run, and R1 was restated. And random search, the null model, is not weak at all once given 40 M steps.
- Open question: would fresh random evaluation starts each generation (ADR-055 D2B) or a fitness measured in metres actually driven remove the inside-line trick and the overfitting, and which GA checkpoint should Phase 8 compare with imitation, the first that laps or the fastest?

### 2026-11-16 — Phase 7 complete (tag `phase-7`)
- What was built: a performance check of one GA-sized generation and per-direction wall lists that
  made the ray sensors fast enough for a population (7.0, 7.0b); the genome as one flat vector with
  a named address for every gene (7.1); the population evaluation, which scores every network with
  random search's fitness on the exam's 10 starts (7.2); tournament and rank selection, Gaussian
  mutation and uniform crossover, each tested against its exact probabilities (7.3, 7.4); the
  generation loop with elitism, elites scored again so that elite drift must be 0, resumable (7.5);
  population mode, which races a whole generation coloured by rank with an earlier champion as a
  ghost (7.6); evolution charts with the fitness distribution, the diversity and per-start results
  (7.7); exact lineage, the champion's line of descent and a mutation diff in the Network view
  (7.8); and Study S6 with a configurable fitness formula and a racing-line measure (7.9). At the
  closing check 2,113 Python tests (one skipped without PyTorch), 195 web unit tests and all 79
  browser tests passed, and so did every pre-commit hook.
- What was learned: the GA masters the training loop in 10 of 10 seeds, but at an equal budget of
  40 M environment steps so does random search, so completion cannot separate them; the GA's
  clear edge is speed (a lap 2.1 s faster). Stronger mutation (σ = 0.2) helped, contrary to the
  prediction, and population size made no clear difference. Without the time bonus evolution stops
  at the first network that finishes, so the time pressure is what makes cars fast. The fastest
  networks keep to the inside of the anticlockwise loop all lap, because progress is measured along
  the centreline: a documented fitness exploit. Most evolved networks fail the held-out tracks, and
  the first checkpoint that laps every start generalises better than the faster one chosen later.
- Decisions: ADR-053 to ADR-062 (sensor wall lists; the gene map; fitness v2 shared with random
  search; the GA learner; saved generations and the population driver; evolution charts in Python;
  per-start results; lineage; parallel tests in tiers; the fitness formula and Study S6).
- Fixed along the way: tests whose small runs could not see a mistake (a tournament tie rule, the
  outcomes stored one start over) were rebuilt with data in which the mistake shows; the test suite
  was made parallel (about 3 min instead of 12 min 44 s); a stale database mirror of older DAgger runs
  was repaired with `nd db rebuild`.
- Open questions: does a fitness that measures progress along the car's own path, or fresh random
  starts each generation, remove the inside-line exploit and improve held-out driving? Which GA
  checkpoint and which budget should Phase 8 use when it compares evolution with imitation, given
  that `best_unit` favours training-loop speed over generality? Would the GA's advantage over
  random search appear at a smaller budget, before random search saturates?

### 2026-11-16 — Task S0: groundwork for the 2D redesign, no visual change (ADR-063)
- Built: the migration's decisions recorded (ADR-063: in place, world selector in S2, IBM Plex and a theme setting in S1, one branch per view group); the stylesheet split into `web/src/styles/` (tokens, base, one per view) in the original order; the redesign's shared controls with test-id props (unused yet); the Network view's two server lookups in `hooks.ts`; one `/ws/runs` hook with a guard, `historyFor`, used by the Timeline and Training tools.
- Learned: a *refactoring* is proved by what does *not* change; for a user interface that needs a *golden-image comparison* as well as the tests, because the tests check behaviour, not looks. CSS is order-sensitive: equal-weight rules on the same element are decided by which comes later, so a split must keep the order. A *stale read* lasts exactly one render in React: the render with the new value runs before the effect that resets the old state, so only a check during the render can guard it.
- Key equation(s) in words: none (plumbing). The guard: if the stored history belongs to the run asked for, use it; otherwise use an empty history for that run, keeping every run's status.
- What we observed: switching runs in the Timeline 16 times made the original code fetch 8 exam cards of the wrong run (all 404, nothing wrong on screen); the new code fetched none. The shipped CSS was identical up to the three intended edits.
- Surprise or difficulty: the screenshot check first passed a planted one-level colour change, because Playwright forgives small colour differences per pixel by default. At zero tolerance, unchanged code photographed twice already differs in up to 88 edge pixels by 1–2 levels (anti-aliasing), so "zero different pixels" is impossible; the honest criterion is "the same noise as unchanged code", backed by a byte comparison of the built CSS.
- Open question: should the golden-image comparison become a permanent check for the visual steps (with a stored baseline per step), or stay a scratch tool, given that every later step changes the pictures on purpose?

### 2026-11-16 — Task S1: identity for the 2D redesign (palette, type, top bar, breadcrumb, theme, drawer)
- Built: the redesign's tokens (IBM Plex bundled, a type and space scale, the dark chrome, a light and a dark page palette chosen by `<html data-theme>`); a dark top bar with the brand mark, tabs with icons, a breadcrumb of the shared selection (`crumbsFor`), Layout and Theme switches and a connection pill; a theme setting (light, dark, follow the system) remembered in the layout store; the drawer as a panel with a header and a collapsed rail.
- Learned: *semantic colour roles*: one colour per meaning (violet = selected, blue ↔ orange = positive ↔ negative, green / amber / red = how a drive ended); before, one blue meant selected, positive and pressed at once. A restyle can keep one part fixed on purpose by giving it its own tokens: the track reads `--w-*` tokens holding its old colours, so this step changes the frame and not the picture. Hiding text with `display: none` also removes it from the accessible name, which screen readers and the browser tests both rely on; clipping hides it from sight only.
- Key equation(s) in words: none (plumbing). The theme shown is the setting itself when it is light or dark; on "auto" it is dark exactly when the system asks for dark.
- What we observed: the track canvas, read pixel for pixel without the HUD over it, was identical in a centred crop for the keyboard driver; with 20 cars it differed only along line edges, from a half-pixel shift of the centre (the canvas height changed from odd to even), with no new colour. The sign pair and the dark series and ramp passed the dataviz validator on the new dark surface. 79 existing browser tests passed unchanged.
- Surprise or difficulty: a screenshot of the canvas element also photographs the HUD laid over it, so the first comparison "found" the new green of the status chip; reading the canvas's own pixels separated the two. On a phone the new top bar first took three rows.
- Open question: when E1 gives the track its world palette, should the canvas follow the page theme (a night track in dark mode, as the prototype does) or stay one look in both themes like the top bar?

### 2026-11-16 — Task S2: the world selector (no visual change)
- Built: `web/src/state/world.ts`, one pure answer to "what is on screen for the selected car right now" (`buildWorld`), from the live store, the playback clock and the selection; a derived store that rebuilds it only when an input changed, read with `useWorld()` by components and `getWorld()` by the canvas loop; 17 unit tests. Nothing imports it yet: the Environment and Network steps switch to it.
- Learned: a *selector* (derived state): the stores hold facts, the selector draws the conclusion every screen needs, once. Rebuilding only on a changed input, compared by identity, works because the stores never edit a message in place: a new frame is a new object, so "same object" means "same facts". Caching the per-car poses per frame object lets a canvas that redraws 60 times a second reuse one list.
- Key equation(s) in words: none (plumbing). The look back is shown only when a step is looked at and the server's answer is about that step of the car on screen; a what-if answer applies only while an input is changed and only to the car and step it was asked about.
- What we observed: removing the car check from either rule failed exactly one test, the one named after that case; 234 web tests passed.
- Surprise or difficulty: the prototype's world also carried the network's origin, fetched by REST inside the source; keeping it out was needed for the selector to stay pure, and production already fetches it in `views/network/hooks.ts`.
- Open question: when the four components switch over, should their old per-component checks (`activeGhost`, the what-if check in `WhatIfPanel.tsx`) be deleted in the same step, or kept as thin wrappers over the world until the whole view group is done?

### 2026-11-16 — Redesign shell group complete (tag `phase-visual-shell`)
- What was built: the 2D redesign prototype, run on the real server through production's own
  client code, with its migration audit and plan, and the decisions D1–D5 (ADR-063); S0, the
  groundwork with no visual change (the stylesheet split into tokens, base and one file per view,
  the shared controls, the Network view's REST hooks, one `/ws/runs` hook with a stale-read
  guard); S1, the identity (IBM Plex bundled, the redesign's palette with one colour per meaning,
  a dark top bar with icons and a breadcrumb of the shared selection, a light / dark / system theme
  setting remembered per browser, the drawer with a header and a rail, the track kept in its old
  colours on its own tokens); S2, the world selector, one tested answer to "what is on screen for
  the selected car". At the gate 2,113 Python tests (one skipped without PyTorch), 234 web unit
  tests and all 81 browser tests passed, and so did every pre-commit hook.
- What was learned: a refactor of a user interface is proved by tests and pictures together, and
  a picture comparison needs an honest noise floor (unchanged code differs from itself by up to
  ~100 anti-aliased edge pixels), checked by planting a small change it must catch. Colour carries
  meaning only if each colour means one thing. Rules that several screens apply (which moment is
  shown, whether a what-if answer applies) belong in one pure selector with its own tests.
- Open questions: when E1 restyles the track, should the canvas follow the page theme or keep
  one look? Should the golden-image check become a stored per-step baseline? When the views switch
  to the world selector, are their old per-component checks deleted in the same step?

### 2026-11-16 — Task E1: the track
- Built: the track as a place: grass with mowing stripes, a verge, sand traps outside the tight bends, dark asphalt with grain and a rubbered-in line, red-and-white kerbs outside the edges, white edge lines exactly on the edges the rays use, centre dashes, direction arrows, a chequered start and distance boards every 100 m; a day and a night palette that follow the page theme (ADR-064). `draw.ts` became `scene.ts` (the order of layers), `drawWorld.ts`, `drawCars.ts` and `drawOverlays.ts`; the decoration is computed once per track in `trackArt.ts`, with 15 unit tests. Cars and rays keep their old shapes in light-on-dark colours until E2; the Datasets map keeps its plain look until X4.
- Learned: *world space and screen space*: giving the canvas the conversion once (a transform: scale, flip, shift) lets the world be drawn in metres, while labels switch back to pixels to keep their size. Decoration can be *derived* from data without becoming data: kerbs come from the centreline's curvature, κ = change of heading per metre, and sit outside the edges, so the picture never shows room the car does not have. A canvas path keeps its points as transformed when they were added, so a world-space path can be filled with a screen-space pattern.
- Key equation(s) in words: a world point (x, y) lands at X = w/2 + (x − cx)·s, Y = h/2 − (y − cy)·s; as a transform (s, 0, 0, −s, w/2 − cx·s, h/2 + cy·s). Curvature κᵢ = wrap(hᵢ₊₁ − hᵢ₋₁) / (2Δ): a 50 m bend has κ = 0.02 /m and gets an inside kerb (radius under 85 m) but no sand (radius under 46 m).
- What we observed: the first version took 25–32 ms a frame (the old drawing 1–2 ms); timing each layer showed the scaled and rotated texture patterns cost 2–15 ms each. Stripes as plain bands, grain at whole-pixel offsets, and a cached picture of the still world brought it to 0.3–6.5 ms at ratio 1 and 4–14 ms at ratio 2 (the old drawing 0.6–8.5 ms), within the 33 ms budget. On all six tracks no kerb or sand point is inside the road (the deepest 1.5 cm, the kerb's inner corner on the edge). A planted bug (kerbs pushed inward) failed exactly the "nothing inside the road" test. 249 web unit tests, the 40 browser tests of the affected specs and 2,113 Python tests passed.
- Surprise or difficulty: the GA race legend's swatches still used the page's rank ramp (dark = best by day) while the cars on the dark asphalt use the light-best ramp; only a screenshot showed the contradiction, so the legend now reads the cars' ramp. Turning on GPU flags in headless Chromium made drawing slower, not faster, because each read-back waits for the GPU.
- Open question: should the grain keep one size at every zoom (cheap, as now), or be redrawn at world scale only for the still, cached view, where its cost no longer matters?

### 2026-11-16 — Task E2: cars, rays, trail, overlays
- Built: the cars as little race cars (shadow, tyres, wings, body in a livery, cockpit, helmet, brake lights when the throttle is below −0.1, headlights at night), drawn once in the car's own coordinates and placed by one transform; small darts below 4.2 px per metre, never shorter than 10 px; every car state (crashed, finished, stalled, out of time as faded cars with badges, selected with a reticle and a name tag, elite rings, the GA ghost, look-back and what-if cars); the rays as a fan with cased lines that fade in from the car, ringed hit dots and number pills placed so they do not overlap; a cased trail; the legends as dark stage panels. With up to ten cars of one driver every car but the selected one carries its number (ADR-065), because colour alone cannot tell every pair apart.
- Learned: *local coordinates*: drawing a shape once around (0, 0) and handing the canvas a transform (cos ψ·su, sin ψ·su, −sin ψ·sv, cos ψ·sv, x, y) puts it anywhere, at any heading and size; the −sin ψ is what keeps the car's left side on its left. *Level of detail*: what is worth drawing depends on how many pixels it gets. A colour palette for marks that can sit side by side must pass for *every* pair, not only neighbours as a chart's series do; when it cannot, a direct label is the honest fix.
- Key equation(s) in words: a sprite point (u, v) lands at X = x + u·cos ψ − v·sin ψ, Y = y + u·sin ψ + v·cos ψ (car at (10, 5), ψ = π/2: the nose (2.25, 0) → (10, 7.25)). The grow factor max(1, 10 / (L·s)): a 4.5 m car at 1.2 px/m is drawn 1.85 times longer, 10.0 px. A ray's colour comes from f = d / R: under 0.2 red, under 0.5 amber, else green.
- What we observed: 268 web unit tests; planted bugs (no "stalled" badge, no gap between pills) each failed exactly one. Frame time worst 26.5 ms (100 bunched cars at night on a ratio-2 screen) against 33 ms. Eight hues on dark asphalt: coral and orange only ΔE 7.1 apart for everyone, pink and green ΔE 1.6 for a deuteranope. With E3's verification (the backend in a Linux container, because Smart App Control blocked `pydantic_core` on Windows): all 81 browser tests, 2,113 Python tests, and every car state found in a real run, including "time limit" after 92 s with 100 random networks.
- Surprise or difficulty: a mirrored car (wrong sign of sin ψ) is invisible to the eye, because the sprite is symmetric; only the test against `carCorners` catches it.
- Open question: should a ray label near the canvas edge be kept inside the canvas, now that the floating panels sit there?

### 2026-11-16 — Task E3: the stage
- Built: the Environment page as one stage: the track fills it, with floating bars (Play, Step, Reset and speed top left, the Record bar under them for the keyboard, Follow / Whole track / zoom and a minimap top right), the status banner, the legends and a one-row telemetry strip along the bottom (`Telemetry.tsx`, the former HUD with the same test ids), and the look-back strip below (steer and throttle over the last minute, with the slider laid over them). The camera glides between targets, looks ahead of a followed car, and keeps the whole track and the followed car in the area the panels leave free; the drawer has a Network and a Standings tab (every car in race order).
- Learned: *easing*: a glide is a target camera blended with the old one by an eased fraction of the time; the zoom is blended geometrically, s₀·(s₁/s₀)^p, because the eye judges zoom in ratios. *Camera look-ahead*: centre the camera a little ahead of a moving car, never more than a fraction of the screen. Margins measured from the real panels beat fixed numbers, but they need a cap: on a small stage the panels can be taller than the stage.
- Key equation(s) in words: the free area's centre lies (l − r)/2 px right of and (t − b)/2 px below the canvas centre, so the camera moves by (−(l − r)/(2s), (t − b)/(2s)) m; with t = 70, b = 164, s = 6 that is −7.83 m, the car 47 px above centre. Look-ahead d = min(0.28·v + 2, 0.22·min(w, h)/s). The cap: when t + b > h/2 both are multiplied by (h/2)/(t + b); on a 390 × 260 stage t = 70, b = 230 become 30.3 and 99.7, so the shift is at most h/4 and the car stays on the canvas.
- What we observed: the first full browser run had 11 failures. Six were the test setup (`/api/runs` took 3 s through a Windows folder mounted into the container; with `runs/` copied into it, 0.03 s, and they passed). Five were E3: in the All layout at 1280 × 720 the stage was 390 × 260 px, the panels covered it, and the followed car was drawn 113 px above the canvas; and three specs aimed at places E3 had covered or added buttons to. After the fix (cap the margins, a 420 px stage for a narrow view) and the three re-aimed specs: 81/81, the click-a-car specs 80/80 in 20 repetitions, 283 web unit tests, and Whole track clear of the panels on all six tracks.
- Surprise or difficulty: a container query rule placed above the base rule it should override silently loses, because both have the same specificity and the later one wins; the computed style (`min-height: 260px`) showed it at once.
- Open question: in the All layout the Environment column is still crowded (legends, telemetry and bars over a 420 px stage); should R1 give that column a compact telemetry, as the drawer has?

### 2026-11-16 — Redesign Environment group complete (tag `phase-visual-environment`)
- What was built: E1, the track as a place (grass, verge, sand, asphalt with a rubbered line,
  kerbs, edge lines exactly where the rays end, arrows, a chequered start, distance boards) with a
  day and a night palette that follow the page theme (ADR-064); E2, the cars as race cars with
  every state (crashed, finished, stalled, out of time, selected, elite, ghost, look-back,
  what-if), car numbers for up to ten cars of one driver (ADR-065), ray fans with placed label
  pills and a cased trail; E3, the stage: floating bars, a minimap, a one-row telemetry strip, a
  look-back strip, a camera that glides and looks ahead, margins measured from the real panels and
  capped at half the stage, and a Standings tab in the drawer. At the gate three small faults were
  fixed (hints cut at the stage's edges, ray distances reading as one number, ray labels leaving
  the canvas), and 2,113 Python tests (one skipped without PyTorch), 284 web unit tests, all 81
  browser tests and every pre-commit hook passed; every Environment function of `UI_AUDIT.md` §4
  was exercised, the server-error banner by sending the server a command it rejects.
- What was learned: a canvas can be drawn in world units once a transform carries the camera, and
  shapes drawn once in their own coordinates can be placed anywhere by one more transform. Layout
  numbers measured from the page beat fixed ones, but every measured margin needs a cap, because a
  small window makes the panels bigger than the space they float over. A stage that clips its
  edges must also keep its own hints and labels inside. The Python backend could be checked in a
  Linux container when the development machine blocked a compiled library, and copying the data
  onto the container's own disk was what made it fast enough for the browser tests.
- Open questions: R1 has to decide what a very small stage gives up (at 390 px with the drawer
  open the camera bar wraps under the transport); should ray label pills also avoid the floating
  panels, not just the canvas edge; and should the telemetry in the All layout become the compact
  one the drawer uses?

### 2026-11-16 — Task N1: the Network diagram
- Built: the redesign's network diagram. Connections are S-curves; inputs show name, value and a bar; outputs a large value, a signed bar and words ("slightly right", "braking"); column heads name the activation function, the gaps the weight and bias counts; hovering opens a floating card with only numbers Python sent; a selected neuron has an accent ring and halo, unrelated lines fade; "Lines show: Weights / Mutation / Change" replaces two check boxes; the lineage sentence names the parents' ranks; with Steer or Throttle selected its four strongest contributors stay lit.
- Learned: a *cubic Bézier curve* leaves and arrives horizontally when its inner control points share the end points' heights, so a fan of 16 lines into one neuron reads as a fan. *The strongest contributors* of an output are simply the largest |w·a| of the receipt Python already sends; the browser only ranks them, it computes nothing.
- Key equation(s) in words: B(t) = (1 − t)³P₀ + 3(1 − t)²t·P₁ + 3(1 − t)t²·P₂ + t³P₃; for P₀ = (210, 182.4), P₃ = (352, 60) and control points at x = 281, B(½) = (281, 121.2), half-way. Row spacing g = min(30, 408 / (n_max − 1)) = 27.2 for [7, 16, 16, 2]; inputs at least 26 and outputs at least 104 apart, hidden radius 0.4·g between 2.5 and 10.
- What we observed: in the live app the four lit lines into Steer were exactly the four largest |w × a| read back from the cards of all 16 connections; the card's tanh(z) and weight matched `data-activation` and `data-weight`; 11 mutated weights in the legend, 11 lines marked mutated. The scratch renders of [7, 2], [7, 8, 2], [7, 64, 64, 2] and four hidden layers found two collisions (heads 97 units apart, 4-digit weight counts) that the only real size, [7, 16, 16, 2], never shows. Browser tests 81/81, web unit tests 292, Python 2,113 + 1 skipped (in the Linux container).
- Surprise or difficulty: right after clicking Steer the pointer is still on it, so "hide the lit lines while hovering" hid them exactly when they were wanted; hovering the selected thing itself must not count. And a Playwright filter "network" matched every spec, because the folder is named "Racing with Neural Networks".
- Open question: should the "faint" unchanged lines of Change and Mutation be fainter still in dark mode, where opacity 0.12 reads stronger than on white?

### 2026-11-16 — Task N2: the inspector rail
- Built: the Network view in two columns: the diagram, and beside it a rail that explains the selected car's decision without scrolling. Two cards (Steer, Throttle) with value, bar and words; with one chosen, the receipt (the six largest contributions, the rest together, the bias), the sum z beside a small plot of Python's activation curve with the output's own point, the sensitivity rows, and what-if, whose locked states now offer Pause or Back to now. Pointing at a receipt or sensitivity row lights that neuron in the diagram. Under 860 px of view width the rail goes under the diagram.
- Learned: *saturation* can be seen rather than told: the dot on the tanh curve shows whether the output sits on the steep middle (a nudge to z moves it) or a flat end (nothing moves it). The plot needs no maths in the browser: Python sends the sampled curve and the (z, value) pair, so the dot is on the curve by construction. And a *container query* lets one rule fit every layout, because it asks how wide the view is, not the window.
- Key equation(s) in words: the receipt is z = Σ c_j + b with c_j = w_j·a_j; in the Brief's example the six shown rows, the rest (0.01) and the bias (0.10) add up to 0.19, and tanh(0.19) = 0.188; the bars are each number over s = max(|c_j|, |b|, |rest|) = 0.45. On the plot, x = 8 + 134·(z + 5)/10 and y = 8 + 70·(1 − (a − min)/(max − min)); for z = 1, a = 0.7616, x = 88.4 and y = 21.5.
- What we observed: over ten live frames of car 5 the plot's value equalled the diagram's Steer output to 4 decimals and sat on Python's curve within 0.0009 (the error of drawing straight lines between samples 0.1 apart). At 1280 × 720 with the drawer open the view is 916 px wide, the rail is beside the diagram and the sum ends 65 px above the rail's bottom. Browser tests 81/81 without changing one, web unit tests 298, Python 2,113 + 1 skipped.
- Surprise or difficulty: a feedback loop made of layout. With the rail under the diagram, pointing at a row made the diagram's read-out sentence longer, the sentence wrapped to another line, the rail moved down, the row left the pointer, the sentence shrank, the row came back: Playwright reported the row as "not stable" for ever. The read-out now ignores a peek. A second layout surprise: turning the view into a flex column let its wrapped header shrink and overlap the text below; every part but the columns now keeps its height.
- Open question: should the rail stay visible, perhaps as a bottom sheet, when the view is narrower than 860 px, instead of going under a diagram that can be taller than the screen?

### 2026-11-16 — Task N3: compact network and the neuron driver
- Built: the neuron driver's page in the redesign's two columns. On the left the wiring diagram and "The neuron now", a receipt with one row per term of the sum (each ray's weight × reading, the bias), the sum z, the steer and N2's activation plot with the neuron's own point; on the right a rail with the weight, bias and throttle sliders and the activation menu. The Environment page's drawer got the redesign's compact network (input bars, coloured cells per hidden layer, outputs with words, the accent ring for the selection) and a restyled neuron summary.
- Learned: *a single neuron is a weighted vote*: each ray votes w·x, the bias votes regardless, and the activation turns the total into a command it can actually give. Laid out as a receipt, the one-neuron page and the multilayer inspector are the same picture with more rows, which is the point of showing it this way. And once more, a test hook can fix a design choice: the activation stays a drop-down because the spec chooses it with `selectOption`.
- Key equation(s) in words: z = w_L·x_L + w_R·x_R + b, steer = f(z); with w = (−8, 8), x = (0.40, 0.25), b = 0.1: z = −3.2 + 2.0 + 0.1 = −1.1 and tanh(−1.1) = −0.80, "hard left"; the bars are each term over s = max|term| = 3.2: −1, 0.625, 0.031; the dot at (60.26, 65.60) on the plot and the dial at −56°.
- What we observed: live, both rays at 0.14 gave c = (−1.12, +1.10), z = 0.08, steer 0.08 "slightly right", bars 50 %, 49.29 %, 4.48 % (= Python's unrounded terms over 1.117); the dot sat on Python's curve within 0.06 plot units for all four activations. Browser tests 81/81 without changing one, 125/125 over five repeats of the plan's specs, web unit tests 298, Python 2,113 + 1 skipped, this time natively on Windows.
- Surprise or difficulty: the same layout worked at 1440 px and broke at 390 px with the drawer open, where the view is only about 200 px wide: rows designed as name | bar | number need a second line there. A container query now gives each bar and slider its own line under 520 px of view width.
- Open question: the diagram says "Left ray +60°" and the receipt "Ray +60° (left)"; should one name win everywhere?

### 2026-11-28 — Redesign Network group complete (tag `phase-visual-network`)
- What was built: N1, the network diagram with S-shaped connections, value bars and words on the
  inputs and outputs, a floating card with Python's exact numbers, and "Lines show" (weights,
  mutation, change), lighting the four strongest pulls on a selected output; N2, an inspector rail
  beside the diagram (under it in a narrow view) with Steer and Throttle cards, the receipt, the
  weighted sum and Python's activation curve with the output's dot, sensitivity, and a what-if
  panel that says why it is locked and offers the fix (pause, or back to now); N3, the neuron
  driver on the same two columns (its own receipt and curve, a rail of weight, activation and
  throttle controls) and a restyled compact network in the drawer. At the gate one wording fault
  was fixed: looking back, the legend now says "at step N" instead of "now", like the intro. Every
  Network function of `UI_AUDIT.md` §4 was exercised, by a browser spec or by hand (the car
  stepper and picker, both output cards, both locked what-if states and their buttons, the past
  banner's Back to now, the drawer links, the neuron's throttle slider). Final checks: 2,113
  Python tests (one skipped without PyTorch), 298 web unit tests, all 81 browser tests and every
  pre-commit hook passed.
- What was learned: an explanation reads best as a receipt, one row per term and the sum at the
  bottom, with the curve showing where the sum lands; the page arranges Python's numbers and adds
  none of them up, so what it shows can be checked against the server to the last decimal. Words
  such as "now" in a legend are state too, and must follow the moment shown. The browser tests are
  sensitive to the machine's speed: on battery, with other programs busy, the suites ran 2–4 times
  slower and three timing-based tests failed (the expert's track change, the GA race's spread-out
  cars, a launcher test), the same with or without the phase's last change; on mains power
  everything passed. Faster isn't safe either: the trail test that plays for 1.5 s failed against
  the faster Linux backend, because every car's episode had ended before its pause.
- Open questions: should the timing-based browser tests wait for a step count instead of a
  duration, so that neither a slow nor a fast machine breaks them? Should one ray name ("Left ray
  +60°" or "Ray +60° (left)") win everywhere? R1 has to decide what a phone-width Network view
  shows (N16's compact summary, the small diagram, the cramped rail).

### 2026-11-28 — Redesign step X1: the chart kit
- What was built: `Plot.tsx`, a small chart kit (a plot that measures its panel and draws at that
  many pixels, the two axes, the figure with its title, the objective badge), and all fourteen
  Experiment charts rebuilt on it: the loss and live charts, Compare, the prediction curve and
  map, the toy network, the six evolution charts, the ancestry and the dataset histograms. The
  read-out card is dark in both themes, bars are capped at 24 px with round tops, the x-axis shows
  about one tick per 80 px, and a chart's left margin grows to fit long tick labels. No browser
  test changed: 20/20 Experiment specs, 301 unit tests and 2,114 Python tests passed.
- What was learned: a stretched `viewBox` couples three things that should be separate (the data's
  layout, the text size and the hover maths); measuring the width first and drawing in pixels
  separates them, and the hover then needs no conversion, which removes a whole class of the old
  "stretched read-out" bugs. A run-once resize effect is not enough when the chart appears after a
  loading message: a callback ref measures the element whenever it appears. The hand check found a
  defect the tests could not: a diverged toy run's tick labels ("1.00e+260") were cut off, which the
  old stretched charts did too; the margin is now computed from the longest label.
- Open question: at 400 px a 117-generation axis shows only 50 and 100; should a generation axis
  always show generation 1 as well, as the prototype does?

### 2026-11-28 — Redesign step X2: the Timeline dashboard
- What was built: the Timeline as a 12-column dashboard. On top the run (method and status chips,
  settings line, track, start shift) with four headline numbers; a bar that stays at the top of the
  view while it scrolls; for a GA run the fitness chart (now with the middle-half band and a ring
  per checkpoint) with the heat map under it on the same generation axis, beside the Driving Exam
  card (training and held-out blocks, a row per track, the per-car rows under it); then histogram,
  diversity and starts map; then the outcome grid (status fills, raced start dashed, selected car
  solid) beside the ancestry (accent over a dashed best). `Evolution.tsx` was split into one file
  per chart plus `GenerationFrame.tsx`. A GA run's slider now moves over generations (one cursor for
  every chart); "Replay champion" replays the newest checkpoint at or before it. No browser test
  changed: 20/20 Experiment specs, 307 unit tests, 2,114 Python tests.
- Concept: linked selection. The chosen generation is one piece of state owned by the page; every
  chart draws it (an accent column) and any chart can change it.
- Key equation(s) in words: the exam card (and the champion) for generation g is the newest
  examined (checkpointed) unit u ≤ g; the generation axis gives every generation a column of
  (plot width) / n pixels, the same in every chart with the same margins.
- What we observed: an S6 run has 31 checkpoints in 117 generations and one exam card (generation
  117), so a checkpoint slider could never reach most generations, and the exam panel at
  generation 50 now says so and offers "Go to generation 117". Under simulated protanopia,
  deuteranopia and tritanopia the closest pair of outcome fills stays ΔE00 ≥ 15.4.
- Surprise or difficulty: at 1440 px with the drawer open the Experiment view is only about
  1,080 px wide, so a 1,100 px breakpoint stacked every panel; container queries on the view (not
  the window) with an 860 px breakpoint fixed it. Tiny histogram bars put their counts side by
  side ("2 2" read as 22); counts are now shown only where the band is at least 16 px wide.
- Open question: should clicking an outcome cell of the start already racing only select that car
  (as the prototype does) instead of restarting the race?

### 2026-11-28 — Redesign step X3: Compare runs and Training
- What was built: both tools on the Timeline's 12-column dashboard. Compare: a note that comparing
  methods on the Driving Exam comes with task 8.1, the run list (only runs with a loss, under one
  heading per method, each sweep one row whose seeds open when ticked, a search box, a line saying
  how many runs were left out) beside the chart and the table. One task per chart: ticking another
  task starts a new comparison (imitation and DAgger count as one). End labels stay inside the plot.
  Training: launch form and run cards (status chip, progress bar that shimmers while the run trains,
  units, Stop) beside the watched run (four stats, the live chart with the not-yet-reached axis
  shaded and a pulsing last point, the exam table). The tools switch got icons. No browser test
  changed: 5/5 Compare and Training specs, 33/33 other Experiment and smoke specs, 315 unit tests,
  2,114 Python tests.
- Concept: the honest denominator. "Unit 3" says little; "3 of 40", a bar 7.5 % full and 92.5 % of
  the axis still grey say the run has barely started. The same for a list that says how many runs
  it leaves out.
- Key equation(s) in words: the bar is p = min(1, units done / budget); the grey area runs from the
  last unit to the budget, W · (b − u) / b pixels; end labels are pushed apart top-down
  (y_i ≥ y_{i−1} + 14) and then back up from the plot's bottom.
- What we observed: on a 591 px plot with a budget of 40 the grey area shrank by exactly 14.775 px
  (591 / 40) per unit (576.225 → 561.45 → 546.675). The real run folders: 360, of which 170 have a
  loss; 33 list entries under 6 headings; a search for "s5c" leaves 6 in 12 ms.
- Surprise or difficulty: at 390 px with the drawer open the Experiment view is about 190 px wide,
  narrower than the chart's 130 px label margin, so the plot collapsed and the label hung outside.
  Narrow charts now leave the end labels to the legend. Also, every row under "imitation" read
  "imitation-…": the name repeated its heading before being cut; rows now drop the method.
- Open question: is grouping by study worth a `study` field in `GET runs` (a small API change),
  or is searching by tag enough?

### 2026-11-28 — Redesign step X4: Toy lab and Datasets
- What was built: the last two Experiment tools on the dashboard. Toy lab: a run summary (runs
  grouped by task), a sticky checkpoint bar, the loss curve with the accent cursor column beside
  the prediction (ringed data dots), and the gradient glow in the Network view's look (curved
  connections, node size from the row spacing). Datasets: a summary with both datasets, the label
  and observation histograms (dense stretches a 3 px rule, the reach a hairline), the map now drawn
  on the Environment's own track with the frames as cased dots, and the episodes with chips. The
  old plain road (`drawMap`) is gone. No browser test changed.
- Concept: the same picture for the same thing. One track drawing, one cursor and one set of
  chips across the app let the eye stop checking and start comparing. And colours follow the
  background, not the theme: dots on asphalt use the on-asphalt colours in both themes.
- Key equation(s) in words: the cursor sits at x(u) = L + W·log₁₀(u + 1) / log₁₀(E + 1), so epoch 0
  is the left edge; a toy node's radius is min(7, max(2.5, 0.4 × the row spacing)), 5.12 px for
  1-16-1 in the 280 px frame; a dot's colour mixes |v| / m of the pole into the neutral grey.
- What we observed: the cursor column's centre fell on the selected ring to 0.01 px; 25 mouse moves
  over the map redrew the world 0 times, a theme switch exactly once. A DAgger dataset's
  episodes show the three endings side by side: finished, stalled, crashed.
- Surprise or difficulty: the full browser suite failed one or two timing-sensitive specs in every
  run with X4 (the Timeline's picker under load, a GA race counted by the clock), and one of them
  also failed on X3's code. Stashing X4 and running the same suite was the only way to tell an
  existing flake from a new fault; a probe then showed the new tools do no work while idle.
  Also: Python's `write_text` on Windows writes CRLF unless told `newline="\n"`.
- Open question: should the population spec pause its race at a fixed step instead of "after more
  than 300", so the car positions it checks are the same in every run?

### 2026-11-30 — Redesign Experiment group complete (tag `phase-visual-experiment`)
- What was built: X1, a chart kit that measures each chart's panel and draws at that real size
  (ticks from the width, the same 10.5 px tick text at any width, capped bars, an objective badge
  saying whether lower or higher is better); X2, the Timeline as a dashboard: run summary, a
  sticky bar, one generation cursor shared by every GA chart, the fitness band over its heat
  map, and the Driving Exam card beside the first chart; X3, Compare runs (list by method with
  search, one task per chart) and Training (progress bars, a pulsing live point, the axis still
  to come shaded) on the same grid; X4, the Toy lab and Datasets as dashboards, with the
  dataset map drawn on the Environment's own track. At the gate every Experiment function of
  `UI_AUDIT.md` §4 was exercised, by a browser spec or by hand (the Timeline's track picker and
  the Training chart's metric picker were checked here). Final checks: 2,114 Python tests (one
  skipped without PyTorch), 318 web unit tests, all 81 browser tests and every pre-commit hook
  passed.
- What was learned: a chart is easier to read when it is drawn for the space it really has, and
  easier to trust when the same kind of mark means the same thing everywhere (one cursor, one
  set of chips, one track drawing). The gate's first browser run also found an old server bug:
  with two live sessions at once (here the user's own open tab plus the test page) the server's
  two simulation timers, each sleeping 8.3 ms, woke each other about 85,000 times a second
  instead of about 130, so one core stayed busy and a 0.06 s run list took 7–15 s. One session
  is fine, and a 20 ms tick removes it. Before blaming a page, the fastest clue was timing the
  same request from curl and from the page: the same code, so the difference had to be in what
  else the server was doing at the time.
- Open questions: the timer fix comes next, on its own branch, with a test that two sessions do
  not spin the loop. Does it also cure the old Timeline picker timeouts under parallel workers?
  R1 has to make every view work from 390 to 1920 px and in the All layout.

### 2026-11-30 — Redesign step R1: small windows and the All layout
- What was built: every view now works in the space it is given, from a 390 px phone to a
  1920 px screen, in Page, Split and All. Under 860 px of window the top bar wraps, the drawer
  goes under the view, and Split and All become one scrolling column. The Environment folds its
  scenario fields behind a "Scenario" button under 600 px of view, and its legends behind a
  "Legend" chip under 600 px of stage. The Network view shows the compact summary instead of the
  diagram under 560 px. A new browser spec guards all of it: no sideways scroll, no control
  outside its view, the track on screen.
- Concept: a component should respond to the space it has, not to the size of the screen. A
  media query asks how wide the window is; a container query asks how wide the box is. The same
  Network view is about 1,000 px alone and 479 px in the All layout on the same 1440 px window,
  so only the second question gives one rule for every layout.
- Key equation(s) in words: an All column is about (W − gaps) / 3, measured 424, 479 and 642 px at
  W = 1280, 1440 and 1920; the diagram's input labels are t = 12.5 · s px with s = (v − 34) / 860,
  7.6 px at v = 560, which is where the summary takes over; three 280 px columns plus two 6 px
  separators need 852 px, hence the 860 px window threshold.
- What we observed: before R1 every layout scrolled 35 px sideways at 768 px and the All layout
  cut the driver field and drew 6 px labels at 1440 px; after it the probe read 0 and 0 in every
  width, layout, state and theme. The first full browser run failed 20 tests, all in specs that
  click the diagram or the Environment's fields in the All layout at Playwright's 1280 × 720:
  there a column is 424 px, so the summary and the folded scenario had replaced what they click.
  A 1920 × 1080 window for those 9 files fixed all 20 without changing an assertion.
- Surprise or difficulty: a `<details>` element did not give its wide table a way to scroll, so
  the ancestry's race buttons stayed cut until the table itself became a scrolling box. And a
  control measured as "cut" can be fine if it sits in a box meant to scroll sideways; the spec had
  to learn that difference.
- Open question: one lineage run in 168 failed and never came back in 128 more; was it the same
  timing flake as the earlier GA-race specs, or something new in its larger window?

### 2026-11-30 — Redesign step M1: the migration's closing checks
- What was built: no feature; a proof that the redesign changed only the look, the six checks of
  the migration plan's §5, written up in `prototypes/2d-redesign/MIGRATION_CLOSING.md`. Every test
  name from before the migration still exists; every function of `UI_AUDIT.md` §4 was exercised;
  the old and new apps, driven with the same clicks, sent and received identical messages; every
  difference from the prototype's screenshots was traced to a step's choice, or fixed. The
  prototype is kept and frozen as the design reference (ADR-067).
- Concept: a regression check by recording (a golden master). Instead of writing down the right
  answer, record what the old system does for a fixed input and demand the new one does exactly
  the same. The fixed input matters most: stepping one step at a time took the clock out of it.
- Key equation(s) in words: no test lost means every old name is in the new set (O ⊆ N), not just
  more tests (|N| ≥ |O|); identical frames means f_old(k) = f_new(k) for every field and every step
  k, with no tolerance, because the same code and seed give the same floating-point numbers.
- What we observed: 207, 202, 202 and 202 commands and about 266,000 frame values matched exactly
  in four scenarios; a planted default seed of 1 lit up every level of the comparison. The
  screenshots found four faults the step gates had not: a 2 px shortfall that wrapped the camera
  bar, a look-back line that pushed the telemetry onto two rows, a phone's stats one per row, and
  the Network and Experiment headers without their question.
- Surprise or difficulty: the world selector built in S2 is imported by nothing; each later step
  quietly kept its own copy of the rules. A plan that says "components switch to it later" needs
  a check that they did. And two planned details (ray and trail toggles, the random network's
  origin line) were never built and never reported.
- Open question: switch the four components to the world selector, or remove it with an ADR?

### 2026-12-01 — Redesign step R2: after the user's look, a clearer Environment and a fuller drawer
- What was built: five of the six changes asked for after looking at the comparison images. The
  help line, the look-back readout and the trail's colour key no longer stand under the strip: the
  help is in the controls' tooltips and the keyboard driver's telemetry, the readout is in the
  strip's right column, and the trail's key is on the track only while the trail is coloured. Step
  and Reset are icons and the speed is a row of buttons (0.5× to 8×). The telemetry shows km/h
  large with mph under it. Two camera-bar switches hide the selected car's rays and trail
  (`toggle-rays`, `toggle-trail`, one of M1's planned-but-never-built details). The Environment
  drawer's track fills the drawer's height, as in the prototype, reversing R1's 4 : 3 shape.
- Concept: a screen budget. Each line of text costs space that the thing being studied could use,
  so a line earns its place only if it says something you cannot already see; a one-time hint goes
  in a tooltip, a colour key beside what it colours and only while it is coloured. And unit
  conversion at the edge: Python keeps metres and seconds, the browser only writes the number
  differently, and the tests keep reading the m/s value.
- Key equation(s) in words: km/h = v × 3.6 and mph = v × 3,600 ÷ 1,609.344 ≈ v × 2.2369, with v
  the speed in metres per second; 17.5 m/s is 63 km/h and 39 mph, and 26.8224 m/s is exactly
  60 mph (the unit test checks both).
- What we observed: the new switch test failed with a planted fault (the trail switch ignored) and
  passed without it. The full browser suite (97, one new) passed once the drawer's "fill the
  height" got a floor of 240 px: under a narrow window the drawer sits under the view and has no
  height of its own, so the stage had collapsed to 1 px and the phone checks of R1 caught it.
- Surprise or difficulty: "fill the available height" only means something when a parent has a
  height. The same CSS rule is right in a side drawer and wrong in a stacked one; R1's 4 : 3 had
  hidden that by never asking for the parent's height.
- Open question: the user's second point, lighting the whole route back to the inputs, needs every
  layer's weight × value from Python (step F1, API v1.26).

### 2026-12-01 — Redesign step F1: Flow and routes to the inputs
- What was built: the user's second point after R1 and M1. Python now sends, with every frame's
  explanation (and every look-back and what-if), what each connection of every layer carries:
  c = w × a (`Explanation.contributions`, api v1.26, ADR-068). The Network view lights the
  strongest routes from the chosen output back to the inputs (fan 4-2-2, at most 28 lines) instead
  of the 4 lines into the output, and "Lines show" has a Flow mode that draws every line by what it
  carries now, against the largest in its layer. The hover card says "carries w × a" in every layer.
- Concept: weights versus flow. A weight is what the network learned and stays fixed while it
  drives; the flow is what a connection carries this step. A thick weight from a ray reading 0
  carries nothing, so it had no part in this decision. A route is the explanation followed
  backwards: the biggest pushes into the output, then into each of those neurons, back to the
  sensors.
- Key equation(s) in words: c_l[j, i] = W_l[j, i] × a_l[i], and z_l[j] = the sum of row j plus the
  bias b_l[j]. In the Brief's 2-2-1 example, inputs (1.0, 0.5) give hidden contributions
  (0.8, −0.2) and (0.2, 0.5), Steer's contributions (0.9066, −0.3022), so the route is input 1 →
  hidden 1 → Steer. Flow's width is 0.3 + 4.4·s^1.3 px with s = |c| / the layer's largest: 4.7,
  2.69 and 1.03 px for c = 0.8, 0.5 and −0.2 when the largest is 0.8 (the unit test checks these).
- What we observed: on car 5 of a random-network race the route to Steer ran mostly back to Ray 0°,
  the largest reading (0.84); the route lit 4, 8 and 8 lines from the output back (the 8 lines into
  the first hidden layer reached only 4 different neurons, each giving its 2 strongest inputs). A planted fault (routes stopping after one layer)
  failed two unit tests and the new browser test. Flow at full frame rate cost a lot: in headless
  Chromium during a 20-car GA race in the All layout, script time went from about 60–78 % to about
  100 % and the drawing fell to 8 frames a second. Two fixes brought it to 70–73 % against 62–66 %
  for Weights: the transparent hover curves became their own layer drawn once per network, the
  lines stopped fading on every change (400 CSS transitions restarted each frame), and Flow and
  the routes follow the frames at most 15 times a second.
- Surprise or difficulty: the cost was not the numbers (3 KB a frame) but redrawing 800 SVG
  elements 30 times a second, and a CSS fade meant for occasional changes became the most expensive
  part when the values changed every frame.
- Open question: the routes rank the largest pushes, but a push into a hidden neuron passes through
  tanh before it reaches the next layer, so a large push into a saturated neuron may matter little.
  Comparing the routes with the sensitivity table (exact slopes) on a trained network would show
  how often the two agree.

### 2026-12-01 — Redesign small steps complete (tag `phase-visual-small`)
- What was built: R1, every view working from 390 to 1920 px wide in Page, Split and All (a
  stacked layout under 860 px, the compact network summary under 560 px of view, folded scenario
  fields and legends); M1, the migration's six closing checks (no test lost, the same clicks give
  identical `/ws/live` messages before and after the redesign, screenshots beside the prototype's,
  the prototype kept frozen, ADR-067); R2, the user's look at R1 and M1 (less text under the
  track, Step and Reset as icons, speed buttons, km/h with mph, switches for the rays and the
  trail, the drawer's track filling the drawer); F1, every layer's weight × value from Python
  (api v1.26, ADR-068), the "Flow" line mode and the strongest routes back to the inputs. Final
  checks on F1's commit: 2,119 Python tests (one skipped without PyTorch), 330 web unit tests,
  all 98 browser tests and every pre-commit hook passed.
- What was learned: the redesign is finished when the app does what the prototype only showed,
  with Python still computing every number: F1 was the one design that needed the server to send
  more, and it was the one where drawing, not data, turned out to be the cost (800 SVG elements
  and 400 CSS fades restarted every frame). Measuring before and after each fix was what told
  them apart.
- Open questions: the world selector (switch the views to it or remove it) and the random
  network's origin line are still open from M1; does the lit route agree with the sensitivity
  table on trained networks? Phase 8 starts with task 8.1, which includes the exam strip (F2).

### 2026-12-07 — Task 8.1 Comparison page
- Concept: comparing methods that learn from different feedback. Loss and fitness are each
  method's own objective and never share an axis; the Driving Exam is the one measure every
  network takes. Budgets come in several currencies (environment steps, demonstration frames,
  teacher queries, training time), and a method can spend none of one. Which checkpoint of a run
  is read is a choice that must look only at the training track.
- Key equation(s) in words: a seed's score after spending x is the score of its latest checkpoint
  examined by then (step-hold); a group's curve is the median and quartiles of those held scores at
  every checkpoint budget of every seed, up to the smallest final budget, so every seed counts at
  every point. The training-track rule picks the checkpoint with the highest training completion
  rate, then the highest training median progress, then the earliest.
- What we observed: on the real study runs the checkpoint rule changes the ranking. At each run's
  last checkpoint the held-out median progress is GA 0.117, random search 0.138, imitation 0.104,
  DAgger-wide 0.245; at the checkpoint chosen on the training track it is 0.175, 0.157, 0.711 and
  0.732. Imitation's whole curve on environment steps is one point at 0, and on training time its
  early peak and fall (Study S5a) show at once. The S6 ablation runs were examined only at their
  chosen checkpoint, so they have table rows but no curve.
- Surprise or difficulty: a planted "choose on held-out progress" bug passed every test, because
  the plant changed only one side of the comparison. Rewriting the rule as one key function made a
  real plant a one-line change, and that one failed. The Brief also missed that the redesign had
  already chosen the exam strip as this page's visual brief (ADR-067); it was added before the
  Report.
- Open question: is a median over seeds of a held score the right summary when seeds end at
  different budgets, or should the curve continue past the smallest final budget with fewer seeds?
  And which checkpoint rule should Study S7 pre-register?

### 2026-12-07 — Task 8.2 Budget accounting review
- Concept: budget accounting as a ledger. Each kind of experience is counted in exactly one
  currency: steps the learner's own network drove (environment steps), steps the teacher drove
  and labelled (demonstration frames, counted once), the teacher's labels on states the learner
  reached (teacher queries) and training time without the exams. A fair "per unit of experience"
  comparison needs all of them, and also the experience spent choosing which checkpoint to
  report (the selection cost).
- Key equation(s) in words: a group's cell is the median and quartiles over its seeds of what
  each whole run spent (its last metrics line), with the median at the reported checkpoint under
  it; the selection steps of a run chosen on the training track are the training-track exam
  car-steps of every checkpoint it examined, because the rule compares them all (three
  checkpoints of 300, 250 and 400 steps give 950); the last-checkpoint rule compares nothing.
- What we observed: every learner already reported its currencies correctly; the independent
  recount (each network driven alone) matched unit by unit. The hidden cost is selection: S5a
  imitation, "0 environment steps", read 1.28 M training-track car-steps to choose its
  checkpoints; DAgger-wide 186 k against its 164 k training steps; the S6 GA 0.55 M against
  40.3 M, about 1.4 %. And DAgger-wide's checkpoints chosen on the training track are mostly
  round 1, before any DAgger round: plain cloning.
- Surprise or difficulty: the cost was invisible because it sits outside training by design
  (exams are kept off the clock), and it matters most for the method that trains without driving.
  On the tooling side, Python's text mode on Windows rewrote edited files with CRLF line endings;
  they were converted back before the commit.
- Open question: should Study S7 pre-register the last checkpoint, or the training rule with a
  fixed, equal exam schedule for every method, so that the selection cost is the same?

### 2026-12-08 — Task 8.3 Study S7 runs
- Concept: a pre-registered, cross-method study. The hypotheses, the checkpoint rule and the
  pass/fail rules were written before any run existed, and run on fresh seeds (10-19), so the
  rule found after the fact on seeds 0-9 is now a real test. Methods that spend different
  currencies are compared on the one thing they share, the Driving Exam, and on experience
  X = E + D (car-steps seen by anyone).
- Key equation(s) in words: X_lap is X at the first examined checkpoint that finishes all 10
  training starts (infinity if none); two methods' seeds are unrelated, so their difference of
  medians gets an unpaired bootstrap (each method's seeds resampled on their own); rule against
  last is paired, seed by seed.
- What we observed: teachers lap the loop with about 1/170 of the GA's experience (39,338 against
  6.65 M car-steps); X1, G4, R1 and R2 held. But at the rule's checkpoint imitation 0.471, DAgger
  0.305, GA 0.199 and random search 0.128 held-out progress, and none of the teacher-vs-evolution
  differences has an interval clear of 0: the teacher methods' seeds split into a group that
  generalises (0.7-1.0) and one that does not (0.1-0.3), and the median sits in the gap. The
  evolution methods' "unseen" finishes are almost all on the training loop's mirror image.
- Surprise or difficulty: the training rule saturates. Every lapping checkpoint scores 1 on the
  training track, so the rule always picks the first one: for DAgger that is round 1, plain
  cloning, in 7 of 10 seeds. And the priors from seeds 0-9 (0.711, 0.732) were not reproduced,
  a lesson in why fresh seeds matter.
- Open question: should the write-up (8.4) propose a rule that keeps looking after the first lap
  (lap time, shifted starts), and what in the network separates a seed that generalises from one
  that does not?

### 2026-12-08 — Task 8.4 Study S7 write-up
- Concept: reading a study honestly. A confirmatory finding is a pre-registered hypothesis tested
  by its own rule; an exploratory (post hoc) finding is a pattern noticed afterwards, which can
  explain but is not evidence until a fresh pre-registered study repeats it. S7 keeps the two in
  separate files, so the pre-registered verdicts cannot drift. "Not shown" (an interval that
  includes 0) is not "shown equal".
- Key equation(s) in words: Spearman's rho is the correlation of ranks (ties share the mean of
  their ranks); steering coverage is the share of labels with |steer| at least s; the cost of
  finding the first lap is X_lap plus the training-track exam car-steps of every examined
  checkpoint up to it.
- What we observed: X1 holds by two orders of magnitude, even with the cost of finding the lap
  (ratios 0.010-0.026). Post hoc, imitation's median held-out progress is 1.0 at every epoch from
  3 to 21, just after the rule's epochs 1-5, so the "two groups" at the rule's checkpoint are
  mostly timing; DAgger's round 1 is imitation's epoch 30 bit for bit; no network of any method
  finished a hairpins_01 drive at any of 1,694 checkpoints. The best generaliser meets a 12.5 m
  hairpin with a teacher that never steered beyond 0.29 of lock: it turns half as hard as needed
  and accelerates, with no saturated neuron, because its two right-hand rays pull in opposite
  directions. The GA seed that never lapped never got past "progress", so its time bonus never
  switched on.
- Surprise or difficulty: checking the report against the data caught four of my own slips
  (a bend located twice over, a median shift overstated, a Monza claim true only at the rule's
  checkpoints, a rounded rho). A number is only as good as the check that ties it to its file.
- Open question: does "stop a fixed few epochs after the first lap" (or a rule reading unscored
  drives, such as shifted starts) hold up when pre-registered on fresh seeds, and would a teacher
  that shows hard steering and braking (demonstrations on monza_cw) open the hairpins?

### 2026-12-08 — Phase 8 complete (tag `phase-8`)
- What was built: a Compare methods page that puts every driving method on the one measure they
  all take, the Driving Exam: an exam strip and a table of the five exam numbers (median and IQR
  over seeds) at the last checkpoint or at the one chosen on the training track, step-hold curves
  against any budget currency, and each method's own loss or fitness in its own panel (8.1); a
  review of budget accounting as a ledger of four currencies (environment steps, demonstration
  frames, teacher queries, training time), an independent recount, the selection cost of choosing
  a checkpoint, and a budget table on the page (8.2); Study S7, imitation, DAgger, the GA and
  random search on fresh seeds 10-19 with hypotheses, a checkpoint rule and pass/fail rules written
  before any run (8.3); and its write-up `docs/studies/S7.md`, with a post hoc follow-up kept in its
  own file and two failures traced in the linked views (8.4). At the closing check 2,171 Python
  tests (one skipped without PyTorch), 343 web unit tests and all 101 browser tests passed, and so
  did every pre-commit hook.
- What was learned: a teacher saves 60 to 170 times the experience. Imitation and DAgger lap the
  training loop on 39,338 car-steps, the GA on 6.65 M and random search on 2.33 M, and the gap
  survives counting the exam drives needed to find the first lap (ratios 0.010 to 0.026). Whether teachers
  also generalise better was not shown: the medians favour them (0.471 and 0.305 held-out progress
  against 0.199 and 0.128), but each teacher method's seeds split into two groups and every
  interval includes 0. Stopping at the first lap beats training on, for imitation and for the GA,
  now confirmed on fresh seeds. Which checkpoint is read changes the ranking, and choosing it has
  a cost that is largest for the method that trains without driving. A training-track rule
  saturates once every checkpoint laps. Post hoc: imitation's held-out progress peaks just after
  the rule stops, DAgger's round 1 is plain cloning, and no network of any method drives the
  13 m hairpins, because neither the teacher's data nor the fitness ever asked for hard steering
  with full braking.
- Decisions: ADR-069 to ADR-072 (the comparison page and its checkpoint rule; the budget ledger
  and the selection cost; Study S7's pre-registration; the write-up with post hoc results kept
  apart from the confirmatory ones).
- Fixed along the way: a planted "choose on held-out progress" bug and a text-sorted unit list
  passed their first tests, because the data could not show them; both tests were rebuilt until
  the plant failed. Checking S7.md against its JSON caught four slips in the report before the
  commit.
- Open questions: does a rule that keeps looking after the first lap (a fixed few epochs more,
  lap time or shifted starts) hold up when pre-registered on fresh seeds? Would demonstrations
  with hard steering and braking (on `monza_cw` or a hairpin track) open the hairpins for the
  teacher methods? Does a fitness measured along the car's own path remove the GA's inside-line
  exploit and help it generalise? `save_dagger_dataset` still leaves the database row stale until
  `nd db rebuild`.

### 2026-12-08 — Task 9A.1 ES learner
- Concept: Evolution Strategies estimate a gradient from fitness alone. One network, the centre
  θ, is nudged in N random directions; each nudged network drives and is scored; the directions,
  weighted by how well each did, are averaged into an estimate of which way fitness rises, and
  Adam steps θ that way. Antithetic sampling tries every nudge in both directions; fitness
  shaping (centered ranks) keeps only the order of the scores.
- Key equation(s) in words: the estimated gradient is the sum of every nudge direction times its
  weight, divided by N times the nudge size σ; the weight is the network's raw fitness, or its
  place from the worst divided by N − 1, minus one half. On a quadratic F = −|x|² the smoothed
  fitness has exactly the true gradient −2θ, which is what makes a quadratic a fair test.
- What we observed: the worked example (θ = (1, 2), σ = 0.5, two mirrored pairs) gives the true
  gradient (−2, −4) exactly with raw fitness and (−1/3, −2/3) with centered ranks, the same
  direction at a sixth of the length; Adam's first step then moves each weight by η = 0.1. In
  200 seeds of a 20-weight quadratic the estimate never pointed the wrong way (smallest cosine
  0.52, median 0.75), and 2,000 raw estimates averaged to within 1.4 % of the true gradient.
  Adding 1,000 to every score changed nothing with mirrored pairs and wrecked independent nudges.
  On the training loop a 10-generation smoke run raised the centre's fitness from 0.007 to 0.231
  while one nudged network already finished a start.
- Surprise or difficulty: the first learner test recomputed the update with the same helper it
  was checking, so a planted "descent instead of ascent" bug slipped past it (only the pure-maths
  tests caught it); calling Adam directly with −ĝ made it independent. Adam's first step had
  length exactly η·√P = 0.02·√434 = 0.417, whatever the estimate's size: the optimizer, not the
  estimate, sets the early step length.
- Open question: is σ = 0.05 the right nudge size for these networks, and does ES at an equal
  budget of environment steps learn faster than the GA (9A.2, 9A.3)?

### 2026-12-08 — Task 9A.2 ES configs and runs
- Concept: hyperparameters (σ, the nudge size; η, the step size) and tuning them with a small pilot,
  one factor at a time, judged on training-track fitness only and on seeds of its own, so the
  study can test the choice on seeds that played no part in it.
- Key equation(s) in words: a generation costs (N + 1) × S × k̄ environment steps (the centre
  drives too); a nudge has length about σ√P (0.05 × √434 ≈ 1.04, about a fifth of |θ₀| ≈ 5.4) and
  Adam's early steps move θ by about η√P (0.02 → 0.42, 0.05 → 1.04).
- What we observed: ES now trains, sweeps and resumes like the GA (a real run killed after 4
  generations and resumed equals an uninterrupted one). In the pilot, seed 91 found a centre that
  finishes all 10 starts within 10 M steps in four of five arms (generation 11 at η 0.05, 18 at the
  base point, 25–26 at η 0.01 or σ 0.1), but seed 90 stalled near fitness 0.3 in every arm. The
  rule chose η 0.05; σ 0.02 was clearly the worst, its nudged networks too alike to rank.
- Surprise or difficulty: the seed mattered more than any setting: the two seeds differed by
  0.65–0.96 in every arm, the arms by about 0.16 at most. And the fastest arm was also the least steady:
  its θ kept growing (5.4 → 9.8) and one centre fell from 1.24 to 0.33 three generations after its
  best. A pilot of two seeds can only rule out bad settings, not rank good ones.
- Open question: why does seed 90 stall in every arm (a crash spot every nudge shares?), and over
  S8a's longer budget, does η 0.05 keep its lead or does its growing θ need weight decay?

### 2026-12-08 — Task 9A.3 Study S8a: ES vs GA
- Concept: two ways of using the same score at an equal budget of environment steps: selection
  (the GA keeps its best networks and breeds from the winners) against an estimated direction
  (ES weights 50 nudges of one centre by their ranks and steps uphill with Adam); common random
  numbers (two ES arms with the same seed share θ₀ and every nudge, so they compare paired);
  comparing steps-to-lap on a log scale.
- Key equation(s) in words: the difference of median log10 E_lap is log10 of a ratio of steps
  (+0.245 → 10^0.245 = 1.76 times as many); the drop is the best centre's fitness minus the median
  of the last 10 centres'; the grip-limited speed in a bend is √(a_lat · R) (9 m/s², 27.4 m →
  15.7 m/s).
- What we observed: every one of 30 runs lapped the training loop, but the GA first (median
  4.26 M steps against ES's 7.49 M; L1 reversed). At the first lap ES's networks were more general
  (held-out P 0.254 against 0.147, G1 supported; ES finished the sweeper in 5 seeds, the GA in 1),
  and its last centres drove the loop fastest (28.5 s against 31.6 s). Stopping at the first lap
  helped the GA again (R2) but not clearly ES (R1). The pilot's late collapse did not recur: the
  drops were 0.01–0.05 at both step sizes, and the small step lost slightly more (E1 reversed);
  the centre's swings happen mid-run instead (post hoc).
- Surprise or difficulty: the failure rule written before the runs picked a run whose "failure"
  finished every training drive, so the real failure (the same run crashing on the sweeper at
  21 m/s, where its earlier checkpoint finished) had to be added post hoc and labelled as such.
  A rule for picking failures should say which track it looks on, not only which run.
- Open question: is ES's generality the "flat region" effect (a centre whose nudges still drive
  well), and would measuring fitness under small weight noise predict held-out progress? Would a
  GA → ES hybrid get the GA's fast first lap and ES's generality (Phase 11)?

### 2026-12-08 — Task 9B.1 NEAT genome + innovation tracking
- Concept: a genome that describes structure as well as weights: node genes (a bias and an
  activation per computing neuron) and connection genes (source, target, weight, on/off and an
  innovation number); the innovation number as a historical marker that lets two genomes be lined
  up by history instead of by position, which side-steps the permutation symmetry of task 7.1;
  matching, disjoint and excess genes; feed-forward networks as DAGs and Kahn's topological order.
- Key equation(s) in words: innovation(s, t) is the number already stored for the pair (s, t),
  otherwise the next free number; the 7 × 2 start's wire from input i to output j gets
  i · n_out + j; parameters P = enabled wires + hidden nodes + outputs (16 for the start, against
  434 for the fixed network); a gene only one genome has is excess when its number is larger than
  every number of the other genome, otherwise disjoint.
- What we observed: two genomes that split the same wire independently got the same hidden node
  (3) and the same two innovation numbers (2 and 3), and a wire 1 → 3 added in either order got 4
  both times; the NEAT paper's two example genomes line up as 5 matching, 3 disjoint (8 | 6, 7) and
  2 excess (9, 10). For every wire a hand-built genome could get, "would it close a cycle" agreed
  with the genome's own validity check, also when the path ran through a switched-off wire.
- Surprise or difficulty: the planted bug "excess with ≥ instead of >" cannot be observed: a
  number equal to the other genome's largest is in both genomes, so it is matching anyway. The
  real trap is comparing with the genome's *own* largest number, which made every excess gene
  disjoint. Also, a split must not hand a genome a node it already has (after a switched-off wire
  is switched back on and split again), so the tracker keeps a list of nodes per split wire.
- Open question: none of the NEAT tasks names a learner, config or checkpoint file, yet the
  Network view (9B.5) and Study S8b (9B.6) need saved NEAT networks; where should that task go, and
  should a NEAT network file be a network v2 or a genome file beside the exam?

### 2026-12-08 — Task 9B.2 DAG forward pass
- Concept: a forward pass for a feed-forward network of any shape (a DAG), where a node may read
  inputs and hidden nodes at once (skip connections); the depth of a node as "which round it can
  be computed in", which turns a shapeless graph back into layer-like batches; the genome →
  phenotype step as a real translation (disabled wires and innovation numbers stay behind);
  gather and scatter-add to compute many different networks in one pass.
- Key equation(s) in words: z_j = the sum over the enabled wires into j of weight × the source's
  value, plus b_j; a_j = f_j(z_j); depth 0 for inputs and 1 + the largest depth of a node's
  sources otherwise, so every wire goes from a shallower node to a deeper one.
- What we observed: in the worked example node 2, fed by input 0 and hidden node 3, has depth 2
  and output 0.91794 (z_2 = 1.57577); switching the disabled wire back on would add 4 to z_2. The
  7 × 2 starting genome and a 434-weight [7, 16, 16, 2] network rewritten as a DAG agree with the
  layered `forward` to within 1e-12, and any network gives bit-for-bit the same numbers alone, in a
  batch or among 11 other networks of different shapes. 150 minimal networks take about 12 µs per
  pass.
- Surprise or difficulty: "same numbers" has two strengths. Alone and in a population the same
  code adds each node's products in the same order, so the results are identical; against the
  layered pass, a matrix product may add in another order, and floating-point addition is not
  associative, so only "within 1e-12" holds. Also, depth must use the *largest* source depth: with
  the smallest, a node is computed beside the node feeding it and reads a value that does not
  exist yet (planted bug 2).
- Open question: NEAT networks will often be deeper but much smaller than the fixed one; will the
  number of depths (the number of rounds per pass) or the number of wires dominate the cost once
  networks grow in 9B.6?

### 2026-12-08 — Task 9B.3 NEAT mutation + crossover
- Concept: two kinds of mutation, weight mutation (perturb most weights and biases a little,
  replace a few with fresh values) and structural mutation (add node: split a wire; add
  connection: a new wire that closes no cycle), so networks grow only when evolution keeps the
  growth (complexification); crossover by innovation number, where the child takes the fitter
  parent's shape and mixes only genes that describe the same structure.
- Key equation(s) in words: perturbed w' = w + σ z if u < p_perturb, replaced w' = a (2 r − 1) if
  u ≥ 1 − p_replace; a split of s → t (weight w) changes the target's weighted sum by
  w (tanh(a_s) − a_s), at most |w| |a_s|³ / 3; a crossed matching gene takes A's weight if its coin
  u < 0.5; a gene off in either parent stays off with probability 0.75.
- What we observed: splitting wire 0 of the 2 × 1 example moves z_2 from 0.2 to 0.16969 (output
  0.19738 → 0.16808) and P from 3 to 5; every split of the 7 × 2 start moves z by exactly
  w (tanh(a_s) − a_s) on 200 observations. The paper's crossover figure gives the child genes
  1–5 and 8 (the fitter A's), gene 5 switched back on in the 25 % case. 150 generations of random
  crossover and mutation in a population of 20 never made an invalid genome.
- Surprise or difficulty: putting perturbation at the bottom of u and replacement at the top lets
  both masks nest across rates with one random number per gene. Crossover can never make a cycle
  only because the child copies one parent's whole wiring; the paper's "union on equal fitness"
  variant would need cycle repair.
- Open question: with p_node 0.03 and p_conn 0.05, how many generations does it take before
  hidden nodes appear in a driving population, and does speciation (9B.4) keep them alive long
  enough to be tuned?

### 2026-12-08 — Task 9B.4 Speciation + fitness sharing
- Concept: speciation as protection for new structure: genomes are grouped by a compatibility
  distance and compete mainly inside their species; explicit fitness sharing (fitness divided by
  the species' size) makes a species' share of the next generation follow its mean, not its
  head count; stagnation ends species that stopped improving; largest-remainder rounding turns
  fractional shares into whole children that add up exactly.
- Key equation(s) in words: the distance is excess genes plus disjoint genes (each divided by the
  larger genome's gene count, or by 1 below 20 genes) plus 0.4 times the mean weight difference of
  the shared genes; a species' quota is N times its mean fitness divided by the sum of the means.
- What we observed: the NEAT paper's two genomes are 5.24 apart; three equal-quality species of
  5, 4 and 1 members with means 0.6, 0.5, 0.4 get 4, 3 and 3 children of 10 (5, 4 and 1 without
  sharing). A new neuron in one network out of 20, scoring half as well as the rest, was carried
  by 7 children with speciation and by none without. On XOR, which needs a hidden neuron, 20 of 20
  runs solved it with speciation and 10 of 20 with one species, although the runs that did solve
  without speciation were faster (median 21.5 against 32 generations): protection costs speed but
  buys reliability.
- Surprise or difficulty: the paper's "divide by 1 for small genomes" rule makes the distance jump
  at 20 genes: a test genome with three splits of the 7 × 2 start (20 genes) was suddenly only 0.3
  from the start instead of 6 and joined its species. Also, rounding alone could leave the
  champion's species without a child, so the champion's seat had to be a rule of its own.
- Open question: what target number of species suits driving, and does speciation still help
  when the fitness landscape rewards small networks as much as XOR rewards a hidden neuron?

### 2026-12-08 — Task 9B.4a NEAT learner, config and checkpoints
- Concept: a learner whose networks change shape inside a framework built for one shape. The
  checkpoint stores the phenotype (what drives: nodes, biases, activations, enabled wires) as a DAG
  network file that `core` alone can read; the genotype's history (innovation numbers, switched-off
  wires) lives in the run's `extra/` lines and the learner's state. Exact resume needs more than the
  networks: the innovation tracker, every species with its representative and stagnation clock, the
  threshold and three random generators.
- Key equation(s) in words: the GA's fitness, f = progress + finish · (1 − time / time limit),
  averaged over the exam's 10 starts; the generation's best is the checkpoint and is copied
  unchanged, so it must score the same again (elite drift 0) and the best never falls; the budget
  is every car-step of every genome, the copies included.
- What we observed: the minimal 7 × 2 network (16 numbers, no hidden neuron) already finishes all
  10 training starts at generation 2 (seed 0, 0.27 M environment steps) or 4 (seed 1, 0.79 M); the
  GA's first lap in S8a took a median 4.26 M. After 30 generations (about 4.5 min of training each)
  the champions had 1–2 hidden neurons and 16–23 parameters (the GA's network has 434), best
  fitness 1.30 and 1.28, lap times 30.5 and 31.4 s, and the same poor held-out driving as the GA
  (median progress 0.10–0.13). The threshold walked down to its floor before species formed, then
  swung between 0.3 and 3.0 as the count passed 10. N = 150 at the same 14.1 M steps fitted only
  15 generations and reached 1.28.
- Surprise or difficulty: how little the network needs. The track is learnable by a linear map
  from rays to steer and throttle; NEAT's added neurons only polish the lap time, so on this task
  complexification has little to complexify. Also: every learner so far returned layered networks,
  so a quiet assumption sat in the runner, the exam, the mirror, the replay and the Network view;
  finding each place was most of the work.
- Open question: does a network of 20 numbers generalise worse or better than the GA's 434 on the
  held-out tracks, at equal budget and over 10 seeds (Study S8b)? And does a NEAT run need a
  harder fitness (or tracks) before structure pays off?

### 2026-12-08 — Task 9B.5 Network view for arbitrary DAGs
- Concept: drawing and explaining a network that has no layers. Each node goes in the column of
  its depth (inputs left, every output in the last column), so every wire still runs left to
  right and a skip wire simply crosses a column; a hidden column is ordered by the barycentre of
  its sources so fewer wires cross. The explanations carry over from layers to wires: each wire
  carries w × a, the wires into an output plus its bias make its z, and the sensitivity is
  backprop through the DAG in reverse evaluation order, adding up every path from an input to the
  output. Two NEAT checkpoints compare gene by gene (node by id, wire by its source-target pair).
- Key equation(s) in words: c_e = w_e · a of its source; z_j = sum of c over the wires into j,
  plus b_j; going backwards, g_source += w_e · g_j · f'(z_j). In the worked example input 0 reaches
  the output straight (slope 1) and through neuron 3 (2 · 0.786 · 0.5), so its sensitivity is
  0.157 · (1 + 0.786) = 0.281, and the finite difference agrees to 1e-8.
- What we observed: on seed 1 of the first NEAT run, checkpoint 8 shows complexification as it
  happens: neuron 16 split the wire Heading error → Steer (that wire switched off, two new wires
  through 16 dashed). Checkpoint 9 is a different champion: neurons 13 and 17 are new, 16 and its
  wires are gone (6 new wires, 3 switched off). By checkpoint 30 Steer leans mostly on Ray +30°
  (sensitivity −2.9) while the single hidden neuron 12 adds only +0.13 to its sum.
- Surprise or difficulty: a "new best" is not always a new network: the runner checkpoints the
  last unit too, and checkpoint 30 is the very same champion as 28, so Change shows an empty
  picture there, correctly. Also, two hidden neurons squeezed to the inputs' 30-unit spacing
  collided with their id labels; a DAG's depth columns hold few neurons and can be spaced wider.
- Open question: what-if questions and the GA's population race, evolution charts and lineage do
  not cover NEAT yet; would a per-generation genome file (ADR-080 D2C) be worth it for S8b's
  failure analysis?

### 2026-12-08 — Task 9B.6 Study S8b: fixed vs evolving topology, including network size
- Concept: a structural control (NEAT with its add-neuron and add-wire mutations off) separates
  "the structure grows" from "the algorithm" and "the size"; a GA on the small [7, 2] network
  separates size from algorithm; network size K = weights + biases, read from each checkpoint; a
  reused arm (S8a's GA) is allowed when config, seeds, budget, tracks, fitness and exam match and
  the code still gives the same numbers (checked: 3 generations re-trained at HEAD, identical).
- Key equation(s) in words: K of a NEAT network = enabled wires + hidden neurons + outputs (a split
  adds 2: two wires and a neuron, minus the wire it switches off); the small GA's mutation rate
  keeps the moved genes per child: 0.02 × 434 / 16 = 0.5425; T1 compares the training lap paired
  by seed, a checkpoint without a finished drive counting as the 92 s time limit.
- What we observed: 40 runs at 40 M environment steps (30 new, 2 h 17 min with 11 processes).
  NEAT lapped 5.8× sooner than the GA (0.74 M against 4.26 M steps, L1), and grew from 16 to 23
  numbers (1.5 hidden neurons, C1), but the same algorithm with growth off ended with a 0.56 s
  faster training lap (T1 reversed) and the same generality (G2). The small GA lapped 3.6× sooner
  than the large one but generalised no differently (Z1). Every arm ended at held-out P ≈ 0.11,
  whatever its size. NEAT lost generality late (R3), like the GA in S7 and S8a. The most grown
  network (seed 25, three neurons) crashed on Monza after 4.5 s, accelerating to 19 m/s into a
  23.6 m bend whose grip limit is 14.6 m/s while the expert braked fully.
- Surprise or difficulty: a 16-number network is not cheaper per environment step than a
  434-number one (63-68 s per million steps for every arm): sensors and physics dominate. And
  common random numbers held long enough that in 4 of 10 seeds the two NEAT arms' first lapping
  checkpoints were the very same network.
- Open question: on a task a linear network cannot lap (several training tracks, or a fitness that
  rewards braking before bends), would NEAT's growth start to pay, and would tuned speciation
  (fewer protected newcomers) remove T1's cost?

### 2026-12-08 — Phase 9 complete (tag `phase-9`)
- What was built: Evolution Strategies, a learner that keeps one centre network, drives 50
  mirrored nudges of it, turns their centered fitness ranks into an estimated gradient and lets
  Adam step uphill (9A.1), with its config, CLI, budget audit and a pilot that chose σ 0.05 and
  η 0.05 (9A.2), and Study S8a, ES against the GA at 40 M environment steps on fresh seeds 20-29
  (9A.3). Then NEAT from first principles: a genome of node and connection genes with innovation
  numbers (9B.1), a batched forward pass for feed-forward networks of any shape, evaluated by depth
  with a per-node trace (9B.2), weight, add-node and add-connection mutation and crossover by
  innovation number (9B.3), the compatibility distance, speciation, fitness sharing and the
  generation step (9B.4), a NEAT learner with DAG network files (network file v2), DAG driving
  policies and `configs/neat.yaml` (9B.4a, a task added when 9B.1 found the roadmap had none), a
  Network view that draws an evolved network by depth with Weights, Flow, Change and an inspector
  whose sensitivity counts every path (9B.5, api v1.31), and Study S8b, fixed against evolving
  topology including network size (9B.6). At the closing check 2,475 Python tests (one skipped
  without PyTorch), 359 web unit tests and all 104 browser tests passed, and so did every
  pre-commit hook.
- What was learned: an estimated gradient is a real gradient on average (the quadratic checks), but
  on the track it starts slowly: while every nudge crashes alike, the ranks carry no direction, so
  ES needed 1.76 times the GA's steps to its first lap. In return its networks generalised better
  (+0.107 held-out progress at the checkpoint chosen on the training track), while the GA's elite
  keeps whatever happens to fit the 10 scored starts. NEAT found the first lap 5.8 times sooner
  than the GA with networks of about 23 parameters against 434, and the Network view makes what
  grew readable as a few named neurons. But growth did not pay on this loop: with structural
  mutations switched off NEAT laps 0.56 s faster, and at the end every arm, small or large, fixed
  or growing, sits at held-out progress of about 0.11, below the hand-wired neuron. Network size
  barely changes the cost of a step, which sensors and physics dominate. Pre-registered
  hypotheses came out the other way more than once (L1 and E1 in S8a, T1 in S8b), which is what
  writing them down first is for.
- Decisions: ADR-073 to ADR-082, every one the Brief's recommendation on the user's standing
  instruction (ES learner and its defaults, Study S8a, the NEAT genome, the DAG forward pass,
  NEAT variation, speciation, the NEAT learner and network file v2, the DAG Network view, Study
  S8b).
- Fixed along the way: a test that recomputed ES's step with the helper it was checking let the
  "descent instead of ascent" plant through, until it called Adam directly; at the closing check the
  new NEAT browser test raced the Timeline's automatic replay (it asked whether Replay was enabled,
  then clicked a button the replay had just disabled) and now clicks only where the slider cannot
  replay by itself.
- Open questions: on a task the 7 → 2 network cannot lap (several training tracks, or a fitness
  that rewards braking before bends), does NEAT's growth start to pay? Do tuned NEAT settings (150
  genomes, a species threshold that does not swing between its limits) change S8b? Can ES's centre
  be protected (an elite or a step-size rule) without losing its generality? What-if, the
  generation race, the evolution charts and lineage do not cover ES or NEAT yet.

### 2026-12-10 — Task 10.1 Reward review + step-reward tap
- Concept: the step reward, the third feedback tap: a small number after every step instead of a
  label (imitation) or one score per drive (evolution). And the two ways an episode can stop:
  terminated (a crash, a finish or a stall: nothing more to earn) and truncated (the time limit
  cut off a car that could have kept earning).
- Key equation(s) in words: the reward is a tenth of the metres gained in the step, minus 5 in the
  step the car crashes; over a drive the rewards add up to a tenth of the progress, minus 5 for a
  crash. A later critic's target for an episode's last step is the reward alone when terminated,
  and the reward plus γ times its estimate of the next state when truncated.
- What we observed: on `train_loop_01` the expert (66 s) and a slow expert (86.5 s) both earn
  exactly 146.18 for two laps: without a discount the reward cannot see speed. With γ = 0.99 the
  fast one earns 4.86 against 4.12. The −5 crash penalty is about the whole discounted value of
  driving on at γ = 0.99, and a finish bonus 1,980 steps away would be worth 0.99^1980 ≈ 2e-9.
- Surprise or difficulty: the reward we planned in Phase 0 hides its time pressure in the
  discount factor, which fitness v2 makes explicit with its time bonus. Choosing γ is therefore
  partly choosing how much a fast lap matters.
- Open question: will a policy trained with γ = 0.99 (a horizon of about 3 s, 60 m) learn to brake
  before a hairpin it cannot yet "see" in its return, and does a larger γ help or only add noise?

### 2026-12-10 — Task 10.2 Returns and discounting
- Concept: the return G_t is the reward still to come from step t, with a reward n steps ahead
  counted γⁿ times. Worked backwards from the end it is one pass over the episode (the
  reward-to-go). A real end (terminated) cuts the sum to the reward alone; a cut by the clock
  (truncated), or the end of a recording, continues it with a guess of what would have followed
  (bootstrapping), 0 until a critic exists.
- Key equation(s) in words: the return of a step is its reward plus γ times the return of the
  next step; after a terminated step nothing follows; after a truncated step the critic's value of
  the next state follows. The effective horizon is 1 / (1 − γ) steps, the half-life ln 0.5 / ln γ.
- What we observed: rewards 1, 1, −5 at γ = 0.9 give −2.15, −3.5, −5: a crash two steps ahead
  already makes the first step look bad. A truncated run of rewards 1 is worth 2.71 without a
  bootstrap and exactly 10 = 1 / (1 − 0.9) with the right one. The expert's ten exam drives give
  mean returns of 4.86, 12.01, 61.83 and 146.18 at γ = 0.99, 0.995, 0.999 and 1, the 10.1 review's
  numbers, now from the project's own code.
- Surprise or difficulty: of five planted bugs, the one that survived the first tests was the
  quietest: a sequence that ends exactly where a car crashed still added the critic's guess. The
  rule "a real end wins over a bootstrap" needed its own test at the last step.
- Open question: γ = 0.99 looks 2.3 s ahead at half weight; a car at 20 m/s covers 46 m in that
  time. Is that enough to see the hairpin of `train_loop_01` before braking is too late?

### 2026-12-10 — Task 10.3 Gaussian policy
- Concept: a stochastic policy gives a distribution over actions and draws from it, so the car
  explores. Ours is a bell curve per action: the network gives its centre μ, a learnable log σ its
  width, the same for every state. The log-probability of a drawn action, and its gradient (the
  score function), say how to change every parameter to make that action more likely.
- Key equation(s) in words: log π is, for each action, minus half the squared number of σ the
  action landed from the mean, minus log σ, minus half the log of 2π, added over the actions. Its
  slope towards the mean is the distance divided by σ²; its slope in log σ is the squared distance
  in σ units minus 1. Backpropagation carries the first through the network like a loss gradient.
- What we observed: an action two σ above the mean gives log π −2.23 for that action; the gradient
  says "move the mean up by 4 per unit, widen σ by 3"; an action dead on the mean says "narrow σ,
  −1". The gradient check agreed with finite differences on all 436 parameters to better than
  1e-6, and over 200,000 draws the score function averaged out to zero.
- Surprise or difficulty: that last fact is the heart of policy gradients: the score function
  alone carries no information; only weighting it by the return makes some actions win. Also,
  the worked example's sixth decimal was wrong by hand (rounding ½ ln 2π twice), and the test
  caught it before the code was blamed.
- Open question: the mean is a tanh output but the drawn action is clipped by the world; near
  full throttle about 42 % of draws (μ 0.9, σ 0.5) are clipped yet still pull μ towards values tanh
  cannot reach. Will that saturate the throttle in 10.5, and do we then need a floor on σ or a
  squashed Gaussian?

### 2026-12-10 — Task 10.4 Toy corridor environment
- Concept: a Markov decision process is states, actions, a transition and a reward per step. The
  toy corridor is one small enough to write on four lines: a car's sideways position is the whole
  state, a sideways speed is the action, and the best policy is known exactly ("full speed to the
  centre, then hold"). A learner that cannot solve it has a bug; the track is not to blame.
- Key equation(s) in words: the next position is the old one plus a tenth of a second times the
  clipped speed (plus drift and push); the reward is one minus the squared position as a share of
  the half-width, minus 5 in the step the car touches a wall; a wall ends the episode for real
  (terminated), step 100 only cuts it off (truncated).
- What we observed: the optimal driver scores 99.53 of a possible 100 on nine starts, doing
  nothing 73.33, a driver heading for a wall about 1.3. Untrained one-input networks are spread
  across that whole range: two of five already nearly centre (98.7), two steer into a wall (13
  and 10), and the policy's noise (σ 0.5) always costs a little more.
- Surprise or difficulty: the reward's form decides what is learnable. With "−x²" a car near the
  wall loses 90 by staying but 5 by crashing, so it would learn to crash; paying for every
  centred step makes survival worth something. Also: a car pushed from the centre at 0.1 m a step
  crashes in step 11, not 10, because ten additions of 0.1 are 0.9999999999999999 in floating
  point. And with a crosswind, I first expected the same optimal score as without one, but going
  against the wind is slower, so it is a little lower (99.47).
- Open question: since some random networks start near the optimum, how should 10.5 show that
  REINFORCE really learns: several seeds, wrong-way starting networks, or the drift (which makes
  "do nothing" crash and needs a learned bias)?

### 2026-12-10 — Task 10.5 REINFORCE
- Concept: the policy gradient. The world cannot be differentiated, but the policy's own
  log-probability can: the gradient of the expected return is the average of "return after the
  action times the score of the action" (the likelihood-ratio identity). REINFORCE drives a batch
  of episodes, weights every step's score by its return-to-go and steps up that estimate. It is
  on-policy: every update needs fresh driving.
- Key equation(s) in words: the estimate is one over the number of episodes, times the sum over
  every step of the return from that step on, times the gradient of the log-probability of the
  action drawn there; the optimizer descends, so it is handed minus that.
- What we observed: on the corridor 100 updates of 16 episodes bring every seed to 97-99 of the
  optimal 99.5, also the two whose random networks started by steering into the walls (9.9 and
  22). On the track, two of three seeds learned to lap `train_loop_01` from every exam start in
  55-84 updates (best laps about 30 s, faster than the expert's 33 s); the third sat for 250
  updates on a plateau of "drive 300 m fast, then crash". The laps do not transfer: every
  held-out track crashes, even the same loop driven the other way round.
- Surprise or difficulty: that vanilla REINFORCE laps at all; I expected slow progress. And how
  noisy one estimate is: on a one-step problem half of the single estimates point the wrong way,
  yet their average is the exact gradient. Keeping the clipped action instead of the drawn one
  breaks learning completely; weighting by the reward instead of the return does not, on the
  corridor, because there the greedy choice is optimal. σ hardly learned: with returns near 99,
  its signal is a large number times pure noise.
- Open question: is seed 1's plateau a variance problem a baseline (10.6) fixes, or a real local
  optimum? And how much of the lap is memorised bend order rather than driving?

### 2026-12-10 — Task 10.6 Baseline + critic
- Concept: a baseline b(s) subtracted from the return leaves the policy gradient's average
  unchanged and only changes its noise; the best practical baseline is a learned value function,
  the critic V(s), trained by regression on the returns it sees. Actor (the policy) + critic =
  actor-critic; each action is judged by its advantage A_t = G_t − V(s_t). A critic also lets an
  episode stopped by the clock be completed with its guess V(s_end) (bootstrapping, ADR-083).
- Key equation(s) in words: g_hat = (1/M) Σ (G_t − V(s_t)) ∇ log π(a_t | s_t); the critic
  minimises the mean of (V(s_t) − G_t)², the targets held fixed. Bandit example: the variance of
  one estimate is 21.75 with no baseline, 10.5 with the average reward, 191.75 with a bad guess,
  while the average stays the exact gradient 2.
- What we observed: on the corridor a good driver's gradient variance fell 50 to 10,000 times
  with any baseline, because every return is about 100 and one constant removes that; for drivers
  that steer into the walls only 30–43 % went, and the critic did no better than the batch's
  mean return. The corridor was learned as with REINFORCE (98–99 in every seed). On
  `train_loop_01` (seeds 0–2, paired with 10.5): seed 2 lapped from every exam start 5 updates
  sooner; seed 0's noisy policy learned better and more steadily (91 % of training drives
  finished against 77 %, no collapse, gradients 3–4× smaller) but its mean network lapped 6/10 at
  best where REINFORCE's lapped 10/10; seed 1 stayed on the same plateau although its critic
  explained 72 % of the returns' spread. Both hypotheses on the variance (V1) and the track (T1)
  failed as stated.
- Surprise or difficulty: that the explained variance is a poor sign of a good critic once the
  policy is good (returns that hardly differ leave nothing to explain); that removing the
  bootstrap at the time limit leaves driving intact but makes the critic's error 3,000 times
  larger, because the return then depends on the time left, which the car cannot see; and that
  a calmer gradient for the noisy policy did not give a better mean network for the exam.
- Open question: should RL checkpoints be judged on the noisy policy as well as on the mean, or
  chosen by a rule that rewards stability? Does PPO's limit on how far the policy moves (10.7)
  stop the mean network's jumping between a lap and a crash?

### 2026-12-10 — Task 10.7 GAE and PPO
- Concept: PPO keeps the actor-critic's two networks and changes two things. The advantage is
  GAE, a discounted sum of one-step TD errors whose dial λ runs from "trust the critic after one
  step" (λ = 0) to "real return minus guess" (λ = 1, task 10.6). And each rollout is reused for
  10 epochs of 32 minibatch steps, made safe by clipping the probability ratio: a row stops
  pulling once its action is 20 % more (or less) likely than when the car drove.
- Key equation(s) in words: the TD error is the reward plus the discounted guess for the next
  state minus the guess for this one; the advantage is the TD errors summed ahead with weight
  (γλ)^k; the ratio is the new policy's probability of the drawn action over the old one's; the
  objective is the mean of the smaller of (ratio × advantage) and (ratio clipped to [0.8, 1.2] ×
  advantage); its gradient is the score function weighted by advantage × ratio on the rows the
  clip leaves active, zero elsewhere.
- What we observed: the corridor reached 95 sooner than with the actor-critic (units 10/5/5/0/0
  against 40/5/25/0/0). On `train_loop_01` the mean network lapped from all 10 exam starts in
  seeds 0, 2 and 4 (the phase's "3 of 5", first seen here), seed 0 after only 0.09 M environment
  steps (REINFORCE 0.77 M), and every lapping seed was still lapping at unit 300 with laps 2-3 s
  faster than REINFORCE's. One update moved the policy little (approximate KL 0.003-0.006); with
  the clip off, the same update at a high learning rate moved it about 6,500 times further.
  Seed 1, stuck for REINFORCE and the actor-critic, left its plateau: its noisy policy finished
  every drive from about unit 75.
- Surprise or difficulty: in seeds 1 and 3 the noisy policy finished 50 of 50 drives from the
  exam's starts while its own mean network crashed on every one, running into the first bend at
  top speed without steering or braking. The network learned to drive the states its wobble
  produces; without the wobble it never reaches them. The exam, which drives the mean, missed two
  working drivers. Seed 2 lapped later than REINFORCE (T2 failed), its mean network jumping
  between 9/10 and a crash.
- Open question: how should an RL checkpoint be examined and chosen, the noisy policy, the mean,
  or both, and should σ be allowed to shrink to its floor (the steering σ hit 0.05 in four
  seeds)? 10.7b and S9 must decide; S9 also asks whether the entropy bonus (left at 0 after a
  two-seed pilot) changes this.

### 2026-12-10 — Task 10.7b RL configs and runs
- Concept: a method's native metric against the shared exam. RL optimises the return, its own
  number, which is read in its own panel; only the Driving Exam is compared across methods. The
  three RL learners became full methods (configs, `nd train` / `sweep` / `resume`, Training,
  Timeline, Compare), with no change to what they learn.
- Key equation(s) in words: one update costs the sum of the steps its cars drove before their
  episodes ended (3 cars driving 1,800, 300 and 60 steps cost 2,160). Its native number is the
  mean over the cars of the undiscounted return G = 0.1 × metres − 5 × crashed (146.2, 15 and −2
  give 53.07).
- What we observed: building the learner from the shipped config gives bit for bit the same
  updates as the check scripts' direct construction, for all three methods. A PPO run killed hard
  after update 3 and resumed was identical to an uninterrupted run in every metric, episode,
  critic file, checkpoint and exam drive. Both the budget audit's independent step count and the
  episode lengths match the ledger. The `reward` section reaches the world: doubling k doubles
  every return of the first rollout.
- Surprise or difficulty: almost nothing was new code. The decisions were the hard part: what
  Compare should draw for RL (the per-update mean, which can fall, rather than a best-so-far
  that hides collapses), and whether to examine the noisy policy (not yet: the exam stays
  deterministic as the protocol says).
- Open question: should a stochastic exam be added before Study S9, so that a policy that laps
  only with its noise is not scored as a crash?

### 2026-12-15 — Task 10.8 RL views
- Concept: reading a critic against reality. At every step the critic forecasts the reward still to
  come (V); the drive then shows what really came (G); the gap A = G − V is the advantage the
  learner trains on. All three are now on the look-back strip, with the step reward, and the
  policy's spread σ is a chart in the Timeline.
- Key equation(s) in words: the return from a step is its reward plus γ times the return from the
  next step; after a crash nothing follows, for a car still driving the critic's guess stands in.
  Rewards 0.05, 0.05, −4.96 with γ 0.9 give returns −3.9226, −4.414, −4.96.
- What we observed (PPO runs of 10.7, unit 300, the 10 exam starts on `train_loop_01`): in seeds 1
  and 3 every car crashes, and one step before the crash the critic still expects 8.4 (median).
  30 steps before it, it expects about 9 and the car gets about −0.9. In seeds 0, 2 and 4, whose cars all finish, the
  average advantage over a drive is close to 0 (median 0.06 to 0.10): there the critic is right.
- Surprise or difficulty: the Brief predicted that the value would fall before the bend where seed 1
  crashes. It does not. The critic learned from the noisy policy, which gets through that bend, so
  it has no reason to expect trouble. It is as blind to the finish: 30 steps before it, it expects
  8 to 9 where about 2.5 is left, because no input says how much of the race remains.
- Open question: would a critic trained on the mean network's own drives see the crash coming, and
  would the policy then learn to brake there without its noise?

### 2026-12-15 — Task 10.9 Study S9
- Concept: reward design. The reward is all RL is told about driving well, and it pays for what it
  says, not for what was meant. An ablation changes one setting and keeps the rest, so a change in
  behaviour has one possible cause.
- Key equation(s) in words: the step reward is 0.1 × metres forward, minus the crash penalty C in the
  step a car crashes, minus b × the distance from the centreline. Rewards of 0.5 at offsets 0, 2 and
  −1 m with b = 0.1 and γ = 0.9 give a return of 1.094 instead of 1.355.
- What we observed: a centring penalty of 0.01 moved the car 1.8 m closer to the middle, so reward
  design does change the line. No run found a racing line: 54 of 59 finishing runs hug the inside of
  the loop, the cheapest way to collect centreline progress. Imitation lapped after 0.039 M frames,
  PPO after 1.01 M steps (7 of 10 seeds), the GA after 6.65 M (7 of 10). Without a crash penalty all
  ten seeds learned to finish.
- Surprise or difficulty: the crash penalty can teach a beginner to stand still. In seed 12 the same
  first practice drives were worth −0.44 with the penalty and +0.31 without it; with it, PPO stood
  still for 8,316 of 8,330 updates. And the network the exam drives is not the one that practised:
  the default's median T is 0.00 without its noise and 0.89 with it.
- Open question: would a crash penalty that starts at 0 and grows keep the careful driving without the
  standing still? And should σ shrink to 0 by the end of training, so the mean network is also the
  one that practised?

### 2026-12-15 — Phase 10 complete (tag `phase-10`)
- What was built: the third feedback channel, a reward after every step, with separate flags for a
  drive that ended and one cut off by the clock (10.1); returns and discounting (10.2); a Gaussian
  policy whose network gives the mean action and whose spread σ is learned (10.3); a toy corridor
  with a known best answer (10.4). On these, three learners from first principles: REINFORCE (10.5),
  the actor-critic, where a second network learns what to expect (10.6), and PPO with GAE, the
  clipped objective and an entropy bonus (10.7). They became full methods with configs, sweeps,
  exact resume, budgets and exams (10.7b, a task added in 10.5); the views show the reward, the
  critic's value, the real return and the advantage along a drive, and σ over training (10.8, api
  v1.33). Study S9 ablated the reward, the discount and the entropy bonus and compared PPO with
  evolution and imitation (10.9). At the closing check 2,729 Python tests (one skipped without
  PyTorch), 366 web unit tests and all 107 browser tests passed, and so did every pre-commit hook.
- What was learned: RL is told how good each step was, never what to do, so it learns what the
  reward says and not what was meant. PPO laps the training loop in 3 of 5 seeds (10.7) and 7 of 10
  (S9), in about 28 s. No run drives a racing line: most hug the inside of the loop, where progress
  along the centreline is cheapest. A small centring penalty moves the car 1.8 m closer to the
  middle. The fine for crashing can teach a beginner to stand still (found after the runs, not yet
  tested). And the policy that practises, with noise, is a different driver from its mean network,
  which the exam tests: either can finish where the other crashes.
- Decisions: ADR-083 to ADR-087, all chosen by the user (reward v1 confirmed and the step-reward
  tap, REINFORCE in Python first, the RL configs and the deterministic exam, the RL views, Study
  S9 and the centring penalty).
- Fixed along the way: ten S9 runs stopped when Windows refused to rename a saved state that
  another program had open; every atomic write of a run folder now retries, and the runs continued
  from their last saved update.
- Open questions: would a crash penalty that grows from 0 avoid the standing still? Should σ shrink
  to 0 by the end of training, so that the exam drives the policy that practised? What reward would
  make a racing line pay? Does PPO, given more than 10 M steps, lose generality late as the GA does?

### 2026-12-15 — Task 11.1 Distillation
- Concept: distillation. A network that one method trained becomes the teacher of a fresh one. The
  GA only ever heard one score per drive, but its champion can say what to do in every moment, so
  evolution's feedback becomes labels.
- Key equation(s) in words: the loss is still the average squared difference between the student's
  and the teacher's actions. If the same input carries throttle labels 1.0 and 0.6, the best answer
  is 0.8 and the throttle loss cannot go below 0.04. A network teacher never gives two labels for
  one input, so nothing but the student's shape and training stands in the way of 0. Total
  experience = the teacher's training + the frames recorded.
- What we observed: three GA champions each taught a student. After one or two passes over about
  50,000 frames every student lapped the training loop from all 10 starts. At epoch 100 less than
  0.3 % of the variation in the teacher's actions was left unexplained, against 7.4 % for
  expert-taught networks. The students copied the weaknesses as well: in all 120 held-out drives the
  student ended the same way as its teacher, in 113 of them within 5 m of the same spot.
- Surprise or difficulty: two mistakes in our own check. The first students shared the GA's seed and
  so began as genome 0 of their teacher's first generation (harmless here, but it could have been
  the winner). And the bar for the loss was so loose that always answering the average would have
  passed, because a GA champion's actions vary so little.
- Open question: distillation moved the skill without improving it. Can the student go past its
  teacher if it continues with another kind of feedback (11.2, 11.3)?

### 2026-12-15 — Task 11.2 Pretrain then fine-tune
- Concept: fine-tuning. A network that learned by copying the expert goes on learning from another
  kind of feedback: the GA's score per drive, or PPO's reward per step.
- Key equation(s) in words: the GA's first generation is the pretrained network itself plus 49
  copies with about 2 % of their numbers nudged. The network itself competes like any other and the
  best are always kept, so the best training fitness cannot fall. PPO acts with the network's answer
  plus noise (0.2 + 0.5 × 1.5 = 0.95), and nothing keeps the old network. Experience of a hybrid =
  the frames or steps of the first stage + those of the second.
- What we observed: from three imitated networks (fitness 1.22 to 1.25) the GA reached 1.32 to 1.33
  in 10 million steps, above what S7's GA runs of the same seed numbers reached from random weights
  in 40 million (1.19, 1.25, 1.27). PPO climbed higher and with less driving, to 1.36 to 1.37 within
  3.5 million steps, but at update 100 two of its three networks finished none of the 10 training
  starts. On the held-out tracks there was no common direction: one network fell from 0.70 to 0.18
  (GA) and 0.14 (PPO), one fell slightly, one rose from 0.11 to 0.23 and 0.24.
- Surprise or difficulty: PPO had not forgotten how to drive. Its practice cars, which drive with
  noise, all finished at update 100; only the network without its noise clipped the same bend 481 m
  round from every start, the gap Study S9 found. And our own rule for choosing a checkpoint turned
  out to be blind here: the imitated network already finishes every training start, so the rule
  always picks the untouched starting point.
- Open questions: how should Study S10 choose a fine-tuned checkpoint without looking at the
  held-out tracks? Does fine-tuning on one track cost generality, as the first network suggests?

### 2026-12-16 — Task 11.3 Evolved initialisation → gradient refinement
- Concept: global search, then local refinement. The GA looks for a network that can finish the
  track; PPO then follows the reward's gradient from there.
- Key equation(s) in words: an action that went better than expected pulls the network's answer
  towards it: advantage × (action − answer) / noise². With 2 × (0.45 − 0.2) / 0.25 = 2 and a step of
  0.01 the answer moves from 0.20 to 0.22. Cost = evolution's car-steps + PPO's: 4,254,394 +
  4,000,000 = 8,254,394.
- What we observed: from the first evolved network that finished all 10 starts, PPO reached a best
  training fitness of 1.36 to 1.38 in all seven runs, above what the GA had after 40 million car-steps
  (0.28 to 1.27). But PPO from random weights, with the same seeds and budget, did the same (1.36 to
  1.38) and its practice cars finished after 0.3 to 1.1 million car-steps, against 4.9 to 14.3 million
  counting evolution. The evolved start bought nothing we could measure.
- Surprise or difficulty: the evolved skill did not survive the hand-over. Practising with noise, all
  six networks that could finish every start could finish none at some checkpoint within 10 updates,
  and then learned to drive again. The comparison that showed this was the control arm: both
  predictions held, and without PPO from scratch beside it the hybrid would have looked like a
  success.
- Open questions: would an evolved start pay off where PPO from scratch often fails, for example on a
  harder track? Could the noise start small and grow, so that the skill survives?

### 2026-12-16 — Task 11.4 Study S10: do hybrids beat their parts?
- Concept: a fair test of a combination. A hybrid has to beat each of its parts, not just the weaker
  one, and the first stage's driving counts towards its total.
- Key equation(s) in words: total experience = car-steps + demonstration frames of both stages. With
  39,338 frames and 100,000 steps that is 139,338; against 1,310,000 it is a ratio of 0.106, or −0.973
  as a difference of log10.
- What we observed: imitation then PPO reached a 30 s lap after a median of 0.19 million, PPO alone
  after 0.80 million. Imitation then GA lapped in 29.6 s, faster than both its parts (30.9 and 34.3).
  Evolving first did not help PPO, and a copy of a GA network was as good as the GA network. No hybrid
  beat both its parts on unseen tracks: continuing the imitation network on one track made it worse
  there in 20 of 20 runs (median 0.72 before, about 0.14 after).
- Surprise or difficulty: the usual rule for choosing a checkpoint would have hidden all of this, as it
  always picks the untouched starting network. Breaking ties by lap time shows what the second stage
  did, but it also picks the fast networks that generalise worse.
- Open questions: why does PPO keep the skill of an imitation network (9 of 10 seeds) and lose that of
  an evolved one (10 of 10)? Would training the second stage on several tracks keep the generality?

### 2026-12-16 — Phase 11 complete (tag `phase-11`)
- What was built: four ways to train one network with two kinds of feedback. Distillation, where a
  trained network records the demonstrations a fresh one copies (11.1); pretraining by imitation,
  then fine-tuning by the GA or PPO (11.2); evolution first, then PPO (11.3). Each second stage is an
  ordinary run of its method that starts from a named network of another run, with the first stage's
  cost recorded beside it. Study S10 compared all four with their parts at the same total
  experience (11.4). At the closing check 2,783 Python tests (one skipped without PyTorch), 368 web
  unit tests and all 107 browser tests passed, and so did every pre-commit hook.
- What was learned: a hybrid inherits a starting point, not a guarantee. Imitation then PPO reaches a
  30 s lap with about a quarter of the experience PPO needs alone. Imitation then the GA laps faster
  than either part. Evolving first does not help PPO, whose noisy practice lost the evolved skill in
  all ten seeds before it got fast, and a copy of a GA network is only as good as the GA network. No
  hybrid beat both its parts on unseen tracks: continuing an imitation network on one track made it
  worse there in 20 of 20 runs.
- Decisions: ADR-088 to ADR-091, all chosen by the user (a network as the teacher, how a second stage
  starts and what it costs, which evolved network PPO gets, and S10's budget, seeds and rule for
  choosing a checkpoint).
- Fixed along the way: our usual checkpoint rule cannot see fine-tuning, because it always picks the
  untouched start; S10 breaks ties by the fastest training lap. One browser test sometimes clicked
  where a car had been before the camera moved; it now waits for the camera.
- Open questions: would fine-tuning on several tracks, or keeping the expert's frames in the second
  stage, save the generality? Why does PPO keep the skill of an imitated network and lose that of an
  evolved one? Would a good start matter more on a track where PPO alone often fails?

### 2026-12-16 — Task 12.1 Study S11: which methods drive roads they have never seen?
- Concept: generalisation, and how far from home it is tested. New roads with familiar bends and new
  roads with sharper bends ask different questions, so they are scored apart.
- Key equation(s) in words: the radius of a bend is 1 divided by how fast the road turns: 1 / 0.0444 =
  22.5 m, the sharpest metre of the training loop. Q is the average progress over all drives (1.0 and
  0.4 give 0.70); the mirror gap M is the difference between a road and its mirror image (0.60).
- What we observed: 79 of 90 networks finish every start on the training loop. On new roads with
  familiar bends, imitation's median is 1.00, DAgger's 0.94, the others' 0.33 to 0.74, and one
  hand-wired neuron gets 0.94. On roads with sharper bends imitation falls to 0.46: it finishes more than
  half its drives down to bends of about 15 m and almost none at 12 m.
- Surprise or difficulty: two of five predictions failed. The fastest imitation network was not less
  general than the first one that laps, although four exam tracks had suggested so in S10. And most networks
  do prefer one direction, but which one is luck of the seed, not the direction of the training loop.
- Open questions: would training on several roads, some sharp, give the GA and PPO the general rule too?
  Why are imitation's fastest network and imitation then GA better on right-turning roads, after a
  loop that turns left?

### 2026-12-16 — Task 12.2 Study S12: which methods still drive when the world changes?
- Concept: robustness. The road stays the same and one other thing changes: the sensors, the car or the
  start. Generalisation (S11) was the opposite: the same car on a new road.
- Key equation(s) in words: the top speed in a bend is the square root of grip times radius: √(9 · 22.5) =
  14.2 m/s, with half the grip 10.1 m/s. A constant throttle settles at throttle · 8 / drag: 0.24 · 8 /
  0.1 = 19.2 m/s, at three quarters of the drag 25.6 m/s. R is the average progress over all sizes of a
  change (1, 1, 0.5, 0.25, 0.25 give 0.60).
- What we observed: imitation keeps 0.96 of its driving with noisy sensors, 0.86 with less grip and all of
  it with other drag. It takes 0.20 off the throttle when told it is 3 m/s too fast; the GA 0.02. The
  hand-wired neuron falls to 0.31 with noise but finishes from all 155 odd starts. Within a method, sturdier
  networks also did better on S11's new roads (+0.48, still +0.39 at equal lap times).
- Surprise or difficulty: weak brakes looked harmless in the pilot and ruin half of the PPO networks, the
  fast ones that have learned to brake. And H4 held for the wrong reason: PPO copes with odd starts, but so
  does ES, which never practised with noise, and the actor-critic practised and does not.
- Open questions: would training with a little noise and a slightly different car every time teach the GA
  and PPO to watch their speed, and would that help on new roads too? What do PPO, ES and REINFORCE share
  that makes them good from odd starts?

### 2026-12-17 — Task 12.3 Performance pass
- Concept: profile first, then fix the largest share. Amdahl's law says how much a local speed-up is
  worth for the whole.
- Key equation(s) in words: speed-up = 1 / (the share left alone + the improved share / how many times
  faster it got). The sensors were 69 % of a generation and got 1.8 times faster: 1 / (0.31 + 0.38) =
  1.44 times for the whole. With the world step (25 %, 1.7 times) it is 1.69; measured 1.73.
- What we observed: the generation target had long been met, the live one had never been measured where
  it counts. 30 frames a second reached the browser, but in the All layout it mostly drew under 30. Now it
  never falls below 75. Real generations take less than half the time, with every number unchanged: 53
  saved exam cards of all nine methods came out the same.
- Surprise or difficulty: in the All layout the thinking was not the problem but the painting. The 434
  lines of the network never change while driving, and the browser painted them again with every frame
  because they shared a drawing with the neurons. Hiding one part at a time found it in a minute.
- Open question: is a race smoother to the eye if the server sends its frames evenly (31 ms apart, not
  31 and now and then 62)?

### 2026-12-17 — Task 12.4 Guided tour mode
- Concept: a guided tour, a fixed path through a tool. It sets each scene up, says where to look and
  suggests one thing to try, like an audio guide that walks you to the paintings without moving them.
  Twelve stops follow the learning stages: one neuron, random networks, the inspector, backprop on XOR,
  the expert, imitation, DAgger, a GA generation, NEAT, PPO, and the comparison.
- Key equation(s) in words: none new. The tour repeats the project's ideas in words: weighted sum and
  activation, the loss and its gradient, fitness for a whole drive, the return as the discounted sum of
  rewards, the advantage as return minus value. The one rule it adds is the run picker: the study's own
  run by tag, else the newest finished run of the method not made by a browser test, else any run,
  else the command that trains one.
- What we observed: every stop found its study run on this machine (`s7-imitation-s11`, `s7-dagger-s17`,
  `s7-ga-s10`, `s8b-neat-s28`, `s9-default-s16`, an XOR run), with no console errors in light or dark.
  Four planted bugs were all caught. Writing the stops meant re-reading every study's conclusion, and the
  twelve paragraphs put side by side tell one story: a teacher makes learning cheap and general, and a
  score finds whatever the score rewards on the track it is given.
- Surprise or difficulty: selecting the steer output for the inspector stop had to wait for the
  server's answer, because the shared selection forgets the output whenever a new scenario arrives. On a
  phone, three controls the tour points at do not exist (the narrow views show smaller versions), and the
  docked card hid the control it pointed at. Both were found only by walking the tour at 390 px.
- Open question: does someone new to the project understand the stops in this order, or should the
  expert come before backprop, so that the teacher appears before the first thing it teaches?

### 2026-12-17 — Task 12.5 Final report
- Concept: synthesis under the rule of comparable evidence. Seventeen studies each answered a narrow
  question under their own seeds and budgets. A final answer may compare only numbers measured under the
  same conditions, like times from one race. So one scorecard (S11's and S12's same 90 networks) puts
  all nine methods side by side; every other number keeps its study's label.
- Key equation(s) in words: none new. The cost of a teacher in S7: 39,338 frames divided by the GA's
  median 6,646,283 car-steps is 0.0059, about 1/170. "Clear" stays a study's own verdict: its bootstrap
  interval for a difference excludes 0.
- What we observed: read side by side, the rows sort by feedback, not by method. Labels give the most
  general drivers and the ones that watch their speed; scores and rewards find what they pay for on the
  one loop (the inside line, a throttle for one car). The training score never told a good driver from a
  lucky one, and when to stop mattered as much as which method.
- Surprise or difficulty: writing the one-page answer pulled every sentence towards a stronger claim than
  its study made. Checking each against its conclusion corrected about 20 of them. For example, PPO's
  robustness from odd starts is not explained by practising with noise, and one inspected failure did
  have a saturated neuron. And a planted wrong-case link passed the first link check, because Windows
  finds `S8B.md` for `S8b.md` and GitHub does not.
- Open question: would everything here survive training on several roads? Most of the lessons come down
  to "one loop never asked for more", and no study tested what a wider question teaches.

### 2026-12-17 — Task 12.6 Final validation
- Concept: reproduction versus replication. Reproduction asks whether the same code, data, configs and
  seeds give the same numbers; replication asks whether new seeds or a new setup give the same
  conclusion. The studies replicate within themselves (5 or 10 seeds per arm); this task checked the
  bookkeeping underneath them. The **prefix property** made it affordable: no learner looks at its total
  budget, so the first quarter of a run, made again, must equal the stored run's first quarter.
- Key equation(s) in words: none new. "The same" was bit-identical: two JSON numbers must read back to
  the identical 64-bit float, two checkpoints must have the same SHA-256 fingerprint. Floating-point
  addition is not associative: (0.1 + 0.2) + 0.3 is 0.6000000000000001 but 0.1 + (0.2 + 0.3) is 0.6.
- What we observed: everything came back. All 20 analyses wrote the same numbers (S11 and S12 drove all
  their test drives again), and all 79 retrained arms matched in 1,876,017 numbers and 5,388 files.
- Surprise or difficulty: six imitation arms first came back different in the last digit of their
  gradient norms and loss parts, never in a weight. The early studies had let OpenBLAS choose its thread
  count, the later ones pinned one thread, and a long sum split over threads is added in another order.
  Retrained with the thread setting they were made with, they matched exactly. The checker also raised
  two false alarms of its own (Windows line endings seen by `git status`, and S5b's record of how long
  its drives took), which showed that "same" needs an explicit list of what may differ.
- Open question: how far would the numbers move on another machine? Last bits differ there the way they
  differ between thread counts, and a GA amplifies a bit over hundreds of generations. The conclusions
  should replicate; the numbers would not reproduce, and the run folder does not yet record the thread
  setting that would say why.

### 2026-12-17 — Phase 12 complete (tag `phase-12`)
- What was built: the closing studies and the finish. Study S11 tested every method on 40 generated
  roads (12.1), and Study S12 under noisy sensors, another car and odd starts (12.2). A performance
  pass made real generations two to three times faster with every number unchanged, and let the live view
  keep up with 50 cars (12.3). A guided tour walks from one neuron to PPO in 12 stops that set the app
  up themselves (12.4). The final report `docs/studies/FINAL.md` answers the central question from all
  seventeen studies (12.5). The final validation made every study's analysis and a sample run of every
  arm again from their configs and seeds (12.6). At the closing check 2,888 Python tests (one skipped
  without PyTorch), 394 web unit tests and all 111 browser tests passed, and so did every pre-commit
  hook.
- What was learned: the kind of feedback, not the network, decided what each car learned. A teacher's
  labels gave the cheapest and most general drivers, within what the teacher showed; scores and
  rewards found what they paid for on the one training loop. Imitation drove new roads best, sharper
  bends than in training stopped every method, and drivers that watch their speed survived a changed
  car. Underneath it all, the results are computations anyone can redo: 1,876,017 numbers came back
  bit for bit, once each run used the thread count it was made with.
- Decisions: ADR-092 to ADR-097, all chosen by the user (S11's roads and methods, S12's changes, the
  performance targets and what may change, the tour's stops, the final report's form, and the final
  validation's sample and meaning of "the same").
- Fixed along the way: a wrong-case link that Windows found and GitHub would not (the link check now
  compares names exactly), and two false alarms of the reproduction checker (Windows line endings, and
  S5b's record of how long its drives took).
- Open questions: would the lessons survive training on several roads instead of one loop? How far
  would the numbers move on another machine, where only replication, not reproduction, can be
  expected? Should the run folder record its thread setting?

### 2026-12-17 — Limitation L0.1 — Make `.env.example` honest
- Concept: an environment variable is a named setting the operating system hands to every program
  it starts; a program reacts only if it reads it. `.env.example` is the list of the ones NeuroDrive
  promises to read. A guard test checks a rule about the repository rather than the maths.
- Key equation(s) in words: F is the set of names the file assigns, R the names of F that some file
  under `src/neurodrive` quotes; the guard passes when F minus R, the names listed but never read,
  is empty. Old file: F = {ND_SERVER_PORT, ND_RUNS_DIR}, R empty, 2 missing, fail. New file: F
  empty, pass. A planted ND_FAKE=1: 1 missing, fail.
- What we observed: the limitation from task 0.5 had been half fixed in commit `9817106`, which
  added a "not read yet" note, but the header still said every variable is read and should be
  copied to `.env`, which nothing loads. The guard failed on the old file and passes on the new
  one; the full suite gave 2,892 passed, 1 skipped. Decisions: ADR-098 (the limitations workflow)
  and ADR-099 (the file lists only what the code reads).
- Surprise or difficulty: the first draft of the new header claimed the prototype's scripts
  document their own variables; two of the three do not, so the sentence was reworded. A fix for
  a dishonest file can itself make a new false claim, which is why each claim was checked.
- Open question: the guard checks that a name is quoted in the source, not that it is really read;
  is that enough once a real variable exists?

### 2026-12-17 — Limitations Phase 0 complete (tag `limitations-phase-0`)
- What was cleared: ✅ 1 · ◑ 0 · ✗ 0. L0.1 made `.env.example` honest: the two variables no code
  read are gone, the header says what is true (nothing is read, no `.env` is loaded, the settings
  are `serve --port` and `--runs-dir`), and a guard test fails if the file ever lists a variable
  that no code under `src/neurodrive` reads.
- What was learned: a document that makes promises about the code drifts unless something checks
  it; the fix was half done for two months because only a person could notice. The limitations work
  now has its own recorded way of working (ADR-098): one branch per phase, a verdict per task.
- Conclusions changed: none. The limitation had low effect; no study depended on it.
- Open questions: none from Phase 0. Phase 1's Brief waits for its decisions.

### 2026-12-17 — Limitation L1.1 — Add a second neuron that controls the throttle
- Concept: a feedback controller with a set point. The throttle neuron compares the road ahead
  with the speed and acts on the difference; its aim speed is where the two balance. A fixed
  throttle has one aim speed everywhere, so it is either too fast for the chicanes or too slow for
  the straights. What a controller can express comes before how well it is tuned.
- Key equation(s) in words: throttle = tanh(w_c · c + w_v · v + b), with c the centre ray
  (distance ahead / 50 m) and v the speed (/ 30 m/s). It is zero at the aim speed
  30 · (w_c · c + b) / (−w_v) m/s. Example: 4, −4, 0 at 19 m/s gives +0.90 on a clear road and
  −0.73 with a wall 20 m ahead, a loss of 0.45 m/s in one 1/30 s step.
- What we observed: the old numbers came back exactly first. Then 47 of 180 throttle neurons
  finished both training tracks from all ten starts, where no fixed throttle finished Monza. The
  aim speed with a wall 15 m ahead sorts them: below 6 m/s the car stalls or times out, 6 to
  14 m/s it finishes, 18 m/s or more it crashes. The chosen one (16, −12, 1) laps Monza in 219 s
  (limit 363 s) and finishes every exam track: held-out completion 1.00 against 0.25.
- Surprise or difficulty: how far it generalised. The hairpins and the reversed Monza, never
  driven while choosing, finished 10 of 10. My aim-speed prediction (below 13 m/s at c = 0.3) was
  wrong (14.5); the mechanism was right. The best settings differ by seconds because the car sits
  at its 30 m/s top speed 63 % of the time.
- Open question: a throttle that sees only straight ahead is fooled in the middle of a chicane:
  the neighbour with bias 2 brakes, sees open road, goes to full throttle while still turning, and
  crashes. Would a side ray in the throttle neuron, or a larger w_c, fix that? And how do the
  learned methods compare with this 5-number baseline on S11's roads?

### 2026-12-17 — Limitation L1.2 — Stretch sigmoid's output to −1…1
- Concept: an output's range is part of what a network can express. Weights act before the
  squashing, the range is fixed after it, so no weight can make a sigmoid say "left". Two
  activations that look different can be the same function once their ranges match.
- Key equation(s) in words: the stretched sigmoid is 2σ(z) − 1 with σ(z) = 1 / (1 + e^−z), and it
  equals tanh(z / 2). Example: S1's crash sum z = −5.364 gives σ = 0.0047 ("straight on") but
  2 × 0.0047 − 1 = −0.991 = tanh(−2.682), almost full left.
- What we observed: with S1's settings the plain sigmoid finishes 0 of 10 on the loop and the
  stretched one 10 of 10 (86.43 s, like tanh ±6). In 23 weight pairs on the loop and on Monza the
  stretched sigmoid ±w and tanh ±w/2 gave the same outcomes, their steering differed by at most
  5.5 × 10⁻¹⁴, and their exam cards were identical. Monza still finishes nothing at a fixed throttle.
- Surprise or difficulty: none in the numbers, which was the point: the result was certain on paper,
  and the drives only confirm the simulator agrees. The rounding gap never changed an outcome.
- Open question: S1's "sigmoid fails" really meant "the output range was wrong". Are there other
  places in the project where a choice was blamed on the function when it was the range?

### 2026-12-17 — Limitation L1.3 — Test a bias and extra inputs, one at a time
- Concept: an input is useful only if it carries the information the decision needs. Steering is
  a decision about side; the centre ray and the speed read the same whichever side the wall is on,
  the ±30° rays and the heading error do not.
- Key equation(s) in words: steer = tanh(−12 · d1 + 12 · d5 + addition) at a fixed throttle, with
  the addition one of b, w · d3, w · v, −w · d2 + w · d4 or w · h. The fastest safe throttle is the
  largest throttle at which no start crashes or stalls. About 0.19 × 392.1 / 363 = 0.205 finishes
  Monza in time.
- What we observed: S1b's sweep came back exactly. The ±30° rays raised the fastest safe throttle
  from 0.19 to 0.235 and finished `monza_cw` from all ten starts from 0.205 up, exactly the
  estimate, fastest 318 s; the held-out `monza_ccw` too. Bias and heading error gained one step,
  speed two, and the centre ray made it worse. Above 0.235 the car slides wide in Lesmo 1.
- Surprise or difficulty: H3 failed. I expected steering alone could not finish Monza; it can. The
  first sweep's top (0.23) censored the result, so a post hoc extension, committed before it ran,
  measured the real limit.
- Open question: why does a speed term that leans the car left help in both directions? And how
  much faster is the braking driver of part 1 once its steering also reads the ±30° rays?

### 2026-12-17 — Limitation L1.4 — Drive with growing sensor noise
- Concept: robustness and gain. Large weights multiply every sensor error; a controller that can
  act on a warning (slow down when the wall comes closer) can correct the mistakes noise causes.
- Key equation(s) in words: each ray reading gets d' = clip(d + (σ / 50) · z, 0, 1), z a fresh
  bell-curve draw. The steering sum −12 · d1 + 12 · d5 is then off by about 12 · (σ / 50) · √2:
  0.17 at σ = 0.5 m. A driver survives σ when at least 90 of 100 drives finish at σ and below.
- What we observed: S12's numbers came back exactly. The old neuron survives 0.25 m on the loop
  (75 of 100 at 0.5 m, 6 at 1 m); the braking driver, with the same steering neuron, survives 4 m on
  the loop and on Monza. The old neuron's crashes all sit in the loop's two tightest bends.
- Surprise or difficulty: H2 and H5 failed. I expected the unchanged steering to make both equally
  fragile, and speed to make the new one worse. My first explanation, speed margin, was wrong too:
  the braking driver passes those bends faster. A bug in the first analysis (searching by step count
  instead of the first lap) gave a speed of 0 there before it was fixed.
- Open question: does the throttle neuron really catch the slide as it starts (brake when the wall
  enters the centre ray)? A step-by-step replay of one noisy bend would show it.

### 2026-12-17 — Limitation L1.5 — Measure how much results depend on grip, drag and braking
- Concept: sensitivity analysis. Change one constant of the simulated world at a time and see which
  conclusions flip: those are about the constants, the others about the problem.
- Key equation(s) in words: grip speed √(a_lat_max · r) scales with √(grip factor); a fixed
  throttle t cruises at t · 8 / k, so with drag × f the same speed needs f times the throttle.
  Example: radius 22.5 m allows 14.2 m/s, 12.3 m/s with grip × 0.75.
- What we observed: every known number came back first. Throttle 0.24 is an accident of the values
  (it fails with any drag change); "no fixed throttle finishes Monza" breaks only with 25 % more
  grip; the braking driver survives everything but a quarter of the brakes; the ±30° driver fails
  with 25 % less grip by a hair (0.20 safe, 0.205 needed).
- Surprise or difficulty: half the drag left no throttle window at all, and my guess (the car spins
  at low speed) was wrong: the stall rule wants 2 m by 2 s, which no throttle below 0.125 reaches
  from rest. A sweep capped at 0.40 also cut off drag × 2's windows until a post hoc extension.
- Open question: should a stall rule give cars a longer run-up? And are physics v1's 9, 0.1 and 16
  realistic at all (the physics-v2 plans in `future/`)?

### 2026-12-17 — Limitation L1.6 — Start at 0 to 30 m/s
- Concept: initial conditions. A controller is only tested where its tests put it; one that never
  leaves its operating point by itself may have no way back to it.
- Key equation(s) in words: with a fixed throttle the extra speed above the cruising speed
  u · 8 / 0.1 shrinks by e^(−0.1 · t): from 30 m/s at throttle 0.24, 28.97 m/s after 1 s and
  25.75 m/s after 5 s. Shedding 5 m/s down to 0.8 m/s takes about 20 s, about 400 m.
- What we observed: the old neuron finishes the loop from 0 to 20 m/s and crashes every drive from
  25 and 30 m/s, even from 400 m before the tightest bend, which it reaches at 20 to 21 m/s. The
  braking driver finishes all 140 drives and is at most 2 s faster from a flying start.
- Surprise or difficulty: a cliff, not a slope: I expected only the starts just before a bend to
  crash at 25 m/s. The old neuron's cruising speed sits about 1 m/s under what the tightest bend
  allows, so any extra speed it cannot shed in time is fatal.
- Open question: do learned drivers with a throttle output (S7 to S10) recover from a flying start
  as the braking driver does, or did they also only ever see starts from rest?

### 2026-12-17 — Limitation L1.7 — Measure the radius the car really drove
- Concept: a proxy measure against the thing itself. S1b used the road's centre line as a stand-in
  for the path a car can drive; the recording holds the real path, so it can be measured.
- Key equation(s) in words: grip speed √(9 · r); a car turning as hard as physics v1 allows follows
  r = v² / 9, so at 18.8 m/s 39.3 m, against T1-T2's 17.5 m centre line (grip speed 12.5 m/s).
- What we observed: S1b's 22 crash reports came back exactly. Every crashing car was at its grip
  limit for its whole last second, on an arc of v² / 9, 1.3 to 2.3 times the road's radius. The
  braking driver takes Monza's tight chicanes on a line tighter than the centre line, at almost
  exactly S1b's grip speed, and the open bends on a wider line, 2 to 4 m/s faster.
- Surprise or difficulty: H3 failed. I expected a real line to be wider everywhere; in a chicane two
  quick changes of direction leave no room to cut across, and the 10 m measure of the car's own path
  can be sharper than the smoothed centre line.
- Open question: what is the fastest line through T1-T2 at all? An optimal racing line (the expert's
  speed plan) would bound every driver's speed there.

### 2026-12-17 — Limitations Phase 1 complete (tag `limitations-phase-1`)
- What was cleared: ✅ 6 · ◑ 1 · ✗ 0 · ⏸ 1. One study, S1c, in seven parts: a second, hand-wired
  neuron for the throttle (the braking driver, baseline `two_neurons`), a stretched sigmoid, one
  more steering input at a time, sensor noise, changed grip, drag and brakes, flying starts, and
  the radius each crashing car really drove. L1.5 is partly cleared: the physics values were
  varied, but whether they are realistic is left to the car-model project. L1.8 (optional) was
  deferred by the user's decision, to be done with L5.6.
- What was learned: most of what S1 and S1b said about "one neuron" was really about one neuron
  that cannot brake. Once a second neuron chooses the throttle, the narrow throttle window, the
  failure on Monza, the fragility to noise and to a flying start all go away. A limit that looks
  like a property of the learner or the weights can be a missing output. Checking a conclusion
  against one changed condition at a time showed which of its parts were general and which held
  only in physics v1, without noise, from a standing start.
- Conclusions changed: S1's "narrow throttle window" and S1b's "no fixed throttle finishes Monza"
  are refined (a dated note in `FINAL.md`; the old text stays). The ±30° rays let even a fixed
  throttle finish Monza; "a sigmoid cannot steer left" holds only for its plain 0…1 range;
  S1b's crash explanations stand, measured on the car's own path.
- Open questions: how realistic physics v1's values are; the engine's acceleration was never
  varied; the braking driver was chosen with one steering setting and never driven on S11's
  generated roads.

### 2026-12-17 — Limitation L2.2 — Add He initialisation
- Concept: a starting-weight rule is a promise that a layer's output is about as big as its input.
  The promise depends on the activation: tanh passes both signs, ReLU only the positive half, so
  ReLU needs twice the weight variance to keep the signal's size.
- Key equation(s) in words: He draws every weight evenly from [−a, a] with a = √(6 / n_in), so its
  variance is a² / 3 = 2 / n_in; Xavier's is 2 / (n_in + n_out). For the app's first layer
  (7 inputs, 16 neurons): He a = 0.926 and variance 0.286, Xavier 0.511 and 0.087.
- What we observed: through three square ReLU layers of 256, the mean square of the weighted sums
  stays at its first value under He and falls to a quarter under Xavier, as the formula says
  (16 × 2/16 × 0.5 = 1 against 16 × 1/16 × 0.5 = 0.5 per layer).
- Surprise or difficulty: none; the work is one formula. The "unknown scheme" test had used `he`
  as its made-up name and had to change.
- Open question: does He change what random ReLU brains do on the road (L2.3), and does it rescue
  ReLU's learning on the toys (L3.1)?

### 2026-12-17 — Limitation L2.3 — Repeat the random-brain study with other activations and starting weights
- Concept: a random network is a sample from an initial distribution we choose. The activation
  and the weight scale decide how big its random decisions are and, separately, how much they
  depend on what it sees.
- Key equation(s) in words: the first layer's sum has variance n_in × Var(w) × (mean square of the
  inputs): with 7 inputs of mean square 0.25, Xavier's 2/23 gives 0.15 and He's 2/7 gives 0.50. A
  sigmoid layer passes on a constant 0.5 plus a quarter of the wobble (slope 1/4), so two of them
  leave about 1/16 of tanh's input-sensitivity.
- What we observed: tanh/Xavier gave S2a's numbers exactly. In all nine kinds about half the brains
  never move (the first throttle's sign is a coin flip), none circles, and crashers are wired like
  coin flips. He doubled tanh's starting steer and gave 7 finishers against 1. Sigmoid brains steer
  hard (median 0.44) but react 14–19 times less to the walls; the inspected one held −0.76 for its
  whole 2.8 s drive into the left wall.
- Surprise or difficulty: a judge that read 2-decimal medians would have called a tie (ReLU with
  Xavier or uniform weights, 0.0988 and 0.0968) in the prediction's favour by list order; reading
  4 decimals turned H3 into "partly". ReLU/He's few long drivers were less well wired than tanh's.
- Open question: does the near-blindness of sigmoid brains explain S2b's slow sigmoid learning on
  the toys, and does He rescue ReLU there (L3.1)?

### 2026-12-17 — Limitation L2.4 — Measure a brain's wiring over its whole drive
- Concept: a sensitivity is a local explanation, the slope at one point of a curved function.
  Reading it at every step of a drive tests whether it describes the brain or only the moment.
- Key equation(s) in words: for one hidden layer, s_k = (1 − steer²) × Σ_j u_j (1 − h_j²) w_jk.
  The first factor is always positive, so the sign comes from a sum whose terms change size with
  the hidden outputs; it can change only when the sum is near zero. Example: with h1 = tanh(x),
  h2 = tanh(10x − 5), steer = tanh(h1 − h2), the slope is +0.998 at x = 0 and −9.2 at x = 0.5.
- What we observed: 82 % of 1,038 moving random brains keep all four signs for their whole
  drive; the 5 % of rays that change sign have a ninth of the others' slope. Crashers' wiring is
  the same coin flip over the drive (mean 1.957 rays right, as at the last decision). The worst
  case, a +60° ray with a slope never larger than 0.042, changed sign 57 times in its last 4.3 s.
- Surprise or difficulty: the last decision is the least typical moment: a crasher's last second
  is 14 % of its steps but holds 40 % of its sign changes, so H9 missed (89 % against 90 %).
- Open question: do trained networks, whose slopes are larger, keep their wiring even more
  steadily, or does learning create rays that switch on purpose (for example in bends)?

### 2026-12-17 — Limitation L2.5 — Check the straight-line breakdown on many drives
- Concept: a linear approximation and its error. A smooth network looks flat over a short
  stretch; the end-slope breakdown's error grows with the square of the input change, and averaging
  the slopes at both ends (the trapezoid rule) cancels most of it.
- Key equation(s) in words: predicted change = Σ_k s_k(b) × (o_k(b) − o_k(a)); trapezoid
  Σ_k ½ (s_k(a) + s_k(b)) × (o_k(b) − o_k(a)). For tanh from 0 to 0.5 the true change is 0.4621,
  the end slope gives 0.3932 (error 0.069), the trapezoid 0.4466 (error 0.016).
- What we observed: on S2a's 1,038 moving brains the breakdown is within S2a's 0.06 for 99.9 % of
  one-step and 97.8 % of one-second windows; a window with a ray jump is missed about 15 times as
  often as one without. The trapezoid is within 0.06 for 99.7–99.9 %. The worst miss (0.57) came
  from a ray jumping 26 m while steer left tanh's flat top for its steep middle.
- Surprise or difficulty: the plain "within 0.06" share flatters the breakdown, because most
  windows hardly change at all; the share within a quarter of a real change (86 %) is the honest
  number. 21 % of steer misses had no jump, so H14 missed narrowly.
- Open question: should the what-if panel's backward reading use the slopes at both ends? It
  needs one more table per step and would remove most of the error.

### 2026-12-17 — Limitation L3.1 — Repeat the activation study with He initialisation for ReLU
- Concept: positive homogeneity. ReLU(c·z) = c·ReLU(z) for c > 0, so a ReLU network with zero
  biases scaled by c in every layer computes the same function times the product of the c's. He
  and Xavier (same draws) start as the same network at a different volume.
- Key equation(s) in words: per layer c = √((n_in + n_out) / n_in); sine depth 3 gives
  K = 4.12 × 1.41 × 1.41 × 1.03 = 8.50, so the He network's first output is 8.5 times the Xavier
  one; ρ changes by about c_out / c₁ = 1.03 / 4.12 = 0.25.
- What we observed: all 240 S2b ReLU runs reproduced; all 300 He starts had Xavier's dead neurons
  and K times its output (error 9 × 10⁻¹⁵). ρ fell by 3.9–6.4 (sine) and 2.2–2.9 (XOR). On XOR He
  was as good or better; on sine 6.5–29 times worse, diverging at rate 0.1 where Xavier learns.
- Surprise or difficulty: the "right" initialisation for ReLU lost. With one input, He's
  first-layer weights are 4.1 times Xavier's; a kink moves by −Δb / w, so large weights move the
  kinks slowly (spread 1.04 against 1.54 after 3,000 epochs), and a 10 times larger starting loss
  forces a smaller rate.
- Open question: does He win once the networks are deep and wide enough for the signal size to
  matter (part 3's widths go to 64)?

### 2026-12-17 — Limitation L3.2 — Give sigmoid larger learning rates and more epochs
- Concept: the edge of a search grid, and a plateau's length. A best value on the edge of a grid
  says "at least this good"; extend until the next value is worse. A plateau is not a wall: it is
  a stretch the parameters cross slowly, and its length can be longer than the budget.
- Key equation(s) in words: sigmoid's slope σ(1 − σ) is at most 0.5 × 0.5 = 0.25, so five layers
  pass back at most 0.25⁵ ≈ 0.001 of the signal; the rate multiplies every layer's step alike, so
  it cannot repair that ratio. At small rates, epochs to escape × rate stayed about constant
  (XOR depth 3: 14,110 × 0.3 ≈ 4,237 × 1 ≈ 1,435 × 3 ≈ 4,300).
- What we observed: S2b reproduced at epoch 3,000 (240 runs). Sine's best rate stayed 0.3 (rate 1
  diverges or saturates); XOR's moved to 10–30. By 30,000 epochs every depth solved both tasks;
  XOR depth 5 at rate 3 left the plateau at a median epoch of 10,880, against 92 for tanh.
- Surprise or difficulty: three of seven predictions failed in the same direction: I expected deep
  sigmoid to stay stuck. S2b's "cannot learn" was "has not learned yet": 20 to 120 times slower.
- Open question: would tanh, given the same 30,000 epochs and larger rates, pull ahead again by
  the same factor, or do both end at the same floor?

### 2026-12-18 — Limitation L3.3 — Add widths, minibatches and more seeds
- Concept: robustness of a finding, and minibatch gradient descent. A result is a claim about the
  conditions it was found under until it survives fresh seeds and other set-ups; a minibatch step
  uses the average gradient of B examples, so an epoch of N examples is N / B noisy steps.
- Key equation(s) in words: the per-layer vanishing factor is (ρ₁ / ρ₅)^¼; S2b's sine gives
  (0.39 / 0.00078)^¼ = 500^¼ = 4.73. Sine with B = 8: 128 / 8 = 16 steps per epoch.
- What we observed: S2b's table held on 30 fresh seeds; the factor stayed 4.1–5.1 at widths 4 to
  64; at rate 1, XOR depth-5 ReLU lost 8, 2, 0, 0 seeds to dead layers from width 4 to 32.
  Sine with B = 8 learned 4–14 times faster and deep sigmoid escaped (9 of 10); XOR with B = 1
  stopped deep sigmoid even at depth 3.
- Surprise or difficulty: choosing the rate by the median picked, for width 32, a rate at which 4
  of 10 seeds die: the median rewards the six that did very well and hides the four that failed.
- Open question: why do single-example steps stop deep sigmoid on XOR? Our guess is that the four
  gradients nearly cancel at the plateau, so one-at-a-time steps are mostly noise; B = 2 would test it.

### 2026-12-18 — Limitation L3.4 — Find settings that solve two spirals
- Concept: tuning and confirmation seeds, and "solved" versus "nearly solved". Settings chosen on
  some seeds must be reported on others, or the report flatters the choice; a low loss can hide a
  few points on the wrong side.
- Key equation(s) in words: solved = every point on the right side of 0.5 and MSE below 0.01.
  Outputs 0.02, 0.97, 0.45 for labels 0, 1, 1: accuracy 2/3, MSE (0.0004 + 0.0009 + 0.3025) / 3 =
  0.101, not solved.
- What we observed: task 3.7's default solved 2 of 10 seeds (median 98 % right, the worst 52 %);
  the same method needs 20,000 epochs. Adam at 0.003 solved all 5 tuning seeds by 2,000 epochs and
  all 10 confirmation seeds; it is now the shipped default (ADR-102).
- Surprise or difficulty: how close the old default came: a median of 98 % right made it look
  fine in the toy lab, while it solved only 2 seeds.
- Open question: do the solved networks classify points off the arms sensibly, or only along them?

### 2026-12-18 — Limitation L4.1 — Give RMSProp smaller learning rates, down to 0.0001
- Concept: the travel budget of a step-size-bounded optimiser. RMSProp moves each weight by about
  η per step whatever the gradient, so in T steps a weight travels at most about T · η; too large
  a rate hovers around the minimum, too small a rate never arrives.
- Key equation(s) in words: v ← ρv + (1 − ρ)g², step = η g / (√v + ε). A steady gradient gives
  v → g² and a step of η. In 3,000 steps: at most 3 (η 0.001), 0.9 (0.0003), 0.3 (0.0001).
- What we observed: S3 reproduced (80 runs). RMSProp's median final loss: 0.0073 (0.0001), 0.0021
  (0.0003), 0.0018 (0.001), 0.0026 (0.003): the best stays 0.001, now inside the grid. S3's ranking
  stands on the test seeds: Adam, Momentum, RMSProp (3 times better than SGD), SGD.
- Surprise or difficulty: I expected 0.0003 to win by hovering closer; it arrived (epoch 946) but
  improved too slowly afterwards. What keeps RMSProp behind Adam is direction, not step size.
- Open question: would RMSProp with a decaying rate (L4.2) close the gap to Adam?

### 2026-12-18 — Limitation L4.2 — Add learning-rate decay and weight decay
- Concept: the learning rate as a schedule, and regularisation as a pull towards zero. A rate that
  falls over time can take big steps early and still settle; weight decay shrinks every weight a
  little each step, so only weights the data keeps pushing stay large.
- Key equation(s) in words: η_t = η₀ · 2^(−(t − 1)/h): with η₀ 0.01 and h 1,000, steps 1, 1,001
  and 2,001 use 0.01, 0.005 and 0.0025. Decoupled weight decay: θ ← θ − (the optimiser's step) −
  η_t λ θ; θ = 2, gradient 0, η 0.1, λ 0.5 → 1.9, then 1.805 (a factor 0.95 a step).
- What we observed: both now exist for every optimiser and every config (ADR-103), switched off by
  default, so every old run and config is unchanged (S3 reproduced, 50 runs). On sine, decay turned
  RMSProp's hovering at 0.1 (0.036) into 0.000015, 100 times below its best fixed rate and near
  Adam's best; it rescued rates up to 1 but not 3. On S3's overfitting network, λ = 0.1 and 1 cut
  the final validation loss from 0.097 to 0.059 and 0.050.
- Surprise or difficulty: decay never helped at a rate that was already the best, not even Adam's:
  all four were still descending at epoch 3,000, so a smaller rate only slowed them. And λ = 0.01
  did nothing to overfitting: the pull must be big enough to change the weights noticeably.
- Open question: why does RMSProp free its pinned units after a too-large start while Adam does not?
  Our guess is Adam's first moment averaging the pinned units' tiny, noisy gradients to zero.

### 2026-12-18 — Limitation L4.3 — Repeat S3 on a second task and network, with a larger validation set
- Concept: a measure can stop measuring what you care about. A sigmoid output's MSE keeps falling
  after every point is right, so "lowest final loss" can rank confidence instead of learning; and a
  small validation set measures overfitting with an error as big as the effect.
- Key equation(s) in words: the standard error of a mean of n squared errors is their standard
  deviation over √n: with noise σ² = 0.04, about 0.057 / √16 = 0.014 (35 % of 0.04) on 16 points,
  0.057 / √192 = 0.004 (10 %) on 192.
- What we observed: on two spirals the order by final loss was RMSProp, Adam, Momentum, SGD, not
  S3's; but the top three all solved 10 of 10 seeds and every held-out point, and RMSProp led only
  because its output sums were twice as large. Adam was fastest and usable over the widest range;
  SGD solved half. The best rates moved up 10 to 100 times from sine. With 192 validation points
  the big network overfit in 10 of 10 seeds (16 points had said 8): two seeds had hidden it behind
  an accidental late best epoch.
- Surprise or difficulty: RMSProp's patchy rates (0.01 and 0.1 work, 0.03 between them does not)
  and a final loss of 10⁻¹⁰ that means nothing more than "very sure".
- Open question: why does RMSProp fail at 0.03 on spirals while succeeding at 0.01 and 0.1?

### 2026-12-18 — Limitation L4.4 — Run the PyTorch cross-check automatically on GitHub
- Concept: continuous integration, and making a check fail loudly. A check that runs only by hand
  is skipped exactly when it is needed; one that runs on every push but can pass by skipping
  itself is no better.
- Key equation(s) in words: none new; the pass rule stays |ours − torch| ≤ 10⁻¹² + 10⁻¹⁰ |torch|.
- What we observed: the new job passed in a fresh Linux container in 39 s (96 gradient, 8
  optimiser, 8 training cases); with PyTorch missing its test step failed, and with Adam's bias
  correction off by one step four Adam cases disagreed and the job failed. Running the whole Python
  job on Linux as well found one of my new guard tests failing there: a 3,000-epoch Adam run's 4th
  digit differs between Windows and Linux.
- Surprise or difficulty: GitHub's default shell runs `bash -e` without `pipefail`, so
  `pytest | tee` would have passed even when pytest failed; and PyTorch cannot run on the
  development machine at all (Smart App Control blocks its DLLs), so the container is the only way
  to run the check here.
- Open question: none.

### 2026-12-18 — Limitation L4.5 — Extend the cross-check to minibatches and the explanation maths
- Concept: an independent oracle. Our own tests check backprop against our own forward pass, so a
  mistake shared by both could hide; PyTorch's autograd is a second, separately written
  implementation of the same derivatives, and agreement to 15 digits rules that out.
- Key equation(s) in words: the what-if prediction f(x) + J (x' − x) is the output plus a
  Jacobian-vector product, which PyTorch computes directly (`jvp`); PyTorch's ExponentialLR with
  γ = 2^(−1/h) gives η₀ γ^(t−1), our half-life.
- What we observed: every new case matched to 1.8·10⁻¹⁵ (decay 1.2·10⁻¹⁴): 8 minibatch runs fed
  our loader's very batches, 96 random layered networks and 20 random DAGs (813 wires) for the
  explanations, 8 decay cases. Feeding the same batches backwards misses by 0.06, and decaying
  Adam's new instead of its old weights by 0.00014: the check sees both.
- Surprise or difficulty: Momentum's and RMSProp's weight decay cannot be compared: PyTorch adds
  λθ to the gradient for them (coupled), which their momentum and scaling then reshape.
- Open question: none.

### 2026-12-18 — Limitation L4.6 — Offer a class-balanced validation split
- Concept: a stratified (class-balanced) split holds back the same share of each class, so the
  validation and training sets keep the whole dataset's class mix.
- Key equation(s) in words: with n_c examples of class c and share f, hold back
  v_c = round(f · n_c) of class c. XOR (two 0s, two 1s), f = 0.5: one of each.
- What we observed: the random XOR split with seed 4 held back both 0s, leaving no 0 to learn
  from; the balanced one holds back one of each for every seed tried (0-99). Reusing the random
  split's shuffle (take each class's rows in the shuffle's order) needs no new random numbers,
  and the default `random` gives every old split unchanged.
- Surprise or difficulty: per-class rounding can differ from the whole set's: XOR with f = 0.25
  is round(0.25 · 4) = 1 example at random, but round(0.5) = 0 per class, so nothing is held back
  (refused).
- Open question: none.

### 2026-12-18 — Limitation L4.7 — Compare runs: optimiser and rate, faster loads, touch zoom
- Concept: curve thinning. A screen cannot show more x positions than it has pixel columns, so
  per column the first, lowest, highest and last point draw the same picture; and a two-finger
  pinch is a zoom by the ratio of finger distances around their midpoint.
- Key equation(s) in words: pinch scale s' = s · |a1 − b1| / |a0 − b0|; the world point under the
  first midpoint stays under the current one. Example: fingers 100 px apart spread to 200 px,
  scale 2 → 4, centre unchanged.
- What we observed: with S3's 20 runs of 5,000 epochs, the browser's part of loading fell from
  81 to 28 ms and a hover from 50 to 31 ms, but the whole load only from 791 to 728 ms: about
  0.7 s is the server building and sending a 1.9 MB answer, which this task did not touch.
- Surprise or difficulty: the "seconds to load" of the old report were mostly the server; and
  rebuilding every path on each hover cost more than drawing it.
- Open question: should the compare answer itself be smaller (a server-side `max_points`, the
  rejected option D8 B), if comparisons grow beyond 20 runs?

### 2026-12-18 — Limitations Phase 2 complete (tag `limitations-phase-2`)
- What was cleared: ✅ 4 · ◑ 0 · ✗ 0 · ⏸ 1. He initialisation (ADR-101) and one study, S2c, in
  three parts: S2a's 2,000 random brains with nine kinds of activation and starting weights, their
  wiring read at every step of the drive, and the straight-line breakdown checked on every window
  of every drive. L2.1 (training with and without the heading-error input) was deferred by the
  user's decision to limitations Phase 5, after L5.2, which gives it a better checkpoint rule.
- What was learned: S2a's main findings were not accidents of tanh, of the moment read or of four
  cars. Whether a random brain drives forward is a coin flip for every kind; its wiring is a fixed
  trait (82 % never change a sign over the drive); the breakdown is right within 0.06 for 97.8 %
  of one-second windows. What does depend on the kind is how hard brains steer and how soon they
  crash, and sigmoid brains hardly react to the side rays at all.
- Conclusions changed: none overturned; S2a gained three dated follow-up lines; `FINAL.md` needs
  no note (its S2a line is confirmed).
- Open questions: L2.1; whether ReLU/He brains survive by something other than good wiring (only
  5 long drivers); whether the what-if panel should use the slopes at both ends.

### 2026-12-18 — Limitations Phase 3 complete (tag `limitations-phase-3`)
- What was cleared: ✅ 4 · ◑ 0 · ✗ 0 · ⏸ 0. One study, S2d, in four parts: ReLU with He starting
  weights, sigmoid with larger rates and 30,000 epochs, fresh seeds, widths and minibatches, and
  settings that solve two spirals (the new default, ADR-102).
- What was learned: S2b's "deep sigmoid networks cannot learn" was a plateau longer than its
  budget; they learn, 20 to 120 times more slowly, and no single learning rate fixes a ratio
  between layers. A He ReLU network is the Xavier one made louder, which does not help small
  networks. S2b's table held on 30 new seeds and every width. Minibatches change the speed, not
  the ranking. A default config is a claim, and two spirals' default did not hold it.
- Conclusions changed: S2b's sigmoid conclusion is refined (a dated note in `FINAL.md`; the old
  text stays); S2b gained three dated follow-up lines; the two-spirals default changed.
- Open questions: tanh with the same long budget; why single-example steps stop deep sigmoid on
  XOR; two spirals judged off the arms.

### 2026-12-18 — Limitations Phase 4 complete (tag `limitations-phase-4`)
- What was cleared: ✅ 7 · ◑ 0 · ✗ 0 · ⏸ 0. One study, S3b, in three parts (RMSProp's smaller
  rates, learning-rate and weight decay, a second task with 192 validation points); decay settings
  for every optimiser (ADR-103); a class-balanced split (ADR-104); the PyTorch cross-check in CI
  and extended to minibatches, the explanation maths and decay; Compare-runs labels, curve
  thinning and pinch zoom.
- What was learned: S3's ranking holds on a second task and with a fair grid for RMSProp. Decay is
  a repair for a rate that is too large at the end of training, not a free improvement; weight
  decay curbs overfitting only when strong enough, and never finds a better fit than the best
  epoch. A loss ranking among classifiers that are already right measures confidence. And a
  check that runs by itself is worth more than one that waits to be remembered.
- Conclusions changed: S3's "too large a rate spoils every run" is refined (a dated note in
  `FINAL.md`; the old text stays); S3 gained dated follow-up lines.
- Also fixed while finishing: a car exactly on a wall corner read as −0.0 by one sensor search and
  +0.0 by the other (pre-existing, found by Hypothesis; now always +0.0).
- Open questions: decay settings for the driving learners (L6.4, L9.3); a smaller compare answer
  from the server for large comparisons.

### 2026-12-18 — Limitation L5.1a — Train on several roads; training, validation and test roads; 23 real circuits
- Concept: training data that varies, kept in three separate sets. Training roads to learn from,
  validation roads to choose with, test roads to report on; a road in two sets would flatter the
  report. A network that practises one road can memorise it; on ten roads only a general rule
  scores well.
- Key equation(s) in words: with S starts and K roads, start k drives road k mod K and the fitness
  stays the mean F = (f_1 + … + f_S) / S of f_k = p_k + c_k (1 − t_k / T), T that road's time limit.
  S = 4, K = 2, f = 1.2, 0.3, 0.5, 1.2 gives F = 0.8; with K = 1 every start is on the one road,
  today's formula exactly. GPS to metres: x = R cos φ₀ Δλ, y = R Δφ; at 26° north 0.001° east is
  99.9 m, 0.001° north 111.2 m.
- What we observed: the 7 shipped configs gave run folders identical to the old code's, and each
  of the 7 methods on the 10 training roads gave identical folders twice with the same seed (2,713
  to 8,250 numbers compared per run); their numbers differ from the one-road runs. All 23 circuits
  passed the four checks; the scripted expert finished one lap from all 5 starts on every one (115
  of 115; Monaco 156 s, Spa 276 s). The GPS laps are within 0.8 % of the stated lengths.
- Surprise or difficulty: GPS lines are polylines with a kink at every point, which a 12 m road
  cannot follow (15 of 23 circuits had bends under 9 m before smoothing); a radial push to open
  bends diverged, and a summed push between two close parts overshot, so the fixes are a local
  average and a mean of pushes. Monaco's Loews hairpin needed a kept-out circle. The source lines
  do not start on the start line, and Marina Bay's runs the wrong way round; fitting each circuit
  onto its map can slide 10 to 15 px along a straight inside the drawn road, so the start line was
  placed only after the fit was pulled to the middle of the road.
- Open question: what several roads change in what the methods learn (S13, L5.1c); the
  checkpoint rule for multi-road runs (L5.2).

### 2026-12-18 — Limitation L5.1b — Let the teacher methods (imitation, DAgger, distillation) learn on several roads
- Concept: the data decides what a clone can learn. Behavioural cloning copies the teacher only
  in the states the teacher visited; ten roads show the same teacher in many more bends, so a
  good copy must have picked up the rule, not the place. Dataset v2 is the bookkeeping: every
  episode names its road, and each road keeps its own time limit.
- Key equation(s) in words: exam-like start k drives road k mod K, random start j road j mod K;
  with roads A (966 m) and B (870 m), 4 exam-like and 2 random starts, starts 0, 2, 4 drive A and
  1, 3, 5 drive B; the time limits are ceil(2 x 966 / 16) = 121 s and ceil(2 x 870 / 16) = 109 s.
  The frame count does not care about roads: 3 frames on A and 5 on B give F = 8. DAgger: car c
  on road c mod K, A's starts drawn before B's; 300 + 250 + 400 + 350 steps give M = 1,300.
- What we observed: the expert over the 10 training roads gave 45,842 frames from 20 drives, all
  finished, twice identical; imitation and DAgger on it, and DAgger collecting on all 10 roads,
  gave identical run folders twice with one seed; the old configs gave the old code's folders.
  A one-seed sanity check: DAgger, 10 rounds on the 10 roads, finished all 10 exam starts on
  `train_loop_01`, a road it never drove, and 3 of 4 held-out tracks (not the hairpins); plain
  cloning for 100 epochs crashed early everywhere, the compounding-error failure of S5a and S7.
- Surprise or difficulty: the default server offers only the top level of `tracks/`, so the
  Datasets map could not fetch a training road; the dataset detail now carries its map road's
  geometry. `reproduce.py --inputs` compares re-recorded datasets with the stored ones, which is
  why a one-road recording must stay a dataset v1 byte for byte.
- Open question: whether several roads make the teacher methods more general than one road, and
  whether DAgger's lead over cloning holds over seeds (S13, L5.1c).

### 2026-12-18 — Limitation L5.2 — A checkpoint rule that does not stop at the first lap, read on separate validation roads
- Concept: a validation set. The score used to *choose* a model must come from data the model did
  not train on and that the final test will not reuse. On the training loop "finished every start"
  stops telling networks apart once training works, and the old rule falls back to "the earliest".
  Eight validation roads, drawn like the test roads but never trained on or reported, keep telling
  them apart.
- Key equation(s) in words: the validation score V is the average progress of 40 drives (8 roads x
  5 centred starts, 2 laps); the rule takes the highest V, then the earliest. Three tied checkpoints
  with drives (1.0, 0.6, 0.4, 0.48), (1.0, 1.0, 0.5, 0.74), (1.0, 0.9, 0.5, 0.56) score V = 0.62,
  0.81, 0.74, so the rule picks the second, where the training rule took the first. A run on K roads
  is judged as it trained: start k on road k mod K (K = 2: all 5 on road A and 3 of 5 on road B, the
  others at 0.4 and 0.6, give T = 0.8 and G = 1.0). Selection steps add every checkpoint's
  validation drives: 70,000 + 85,000 + 90,000 = 245,000.
- What we observed (Study S11b, S11's 130 runs, nothing trained): under the training rule 110 of
  the 119 lapping runs have two or more different networks tied for the top; under the validation
  rule 1 does (imitation seed 20, two checkpoints with V = 1). Inside a run, V orders the networks
  almost exactly as 40 fresh test roads do (median Spearman's rho 0.96). The validation pick drives
  the test roads further: median +0.038 over the 90 runs from scratch, clear by both intervals, and
  +0.212 for imitation, whose training pick was always one of its first epochs. Not more so on tight
  roads (V4 failed), and on the 23 real circuits the gain (+0.018) is not clear (V5 failed). The
  price is about three times the selection steps.
- Surprise or difficulty: the gain is not where we predicted. We expected the tight roads to separate
  the networks; instead the gain spreads over both kinds of road. A count copied into the Brief by
  hand (123 lapping runs) was an addition slip; the printed numbers add up to 119, which the
  analysis found too. Compare's old rules give the same picks, steps and budget tables for all 737
  examined runs, before and after the change.
- Open question: does S11's order of methods change when every method is read by the validation
  rule? S13 (L5.1c) trains on several roads and can use it from the start.

### 2026-12-19 — Limitation L5.1c — Study S13: do several training roads change the order of the methods, or teach the general rule?
- Concept: training-set diversity, and paired comparisons.
  - **Diversity.** What a network can learn is bounded by what its training data asks of it. One
    left-turning loop never asks for a hard right-hand hairpin, so no feedback rewards it. Ten roads,
    some with sharp bends and each with its mirror image, do.
  - **Paired twins.** Every learner draws its first network from its own named random stream. So the
    10-road run of method m and seed k starts from exactly the network its one-road twin started
    from, and the difference between the twins is only what they practised on.
- Key equation(s) in words:
  - **The gain** of seed k is Δ_k = Q_multi,k − Q_one,k, where Q is the average progress on the 40
    test roads. An arm's gain is the median over its seeds. Example: one road 0.30, 0.20, 0.40 and
    ten roads 0.45, 0.15, 0.50 give Δ = +0.15, −0.05, +0.10, median +0.10.
  - **One-sidedness** is |M| = |Q(originals) − Q(mirrors)|. A network at 0.80 and 0.50 has |M| =
    0.30; its twin at 0.70 and 0.60 has 0.10, which is less one-sided.
- What we observed (Study S13: 90 new runs, seeds 20–29, 10 M of experience each):
  - On the test roads, 8 of 9 methods drive further (7 clearly), mostly on the tight roads. The
    median gain of the 7 score and reward methods is +0.267. 8 of 9 are less one-sided.
  - DAgger gains +0.341 and finishes every test road in 6 of 10 seeds.
  - Plain imitation loses: −0.151 on all test roads, −0.301 on the tight ones, both clear. It falls
    from first to eighth; with 10 roads it is clearly behind NEAT and PPO.
  - No GA run finishes all 10 training roads within 10 M, although they drive the unseen test roads
    further than their twins.
  - In the replayed failure, the 10-road imitation network brakes for a 13.1 m bend exactly as often
    as the expert would, but holds its steering at −0.04 where the expert steers +0.59.
- Surprise or difficulty:
  - We predicted the two teacher methods would gain little, since the teacher already showed them
    the speed rule. Instead they went opposite ways. Cloning the expert's own drives on 10 roads made
    imitation worse. Asking the expert about the student's own states (DAgger) made it the best.
  - The analysis first stopped on its own guard: a config field (`pretrained`) missing from S8a's
    older configs and null in S13's. Missing and null mean the same, so the check was relaxed for
    exactly that case, and a test pins it down.
  - The laptop slept for 10 h mid-study. The processes froze and carried on, but the training clock
    counted the sleep, so the analysis takes such jumps off.
  - The reward methods ran about 3 times slower per run on 10 roads: 20 cars spread 2 to a road
    batch poorly.
- Open question: why does plain imitation under-steer after learning from 10 roads? Is the network
  too small to copy 10 roads' steering, or are the frames from the tight roads too few? A larger
  network or more tight-road frames would tell them apart.

### 2026-12-19 — Limitation L5.1d — Race a GA generation trained on several roads
- Concept: exact replay of an evaluation.
  - A GA scores each network by driving it from S starts; on K roads start k is dealt to road
    k mod K. To show "the drive that earned this score", the live view must deal the same start
    to the same road, at the same spot, against the same time limit and lap count.
  - Then the score the live view computes equals the stored one to the last digit, so any slip
    (wrong road, wrong length, wrong time limit) shows up as a different number. The equality is
    the test.
- Key equation(s) in words:
  - **The deal:** road r(k) = k mod K. With 3 roads and 10 starts: 0, 1, 2, 0, 1, 2, 0, 1, 2, 0.
  - **The start spot:** s0 = a_k · L_r, start k's lap fraction times that road's length. Start 7
    on `train_gentle_01_mirror` (966.37 m) at fraction 0.4 starts 386.548 m along.
  - **The score:** f = p + c · (1 − t / T_r). Finishing `train_gentle_02` (T = 109 s) in 87.2 s
    gives 1 + (1 − 0.8) = 1.2. The same finish judged against the wrong road's 121 s would give
    1.279, which is how a wrong road gets caught.
- What we observed:
  - On a small run on 3 roads, every start of 2 generations, ghost included, matched the GA's own
    scoring to the last digit.
  - On S13's GA seed 20, generation 16, all 10 starts (500 drives, 94 of them finished laps) matched
    their stored per-start results with 0 differences.
  - Two planted bugs were caught by the tests: every start on road 0 failed 6 tests, and the right
    road with road 0's time limit failed 4.
  - The road's outline now rides along in the scenario message, because the training roads are not
    in the server's track list.
- Surprise or difficulty:
  - Comparing a car's arc length after it was placed 1.5 m off the centre line gave 483.196 m
    against 483.185 m asked for. That is not a bug: projecting a point back onto a polyline of
    straight pieces moves it by about a centimetre. The fair test places cars the way the GA does
    and compares positions exactly.
  - The refusal blocked more than "Race generation": the Timeline's outcome grid and the ancestry
    went through the same function, so lifting it fixed all three.
- Open question: an RL or NEAT run on several roads has no "race" view of its own. Its checkpoint
  replay still drives the exam's track, not its training roads. Would a "replay on the training
  deal" view help see what it learned on each road?

### 2026-12-19 — Limitation L2.1 — Train with and without the heading-error input
- Concept: an ablation of one input, done fairly.
  - To learn what an input is worth, train the same learner twice, once without it, and compare.
    The fair way is "twins": the same seed, the same config, the same first network, with only the
    input taken away. Then any difference comes from the input, or from where the two training
    paths drift apart afterwards.
  - Taking an input away by zeroing its weights keeps everything else identical: the network file,
    the exam and every view stay the same, and the learner's random draws stay in step with the
    twin's. It only works if the weights stay at exactly 0, so every learner must mask its updates.
- Key equation(s) in words:
  - **Blind input:** hidden neuron j adds up z_j = w_{j,1} o1 + … + w_{j,7} o7 + b_j. With every
    w_{j,7} = 0, the last term is 0 whatever o7 is. Example: weights (0.5, −0.2, 0) on inputs
    (0.4, 1.0, 0.9) and bias 0.1 give z = 0.2 − 0.2 + 0 + 0.1 = 0.1, and the same 0.1 for any o7.
  - **The mask in gradient learning:** set the gradient of each blind weight to 0 before the
    optimizer step. Adam's running averages for that weight then stay 0, so its step is 0/(0 + ε) = 0.
  - **The gain:** Δ_k = Q_blind,k − Q_with,k per seed, the median over seeds, with two bootstrap
    intervals. Imitation seeds 20–22: 0.935 − 0.976, 0.727 − 0.855, … give −0.041, −0.128, +0.009.
- What we observed:
  - No method's score on the 40 unseen test roads changed clearly: imitation −0.018, GA +0.006,
    PPO −0.063. 29 of 30 blind runs still learned to lap; imitation stayed clearly first.
  - Blind networks were less one-sided on mirrored roads, and blind imitation and GA drove the 23
    real circuits clearly further.
  - The clearest losses were cars that brake at a standing start: 9 of 10 blind clones at two starts
    of one gentle road, and one PPO run that never learned to move. At a standing start the heading
    error is 0 anyway, so both twins get the same 7 numbers; the blind networks answer them
    differently because their other weights learned differently.
- Surprise or difficulty:
  - The first guess for the stalls ("the seeing twin goes because o7 = 0 says it is lined up") was
    wrong: given ±20° of heading error at that start, most seeing twins still accelerate.
  - S11b's validation job could not be sent to worker processes from another script (Python pickles
    a function by its module name); the job had to be defined in the S2e script itself.
- Open question: why are the blind networks less one-sided, and better on the circuits? One guess,
  not tested: on one training loop the heading error can stand in for "which way the loop turns",
  a habit that does not mirror; the rays alone mirror cleanly.

### 2026-12-19 — Limitation L5.3 — A second, faster expert that uses the width of the road
- Concept: the racing line, and what makes a good teacher.
  - A car's grip allows a speed of v = √(g · a · r) in a bend of radius r. The road is 12 m wide, so a
    car may drive a larger circle than the centreline does: wide in, close to the inside in the
    middle, wide out.
  - A good driver is not automatically a good teacher. A student copies *choices*, so it must be able
    to read from its own inputs why the teacher made them, and it needs room for small errors.
- Key equation(s) in words:
  - **Least bend:** J = the sum over the lap of (how far each point of the line lies from the middle of
    its neighbours, times 2)². One turn in one place: 1² = 1. The same turn over two points:
    0.5² + 0.5² = 0.5. So the smallest J turns as gently as the road's width allows.
  - **What it buys:** the loop's sharpest bend grows from 22.5 m to 35.9 m, so the planned speed there
    grows from √(0.8 × 9 × 22.5) = 12.7 m/s to √(0.8 × 9 × 35.9) = 16.1 m/s.
- What we observed:
  - Both racing experts finish every start on every road. Two laps of the loop take 61.4 s (racing
    expert) and 56.3 s (full power) instead of 65.6 s.
  - Their imitation clones are far worse than the old expert's: on 40 unseen roads they cover 25 % and
    12 % of the distance instead of 83 %, and only 1 of 20 ever laps its own training loop.
  - With DAgger all 10 networks of the racing expert lap the loop, 2 s faster than their twins and
    3.3 m inside the bends, but they reach less far on new roads (52 % instead of 63 %).
  - The clones run wide and leave the road on the outside at 29 m/s, turning in half as much as their
    teacher would.
- Surprise or difficulty:
  - The line rule first planned ("move each point to the middle of its neighbours") finds the
    *shortest* path, not the straightest. It keeps bends sharp and misses the 5 % target.
  - I predicted that the clones would be faster but fragile. Nearly none survived to be timed, so three
    of five predictions failed, one of them because there was nothing to measure.
  - A test of my post hoc count found that it used the side of the *next* bend for cars that left the
    road between bends. Fixed, 81 of 84 failures are on the outside.
- Open question: why is the racing line harder to copy? One guess, not tested: the teacher moves over
  for a bend the student cannot see yet, so two equal-looking places need different steering.

### 2026-12-19 — Limitation L5.4 — A second smoothness measure
- Concept: one number can hide two behaviours. Smoothness says how *much* the wheel moves, reversals per
  second how *often* it turns back. Hysteresis (a turn back counts only once it is larger than a gap)
  keeps tiny wobbles out of the count.
- Key equation(s) in words:
  - **Reversals per second** = the number of times the steering came back by at least 0.05 from its
    furthest point ÷ the seconds driven.
  - **Example:** steering 0, 0, 0, 1, 1, 1 and 0, 0.2, 0, 0.2, 0, 0.2 both have smoothness 0.2, but 0
    and 4 reversals.
- What we observed:
  - Of the pairs of S11's networks that tie on smoothness, a quarter differ at least twofold in
    reversals. REINFORCE seed 20 swings from lock to lock 0.32 times a second; GA → student seed 22
    hardly moves the wheel and then flips it at nearly every step, 2.09 times a second. Same smoothness.
  - PPO moves the wheel clearly more than the GA; on reversals the two are not clearly apart, and
    PPO's median is the lower one.
  - Imitation and DAgger are the calmest, like the expert they copied.
- Surprise or difficulty:
  - The chatter has a visible cause: a distance ray grazes a road edge, its reading jumps between 24 m
    and "nothing seen", and the steering jumps with it. 70 % of all reversals come with such a jump.
  - Students copied their GA teacher's chatter almost step for step.
  - The rule first planned, comparing neighbouring steps only, counts 0 for a car that weaves slowly.
  - I had assumed that nearly every chosen network finishes the training loop. Only 91 of 130 do; the
    verdicts are the same among those.
- Open question: would calmer sensors (or a small penalty on reversals) remove the chatter, and would the
  car then drive further or faster?

### 2026-12-19 — Limitation L5.6 — Store and scrub a whole drive
- Concept: a memory *budget* instead of a time limit. The live session writes each step into a ring
  buffer. Before, everyone got 60 s; now the number of rows follows from 100 MB and the number of cars.
- Key equation(s) in words:
  - **Bytes per step** = 121 × cars + 8 (15 numbers of 8 bytes and one status byte per car, and the time).
  - **Steps kept** = the smaller of the whole drive and 100,000,000 ÷ bytes per step.
  - **Example:** 10 cars on Monza need 1,218 bytes a step, so all 10,890 steps fit in 13.3 MB. 100 cars
    need 12,108, so the last 8,259 steps (275 s) are kept.
- What we observed:
  - Both laps of a Monza replay can be dragged back to the start line; the network's inputs and outputs
    at step 0 and step 958 are exactly those shown when they happened.
  - On the long strip the two laps show as two copies of the same pattern: the same bends, the same
    brakes.
  - Keeping everything costs no drawing speed, because the number of points drawn did not grow.
- Surprise or difficulty:
  - Remembering was the easy half. Drawing 10,890 steps on 1,000 pixels is the real question: taking
    every 11th step can lose a hard brake, keeping each column's largest and smallest step cannot.
  - The first speed measurement looked like a slowdown (28 updates a second instead of 33). Old and new
    code measured in turn, six times each, were the same: it was noise.
  - The same comparison showed a miss nobody had noticed: with all three views open, a 50-car race gets
    about 28 frames a second instead of 30, with the old code as well. So the task is partly cleared.
- Open question: would a zoomed strip help to study one bend of a long track?

### 2026-12-19 — Limitation L1.8 — Save a neuron's drive from the live view
- Concept: any driver can be a teacher. Imitation learns from pairs (what the car saw, what the driver
  did) and never asks who the driver was, so a neuron with two weights can teach like the expert. The
  file must then say who drove.
- Key equation(s) in words:
  - **Frames in the file** = the steps each car drove before it stopped, added up.
  - **Example:** car A crashes after 3 steps, car B is still driving after 5: 3 + 5 = 8 frames.
  - **The neuron's action:** -12 × 0.3 + 12 × 0.4 = 1.2, and tanh(1.2) = 0.8337; throttle 0.24.
- What we observed:
  - Ten cars driven by one hand-wired neuron gave 25,876 frames, saved in 0.09 s, all ten finishing
    the training loop. The settings in the file give every one of those actions again, bit for bit.
  - The expert's drive saved from the live view is, number for number, the dataset `nd demo-record`
    writes for the same starts.
  - Nothing had to be recorded while driving: since L5.6 the session remembers the whole drive.
- Surprise or difficulty:
  - Naming was the risky part. Imitation learns from the newest dataset called `expert-default`, so a
    live drive of the expert saved under that name would silently have replaced it. Live drives are
    therefore always called `live`.
  - A neuron's weights can move while it drives. The weights at the moment of saving are then the wrong
    ones; the file lists every setting with the step from which it drove.
- Open question: what does a network learn from a drive in which the weights moved, where the same view
  carries two different answers?

### 2026-12-20 — Limitation L5.5 — Browser tests that do not fail by chance, on their own ports
- Concept: a race condition. A test and the app run side by side; if the test acts before the app is
  ready, the faster of the two decides the result. Wait for the app's sign, never for a length of time.
- Key equation(s) in words:
  - **Chance that n repeats all pass** = (1 − p) multiplied by itself n times, p being the chance that
    one run fails.
  - **Example:** p = 0.02: 50 repeats all pass 36 % of the time with nothing fixed, 200 repeats 1.8 %.
- What we observed:
  - Before: 29 of 700 repeats failed. After: 0 of 800, 0 of 400 for the two rarer ones, and three full
    suites in a row with 120 of 120.
  - Holding the server's messages back on purpose shows a race at once: a ghost test that failed about
    once in several full runs then failed 10 of 10, and 0 of 10 once it waited.
  - About 1 page opening in 1,000 stayed blank because Windows refused a connection. The development
    version loads 134 files per opening, so the tests now open the built app, which loads 12.
- Surprise or difficulty:
  - My first explanation of the blank page was wrong. I thought the page was slow and gave it 15 s
    instead of 5; it came back with 15 s too. Only the browser's own error message settled it.
  - The delaying tool had a fault itself: it could swap two messages, and 24 of 25 failures it showed
    were its own doing. A measuring tool needs a check as much as the thing it measures.
- Open question: which other program on this machine uses up the network ports almost every day?

### 2026-12-20 — Limitation L5.7 — Toy runs that can be resumed
- Concept: a learner's *state* is everything the next step depends on, not only the network. Adam also
  needs its running averages and its step count; the minibatch dealer needs its random generator.
- Key equation(s) in words:
  - **Momentum:** running sum = β × old sum + gradient; weight moves by −(learning rate) × sum.
  - **Example:** β 0.9, rate 0.1, gradient 1 twice, weight from 0: −0.1, then −0.29. Resumed after the
    first step without the running sum: −0.2 instead of −0.29.
- What we observed: all 16 combinations of optimizer, batch and decay continue bit for bit, also after
  a real process was killed. Every method can now be resumed.
- Surprise or difficulty: forgetting a part of the state raises no error, the run just learns a little
  differently. And saving is not free: a toy epoch is shorter than writing the file, so saving after
  each one made a run take 2.5 times as long. Once a second costs about 1 %.
- Open question: would a longer gap also pay for the fast RL updates, or is losing one update worse?

### 2026-12-20 — Limitation L5.8 — Sweeps from the app, and launches that survive a restart
- Concept: is a process alive? A run that was killed cannot write that it ended, so somebody else has to
  look. The system's process number is not enough, because it is given to a new program later; number and
  start time together are.
- Key equation(s) in words: alive = a process with this number exists and it started at the noted moment.
  - **Example:** the run noted number 4312, started at 100. Today 4312 started at 250: another program,
    the run is dead.
- What we observed: a server was stopped, one of its runs killed, a new server started: the sweep shows
  as completed, one run as training, one as killed. Nothing had to be asked of the old server.
- Surprise or difficulty: on Windows the usual way to ask "are you there?" (`os.kill(pid, 0)`) ends the
  process. And a process that has ended can still be opened while anyone holds a handle to it, so its
  exit code must be read as well.
- Open question: should the app train a sweep's seeds side by side when places are free?

### 2026-12-20 — Limitation L5.9 — A clean-up command, and a lighter database check
- Concept: follow dependencies to the end before deleting. If a study's run started from a test run's
  network, and that network learned from a test dataset, both must stay, whatever their tags say.
- Key equation(s) in words: kept = kept by the rules, plus everything a kept item names, repeated until
  nothing new is added.
  - **Example:** study run C names B, B names A. Round 1 keeps B, round 2 keeps A, round 3 adds nothing.
- What we observed: 419 leftovers of 357 MB on the development machine, nearly all from browser tests.
  The check of 1,037 runs fell from 132 s and 9.2 GB to 59 s and 0.31 GB, with the same lines.
- Surprise or difficulty: reading one run at a time cut the memory 25 times but hardly the time. The time
  went into copying every row into a second database only to read it back; comparing the rows
  directly halved it.
- Open question: the database is 2.5 times the size of the numbers it copies. Is the copy of every
  checkpoint's weights in it still worth its space?

### 2026-12-20 — Limitations Phase 5 complete (tag `limitations-phase-5`)
- What was cleared: ✅ 11 · ◑ 1 · ✗ 0 · ⏸ 0, and the deferred L2.1 and L1.8 ✅. Training, validation
  and test roads and 23 real circuits; every method can train on several roads (ADR-105 to 108, 110);
  a rule that chooses networks on validation roads (ADR-109); two faster experts (ADR-112); steering
  reversals (ADR-113); whole drives kept and saved (ADR-114, 115); browser tests that do not fail by
  chance (ADR-116); toy runs that resume, sweeps from the app, a clean-up command (ADR-117 to 119).
  Five studies: S11b, S13, S2e, S5d, S11d.
- What was learned: one training road was not a detail of the setup, it decided the result. On ten
  roads scores and rewards teach a general way of driving, and imitation, first on one road, falls
  behind PPO and NEAT. Labels in the states the student reaches (DAgger) are worth more than labels
  in the teacher's own. A faster driver was a worse teacher. A selection score that everyone can
  max out no longer selects.
- Conclusions changed: "imitation drives new roads best" now holds for one training road and the
  centreline expert only (dated notes in `FINAL.md`; the old text stays); S2a, S5c and S11 gained
  dated follow-up lines. 9 of the 24 predictions failed and are reported.
- Open questions: L5.6's 30 frames a second with all three views open (LV.4); why imitation gets
  worse on ten roads; why a racing line is harder to copy; hybrids and robustness (S10, S12) on
  several roads.

### 2026-12-20 — Limitation L6.1a — Short recovery drives for the demonstration recorder
- Concept: a recovery demonstration, a short drive that starts in trouble and shows the way out. What
  a dataset teaches depends on how much of it shows the rescue, not only on whether one is in it.
- Key equation(s) in words: start speed = the expert's planned speed there + a random share of X, at
  most the car's top speed; frames kept = the cut in seconds x 30.
- What we observed: cut after 5 s, rescues from ±3 m and ±20° put 2.4 % of a half-and-half dataset
  beyond 0.29 of steering; cut after 2 s, 5.5 % (S13's dataset: 0.01 %). Old commands still give
  their old files byte for byte.
- Surprise or difficulty: cars started too fast steer *less* (0.75 % beyond 0.29), because the expert
  looks further ahead at speed. They teach braking instead. The expert itself crashes in about one in
  six of them.
- Open question: which of the two lessons, hard steering or hard braking, is the one a clone lacks on
  new roads? Study S5e (L6.1b) tests it.

### 2026-12-20 — Limitation L6.8 — Keep the database right after a DAgger run
- Concept: a mirror, a second copy of data, is right only if it is updated after the *last* change to
  the master copy. Two steps that are each correct can still be wrong in their order.
- Key equation(s) in words: none. The order is: end the run, copy it, save the collected frames, note
  their dataset's name in the folder, and now copy the run once more.
- What we observed: before the fix every DAgger run of two or more rounds left one differing row; now
  a trained run, a 3-seed sweep and a run killed after round 4 and resumed leave none. The extra copy
  takes about 0.04 s for a 10-round run.
- Surprise or difficulty: none in the fix. The bug was reported four times, from task 7.9 on, and hidden
  each time by a rebuild, because no test ever asked the database after a DAgger run.
- Open question: a run killed in the moment between its end and the saving of its dataset counts as
  completed and cannot be resumed, so its collected frames are lost. Is that worth closing?

### 2026-12-20 — Limitation L6.9 — Browser test for an imitation run; other dataset folders in the app
- Concept: a process knows only what its command tells it. The server showed the datasets of one
  folder and started runs that looked in another.
- Key equation(s) in words: none. The folder is named as the way from the process's working folder:
  runs in `work/runs`, datasets in `elsewhere/demos`, so the process is told `../elsewhere/demos`.
- What we observed: before the fix, a launch on a dataset only the server's folder held ended with "no
  dataset". Now the clone, the sweep and the DAgger run pin that very dataset by checksum. The tiny
  test clone laps the training loop after one epoch, and its held-out finishes go 0, 50, 75 % over
  its three epochs.
- Surprise or difficulty: the tour test had always passed here, because this machine holds Study S7's
  runs. Only a fresh copy of the project could show the gap, so the proof was run on one.
- Open question: a run does not note which folder its dataset came from, so `nd resume` needs
  `--datasets-dir` again. Should the run folder remember it?

### 2026-12-20 — Limitation L6.2 — Test "stop a few epochs after the first lap" on fresh seeds
- Concept: a rule made by looking at results is an idea, not evidence. It becomes evidence only when it
  is written down first and then tested on runs it was not made from.
- Key equation(s) in words: gain of a seed = average progress of the network two epochs after the first
  lap, minus that of the network another rule keeps from the same run.
- What we observed: two more epochs help (+0.075, 17 of 20 seeds), training to epoch 100 ruins the driver
  (the rule is +0.318 better, 20 of 20), and choosing on validation roads is clearly better still (by
  0.130). Most of the gain is on tight roads; the median run solves the gentle ones at its first lap.
- Surprise or difficulty: the best epoch is not close to the first lap. The validation rule picks a
  median 8 epochs after it, anywhere from 1 to 27. In the inspected failure, both networks steer about
  half as much as the expert in a bend tighter than the training loop's; the earlier one survived only
  because it came in further inside.
- Open question: would waiting about 10 epochs be as good as validation roads? That number comes from
  these runs, so it needs its own fresh seeds.

### 2026-12-20 — Limitation L6.4 — Why driving collapses while the loss falls
- Concept: a swap test changes one part and keeps the rest, so it can find a cause. But a test must first
  be tried on cases known to be good; otherwise nobody knows what failing it means.
- Key equation(s) in words: late score of a run = the mean of its average progress on the validation roads
  over epochs 51 to 300; gain of a remedy = its late score minus that of the same seed without it.
- What we observed: of 19 collapsed networks, 11 lap again with the early throttle, 6 steer wrongly even
  beside the expert's throttle, and 2 fail only as a pair. 81 % of the failed drives came faster than the
  expert ever was there; the early network did so in 28 %. Weight decay 0.1 and a falling rate lift the
  late score by 0.21 and 0.24; decay 1 stops the learning.
- Surprise or difficulty: the planned swap blamed the late throttle in all 20 seeds, even in the one that
  still laps. The control showed that 43 of 44 healthy late throttles fail the same swap. Beside the
  expert's steering every late throttle laps. And the two remedies were no better than a run without
  them read at the same loss: they mostly stop the training early.
- Open question: would a clone that also sees the expert's corrections from beside the path keep driving
  while its loss falls? Study S5e (L6.1b) can look at that.

### 2026-12-20 — Limitation L6.1b — What should the teacher show?
- Concept: a copy knows what to do only where its teacher has been. A teacher who is never in trouble
  leaves a gap in the lesson, and the gap can be filled by placing the teacher in trouble on purpose.
- Key equation(s) in words: gain of a lesson = the median, over ten seeds, of the average progress with the
  new lesson minus that of the same seed with the old one.
- What we observed: with the same number of frames, 380 two-second rescues instead of ten ordinary drives lift
  the score on unseen tight roads from 0.36 to 0.96, in all ten seeds, close to DAgger's 1.00. Wide starts
  give a high peak that later collapses; too-fast starts give a lower peak that lasts; half of each gives
  both. More tight roads and a network three times as large did not clearly help.
- Surprise or difficulty: the prediction that the best lesson would stay clearly below DAgger failed. And the
  racing expert, the better driver, makes by far the worst copy (0.18 instead of 0.68). Its replayed failure
  is a car that stands in front of a bend and keeps braking for ever.
- Open question: is it the rescue, or only the 380 different starting places? A lesson of short drives
  without any trouble would tell.

### 2026-12-21 — Limitation L6.3 — Compare DAgger with cloning, round by round, at equal training
- Concept: a fair control gives the rival everything except the one thing under test. Only then does the
  difference belong to that thing.
- Key equation(s) in words: gradient steps of a training = epochs × (training frames ÷ 256, rounded up), added up
  over DAgger's rounds, because its data grows.
- What we observed: on ten roads a clone with the same steps and no fewer labels still falls 0.19 short of DAgger, in
  all ten seeds. The clones collapse after their first epochs; DAgger climbs to 1.00 and stays there.
- Surprise or difficulty: on one road the clones clearly win. Their best networks appear in the first 20 epochs,
  inside DAgger's 30-epoch first round, where DAgger is never read.
- Open question: would DAgger with short rounds also win on one road?

### 2026-12-21 — Limitation L6.5 — Clones that start moving, and the +30° weakness
- Concept: the mirror test. Change the road's side and keep the network; what stays on its side is the network's.
- Key equation(s) in words: the network's part = half the sum of the gaps on the road and on its mirror image; the
  road's part = half their difference.
- What we observed: clones finish more starts when they are already moving (+0.131 at 15 m/s). Their usual failure is not
  a crash but a car that stands and brakes for ever. Turned 30° left at rest, the one-road clone answers −0.56 on the
  throttle and stays put in 89 % of the starts, on the mirror image too.
- Surprise or difficulty: two. The prediction about speed was wrong in direction. And I had blamed the steering, which is
  equally strong on both sides; the fault sits in the other output.
- Open question: would a one-road lesson with its left-right throttle difference removed lose the weakness? That would
  test the last link.

### 2026-12-21 — Limitation L6.7 — Let the expert relabel your own drives
- Concept: relabelling. Keep the moments one driver reached and replace that driver's answers with a teacher's; it splits
  "where the driver went" from "what the driver did there". It is one round of DAgger with someone else at the wheel.
- Key equation(s) in words: the new label is the expert's answer in the recorded state, limited to [−1, 1]; for the
  throttle 0.5 × (planned speed − speed). At 18.7 m/s where it plans 12.7: 0.5 × (−6) = −3, limited to −1, full braking.
- What we observed: the same 33,812 states with the expert's answers give clones that lap the loop in 10 of 10 seeds
  (the person's: 0) and score 0.69 on the test roads instead of 0.16. They stay good for all 300 epochs, while the
  expert's own clones collapse after 50.
- Surprise or difficulty: the person's line cost almost nothing (0.69 against 0.82, not clear). And the wandering of a
  clumsy driver acted like the rescues of S5e. Relabelling needs exactly the recorded readings back; the check of 1e-9
  makes sure the expert answers the same moments the network learns from.
- Open question: would a second person's drives, relabelled, do as well? That belongs to L6.6.

### 2026-12-21 — Limitation L7.6 — Make scoring a generation faster
- Concept: a library call has a fixed cost before it touches any number, so ten small batches cost
  almost ten times one large one; and a search for the nearest thing can stop early if it looks near
  first. Both change only how much work is done, never a number.
- Key equation(s) in words: a ray meets a straight wall at most once, at one distance t. If the
  shortest hit among the walls that can be met within 20 m is itself within 20 m, no other wall can
  be nearer, so the far walls need not be tested. Joining roads only renumbers walls and road
  samples by an offset per road; every car is still computed by the same formula on the same inputs.
- What we observed: a late generation of S13's ten-road GA (1,535,173 car-steps) went from 19.83 s
  to 12.45 s on one core (1.59 times), and a late one-road generation of S8a's GA from 9.15 s to
  6.69 s. Every outcome equals the stored one, and S13's GA seed 20 trained again from its config
  matched the stored run in all 16 generations: 99,540 numbers and 3.1 MB of arrays, 0 differences.
- Surprise or difficulty: fewer tests did not mean less time. Three bands cut the tests most but
  were slower than two, because every band adds its own calls; and storing wall numbers in 4 bytes
  saved memory but cost a second per generation, because NumPy converts them on every lookup.
  Timings swing by 30 % between the processor's fast and slow cores, so every comparison was made
  pinned to one core, old code and new one after the other.
- Open question: the grids of ten roads now take 62 MB per process instead of 36 MB. Would a single
  search that walks the cells along each ray (stopping at the first hit) be both smaller and faster?

### 2026-12-21 — Limitation L7.3 — Give S6's comparison arms 10 seeds
- Concept: a paired comparison's bootstrap interval can only resample the pairs it has. With 5
  pairs one odd seed decides where the interval ends; with 10 it no longer does, so intervals
  often halve. A larger sample can make an effect clear or make it vanish; both are answers.
- Key equation(s) in words: d_k = (arm − default) for seed k; the estimate is the median of the
  d_k, the interval the middle 95 % of the medians of 10,000 resamples. Example: d = (+0.02,
  +0.06, +0.03, −0.01, +0.10) has median 0.03 and an interval reaching below 0; five more pairs
  (+0.04, +0.05, +0.02, +0.07, +0.03) give median 0.035 and an interval above 0.
- What we observed: S6's 60 runs gave every stored number again, and one of them trained again for
  10 generations matched file by file. With seeds 5–9 added, all four predictions held: σ = 0.2
  (+0.067) and now p = 0.1 (+0.038) are clearly above the default in best fitness, N = 20 and
  N = 100 stay unclear, and the time bonus buys 6.3 s a lap. Of 38 comparisons 4 became clear and
  none became unclear. Choosing on the validation roads raised Q on the test roads in every arm
  (default 0.34 → 0.54), far more than any setting did.
- Surprise or difficulty: one N = 20 seed never lapped the loop in 304 generations. Its diversity
  fell from 7.7 to 0.3 in five generations and its best fitness crept from 0.22 to 0.28. A small
  population does not just do a little worse; sometimes it gets stuck for good.
- Open question: is that collapse the tournament of 3 being too strict for 20 networks? L7.5
  compares selection pressures and records when diversity halves.

### 2026-12-21 — Limitation L7.1 — Score each generation on fresh random starts, and on several roads
- Concept: evolution is only as good as its exam. Scoring every generation on the same ten starts
  lets the GA learn those starts; *fresh starts* draw ten new ones per generation (the same for
  every network, so the ranking stays fair), and *ten roads* deal the starts across ten different
  roads. The *late loss* (best V minus last V) shows how much a run gives back by its end.
- Key equation(s) in words: a fresh start k is a share u_k of the road (uniform in [0, 1)), an
  offset y_k (uniform in ±1.5 m) and a turn θ_k (uniform in ±0.1 rad); on a 731 m loop u = 0.25,
  y = 0.4 m, θ = 0.05 rad starts the car at 182.75 m, 0.4 m to the left, turned 0.05 rad. Late loss
  = max V_g − V_G: V = 0.40, 0.62, 0.70, 0.58 gives 0.12.
- What we observed: on one road V peaks within a few million steps and falls for the rest of a
  40 M run (median 0.48 → 0.26), fresh starts or not. On ten roads V rises to about 30 M and holds
  (0.85); Q on the test roads is 0.802 against 0.555 (+0.249, clear) and the late loss 0.03 against
  0.22. Fresh starts change nothing on ten roads (+0.020); on one road they lift the validation
  pick (+0.146, seven seeds up, three identical) but the run still collapses, so only the
  validation rule makes use of them. The ten-road runs repeated S13's first generations exactly.
- Surprise or difficulty: I predicted that half of the ten-road runs would at some point have a
  network finishing all ten training starts; only 2 of 10 did, after 36 M and 39 M steps. The
  networks drive most of every road well without finishing the tight ones.
- Open question: is it the score that keeps the ten-road GA from finishing the tight roads (L7.2),
  or the search itself, its selection pressure and mutation size (L7.5, L7.4)?

### 2026-12-21 — Limitation L7.2 — A score that pays for real speed, not for hugging the inside
- Concept: a score is a *proxy* for what we want, and an optimiser may find a loophole where the two
  come apart. Here the time for two centreline laps stands in for fast driving, and the inside of
  the loop is a shorter way round. *Normalising* divides the shortcut out; then we see whether
  behaviour depended on it.
- Key equation(s) in words: the corrected time is the time the car would have needed for two full
  centreline laps at the average speed it really drove, t' = t × 2L / ℓ; f = p + c × max(0, 1 − t'/T).
  With 2L = 1,462 m and T = 92 s, 1,433 m at 20.8 m/s score 1.251 today and 1.236 corrected; 21.0 m/s
  on the centreline scores 1.243 under both, so the order of the two cars turns round.
- What we observed: nothing changes clearly. True speed −0.08 m/s [−0.38, +0.28], distance share
  +0.0004 [−0.0018, +0.0081], Q exactly 0. The inside saves about 1 % of the distance, 0.3 s a lap,
  and in 9 of 10 runs of each arm both scores name the same champion of the last generation.
- Surprise or difficulty: I predicted that the cars would leave the inside (E7); they did not. And
  Q's interval was [0, 0]: in 8 of 10 seeds both runs' validation pick is the very same network,
  found before the two runs parted, so that comparison had almost nothing to compare.
- Open question: if the score is not what limits the GA, is it how strictly it selects parents
  (L7.5) or how boldly it mutates them (L7.4)?

### 2026-12-25 — Limitation L6.6 — A second person, and smoother steering, as the human teacher
- Concept: a control arm. A new driver and a new steering feel arrived together; the same friend driving the same
  starts with the plain keys separates "the person" from "the steering".
- Key equation(s) in words: smooth steering moves the wheel w toward the key direction d by at most 0.1 a step,
  w ← w + clip(d − w, −0.1, +0.1). Three steps with the right key held give 0.1, 0.2, 0.3; released, 0.2, 0.1, 0.0.
- What we observed: the friend's clones never lapped the loop, with either steering, and scored below the first
  person's (Q 0.07 smooth, 0.05 plain, 0.16 first person). Smooth steering cut full lock from three quarters of the
  frames to half and helped the clone by only 0.022. With the expert's answers in the friend's own states, every seed
  lapped and Q rose to 0.76 and 0.68, as it did for the first person (0.69).
- Surprise or difficulty: I predicted the friend would teach better; the friend taught worse, so N1 and N4 failed. A
  smoother wheel changed the labels less than expected: people still hold a key to its end. In the browser test the
  checkbox follows the server's answer, so Playwright's check() raced it; clicking and then waiting fixed it.
- Open question: would a gamepad's analogue stick, which gives every steering value directly, finally let a person
  teach without the expert?

### 2026-12-25 — Limitations Phase 6 complete (tag `limitations-phase-6`)
- What was cleared: ✅ 9 · ◑ 1 (L6.4) · ✗ 0 · ⏸ 0. Recovery drives for the recorder (ADR-120); the
  expert relabelling someone else's drives (ADR-121); smooth steering for the keyboard (ADR-125, API
  v1.43); the database after a DAgger run; app launches on the server's datasets folder and browser
  tests for a clone and a DAgger run. Studies S5e, S5f (two parts), S5g, S5h and S5i (two parts).
- What was learned: what the copy lacked was in the lesson, not in copying. Rescues in the data
  lift a plain clone on unseen tight roads to DAgger's level (S5e); its collapse while the loss falls
  is mostly the throttle arriving too fast, softened by a small weight decay or a falling rate (S5g);
  a person's clone fails because of the keyboard's labels, not the person's line, and the expert's
  answers in the person's own states make it lap every time (S5i). DAgger beats cloning at equal
  steps and labels on ten roads, not on one (S5f part 2). "Two epochs after the first lap" holds on
  fresh seeds, but validation roads choose better (S5f part 1).
- Conclusions changed: "it knows only the teacher's states", "DAgger's extra labels bought nothing",
  "the loss misled" and "a poor teacher teaches poorly" are each narrowed or explained (a dated note
  in `FINAL.md`; the old text stays); S5a, S5b, S5c, S5d, S7 and S13 gained dated link lines only.
  8 of the 27 predictions failed and are reported.
- Open questions: L6.4's 2 seeds where only the pair of outputs is to blame; a control of short
  drives without trouble; a longer wait after the first lap on fresh seeds; DAgger with shorter
  rounds; an analogue teacher and more than two people.

### 2026-12-25 — Limitation L7.5 — Compare selection pressures, and watch diversity
- Concept: *exploration against exploitation* in evolution. Selection pressure (the best network's
  expected children per N picks) decides how fast the population copies what works; diversity
  says how much variety is left to choose from. *Genetic drift* is the part of the loss of variety
  that comes from luck in the draws, not from fitness.
- Key equation(s) in words: a tournament of k gives the best of N networks N (1 − (1 − 1/N)^k)
  copies: 1.98, 2.94 and 6.59 for k = 2, 3, 7 with N = 50. A tournament of 2 gives place r the
  chance (2 (N − r) − 1) / N², rank selection (s − 2 (s − 1) r / (N − 1)) / N; with s = 1 + (N − 1)/N
  = 1.98 the two lines are the same. With N = 4 both give 7/16, 5/16, 3/16, 1/16, but in 4 picks the
  tournament leaves the best without a child one time in ten, rank selection never. The half-life H
  is the first generation with diversity at most half of generation 1's: 7.64, 7.40, 7.06, 6.14,
  3.64 gives H = 5.
- What we observed (Study S6d, 30 new runs on ten roads beside S6b's): the half-life is 4.5
  generations with a tournament of 7, 7 with 3, 12.5 with 2 and 11.5 with rank 1.98; stricter
  selection also leaves a lower floor of diversity (0.39 against 0.75). Yet Q on the 40 test roads is
  0.79 to 0.82 in every arm, and no difference is clear. Every arm reaches its floor within the
  first 4 M of 40 M steps.
- Surprise or difficulty: I predicted that rank selection, with less luck in its draws, would keep
  variety longer (P4); it did not (+0.5 generations, interval ±3.5). With 96 picks a generation the
  tournament's luck averages out. Counted in environment steps rather than generations, even the
  half-lives move closer together, because early generations are cheap.
- Open question: the floor is set by mutation; does stronger mutation (L7.4) make selection
  strength matter, or does it just raise the floor?

### 2026-12-25 — Limitation L7.4 — Nudge each weight in proportion to its size, and re-tune the defaults
- Concept: *hyperparameter tuning* done honestly: choose on one set of seeds and on the validation
  roads, confirm on other seeds, judge on the test roads, which the choice never saw. The *winner's
  curse* is the lead a setting gets from luck among many tried; the confirmation measures it.
  *Relative mutation* lets each gene's nudge grow with the gene's own size.
- Key equation(s) in words: a mutated gene g gets the standard deviation σ_i = √(σ₀² + (r·g)²),
  σ₀ the smallest nudge and r the share of the gene's size; with σ₀ = 0.05 and r = 0.5, genes of 0,
  0.2 and −0.6 move with 0.05, 0.112 and 0.304. To compare it fairly with a fixed σ\*, r is set so
  that the median nudge is σ\*: r = √(σ\*² − σ₀²) / m, m the median gene size (0.211), so for
  σ\* = 0.4 and σ₀ = 0.05, r = 1.878.
- What we observed (Study S6e, 90 new runs on the ten training roads): tuning at 10 M steps put the
  default last of 14 (median V\* 0.752) and p = 0.05, σ = 0.4 first (1.000, tied with four others at
  the ceiling). Confirmed at 40 M steps on fresh seeds, it lifts Q on the 40 test roads from 0.802 to
  0.987 (+0.186 [+0.137, +0.229]), on every seed; every tuned run learns to finish all ten training
  starts, against 2 of 10 default runs. The relative rule drives as well (0.996), not clearly better
  (+0.007 [−0.014, +0.022]), and keeps the weights smaller.
- Surprise or difficulty: the size of the gain. Apart from S6b's ten training roads (+0.25), the
  GA's changes since S6 (fresh starts, the score, selection) moved Q by a few hundredths at most;
  the mutation size, never tuned since task 7.4, moved it by almost a fifth. The default nudge, 0.05 on weights of typical size
  0.2, was too small to explore.
- Open question: σ = 0.4 is the edge of the grid and the validation roads no longer separate the
  top settings; how strong can the nudge get, and would harder validation roads rank them? Do the
  earlier GA verdicts (against ES, NEAT, PPO, imitation) change with the tuned GA?

### 2026-12-25 — Limitation L7.7 — Race a generation on any road
- Concept: *generalisation, watched one network at a time.* The studies measure with one number
  (Q, average progress on 40 test roads) how well evolution's networks drive roads they never saw;
  racing a whole generation on such a road shows it car by car, with every car still coloured by
  its rank on the road it was trained on.
- Key equation(s) in words: a start is a share φ of the road plus a sideways offset d (and a turn θ
  for a fresh start), so on a road of length L it stands at s₀ = φ · L: start 3 of `configs/ga.yaml`
  (φ = 0.4, d = 0) is 292.3 m along the 730.7 m loop and 1,160.1 m along the 2,900.3 m Monza. The
  score there is the run's formula with that road's numbers, f = p + c (1 − t / T), T = 363 s on
  Monza: a car that finishes in 300 s gets 1 + (1 − 300/363) = 1.174.
- What we observed (`population.track`, api v1.44, ADR-127): car i drives exactly as network i
  alone on the new road, to the last digit, in tests on Monza (against `evaluate_genomes`), on the
  held-out `hairpins_01` (against each network alone) and with fresh starts; a planted bug that
  kept the loop's metres failed 4 tests. Three stored generations of seed 20 raced from start 1 on
  Monza: S8a's one-road GA, generation 50, finished 0 of 50 (every car crashed after about 530 m,
  all nearly alike); S13's ten-road GA, generation 16, finished 6 of 50 and its training order
  hardly carried over (rank correlation 0.10); S6e's tuned GA (p 0.05, σ 0.4), generation 62,
  finished 30 of 50 and kept its order (0.88).
- Surprise or difficulty: the one-road generation is not only bad on Monza but uniform: the five
  best at home end within 0.001 of each other there, because diversity collapsed long before
  generation 50 (S6d). The tuned generation is the first whose ranking at home predicts its
  ranking away.
- Open question: which corners of Monza end the drives of the S13 and S8a generations, and do the
  tuned GA's 20 non-finishers fail at the same one?

### 2026-12-25 — Limitation L7.8 — Ancestry: load only what is needed; draw mutated biases
- Concept: *constant memory by streaming.* Tracing a line of descent back needs only two
  photographs at a time, the network and its parent; the old walk opened the whole album first.
- Key equation(s) in words: one generation's genomes take N × P × 8 bytes (50 × 434 × 8 = 0.17 MB);
  holding two of them is 0.35 MB whatever the generation, where holding all 62 of S6e's tuned run
  took 10.8 MB. A bias's ring is drawn like a weight's line with the same change c = nudge / largest
  nudge: width 0.6 + 3.7·|c| px, strength 0.15 + 0.85·|c|, so a bias nudged −0.1 when the largest
  nudge is 0.2 gets an orange ring 2.45 px wide at 0.575.
- What we observed: the line files, not the genomes, were most of the memory: on the 304-generation
  run about 16 MB of one request was the parsed lineage file, even for generation 1. Read from the
  end, one request needs 0.67 MB for generation 76 and 0.76 MB for 304 (21.7 and 37.9 MB before);
  what still grows is the answer, about 1.5 kB a step. Old and new walks agree on all 81,200 steps
  of 317 runs. The test that the walk holds two matrices failed at first: the loop's own variables
  kept the previous generation alive while the next one loaded, three at once for a moment.
- Surprise or difficulty: the bias nudges had been sent to the browser since task 7.8 and never
  drawn, so the phase Brief's expected API change was not needed. In the screenshot a child of
  generation 2 shows one orange ring: its only mutated bias, nudged −0.0641 from 0.
- Open question: none for the walk; the rings make it possible to ask whether mutations of biases
  or of weights more often make a child better than its parents.

### 2026-12-25 — Limitations phase 7 complete — the genetic algorithm
- Result: ✅ 8 of 8 (L7.1–L7.8), four new studies (S6b in two parts, S6c, S6d, S6e), ADR-122 to
  ADR-128, api v1.44; 3 of the 19 predictions written before the runs failed.
- What changed: where the GA is scored and how far its children move decide how well it drives
  unseen roads. Ten training roads raise Q on the 40 test roads from 0.555 to 0.802; tuned mutation
  (p 0.05, σ 0.4, `configs/ga_tuned.yaml`) raises it to 0.987. Fresh starts, a score without the
  inside-line shortcut and the strictness of parent choice changed little. Scoring is 1.6 times
  faster, a generation races on any road, and the ancestry's memory no longer grows with the run.
- Open: the earlier comparisons of the GA with other methods used its default nudge; σ 0.4 is at
  the edge of the tuning grid. (Only 2 of 10 default ten-road runs ever finish all ten training
  starts, but every tuned run does, within 2–14 M steps: S6e.) Kept in `docs/OPEN_QUESTIONS.md`.

### 2026-12-26 — Limitation L8.2 — The same exam schedule for every method
- Concept: *the number of chances is part of a selection rule.* An archer who may keep the best of
  109 arrows usually beats one who keeps the best of 11, even at equal skill; a fair contest gives
  both ten arrows at the same moments of their practice.
- Key equation(s) in words: with U a run's last examined unit and K = 10, the targets are
  t_j = U^(j/9), evenly spaced on a log scale from 1 to U, and each takes the free examined unit
  nearest to it on that scale. Imitation examined every epoch to 300 keeps epochs 1, 2, 4, 7, 13,
  24, 45, 84, 159 and 300; a run with ten or fewer examined units from 1 on keeps them all.
- What we observed: on S7's 40 stored runs every run now has exactly 10 chances (before: a median
  of 109 for imitation, 11 for DAgger, 29.5 for the GA, 19 for random search). The training rule
  still picks the same checkpoint in 28 of 40 runs; where it moves, it moves a little later,
  because the first lapping checkpoint is not always among the ten.
- Surprise or difficulty: the full suite caught five old tests that pinned the api version; and
  the browser test showed that a note added to a table cell breaks any test that reads the cell's
  whole text, so the note went into its own element.
- Open question: whether giving every method the same chances changes any verdict is L8.1's
  question (Study S7b uses it as its primary rule).

### 2026-12-26 — Limitation L8.1 — Study S7b: imitation against evolution again, on ten roads
- Concept: *a comparison is only as good as its weakest part.* S7 had one training road, a rule
  that stopped at the first lap and ten seeds; each could hide a difference or invent one. S7b
  changed all three at once (ten roads, choosing on validation roads with the same ten chances,
  twenty seeds) and kept everything else, so the answer belongs to the question, not to the setup.
- Key equation(s) in words: Q is a network's average progress on 40 roads it never saw; an arm's
  difference is median(a) − median(b) over its 20 seeds, called clear when two bootstrap 95 %
  intervals (seeds drawn again; seeds and roads drawn again) both leave out 0. DAgger 0.982 against
  the GA's 0.799 gives +0.182, intervals [0.135, 0.203] and [0.121, 0.224]: clear.
- What we observed: every prediction came out as written. DAgger is clearly the most general
  driver (Q 0.98, 0.96 on tight roads, 0.59 on real circuits) from 207 thousand car-steps of
  experience, 0.5 % of the GA's. Plain imitation is clearly *less* general than the GA (−0.110):
  1.000 on gentle roads, 0.379 on tight ones. The GA and random search still do not differ. No seed
  of either teacher arm fell far below its arm (S7's two groups are gone). The same ten chances
  changed nothing measurable (paired change 0 in three arms, −0.005 in the GA) and cut imitation's
  cost of choosing from 2.74 M to 0.52 M car-steps.
- Surprise or difficulty: the validation step first failed in its worker processes, because S13's
  job function belongs to a script loaded by path, which a worker cannot find by name; a one-line
  wrapper in S7b's own module fixed it (S5e had met the same problem). The failure replay shows
  the clone steering the opposite way from the expert in a 13 m bend it had never seen.
- Open question: is the teacher's edge DAgger's labels or its wide collection starts? S5e's
  rescue lessons came close on one band; S7b did not separate the two.

### 2026-12-26 — Limitation L8.3 — Compare methods by study, with uncertainty ranges
- Concept: *an interval says how far a median could move with other seeds.* The bootstrap treats
  the seeds we have as the whole world, draws as many from them again with replacement 10,000
  times, and reports where the middle 95 % of the medians fall. A difference whose interval leaves
  out 0 would very likely survive other seeds.
- Key equation(s) in words: an arm's difference from the reference is median(arm) − median(reference)
  over their seeds, each side drawn on its own (unpaired). On S7's runs at the training rule the
  app gives imitation − GA = +0.273, interval [−0.060, 0.633], and GA − random search = +0.071,
  [−0.020, 0.166]: to the last digit S7's G1 and G4, so both "not clear".
- What we observed: "Tick a study…" replaces 40 or 80 ticks with one choice and groups the runs by
  arm. The bootstrap depends on the order of its values, so the app first puts each group's runs
  in seed order; with the runs fed in reverse it still gives the study's numbers.
- Surprise or difficulty: the first idea, sorting the values, would also have made the intervals
  independent of the order, but would have given numbers different from the study scripts', which
  list seeds in order. Ordering by seed keeps both properties.
- Open question: studies whose arms share seeds and start networks (S13, S2e) report paired
  intervals, narrower than the app's unpaired ones; the app cannot know which pairing a study
  meant without a field in the run's metadata.

### 2026-12-26 — Limitations phase 8 complete — imitation against evolution
- Result: ✅ 3 of 3 (L8.1–L8.3), one new study (S7b, 80 runs), ADR-129 and ADR-130, api v1.46;
  all 10 predictions written before the runs came out as expected.
- What changed: S7's open question has an answer. On ten training roads, with each network picked
  on validation roads among the same ten chances and with 20 seeds, DAgger is clearly the most
  general driver (median Q 0.982 on 40 unseen roads, +0.182 over the GA), and plain imitation is
  clearly less general than the GA (−0.110), perfect on gentle roads and the weakest on tight ones.
  S7's two groups of seeds are gone, and the number of chances to be picked hardly mattered. Compare
  methods now ticks a whole study by arm and shows every median's and difference's 95 % interval.
- Open: whether DAgger's edge is its labels or its wide collection starts; paired intervals in the
  app; studies with more than six arms.

### 2026-12-26 — Limitation L9.7 — Correct one sentence in S8b
- What I did: S8b's failure walk-through said the expert "steers more to the left (+0.29 against
  +0.12)". A positive steer turns right (ARCHITECTURE §6), so a dated correction now sits under
  that sentence. The sentence and every number stay, as the rule for old studies requires.
- What I learned: a sign convention is easy to misread when the story ("the car leaves on the
  left") pulls the other way. The expert steers right, away from the left edge the car drifts
  towards; the network also steers right, only less.
- Check: `scripts/final_report.py --check` still agrees with the results files.

### 2026-12-26 — Limitation L9.4 — Keep ES's best centre, and examine the last update
- What I did: ES got two switches, both off by default (ADR-131). `rewind_after: k` sends the
  centre, and Adam's memory with it, back to the best centre after k generations without a better
  one. `examine_final` adds a closing unit that only scores the network the last step made, so it
  becomes the run's last checkpoint and gets an exam.
- What I learned: going back means taking the optimizer's memory back too. Adam's moments and step
  count decide how far the next step goes, so a position from generation 2 with a memory from
  generation 5 would be a state the run never had. The noise generator is not rewound, so the run
  tries new directions from the old place instead of repeating its mistake.
- Check: the planted example (rewinds at generations 5 and 8 with k = 3); S8a's seed-20 runs
  retrain the same with both switches off; full suite 3,713 passed.

### 2026-12-26 — Limitation L9.1 — Repeat S8a and S8b on roads a minimal network cannot lap
- What I did: Study S8c trained ES (with and without the rewind), NEAT (with and without growth)
  and the small GA on the ten training roads at 40 M, seeds 20-29, beside S6b's large GA, and
  scored each validation pick on the 40 test roads and the 23 circuits.
- What I learned: the ten roads did not make a minimal network fail. NEAT without growth and the
  7 x 2 GA finish all ten, so growth still has nothing to buy, even though NEAT grows a hidden
  neuron in every seed. ES's lead over the GA grows from the loop to the ten roads (+0.19 Q), most
  of it on the tight roads. The rewind at k = 10 almost never fires: ES keeps improving.
- Check: 4 helper tests pass; `final_report.py --check` passes; predictions P2, P3 hold, P0, P1,
  P4 do not.

### 2026-12-26 — Limitation L9.5 — Test whether networks that survive small nudges also generalise
- What I did: Study S8d nudged each picked network of S8a and S8c 20 times (the same 20 random
  directions for every network of a size, step 0.05) and measured how much its training fitness
  falls on average, D. Then it ranked D against Q, the progress on the 40 unseen test roads.
- What I learned: flat networks (small D) do drive unseen roads better (Spearman ρ −0.78), and
  ES finds flatter networks than the GA on one road and on ten. The pooled number mixes road sets,
  so I checked inside each study: the link stays (−0.53, −0.65). Among ten GA networks of one
  road it vanishes into noise, so "flatness causes generalisation" is supported across methods,
  not yet within one.
- Check: F1-F3 hold; `final_report.py --check` passes.

### 2026-12-26 — Limitation L9.2 — Tune NEAT's species settings and test 150 genomes
- What I did: Study S8e trained NEAT with eight species settings, five seeds each, for 10 M steps
  on the ten training roads, and scored each run's validation pick on the 8 validation roads.
- What I learned: the shipped settings already score V = 1.00, so nothing can beat them by the
  margin; tuning needs a task with room above the default. A bigger population is worse at the
  same budget, because 150 genomes buy a third as many generations. The threshold's swing that
  S8b saw over 40 M is only half visible in 10 M: it falls to its floor and starts back up.
- Check: N1-N2 do not hold, N3 untested (default kept); full suite 3,717 passed, 1 skipped.

### 2026-12-26 — Limitation L9.6 — Evolution views for ES and NEAT, and what-if for NEAT
- What I did: the what-if question ("what would this car's network do if input k were x?") now
  works for a NEAT network: Python runs the DAG on the changed observation and sends its trace,
  its explanation and its outputs, with the straight-line guess from the DAG's exact sensitivity.
  The Timeline of an ES or NEAT run now also draws its whole population per generation (best,
  quartiles, worst, and the heat map), read from the fitness lines both methods always stored.
- What I learned: a view is cheap when the data is already on disk and impossible when it is not.
  The charts needed no retraining; racing an ES generation would need the 50 nudged networks,
  which ES throws away each generation (only the centre survives), and NEAT keeps only its
  champion's genome. So those views stay GA-only.
- Check: server tests (`test_dag_view.py`, `test_evolution_api.py`), web unit tests and the NEAT
  browser spec.

### 2026-12-26 — Limitation L9.3 — Tune ES with more seeds, combined settings and weight decay
- What I did: Study S8f tried nine pairs of ES's noise scale σ and Adam's rate η, plus two
  strengths of weight decay, five seeds each, for 10 M steps on the ten training roads, and chose
  on the validation roads. The winner then trained on ten fresh seeds beside S13's ES.
- What I learned: σ 0.1, η 0.1 beat the pilot's 0.05, 0.05 clearly in tuning, mostly because a
  bigger nudge gets a stalled start moving: when every nudge scores the same, the ranks point
  nowhere, and only a nudge big enough to make some car move gives ES a direction. On fresh seeds
  the gain was not clear: one seed stalled even with the bigger nudges. Weight decay helped too,
  which I had not expected.
- Check: T1 holds, T2 and T3 do not; full suite 3,719 passed, 1 skipped (after one test changed
  for L9.6); `final_report.py --check` passes.

### 2026-12-26 — Limitations phase 9 complete — advanced evolution
- What the phase did: seven tasks, ✅ 6 · ◑ 1. A sign corrected in S8b (L9.7); ES can rewind to its
  best centre and examine its last step (L9.4, ADR-131); S8a and S8b repeated on ten roads (S8c,
  L9.1); flatness tested against generality (S8d, L9.5); NEAT's species settings tuned (S8e, L9.2);
  ES's σ, η and weight decay tuned (S8f, L9.3); what-if for NEAT and population charts for ES and
  NEAT (L9.6, ADR-132, api v1.47), with racing their generations and ancestry still GA-only.
- What I learned: ES's lead in generality over the GA is real and grows on ten roads, and it comes
  with flatter networks. Growth and tuning both ran into the same wall: the ten roads are easy
  enough that a network with no hidden neuron, or the default settings, already score at the top.
  A harder road set is what the next evolution questions need.

### 2026-12-26 — Limitation L10.1a — Shrink the driver's noise to zero by the end of training
- What I did: an option `policy.shrink` (ADR-133) lets the ceiling on the RL policy's σ fall from
  1 at half the budget to 0.01 at 90 % of it, by the same factor for every equal step. σ stays
  learned underneath. Study S9b part 1 trained S9's default PPO with it on seeds 10–19 and paired
  each run with S9's stored run of the same seed. Every run was identical to its twin, update for
  update, until the shrink began.
- What I learned: annealing the noise makes the exam's driver the practised driver: at the end
  both drivers finish the same share in all 10 seeds, where S9's default had 0.00 against 0.89.
  The exam's score rose in 5 seeds, fell in 1 and could not move in 4, so the median gain is not
  clear on 10 pairs. The surprise is the unseen tracks: the annealed checkpoints finish a median
  75 % of the held-out exam drives, against 0 % without the shrink, though that was not predicted.
  One run fell apart once σ dropped below about 0.013. A very small σ is not free: PPO's
  probability ratios become very sensitive, which may be why.
- Check: S1 and S3 hold, S2 does not; the twin check passes for all 10 seeds; analysis twice,
  byte-identical; full suite 3,749 passed, 1 skipped; `final_report.py --check` and `nd db check`
  pass.

### 2026-12-26 — Limitation L10.1b — Report both drivers: a noisy exam card and a replay with noise
- What I did: an RL checkpoint now has two exam cards (ADR-134). The usual one drives the mean
  network; the new *noisy card* (`noisy_exams/`) drives the policy as it trained, a = clip(μ + σε),
  with σ of the checkpoint's update and nudges from a generator fixed by the run's seed, the
  checkpoint and the track. The runner writes it at every examined RL checkpoint, `nd exam --noisy`
  adds it to old runs, Compare methods shows it as a labelled second row and the Timeline has a
  "Driver: mean / with its noise" switch that also replays the policy with its noise.
- What I learned: a random driver can still have an exact, checkable card if its randomness is
  seeded; S9's own generator names made every stored S9 number a card, so the check could be
  "equal to the last digit" instead of "about the same". Making the noisy driver a kind of
  `MLPPolicy` meant every live view worked with it unchanged. And the two drivers really are
  different drivers: S9's default seed 10 at its last checkpoint finishes 0 of 10 training starts
  without noise and 10 of 10 with it.
- Check: six S9 checkpoints reproduce S9's first repeat exactly and drive bit for bit as S9's
  original code; an S9 run retrained for 6 units equals the stored one, mean cards byte-identical;
  the replay with noise ends every car as its card says; full suite 3,763 passed, 1 skipped, 1
  failed (a test that expected the old echo without `noisy`, updated; `--lf` passes); web 419 unit
  tests, 27 browser tests.

### 2026-12-26 — Limitation L10.6 — Try a driver whose random actions stay in range
- What I did: `policy.squash` (ADR-135) moves PPO's random nudge before the network's tanh: the
  draw is u = z + σε and the car drives tanh u, so no action is ever clipped. The log-probability
  gets the change-of-variables term −ln(1 − tanh² u), checked against PyTorch. Study S9b part 2
  ran it on S9's default, seeds 10–19, each paired with S9's stored run of the same seed.
- What I learned: the twins clipped a real share of their draws (8.8 % in update 1, 13 % of the
  throttle draws at the end), and squashing removed all of it, yet PPO did not learn to finish
  sooner (log10 E_fin −0.01 [−1.05, +0.30]: Q1 fails) and laps just as fast (Q2 holds). The
  noisy driver finished every start in 9 seeds against 4, but 10 pairs cannot call that clear.
  The one seed that failed (19) failed by standing still, S9's trap, and two twins that were
  trapped learned when squashed: the trap seems to depend on early luck more than on clipping.
- Check: configs, first networks byte-identical to the twins', no action outside [−1, 1], the
  twin's noisy drives again equal to S9's, the database; the analysis twice, byte-identical.

### 2026-12-26 — Limitation L10.2 — A crash penalty that starts at 0 and grows
- What I did: `reward.crash_growth` (ADR-136) sets the crash fine to C·min(1, p/p_g) before each
  update, p the share of the budget used. Study S9b part 3 ran S9's default with p_g 0.3, seeds
  10–19, beside S9's `default` (fine 5 from the start) and `no_crash_penalty` (no fine), with
  predictions written first.
- What I learned: update 1 (fine 0) equalled the no-fine run's update 1 in every number, a clean
  check that the fine changes the scoring and not the driving. The standing-still trap vanished:
  no seed stood still in more than 4.5 % of its updates, and S9's example seed 12 learned. But two
  seeds (11, 14) got going and then got stuck crashing, with σ on its floor, so "every seed learns
  to finish" (W4) failed, and by the rule written first the explanation counts as refuted for
  this schedule. Predictions written first can fail for a reason the prediction did not foresee;
  the post hoc reading has to stay labelled as such.
- Check: configs, update 1 against both twins, the twin's noisy drives again, the database; the
  analysis twice, byte-identical; 17 new tests.

### 2026-12-26 — Limitation L10.4 — Reward time instead of centreline progress
- What I did: `reward.finish_bonus` (ADR-137) adds β·k·n·L·(1 − t/T) in the step a car finishes.
  Study S9b part 4 ran it with β 1 on S9's γ 0.999 config, seeds 10–19, each paired with S9's
  stored γ 0.999 run, with predictions written first.
- What I learned: a reward that changes only at the finish gives an exact check for free: every
  run equalled its twin until the twin first finished, and the two runs that never finished
  equalled their twins all the way. The bonus bought speed (−1.21 s a lap, faster in 8 of 8
  seeds, R3 holds) but not a racing line: one seed drove wide, inside, wide, and it was the
  slowest (R4 fails); the cut did not change clearly (R5 fails). On this loop the inside line is
  about as fast, so paying for time has no reason to prefer a racing line.
- Check: configs, equality with the twins until their first finish, the twin's noisy drives
  again, the database; the analysis twice, byte-identical; 5 new tests.

### 2026-12-27 — Limitation L10.5 — Tune PPO and the critic
- What I did: Study S9c trained PPO on the ten training roads with eleven settings, each changing
  one thing from the default (η, σ floor, entropy, λ, ε, epochs, critic η, and S9b's finishing
  bonus with γ 0.999), seeds 40–44, 10 M steps, 55 runs, and picked each run's network on the
  validation roads, with a rule and predictions written first.
- What I learned: the default stays, and not because it beat the others. All five default runs
  finish every validation drive (V 1.000), and so does the median run of nine other settings. A
  score at its ceiling cannot rank anything; only the bad seeds hint at a difference (η 10⁻³,
  c_H 0.003, λ 0.9, ε 0.1 and critic η 10⁻³ each lose one to three seeds, the default none), and
  five seeds are too few to call that. Choosing the measure is part of tuning: once the method
  solves the validation set, the set has to get harder or the measure finer (lap time).
- Check: every config against its twin, the σ-floor runs equal to the default until σ first
  drops below 0.1; the analysis twice, byte-identical.

### 2026-12-27 — Limitation L10.7 — More seeds and more centring strengths for S9
- What I did: Study S9d trained 60 PPO runs on `train_loop_01` (S9's `centring` and `gamma_095`
  on seeds 20–29, centring strengths 0.003 and 0.03 on seeds 10–29), reused S10's PPO runs as
  S9's default for seeds 20–29 and the GA of S7 and S8a, and judged S9's W2, R2, Y1 and L1 on 20
  seeds, plus two new predictions about the strength, written first.
- What I learned: doubling the seeds settled all four. W2 and R2 went from 5 pairs to 13, Y1's
  interval moved clear of 0, and L1, PPO's first lap against the GA's, went from unsettled to a
  factor of about 7 in PPO's favour. A stronger penalty is not "more of the same": at b 0.03 only
  1 seed of 20 learned to finish, so the prediction about the line (B1) could not even be
  measured. A penalty that shapes the line also changes whether anything is learned.
- Check: S10's default configs equal S9's apart from the tag, the expert's line equal to S9's;
  the analysis twice, byte-identical.

### 2026-12-27 — Limitations phase 10 complete — reinforcement learning
- What the phase did: eight tasks, ✅ 8. PPO on several roads was already cleared by S13 (L10.3).
  The noise shrinks by the end of training (L10.1a, ADR-133). Every RL checkpoint gets a noisy
  exam card and a replay with noise (L10.1b, ADR-134). Squashed noise keeps every action in
  range (L10.6, ADR-135). A crash fine can grow from 0 (L10.2, ADR-136). A bonus pays for
  finishing sooner (L10.4, ADR-137). PPO was tuned on ten roads (S9c, L10.5), and S9 was
  repeated with 20 seeds and three centring strengths (S9d, L10.7). Study S9b holds four of
  these as parts, each paired with S9's stored runs.
- What I learned: in RL the reward and the noise are part of what the learner learns. Each fix
  here worked on its own target and showed its own cost. The shrink matched the exam's driver to
  the practised one, but one seed fell apart at a tiny σ. The growing fine ended standing still,
  but two seeds got stuck crashing. The time bonus bought speed, but not a racing line. A strong
  centring penalty stopped learning altogether. More seeds settled S9's narrow verdicts and PPO
  against the GA. The validation roads are now too easy to tune PPO on.

### 2026-12-27 — Limitation L11.6 — Keep the starting network inside the fine-tuned run
- What I did: a GA or PPO run that starts from another run's network now copies that checkpoint
  file, byte for byte, into its own folder as `pretrained.npz` (ADR-138). `nd resume` builds the
  learner from the copy after checking its checksum against the one the config already pinned,
  so the first run may be deleted or moved. Runs without the copy resume from the first run as
  before.
- What I learned: a run folder is only a master record if it holds what it needs, not just a
  pointer. Copying the *bytes* rather than re-saving the network means the copy inherits the
  checksum the config already records, so no new field and no version change were needed. The
  check "killed, first run moved away, resumed, equal to an uninterrupted run" is the same
  file-by-file comparison the reproducibility record uses.
- Check: a real `nd train` of `configs/ppo_finetune.yaml` killed by its process id after 3 of
  8 updates, its imitation run moved out, `nd resume`: 0 differences in 37 files against the
  uninterrupted run; tests for both methods; full suite 3,821 passed.

### 2026-12-27 — Limitation L11.5 — Compare methods counts both stages' cost
- What I did: Compare methods now reads where a run's network came from: a fine-tuned run's
  `meta.json` (`pretrained.cost`, `selection_steps`) or the trained network that recorded a
  student's dataset. By default it adds that first stage's steps, frames and queries to every
  budget of the second run, and its selection steps to S; a switch, "Second stage only", shows
  the run's own part as before, and the budget table shows the first stage on its own line
  (ADR-139, api v1.49). One rule decides whose cost counts (`distill.paying_teacher`), shared
  with `total_experience`.
- What I learned: a record can be complete and still understated by the tool that reads it: the
  cost was in every hybrid's folder since task 11.2, but only S10's own script added it. Adding
  at read time keeps the run's records as they are, so both views stay available. Two numbers
  differ from S10 on purpose, and both come from what was recorded: the GA → PPO pin really read
  all of S8a's 40 M-step checkpoints (S10 counted those within 10 M), and a student's teacher
  that a script chose and then named carries no selection steps. And adding a first stage that
  differs per seed can leave a group without any budget the seeds share (S10's students on
  environment steps), which the existing "no curve" rule already covers.
- Check: for all 40 S10 hybrid runs, Compare's environment steps plus frames equal S10's X at
  every checkpoint S10 read (`tests/experiment/test_compare_s10.py`, 82 tests); runs without a
  first stage compare exactly as before; the Compare browser tests (10) and web unit tests (422)
  pass; full Python suite 3,916 passed, 1 skipped.

### 2026-12-27 — Limitation L11.1 — Fine-tune without forgetting: rehearsal or broader practice
- What I did: PPO can now keep the expert's frames in its loss while it fine-tunes
  (`ppo.keep_frames`, ADR-140): at every minibatch step it also draws 256 frames of a pinned
  dataset and pulls the actor toward the expert's answers with weight λ, off by default and
  identical to plain PPO at λ 0. Study S10b part 1 tried the two textbook cures for S10's
  imitation → PPO forgetting on seeds 20–29 at 10 M: rehearsal (S10's own runs again with the
  frames kept, λ 0.1 from a pilot) and broader practice (S13's ten-road imitation networks handed
  to PPO on the ten training roads).
- What I learned: broader practice cured it outright. On ten roads PPO's fastest checkpoint
  finished every test road in every seed (Q 0.700 → 1.000, circuits 0.329 → 0.935) at a lap as
  fast as the one-road run's, and its fastest and last checkpoints were the same network in 9 of
  10 seeds: when the reward pays for many roads, getting faster and getting more general point the
  same way. Rehearsal did not, at the weight the pilot allowed: a pull weak enough to cost at most
  0.5 s of lap (λ 0.1) left the fast pick as forgetful as before, and the pulls that held the
  validation roads (λ 1, 10) cost about 2 s. On one road the two goals still pull apart, and the
  frames only decide where along that line the run ends. The pilot's rule had to fall back, which
  a rule written first is for. Two smaller lessons: the validation pick cannot choose among
  networks that all score V 1.00, so it takes the earliest and the weakest; and a script that
  loads another script by path must hand its worker pool a function of its own, or pickling
  fails after hours of training.
- Check: λ 0 repeats S10's seed-20 twin in all 35 numbers of each of its first 3 updates; every
  built-in check of S10b passed; a second analysis gave the same bytes; `nd db check` matches;
  12 new unit tests (the worked example, finite differences, λ 0 equals plain PPO, resume);
  full Python suite 3,928 passed, 1 skipped.

### 2026-12-28 — Limitation L11.2 — Why PPO loses an evolved driver, and a gentler second stage
- What I did: PPO can now let its critic learn alone for its first k updates while the actor and
  its spread wait (`ppo.critic_warmup`, ADR-141), off by default and identical to plain PPO at 0.
  Study S10b part 2 tested three suspects for why PPO keeps an imitation network but loses an
  evolved one, on S10's 20 hand-overs, seeds 20–29. First without training anything, it measured
  how each hand-over drives under practice noise and how often it survives random weight changes
  the size of PPO's first steps. Then it trained both PPO hybrids again with less noise (σ₀ 0.1)
  or a critic warmed up for 5 updates (40 runs).
- What I learned: none of the three suspects explains it, and that is the useful part. At PPO's
  noise σ 0.5 neither kind of hand-over finishes a single start, so practice noise hits both alike;
  a random step of PPO's size breaks both about equally (68 % and 79 % of the starts); PPO steps
  both as far; and a critic that has watched the evolved driver for five updates does not stop the
  loss, which in the replayed seed came within three actor updates. What differs must be the
  *direction* PPO's gradient takes from crashed practice drives, which this study did not measure.
  Less noise was worse, not gentler: it made both hybrids reach a 30 s lap more than ten times
  later. The warmed-up critic was a small gain for GA → PPO on the validation roads (V̄ 0.679 →
  0.739), enough for S9c's tuning rule, so it ships as `configs/ppo_evolved_tuned.yaml`, but not a
  cure and not a clear gain on the test roads. A study whose three predictions all fail still
  narrows the question. Two smaller lessons: a long run that shares the machine with others runs
  slower than its twin did alone (34 against 27 min a run), so a time estimate should be scaled by
  the load; and another session working in the same folder means the full suite should run in a
  clean worktree of the commit, not on a tree holding someone else's half-finished code.
- Check: the dry check (k 0 repeats S10's GA → PPO seed-20 twin for 3 updates; with k 5 update 1's
  rollout and critic equal the twin's and the actor is unchanged for 5 updates); the noisy drives
  repeat part 1's stored noisy card in all 10 episodes; every built-in check of part 2 passed; a
  second analysis gave the same bytes; `nd db check` matches; 12 new unit tests; full Python suite
  3,857 passed, 84 skipped in a clean worktree of the study-script commit, and the 115 tests in the
  three files that need `runs/` or `data/` passed with them linked.

### 2026-12-28 — Limitation L11.3 — Evolve, then refine, where PPO fails alone
- What I did: the RL reward can now pay only for finishing (`reward.finish_only`, ADR-142): a car
  finishing at t s earns B·(1 − t/T) in that step and every other step earns 0, crashes too. Study
  S10b part 3 trained PPO from random weights and S10's GA → PPO again under it (γ 0.999, seeds
  20–29, 20 runs paired with S10's), the hybrid with the noise and warm-up that L11.2 measured an
  evolved driver needs to be paid at all (σ₀ 0.1, 5 critic-only updates).
- What I learned: a sparse reward is where a head start pays, but not by itself. All 10 hybrids
  learned from finishes and 8 of 10 ended clearly faster than the network they were handed
  (−3.6 s); the 2 that did not were the hand-overs that crash every practice drive even at σ 0.1,
  so their reward never spoke, exactly as L11.2's noise drives predicted. PPO alone was weaker than
  "fails by construction" assumed: in 1 seed of 10 a near-random network reached the line now and
  then, and from there PPO learned a faster lap than any hybrid. In another, the network drifted,
  unpaid, through a version that finished the exam: with every reward 0 PPO's pushes favour no
  action, yet they still move the weights. The hybrid was not clearly faster than evolution alone
  at the same budget (−0.7 s, interval across 0). Evolve-then-refine helps the second stage start,
  not the final lap, and it needs the handed-over driver to survive the second stage's noise.
- Check: 9 new unit tests (the worked example 50.9 at 60 s; only finishing steps pay in real
  drives; the refusals; PPO from random weights earns exactly 0); the dry check (update 1 drives as
  its twin's, every return 0); every built-in check passed; a second analysis gave the same bytes;
  `nd db check` matches (1,792 runs); full Python suite 3,951 passed, 1 skipped.

### 2026-12-28 — Limitation L11.4 — Why the expert is harder to copy than a network
- What I did: Study S10b part 4 kept the expert's 39,338 recorded states and changed only who
  labels them: the expert, the expert with a soft pedal (never full throttle or full brake), S10's
  GA network of each seed, and that network with a sharp pedal (as often at full as the expert,
  32 %). 40 clones of 100 epochs, seeds 20–29. For each labelling I measured the clones' unexplained
  share U on held-back drives, and a label floor: how well the average of the 5 nearest training
  frames answers, an estimate of what the 7 sensor numbers cannot tell.
- What I learned: neither suspected cause explains the gap. A sharp pedal is not what makes the
  expert hard: the sharpened GA network's clones still copy it to 0.08 %, against the expert's
  7.7 %. Softening the expert even made its clones worse in relative terms (10.0 %), because U is a
  share: the soft throttle varies 21 times less, and what is left is the part that follows the
  expert's target speed. Hidden information is small: the floor is about 1 %. So most of what the
  expert's clones miss could be learned from what they see, but is not, in 100 epochs of a
  [7, 16, 16, 2] network. The GA teacher is easy because it *is* such a network; the expert's
  curvature-ahead plan is not. A floor from nearest neighbours is a ceiling, not a floor: for the
  GA teachers it read 0.3 % while their clones reached 0.01 %.
- Check: every built-in check passed (the expert relabels its own states exactly; U recomputed
  from stored networks equals the metrics; configs differ from S10's only as allowed; each seed's
  clones held back the same drives; the database lists all 40); a second analysis gave the same
  bytes; `nd db check` matches (1,832 runs); full Python suite 3,951 passed, 1 skipped.

### 2026-12-28 — Limitations phase 11 complete — hybrids
- What the phase did: six tasks, ✅ 6. A fine-tuned run keeps the network it started from
  (L11.6, ADR-138), and Compare methods counts both stages of a hybrid (L11.5, ADR-139). Study
  S10b, in four parts paired with S10's runs, tested two cures for forgetting (L11.1, ADR-140),
  three suspects for why PPO loses an evolved driver and a gentler second stage (L11.2, ADR-141),
  evolve-then-refine under a reward paid only for finishing (L11.3, ADR-142), and the two
  suspected reasons the expert is harder to copy (L11.4).
- What I learned: a second stage keeps what its feedback asks about. Asking about ten roads
  instead of one was a full cure; rehearsing the teacher's frames was not, at any weight that left
  the lap fast. Ruling suspects out is progress too: noise, a knife-edge and a fresh critic do not
  explain why PPO loses evolved skill, and a sharp pedal and hidden information do not explain why
  the expert is hard to copy. A sparse reward showed where a head start pays (the evolved driver
  lets PPO hear the reward at once) and where it does not (it still did not beat evolution alone).
  A network teacher is easy to copy because it has its student's own shape.

### 2026-12-28 — Limitation L12.3 — Tune the GA and PPO for generality
- What I did: nothing new was built or run. The row asked for the GA and PPO to be tuned with
  settings chosen on validation roads. Studies S6e (GA) and S9c (PPO) already did exactly that, so
  the row was recorded as cleared by later work, with their numbers checked against the studies.
- What I learned: tuning on the right roads changed the GA a great deal (Q on the test roads 0.802
  → 0.987 with stronger mutation), and PPO not at all, because its default already finishes every
  validation drive. A score at its ceiling cannot rank settings: the validation roads are now too
  easy to tune PPO on.

### 2026-12-28 — Limitation L12.9 — Record the BLAS thread count in every run folder
- What I did: every new run folder's `meta.json` now says how many threads NumPy's matrix library
  used (`threads`, ADR-143): the three variables that set it, the processors, the library itself
  read with `threadpoolctl`, and the count in use. A resumed run adds its own record. The
  reproduction script now repeats a run with the setting its record names, and keeps its hand-made
  list only for runs made before.
- What I learned: a sum split between threads is added in a different order, and floating-point
  addition is not associative, so the last bit moves. A 3-epoch imitation run on the default 12
  threads, made again from its own record, was identical; made again on one thread it differed in
  the last of 16 digits of one validation loss. Nothing a study reads changes, but a bit-for-bit
  claim needs the setting written down where the run is, not in a script that knows the studies.
  The library's record includes its file path, which can contain a user name, so it is left out.
- Check: 10 new tests (the record, the setting from a record, resume, one thread against the
  default in child processes, the retraining rule); the imitation check above; full Python suite
  3,961 passed, 1 skipped.

### 2026-12-28 — Limitation L12.11 — Final report check: counts too, and each number at its place
- What I did: every number in the final report's prose now has a registered place. Each quote
  in `final_report.py` names its value, the study sentence it comes from, and a few words of
  FINAL.md around it. The check reads the prose with line breaks made spaces, finds every decimal
  and every count ("79 of 90", "79 networks"), and asks whether a place registered for that value
  covers it. A value used in two sentences, such as 0.56 (once from S7, once from S11), has two
  entries.
- What I learned: checking a value only by whether it exists anywhere is weak. 0.56 registered
  once let any later 0.56 pass. Tying each number to its place turns the check into a map of the
  report: each number in the report points to the sentence in a study it came from. Counts needed
  one twist: "79 networks" in FINAL.md comes from S12's "the 79 of 90 networks", so for counts the
  study's words must hold each number, not the same phrase.
- Check: planted errors each caught exactly as intended (a changed count, a second 0.56, a place
  given twice, a place without its number); today's FINAL.md passes; 6 new tests; full Python suite
  3,966 passed, 1 skipped.

### 2026-12-28 — Limitation L12.12 — Tour: check its numbers against the study reports, and warn before it replaces what is loaded
- What I did: every number in the guided tour's stop texts (33 of them) is now registered in
  `web/src/tour/quotes.json` with the file that states it, the exact words there, and its place
  in the stop text. The final report's quote rule from L12.11 checks them, in a new test and in
  `final_report.py --check`. The tour reads every number, whole ones too, because "108 sigmoid
  settings" and "434 weights" are findings. Two numbers no source contained were corrected to the
  studies' own: "about 70 %" became S5b's median 0.70, and "about 6 times sooner" became S8b's
  5.8. Every card now says what setting its stop up replaces, and what Next will replace. The Tour
  button's tooltip says what opening it replaces. Both lines are built from the stops' setups.
- What I learned: a rounded number ("about 6") cannot be traced. A check that demands word-for-word
  sources pushes the text towards the source's own figure, which is the point. Reading TypeScript
  from Python needed only a small tokenizer (strings, comments, `key:` labels). To keep it from
  silently missing text, it refuses any string under a key it does not know. A warning written
  by hand on one card goes stale; a warning computed from the same setup the code runs cannot.
- Check: planted errors each caught (a changed number, a new number, a registered number in
  another sentence, an excerpt its source does not say, a missing source, a string under an
  unknown key); 11 new Python tests and 3 new web unit tests; tour browser spec extended; web 425
  unit and 129 browser tests passed; full Python suite 3,977 passed, 1 skipped.

### 2026-12-28 — Limitation L12.8 — Replay a changed car in the app
- What I did: the live view can now drive under changed conditions, as Study S12 did: the car's
  grip, drag and brakes times a factor, and noisy distance sensors (σ in metres, with S12's seed
  122 and a repeat number). The Timeline has a "Conditions" row under the start shift, and the
  Environment view's scenario bar has a "Change car or sensors" box. The server builds the world
  with `changed_car` and adds the sensor errors once per step; that noisy observation is the only
  one the session uses, so the Network view explains what the driver actually saw and a drawn ray
  ends where the driver believes the wall is. API v1.50 (ADR-144).
- What I learned: reproducing a study's drive in a different program is about doing the same
  things in the same order. S12 drew the noise inside the driver at each act; the live session
  draws it when it computes the step's observation, once and cached. One draw per step, in the
  same order, from the same named stream, gives the same numbers, so S12's PPO seed 26 crashes
  at step 202 in the app exactly as in the study. Putting the noise in the observation and not
  in the driver also kept the views honest: otherwise the Network view would explain an exact
  reading whose answer is not the action the car took.
- Check: S12's brakes × 0.5, noise 4 #2, grip 0.6 and unchanged drives of that network end all
  10 cars as stored, bit for bit; the live drive equals `run_episode` for six conditions; 23 new
  Python tests, 6 web unit tests, 2 browser tests; web 431 unit and 131 browser tests passed;
  full Python suite 4,000 passed, 1 skipped.

### 2026-12-28 — Limitation L12.13 — Live view: the network drawer under half busy, and evenly spaced frames
- What I did: the server's live ticker is now a small thread per session that sleeps on a 1 ms
  timer until the session's next frame is due, wakes the event loop once, and lets it tick the
  session with `perf_counter` (ADR-145). The drawer's network follows every second frame, and its
  value bars no longer glide. `live-fps.mjs` can measure only the drawer, with a second live
  session beside it, and reports the share of late frames.
- What I learned: two clocks hid behind one symptom. asyncio's 20 ms sleep ended every 31.25 ms
  on Windows' 15.6 ms clock, and `time.monotonic()` measured in the same steps, so one tick in 16
  found no frame due and that wait was 62.5 ms. A timer that wakes at a deadline computed from
  what the last frame left over cannot drift, whatever its own step. The drawer taught the other
  lesson: halving how often React rebuilt it changed almost nothing (48 → 47 % busy), and a trace
  of the drawing thread showed why: the cost was nine bars each in a 90 ms CSS glide that never
  ended at 15 to 30 changes a second, so the browser recomputed layout and paint at every screen
  update. Measure before choosing the fix, and measure what the browser does, not only the script.
- Check: medians of 5 runs, old → new: one session 39 → 27 % busy, late frames 6.7 → 0.0 %; two
  sessions 42 → 29 %, 9.2 → 0.0 %; 30 frames a second. Planted bugs caught (the coarse clock, a
  thread that keeps its deadline, the drawer on the live store, the glide). 17 new Python tests,
  1 web unit test, 1 browser test; full Python suite 4,016 passed, 1 skipped; web 432 unit and
  132 browser tests passed.

### 2026-12-28 — Limitation L12.1 — Study S11c: the best setups on freshly drawn roads
- What I did: added a hairpin band (sharpest bend 8–11 m) to the road generator as an option that
  leaves every old set byte for byte, and wrote S11c's predictions and script before drawing
  `tracks/final/` (seed 161: 40 roads of `tracks/test/`'s recipe and 20 hairpin roads; ADR-146).
  The expert finished all 600 drives, then 15 stored best setups (seeds 20–29, one pick rule for
  all, the validation rule within 10 M) and the baselines drove every road and `tracks/test/`.
- What I learned: the worn test set had not misled us. On roads nobody had seen the order of the
  best setups held almost exactly (Spearman's ρ 0.976), and no arm's score moved clearly; the small
  rise of every arm came from the draw (gentler sharpest bends on the fresh tight roads, 14.3 m
  against 13.1 m), which the intervals over roads are there to absorb. Q7.1 got its first answer:
  the tuned GA is among the leaders on unseen roads (0.997, +0.199 over the default GA). The
  harder band taught the second lesson: it removed the ceiling (every arm fell, the best to about
  0.69) but did not rank the best setups, because on hairpins each network finishes some roads and
  crashes on others, and ten seeds cannot see through that spread. A harder exam needs more
  sittings, not only harder questions. And a two-neuron driver wired to brake for bends still
  finishes every hairpin that no learned network of 150 but one does.
- Check: guards first (130 picks equal their studies' own, S13's 9 test drives repeated exactly,
  S6e's and S8f's results unchanged after the new validation records), the analysis twice with
  byte-identical results, `db check`, `final_report.py --check`; 13 new tests; full Python suite
  4,030 passed, 1 skipped. O1–O3 hold, O4 (REINFORCE) and O5 fail.

### 2026-12-28 — Limitation L12.6 — Apply S12's changes together, and at other sizes
- What I did: wrote Study S12b part 1's predictions and script before any drive, then drove S12's
  103 drivers and S13's 90 ten-road validation picks on `train_loop_01` under a second set of
  sizes of every change and five combinations at S12's sizes (15,941 conditions of 10 cars, 55
  min). A combination uses S12's noise stream of the same σ and repeat, and its key is S12's key
  for S12's own conditions, so S12's cache is read as it is and stays untouched.
- What I learned: three things. Changes stack: with two at once a network does no better than with
  the worse one (85–100 % of S12's 79 counted networks), and less grip with less drag is the pair
  that crashes drivers who ignore their speed (median 0.34 of the progress, against 0.68 for the
  worse single change). They stack without making each other worse than independent changes
  would. A robustness score depends on its sizes where the methods are close: the second noise
  set has no large errors, every method sits near 1, and the order changes (ρ 0.68), while
  S12's verdicts H1, H2 and H3 come out the same. And variety in training teaches habits nobody
  asked for: ten roads made seven of nine methods watch their speed clearly more, PPO from B 0.07
  to 0.27, but not the GA or ES, which are scored only on whole drives. The failure shows the thin
  reserve: an imitation network that finishes with each change alone enters a 25.8 m bend 1 m/s
  faster with both and runs wide.
- Check: guards first (all 193 unchanged drives equal their exam cards, 11 drivers × 67
  conditions repeat S12's cache, S12's scores recomputed for all 103), the analysis twice with
  byte-identical results, `db check`, `final_report.py --check`; 12 new tests; full Python suite
  4,041 passed, 1 skipped (the 12th test, added after it, passed on its own). C1 holds; C2 (noise
  order) and C3 (PPO) fail.

### 2026-12-28 — Limitation L12.2 — Study S12b part 2: practising under change
- What I did: built practice under change (ADR-147). A `disturb` section in a GA, ES or RL config
  makes every practice drive draw its own sensor noise σ and its own car (grip, drag and brakes as
  per-car factors, `CarFactors` in `env/car.py`). Evolution shares one condition per start among
  all its networks, so they are ranked on the same luck; PPO gives each car its own. Switched off,
  everything stays bit for bit: S13's seed-20 GA, ES and PPO retrained for 2 units equal the stored
  runs file for file. Then I wrote Study S12b part 2's predictions before any run. I trained the
  GA, ES and PPO on the ten training roads, seeds 20–29, each S13's config with only the practice
  added, and judged each against its S13 twin (30 runs, 3 h 33 min).
- What I learned: asking for robustness is not the same as getting it.
  - Practice did not clearly teach any of the three to watch its speed. Easing off B moved by
    −0.003 (GA, clearly lower), +0.004 (ES) and +0.022 (PPO). So what ten roads taught PPO in
    part 1 came from the roads or the longer training, not from changed cars.
  - Only ES became clearly sturdier (R₃ +0.064), mostly because it drove its unchanged loop better
    too. It was no better on the circuits or the fresh roads. Sturdiness made on purpose did not
    carry to new roads, so H5 stays a link, not a cause.
  - PPO had little to gain: half of its pairs already finished every changed drive. It learned to
    steer more calmly instead (shake −0.026, clearly).
  - The GA got a little worse, most likely because practice made its whole-drive scores noisier.
  - The price was at most half a second a lap where it could be judged. ES finished a training
    start with its twin on only 3 seeds, too few to judge it.
- Check: dry check before training; guards (every pick's unchanged drives equal its exam card, the
  seed-20 twins driven again equal the stored drives, part 1's 30 scores recomputed); the analysis
  twice with byte-identical results; `db check`; `final_report.py --check`; 37 new tests. A
  planted swap of grip and brakes in `step_cars` failed 3 of them. Full Python suite: 4,079 passed,
  1 skipped. U1–U3 fail, U4 not judgeable (ES), so ◑.

### 2026-12-29 — Limitation L12.4 — More seeds where S11's and S12's verdicts are narrow
- What I did: wrote Study S11e's predictions before any run, then trained seven of S11's methods
  again on `train_loop_01` with ten fresh seeds, 30–39: imitation, DAgger, random search, the GA,
  ES, REINFORCE and the actor-critic. Each run is S11's seed-20 run with only the seed, the tag and
  (GA, ES) the 10 M budget changed, checked. That made 70 runs in 2 h 07 min. I drove them on S11's
  40 roads and under S12's 67 conditions, and judged the four narrow verdicts on all 20 seeds.
- What I learned: a verdict that passes by a hair is where luck sits, and fresh seeds are the way
  to find out.
  - Three narrow verdicts held on 20 seeds. DAgger above the neuron on tight roads stays narrow
    (+0.125, the second interval now from +0.010). The GA's fastest network giving up general
    driving (−0.077) also repeats on the new seeds alone. Imitation above random search and ES with
    less grip, two near-misses, became clear (+0.159 and +0.171).
  - The actor-critic still finishes the loop with too few networks: 13 of 20 against the 14
    predicted. So E4 fails by one network.
  - The clean repeat is seeds 30–39 alone, because the pooled 20 contain the seeds that made the
    verdicts. On them every S12 verdict among these seven held. But 9 of S11's 34 contrasts that
    were clear were not clear any more, imitation's lead over the GA, ES and random search among
    them. None turned round. On S11's roads, gaps between methods are about as large as the spread
    of ten seeds.
  - A median can stay put to the last digit when new data falls evenly around the old middle pair:
    DAgger's pooled median equals its old one because five new seeds fell on each side.
  - The failure was an early DAgger network braking at rest at the start of a tight road.
    It never moves, because nothing changes while it stands. That is S5h's standing clone again.
- Check: dry check (seven twins retrained for 2–3 units equal file for file); guards (configs,
  seed-20 drives equal S11's and S12's caches, their scores and every contrast recomputed exactly,
  unchanged drives equal their exam cards); the analysis twice with byte-identical results;
  `db check`; `final_report.py --check`; 13 new tests. Full Python suite: 4,092 passed, 1 skipped.
  E1–E3 hold, E4 fails; all four judged, so ✅.

### 2026-12-29 — Limitation L12.5 — Why some drivers do better on right-hand roads
- What I did: wrote Study S11f's predictions, then drove 40 of S11's stored networks again on its 40
  roads with the steering lean, the throttle lean, or both taken out. Nothing was trained.
- What I learned: practice on a left-turning loop makes a network fast in left-hand bends, not safe.
  - Networks that give more throttle on left-hand views do worse on left-turning roads (ρ −0.40).
    Imitation → GA crashes in 87 % of its drives there and in 38 % on the mirror images.
  - My bet that the throttle carries the gap held for imitation → GA (0.73) and failed for the
    fastest clones, where the steering carries it (0.71). L1 holds, L2 and L3 fail.
  - A gap of 0 can hide two opposite faults: the normal clones crash more on the originals and
    stall more on the mirror images.
- Check: the 40 networks as trained drove exactly as in S11; with both leans out the gap is 0 up to
  rounding; 10 new tests. The cause is found and measured, so ✅.

### 2026-12-29 — Limitations L12.10 and L12.14 — Do whole runs and the newer studies repeat?
- What I did: trained S11's 13 methods and hybrids again, one seed whole and another for a quarter;
  trained every arm of the limitation studies again for a quarter; ran their 52 analyses again.
- What I learned:
  - A run repeats to its last unit, not only in its first quarter: 26 of 26 equal. So do all 148 arms
    of the newer studies (P4 and P5 hold).
  - A difference is not always in the result. Two runs lacked an exam card that their study takes
    after training. The check was incomplete, not the runs.
  - My list of analyses had missed two, S5i part 2 and S1c's first drives. Both were added and are equal.
  - One analysis file changed in the 17th digit (P6 fails strictly). Adding many numbers in another
    order rounds differently, and the number of threads sets the order.
- Check: a new test for the later exam cards; S11f run again with free threads and with one, always the
  same two versions. Both tasks ✅.

### 2026-12-29 — Limitation L12.7 — Do the studies hold under Linux?
- What I did: trained and analysed S2b, S3, S4, S5a and S8a again from nothing in a Linux container,
  and compared every verdict and every run with the Windows ones.
- What I learned:
  - All 52 verdicts are the same (P1–P3 hold).
  - I expected the GA to turn a last-bit difference into another champion. All ten GA runs kept
    exactly the same saved networks. The GA only asks who beat whom, so a tiny change matters only when
    it flips an order.
  - Imitation differs from its first step, because a gradient uses the exact numbers. The differences
    stay around 10⁻¹⁶ at first and changed no conclusion.
  - What moved were edges: the best learning rate where two are close, and SGD at a rate where it is
    barely stable.
  - My first comparison said every run differed from unit 0. That was file packing, not numbers: a
    checksum compares bytes, and Linux compresses the same arrays differently.
- Check: 4 tests; S2b and S3 computed twice inside the container agree, and 5 quarter runs equal their
  first run. ✅.

### 2026-12-29 — Limitations phase 12 complete — Final study and polish
- What was done: 14 tasks, ✅ 13 and ◑ 1 (L12.2: the price of practice under change could not be judged
  for ES).
- The phase in four sentences:
  - The order of the methods holds on fresh roads, but no learned driver can drive hairpins (S11c).
  - Practising with changed cars did not teach any learner to watch its speed (S12b).
  - On ten fresh seeds no narrow verdict turned round, though several gaps were no longer clear (S11e).
  - Runs repeat exactly on this machine; under Linux the digits move and the conclusions stay.
- What it teaches about AI: a conclusion has to survive three changes: new roads, new seeds and another
  platform. Large differences between methods did, and gaps as wide as the spread of seeds did not.

### 2026-12-29 — Limitation LV.9 — Why were the real circuits missing from the menu?
- What I did: the Track menu now lists the 23 real circuits under a heading of their own, by name.
- What I learned:
  - The circuits were ready, but the server only looked at the files directly in `tracks/`, not in the
    folders under it. A finished thing nobody can find is not finished.
  - The browser never names a file. It picks a name from a closed list the server made, like ordering
    from a printed menu. Adding circuits means a longer list, not more freedom for the browser.
  - They stay a test set. Watching a network on Monaco is fine; recording or training there is refused,
    because then Monaco could no longer tell us how a network does on a road it has never seen.
- Check: all 23 circuits load and drive; in the browser the expert and the keyboard drive Monaco; with
  the circuits left out on purpose the test failed. ✅.

### 2026-12-29 — Limitation LV.6 — Does hiding the look-back strip lose anything?
- What I did: the strip under the track now shows only when the drive is paused or over. While driving,
  the track picture takes its place: 571 → 723 pixels high at 1440 × 900.
- What I learned:
  - Recording and showing are different jobs, like a dashcam that films the whole trip while its screen
    is off. Python remembers every step either way, so the strip comes back complete, from step 0 to now.
  - Two facts from the server, playing and step, plus "has it ended", are enough to name the moment:
    start, driving, paused or ended. Written once, the same rule can serve the next task too.
  - Hiding something changes whatever pointed at it. The tour's PPO stop explained a strip that would no
    longer be there, so that stop now drives three seconds and pauses by itself.
- Check: a browser test finds no strip while driving and the whole drive after a pause and at the end;
  with the strip always shown on purpose, that test and four unit tests failed. ✅.

### 2026-12-29 — Limitation LV.7 — What happens to the button you just pressed?
- What I did: the track, driver, cars and seed fields are gone while driving, one line on a pause, and
  back at the end. They moved from above the track to just under it.
- What I learned:
  - A control is worth its space only while it can be used well. Changing the track loads a new drive,
    so during a drive those fields could only end it.
  - Removing something above a button moves the button. With the fields above the track, Play slid up 35
    pixels when pressed, and a second click on the same spot opened "Save drive" while the car drove on.
    No test had looked for that; a screenshot showed it.
  - So what comes and goes belongs below what must stay still: now only the picture's bottom edge moves.
- Check: browser tests walk through start, driving, paused and ended, and click twice on one spot to
  play and pause; with the fields always shown, or above the track, they fail. ✅.

### 2026-12-29 — Limitation LV.8 — How much can you read on a moving car?
- What I did: while driving, the panel at the bottom of the track is one line: car, status, speed,
  steer, throttle, lap. The ray distances, the step count and Save drive come back on a pause.
- What I learned:
  - Some numbers are for a glance and some are for study. The step count changes 30 times a second;
    it means something only once the car stands still.
  - A panel costs more than its own height: the camera also kept a strip clear for it. The line had to
    shrink both, or the car would still have been drawn as if the tall panel were there.
  - A measurement needs the same ruler before and after. My first test measured to the panel's edge
    but compared with a number measured to the camera's strip, and the old screen passed it.
- Check: at 1440 x 900 the free height is 630 pixels, 1.87 times the 337 at the start of the phase;
  with the camera's old strip, or the old panel, on purpose, the tests failed. ✅.

### 2026-12-29 — Limitation LV.5 — Who decides where a hint goes?
- What I did: the app has one hint for the whole window instead of one drawn by each button; the tags on
  the track stay on the picture; looking back step by step no longer shakes; ADR-056 to ADR-062 are in order.
- What I learned:
  - A rule that lives in every place is missing in some places. Three panels had an exception so that
    their hints were not cut; every other panel had none. One hint that knows the window's edges needs none.
  - The fault you see may start somewhere else. The camera seemed to glide too often. In fact every view
    turned back to "now" for an instant between asking for a step and getting it, and that changed the
    height of a panel, which moved the picture 13 pixels. The fix belonged in the shared rule.
  - A test sees only what it asks about. All tests passed while the hint's text was dark on dark, because
    its class name was already in use. A screenshot showed it; now the test also measures the contrast.
- Check: 39 of 248 hints were cut in a wide window and 96 of 234 at a phone's width; now none. Eight old
  behaviours put back on purpose each failed a test. ✅.

### 2026-12-29 — Limitation LV.2 — Where does a random network come from?
- What I did: the Network page names the seed a random network was drawn from, and the switches for the
  rays and the trail stay as I left them after a reload.
- What I learned:
  - A random network has an address: its seed and its car number. Car 5 of seed 0 always starts with the
    weight −0.1904, whether 5 or 20 cars drive, because the networks are drawn one after another.
  - "No seed chosen" still means a seed. Python uses 0, so the page has to say 0, not "none".
  - Remembering a switch lets an old choice reach a new place. A trail hidden yesterday would have made
    the tour explain colours nobody can see, so that stop now switches the trail on and says so.
- Check: in the browser, no seed and seed 0 show the same 112 weights and seed 7 others; both switches
  survive a reload; damaged saved values mean on. Four faults put in on purpose each failed a test. ✅.

### 2026-12-29 — Limitation LV.1 — What does unused code cost?
- What I did: the world selector, built for the redesign and never used, is gone; the rule "does this
  what-if answer still apply?" is written once instead of three times.
- What I learned:
  - Unused code falls behind without anyone noticing. Looking back got a new rule in LV.5, and the
    selector still had the old one. Its 17 tests kept passing, because they tested only itself.
  - A passing test proves something only about the code it runs. "Draw the weights only when they are the
    selected car's" looked tested, but the test ran the unused copy. With the check taken out of the real
    view, seven browser tests still passed. It is now a small function with a test of its own.
  - Count the copies before joining them. The plan said two; a search found a third in the live store.
- Check: the full browser run passed 152 of 152 with no browser test changed; six faults put in on
  purpose each failed a test. ✅.

### 2026-12-29 — Limitation LV.3 — Which neurons react when one ray changes?
- What I did: while a what-if is open, the network diagram draws the network's answer to the changed
  inputs. Small marks stay at the real car's values, and the panel keeps explaining the real car.
- What I learned:
  - One changed input goes through the whole network. Car 5's Ray 0° from 0.8355 to 0.20 took Steer
    from 0.4917 to 0.3410, and neuron 15 of the second hidden layer from −0.8231 to −0.4112.
  - No weight changes in a what-if, only what the lines carry. The negative amounts arriving at neuron
    15 fell from −1.21 to −0.50 together, so it answered half as strongly.
  - The straight-line guess was 0.3733. A big change shows the bend of tanh; a small one hardly does.
  - A line that appears above a slider pushes the slider away from the mouse. The new line takes the
    place of words already there.
- Check: in the browser every circle, output and Flow line equals the server's message, for a random
  network and a NEAT one, and "Real inputs" brings every number back. ✅.

### 2026-12-29 — Limitation LV.4 — Who loses the frames?
- What I did: measured a 51-car race with all three views open in a visible window, found where the
  missing frames go, and fixed it.
- What I learned:
  - The slow stage was not where everybody looked. The page drew 100 times a second and still showed only
    26 new frames, because the server had never sent the others.
  - Numbered frames tell who lost one. Steps driven minus frames received was 3.7 a second: Python woke
    late and sent one frame for several steps.
  - The server is one worker. Twice a second it looked at 2,038 run folders in one go, 90 ms, and a frame
    is due every 33 ms. The check grew with every study I ran, so the fault grew with it.
  - Cutting a long job into pieces helps although the job stays as long: only the longest piece makes
    others wait.
  - A prediction can be wrong in a useful way. Mine said that the page was too busy.
- Check: old and new server in turn, five rounds: 26.1 → 30.1 frames a second, late waits 6.2 → 0.0 %.
  Four faults put in on purpose each failed a test. ✅.

### 2026-12-29 — Limitation LV.10 — What does a faster car need?
- What I did: added a top speed and an engine multiplier to the changed conditions of the live view.
- What I learned:
  - Top speed is a ceiling, the engine is a push. One step at 30 m/s and full throttle gives
    30 + (8 − 3) / 30 = 30.17, which the normal car cuts back to 30 and a car with a higher ceiling keeps.
  - A faster car helps only where the road is straight. With both at × 1.5 the expert's slowest drive of ten took
    187.5 s instead of 230.5 s on Monza, but 62.0 s instead of 66.0 s on the loop, where bends set the pace.
  - A trained network did not adapt. PPO seed 26 finished all ten loop drives in the normal car and none
    at top speed × 1.5. Two things changed at once: the car went faster than any it had practised with, and
    its speed input read lower than the true speed. I did not test which one did it.
  - A list that two programs share is a promise to both. Study S12b's script read the same list of car
    changes, and adding to it would have stopped the script; the app now has a list of its own.
- Check: hand-worked steps, S12's stored drives, three faults put in on purpose. ✅.

### 2026-12-29 — Limitations phase V complete — The visual redesign's open points
- What was done: 10 tasks, ✅ 10; five of them the user's own wishes (LV.6 to LV.10). No study was made and
  no conclusion changed.
- The phase in four sentences:
  - While driving, the track gets the room; the fields and the look-back strip wait for a pause (LV.6–LV.8).
  - A what-if now shows which neurons react, not only the two new outputs (LV.3).
  - The missing frames were lost in the server, which looked at 2,038 run folders in one go (LV.4).
  - The car can be made faster, and one trained network, which is not told, crashed in it (LV.10).
- What it teaches: measure before repairing. The slow stage was the server, and nobody had looked there.
- Open question: would a network that trains in a faster car learn to brake earlier than its 50 m of sight?

### 2026-12-29 — Task 13.1 Renderer seam
- Concept: separate what to show (facts in metres) from how it is drawn (a camera and its pixels).
- Key equation(s) in words: none new. A car at (10, 5) m is a fact; 412 pixels across is one camera's
  view of it: half the canvas, 400, plus (10 − 8) m times 6 pixels per metre.
- What we observed: 22 canvas pictures, taken before and after the change, are identical to the pixel.
- Surprise or difficulty: the first picture of the old code did not equal itself when taken twice; it
  repeated once the script waited for the fonts and redrew. A comparison must first be tried on
  something that did not change.
- Open question: does the small interface hold when Three.js arrives in 13.2?

### 2026-12-29 — Task 13.2 Road, cars and a first Chase camera
- Concept: a perspective camera. The road and the cars are placed once in a small model world; moving
  the camera gives a new picture.
- Key equation(s) in words: size on screen is the zoom in pixels times the real size, divided by the
  distance: 800 × 12 ÷ 50 = 192 pixels for a 12 m road 50 m away.
- What we observed: Three.js's own camera gives the hand-worked 960 and 192 pixels, and every car in the
  3D world stands where the server's message says.
- Surprise or difficulty: the centre dashes came out solid white. The build had shortened
  rgba(255, 255, 255, 0.3) to #ffffff4d, and my code did not read that form. All tests passed; the
  picture showed it.
- Open question: with the camera fixed to the car, does the picture feel stiff in bends? 13.3 tries a
  camera that swings.

### 2026-12-29 — Task 13.3 Smooth motion
- Concept: blending. The cars are drawn on the way between two server pictures, and the camera closes its
  gap to the car's heading little by little.
- Key equation(s) in words: shown = old plus u times (new minus old); headings take the short way round, so
  halfway from 3.1 to −3.1 is 3.14. The camera's gap halves every 0.15 s: 0.4, 0.2, 0.1.
- What we observed: on the laptop's own graphics about 60 pictures a second are drawn from 30 frames. A
  frame's exact place is on screen 40 ms after it arrives (median); a key press shows in the picture 5 to 17 ms
  after the first frame that contains it, because the blend starts moving at once.
- Surprise or difficulty: frames do not arrive evenly. Blending from the previous frame would make the car
  jump whenever one comes early; blending from where the car is drawn at that moment does not.
- Open question: can the delay be felt on the keys? Only a person at the keyboard can say.

### 2026-12-30 — Task 13.4 Driver camera and rays
- Concept: the field of view. A person's picture covers everything within an angle; a network gets five
  distances along five lines.
- Key equation(s) in words: a ray at angle α appears the zoom times tan α beside the middle, whatever its
  length: 693 × tan 30° = 400 pixels, and 1,200 at 60°, which is beyond the edge of a 1,600 pixel picture.
- What we observed: in the Driver view each ray is an upright line, because the eye is straight above the
  point the rays start from. The two outer rays measure walls that the driver's picture does not show.
- Surprise or difficulty: a browser test failed for a reason of its own (its recorder went on after the rays
  were switched off), and so a planted fault first seemed caught when it was not. Rerun after the repair, it
  was caught by the check meant for it.
- Open question: is driving on the keys harder from the driver's seat than from above?

### 2026-12-30 — Task 13.5 Looking back, clicking and races in 3D
- Concept: picking. A click on a flat picture is a line into the world, and the first car on it is meant.
- Key equation(s) in words: size on screen is zoom times metres over distance: 693 × 2 ÷ 20 = 69 pixels for
  a car 20 m away, 693 × 2 ÷ 100 = 14 at 100 m. That is why a near miss must count as well.
- What we observed: a raced generation seen from behind one of its cars at the end of the race: most of the
  stopped cars line both barriers within the first 60 m, and the elite went on to 335 m.
- Surprise or difficulty: a planted fault (a drag counted as a click) passed the browser test twice. The test
  asked too early, and then too late: the faulty drag had already moved the camera, so the real click hit
  nothing and the total still came out as one. The check belongs right after the drag.
- Open question: in a dense pack the Chase camera stands inside the cars behind. Should those fade?

### 2026-12-30 — Task 13.6 Trail and what-if paths in 3D
- Concept: a ribbon. A line has no width, so a path in a 3D world is a flat strip of four-cornered pieces
  lying on the road, wide near the camera and narrow far away.
- Key equation(s) in words: width in metres is the top-down width in pixels over 6: steering 0.5 gives 3.5
  pixels, so 0.58 m, which is 693 × 0.58 ÷ 10 = 40 pixels on screen at 10 m and 8 at 50 m.
- What we observed: looking back, the trail runs along the road ahead to where the car is now, so the line a
  driver took through a bend is seen as the driver would see it. From the driver's seat it is behind the car
  while driving and cannot be seen.
- Surprise or difficulty: at speed 4 a frame brings 4 steps at once while the car is still drawn on its way
  through them. Without a cut the trail ended 4 m ahead of the car's middle. And three legends covered the
  very road the paths lie on, because a 3D camera cannot move clear of them.
- Open question: is a trail as wide as from above too much paint near the camera? That belongs to 13.7.

### 2026-12-30 — Task 13.7 Look: cars, light, shadows, day and night
- Concept: asked against real. The steering asks for a wheel angle, but at speed grip allows less bend, and the
  picture now shows what the car really does.
- Key equation(s) in words: bend is change of heading over distance; the wheel angle is the arctangent of the
  axle distance times the bend. At 20 m/s grip allows 9 / 400 = 0.0225 per metre, so 0.056 rad (3°), although full
  steer asks for 0.5 rad (29°). A tyre has rolled the metres driven over its radius: 0.51 / 0.34 = 1.5 rad.
- What we observed: with the left key held down the wheels stood at 0.39 rad at 27 km/h and at 0.067 rad at 66 km/h.
- Surprise or difficulty: a fast wheel drawn sharp seems to stand still or roll backwards, because it turns by
  more than half a spoke gap between two pictures, so it is drawn smeared. And one planted camera fault passed
  every unit test, because the test car faced along an axis on which the fault was zero.
- Open question: is the picture as quick on other computers? That belongs to 13.8.

### 2026-12-30 — Task 13.8 Speed check and polish
- Concept: a time budget. 30 pictures a second leave 33.3 ms for each, and the slowest of server, browser and
  graphics chip sets the pace.
- Key equation(s) in words: time per picture is 1,000 over pictures per second: 95 a second is 10.5 ms, 55 a second is
  18 ms. The step drawn now is start plus share times (newest minus start), and the car stands between the two
  known places around that step.
- What we observed: 86 to 144 pictures a second in Chase and 55 to 144 in Driver with 50 cars, shadows on. The Driver
  camera in a pack is slowest although it does the least work in the browser (39 % busy). Probably cars close to the camera
  fill much of the picture, and the graphics chip has to colour all of it (not checked).
- Surprise or difficulty: a test that "only fails on a busy machine" was right. Three frames arriving together made the
  car take the straight line to the last one, up to 13 cm beside its path. The drawing was wrong, not the test's limit.
- A second one: Enter in a number box applied the number twice (once for the key, once for leaving the box), and the
  second load swallowed the next click. Tests that fail "at random" had pointed at it since 13.3.
- Open question: how fast is it on a computer with weaker graphics than this one? Only this laptop was measured.

### 2026-12-30 — Phase 13 complete (tag `phase-13`)
- What was built: two 3D cameras beside the top-down view, Chase behind the car and Driver over its helmet
  (ADR-156, Three.js, loaded only when one is chosen). They show the road with its barriers, the cars, the five
  rays, the trail, the what-if paths, looking back, clicking and raced generations, by day and by night. Python,
  the physics and the API did not change.
- What was learned: a perspective camera divides by distance, so a car 20 m away is 69 pixels wide and one 100 m
  away 14. Motion between two server pictures is a blend, never a guess ahead. A network gets five distances,
  and two of them end outside what a driver's picture shows. At speed the wheels turn far less than the steering asks.
- Measured: 50 cars at 55 to 144 pictures a second on the development laptop; the target was 30.
- What went wrong on the way: a browser test that failed "only on a busy machine" was right, and so were the ones
  that lost a click: cars cut corners when frames came in a bunch, and Enter in a number box loaded a scenario twice.
- Open questions: is driving on the keys harder from the driver's seat than from above, and can the delay of about
  one frame be felt? How fast is it on weaker graphics chips?
