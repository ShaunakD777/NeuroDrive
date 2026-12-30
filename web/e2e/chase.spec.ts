import { expect, type Locator, type Page, test } from "@playwright/test";

import { chooseDriver, driveLoaded, drivePast, pause, roadDrawn, setCars, startAtRandom } from "./helpers";

// The 3D cameras, Chase (task 13.2, ADR-156) and Driver (task 13.4). Their box reports what stands in the
// 3D world: data-road, data-cars ("x:y:ψ" per car, on the map), data-eye (the camera, "X:Y:Z") and
// data-rays (where each drawn ray ends, "x:y" on the map). Task 13.5 adds data-moment (the step looked back
// at), data-past (the look-back car, "x:y:ψ") and, while paused, data-looks ("colour:opacity" per car),
// data-rings (the cars with an elite's ring) and data-screen (each car's middle, "px:py", empty behind the
// camera). Task 13.6 adds, while paused, data-trail, data-real and data-what-if (the pieces of the trail and
// of the two what-if paths, "x:y:x:y:#colour:opacity:width") and data-trail-screen ("step:px:py"), and always
// data-trail-end (the trail's last step), data-real-end and data-what-if-car. Task 13.7 adds data-sky ("day" or
// "night") and, while paused, data-gear (per car its front wheels' turn in radians, then "b" braking, "l" headlights,
// "w" see-through because it is in the camera's way). Three.js marks its own canvas with data-engine; the one with the cars' tags lies over it.

interface Cars {
  x: number[];
  y: number[];
  psi: number[];
}

/** The car columns of the newest frame the server sent. Call it before the page opens. */
function newestFrame(page: Page): { cars: Cars | null } {
  const newest: { cars: Cars | null } = { cars: null };
  page.on("websocket", (socket) =>
    socket.on("framereceived", ({ payload }) => {
      const message = JSON.parse(typeof payload === "string" ? payload : payload.toString());
      if (message.type === "frame") newest.cars = message.cars;
    }),
  );
  return newest;
}

/** Every file the page asked for that holds 3D drawing code. */
function files3D(page: Page): string[] {
  const files: string[] = [];
  page.on("request", (request) => {
    if (/chaseRenderer/.test(request.url())) files.push(request.url());
  });
  return files;
}

async function open(page: Page) {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await roadDrawn(page.getByTestId("environment-view").getByTestId("environment-canvas"));
}

test("Chase loads 3D only when chosen and puts the road and every car where the server says", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.text().includes("THREE")) errors.push(message.text()); // a colour it cannot read, for example
  });
  const newest = newestFrame(page);
  const files = files3D(page);
  await open(page);
  await chooseDriver(page, "expert");
  await setCars(page, 6);
  await startAtRandom(page);
  await expect(page.getByTestId("environment-canvas").first()).toHaveAttribute("data-camera-mode", "follow");
  expect(files).toEqual([]); // the top-down view needs no 3D code

  await page.getByTestId("camera-chase").click();
  const chase = page.getByTestId("environment-chase");
  await expect(chase).toHaveAttribute("data-ready", "true");
  expect(files.length).toBeGreaterThan(0);
  await expect(chase.locator("canvas[data-engine]")).toBeVisible();
  await expect(page.getByTestId("environment-view").getByTestId("environment-canvas")).toBeHidden();
  const road = await page.getByTestId("environment-canvas").first().getAttribute("data-road");
  await expect(chase).toHaveAttribute("data-road", road!);
  for (const off of ["zoom-in", "zoom-out"]) {
    await expect(page.getByTestId(off)).toBeDisabled();
  }

  /** The cars and the camera stand where the newest frame puts them. */
  const agrees = async () => {
    await expect
      .poll(async () => {
        const { x, y, psi } = newest.cars!;
        return (await chase.getAttribute("data-cars")) === x.map((_, i) => [x[i], y[i], psi[i]].map((v) => v.toFixed(3)).join(":")).join(",");
      })
      .toBe(true);
    const { x, y, psi } = newest.cars!;
    const [X, Y, Z] = (await chase.getAttribute("data-eye"))!.split(":").map(Number);
    expect(X).toBeCloseTo(x[0] - 7 * Math.cos(psi[0]), 2);
    expect(Y).toBe(2.5);
    expect(-Z).toBeCloseTo(y[0] - 7 * Math.sin(psi[0]), 2);
  };
  await agrees();
  const before = await chase.getAttribute("data-cars");
  await page.getByTestId("btn-play").click();
  await drivePast(page, 60);
  await pause(page);
  await agrees();
  expect(await chase.getAttribute("data-cars")).not.toBe(before);

  // Back to the top-down view, and to Chase again: the 3D canvas goes and a new one comes.
  await page.getByTestId("camera-fit").click();
  await expect(chase).toHaveCount(0);
  await expect(page.getByTestId("environment-canvas").first()).toBeVisible();
  await expect(page.getByTestId("environment-canvas").first()).toHaveAttribute("data-camera-mode", "fit");
  await page.getByTestId("camera-chase").click();
  await expect(chase).toHaveAttribute("data-ready", "true");
  await agrees();
  expect(errors).toEqual([]);
});

/**
 * Note every picture Chase draws from now on: the first car as [x, y, ψ] and the camera as [X, Y, Z].
 * The page keeps them in `window.drawn`.
 */
async function watchDrawn(page: Page) {
  await page.getByTestId("environment-chase").evaluate((host) => {
    const drawn: number[][] = ((window as unknown as { drawn: number[][] }).drawn = []);
    new MutationObserver(() => {
      const car = host.dataset.cars!.split(",")[0].split(":").map(Number);
      drawn.push([...car, ...host.dataset.eye!.split(":").map(Number)]);
    }).observe(host, { attributes: true, attributeFilter: ["data-eye"] });
  });
}

/** Distance in metres from point p to the straight line between a and b. */
function distanceToLine([px, py]: number[], [ax, ay]: number[], [bx, by]: number[]): number {
  const length2 = (bx - ax) ** 2 + (by - ay) ** 2;
  const u = length2 === 0 ? 0 : Math.min(1, Math.max(0, ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / length2));
  return Math.hypot(px - ax - u * (bx - ax), py - ay - u * (by - ay));
}

test("Chase draws the car between the server's frames while driving, and exactly on the last one when paused", async ({
  page,
}) => {
  test.setTimeout(120_000); // it checks where the car is drawn, not how fast the machine is
  await page.emulateMedia({ reducedMotion: "no-preference" }); // the camera swings only without the wish for less motion
  const sent: number[][] = []; // the first car of every frame, [x, y, ψ]
  page.on("websocket", (socket) =>
    socket.on("framereceived", ({ payload }) => {
      const message = JSON.parse(typeof payload === "string" ? payload : payload.toString());
      if (message.type === "frame") sent.push([message.cars.x[0], message.cars.y[0], message.cars.psi[0]]);
    }),
  );
  await open(page);
  await chooseDriver(page, "expert");
  await page.getByTestId("camera-chase").click();
  const chase = page.getByTestId("environment-chase");
  await expect(chase).toHaveAttribute("data-ready", "true");
  await expect(chase).toHaveAttribute("data-eye", /./);
  await watchDrawn(page);
  const first = sent.length - 1; // the frame the drive starts from
  await page.getByTestId("btn-play").click();
  await drivePast(page, 300, 75_000); // through the loop's first bend; 10 s, or far longer on a busy machine without a graphics card
  await pause(page);

  // Paused: the exact frame, and once the swing is over the camera is exactly behind the car.
  const last = () => sent[sent.length - 1];
  await expect
    .poll(() => chase.getAttribute("data-cars"))
    .toBe(last().map((v) => v.toFixed(3)).join(":"));
  const [x, y, psi] = last();
  const behind = [x - 7 * Math.cos(psi), 2.5, -(y - 7 * Math.sin(psi))].map((v) => v.toFixed(3)).join(":");
  await expect(chase).toHaveAttribute("data-eye", behind);

  const drawn = await page.evaluate(() => (window as unknown as { drawn: number[][] }).drawn);
  const path = sent.slice(first);
  // Every picture has the car on the server's path: never beside it, never ahead of the last frame. That holds
  // on a busy computer too, where frames come in bunches (task 13.8), so the limit is 1 cm.
  const offPath = drawn.map((p) => Math.min(...path.slice(1).map((b, k) => distanceToLine(p, path[k], b))));
  expect(Math.max(...offPath)).toBeLessThan(0.01);
  // Many pictures lie between two frames, not on one (an unblended car would always be on one).
  const between = drawn.filter((p) => Math.min(...path.map((f) => Math.hypot(p[0] - f[0], p[1] - f[1]))) > 0.05);
  expect(between.length).toBeGreaterThan(20);
  // In the bend the camera trails behind the car's heading, but stays 7 m behind the car.
  const trailing = drawn.map(([cx, cy, heading, X, , Z]) => {
    expect(Math.hypot(cx - X, cy + Z)).toBeCloseTo(7, 1);
    const turn = Math.atan2(cy + Z, cx - X) - heading;
    return Math.abs(Math.atan2(Math.sin(turn), Math.cos(turn)));
  });
  expect(Math.max(...trailing)).toBeGreaterThan(0.03);
  expect(Math.max(...trailing)).toBeLessThan(0.6);
});

test("both 3D cameras draw the five rays as long as the server says, and Driver looks from over the helmet", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.text().includes("THREE")) errors.push(message.text()); // a shader that does not compile, for example
  });
  const server: { frame: { cars: Cars; selected: { index: number; rays: number[] } } | null; angles: number[] } = {
    frame: null,
    angles: [],
  };
  const middle: number[] = []; // the straight-ahead ray of every frame, metres
  page.on("websocket", (socket) =>
    socket.on("framereceived", ({ payload }) => {
      const message = JSON.parse(typeof payload === "string" ? payload : payload.toString());
      if (message.type === "frame") {
        server.frame = message;
        middle.push(message.selected.rays[2]);
      }
      if (message.type === "scenario") server.angles = message.ray_angles;
    }),
  );
  await open(page);
  await chooseDriver(page, "expert");
  await page.getByTestId("camera-driver").click();
  const view = page.getByTestId("environment-chase");
  await expect(view).toHaveAttribute("data-ready", "true");
  await expect(view).toHaveAttribute("data-camera", "driver");
  // Note every picture: how long the straight-ahead ray is drawn and what its label says.
  await expect(view).toHaveAttribute("data-rays", /./);
  await view.evaluate((host) => {
    const seen: [number, string][] = ((window as unknown as { seen: [number, string][] }).seen = []);
    new MutationObserver(() => {
      const [x, y] = host.dataset.cars!.split(",")[0].split(":").map(Number);
      if (host.dataset.rays === "") return; // the rays are switched off
      const [ex, ey] = host.dataset.rays!.split(",")[2].split(":").map(Number);
      seen.push([Math.hypot(ex - x, ey - y), host.querySelectorAll(".env-ray-label")[2].textContent!]);
    }).observe(host, { attributes: true, attributeFilter: ["data-eye"] });
  });
  await page.getByTestId("btn-play").click();
  await drivePast(page, 150);
  await pause(page);

  const pose = () => {
    const { cars, selected } = server.frame!;
    return { x: cars.x[selected.index], y: cars.y[selected.index], psi: cars.psi[selected.index] };
  };
  /** Every drawn ray starts at the car and is as long as the server's number, and the labels say it. */
  const raysAgree = async () => {
    const { rays } = server.frame!.selected;
    expect(rays).toHaveLength(5);
    await expect
      .poll(async () => {
        const { x, y, psi } = pose();
        const ends = (await view.getAttribute("data-rays"))!.split(",").map((end) => end.split(":").map(Number));
        return Math.max(
          ...rays.map((d, k) => {
            const angle = psi + server.angles[k];
            return Math.hypot((ends[k]?.[0] ?? NaN) - x - d * Math.cos(angle), (ends[k]?.[1] ?? NaN) - y - d * Math.sin(angle));
          }),
        );
      })
      .toBeLessThan(0.002);
    const labels = await view.locator(".env-ray-label").allTextContents();
    expect(labels.map((text) => text.replace(/[◂▸]/g, "").trim())).toEqual(rays.map((d) => (d < 50 ? `${d.toFixed(1)} m` : "≥50 m")));
    return labels;
  };

  const labels = await raysAgree();
  // While driving the line grows and shrinks smoothly, between the server's numbers, but its label only
  // ever says one of those numbers.
  const seen = await page.evaluate(() => (window as unknown as { seen: [number, string][] }).seen);
  const said = new Set(middle.map((d) => (d < 50 ? `${d.toFixed(1)} m` : "≥50 m")));
  expect(seen.filter(([, label]) => !said.has(label))).toEqual([]);
  expect(seen.filter(([length]) => Math.min(...middle.map((d) => Math.abs(d - length))) > 0.05).length).toBeGreaterThan(10);
  // The outer rays point 60° to the side, beside the picture: their labels wait at its edges.
  expect(labels[0]).toMatch(/^◂ /);
  expect(labels[4]).toMatch(/ ▸$/);
  const { x, y, psi } = pose();
  await expect
    .poll(async () => {
      const eye = (await view.getAttribute("data-eye"))!.split(":").map(Number);
      return Math.max(...[x - 0.8 * Math.cos(psi), 1.45, -(y - 0.8 * Math.sin(psi))].map((v, k) => Math.abs(eye[k] - v)));
    })
    .toBeLessThan(0.002);

  // Chase draws the same rays, in the same 3D canvas.
  const canvas = await view.locator("canvas[data-engine]").elementHandle();
  await page.getByTestId("camera-chase").click();
  await expect(view).toHaveAttribute("data-camera", "chase");
  await expect(view).toHaveAttribute("data-eye", /:2\.500:/);
  await raysAgree();
  expect(await canvas!.evaluate((c) => c.isConnected)).toBe(true);

  // The rays switch works here too.
  await page.getByTestId("toggle-rays").click();
  await expect(view).toHaveAttribute("data-rays", "");
  await expect(view.locator(".env-ray-label:visible")).toHaveCount(0);
  await page.getByTestId("toggle-rays").click();
  await raysAgree();
  expect(errors).toEqual([]);
});

interface Moment {
  step: number;
  x: number;
  y: number;
  psi: number;
  rays: number[];
}

test("looking back stays in 3D: the camera and the rays go to that step, exactly, and the cars stay", async ({ page }) => {
  const server: { cars: Cars | null; moments: Map<number, Moment>; angles: number[] } = { cars: null, moments: new Map(), angles: [] };
  page.on("websocket", (socket) =>
    socket.on("framereceived", ({ payload }) => {
      const message = JSON.parse(typeof payload === "string" ? payload : payload.toString());
      if (message.type === "frame") server.cars = message.cars;
      if (message.type === "scenario") server.angles = message.ray_angles;
      if (message.type === "moment") server.moments.set(message.step, message);
    }),
  );
  await open(page);
  await chooseDriver(page, "expert");
  await setCars(page, 3);
  await startAtRandom(page);
  await page.getByTestId("camera-chase").click();
  const view = page.getByTestId("environment-chase");
  await expect(view).toHaveAttribute("data-ready", "true");
  await page.getByTestId("btn-play").click();
  await drivePast(page, 150);
  await pause(page);
  const now = server.cars!;
  const carsNow = now.x.map((_, i) => [now.x[i], now.y[i], now.psi[i]].map((v) => v.toFixed(3)).join(":")).join(",");
  await expect(view).toHaveAttribute("data-cars", carsNow);
  await expect(view).toHaveAttribute("data-moment", "");
  await expect(view).toHaveAttribute("data-past", "");
  const eyeNow = (await view.getAttribute("data-eye"))!;

  /** The picture is of step `step`, as the server told it; `eye` works out where the camera must be. */
  const shows = async (step: number, eye: (m: Moment) => number[]) => {
    await expect(view).toHaveAttribute("data-moment", String(step));
    const m = server.moments.get(step)!;
    expect(Math.hypot(m.x - now.x[0], m.y - now.y[0])).toBeGreaterThan(5); // really another place
    await expect(view).toHaveAttribute("data-eye", eye(m).map((v) => v.toFixed(3)).join(":"));
    await expect(view).toHaveAttribute("data-past", [m.x, m.y, m.psi].map((v) => v.toFixed(3)).join(":"));
    await expect(view).toHaveAttribute("data-cars", carsNow);
    const ends = (await view.getAttribute("data-rays"))!.split(",").map((end) => end.split(":").map(Number));
    expect(ends).toHaveLength(5);
    m.rays.forEach((d, k) => {
      const angle = m.psi + server.angles[k];
      expect(Math.hypot(ends[k][0] - m.x - d * Math.cos(angle), ends[k][1] - m.y - d * Math.sin(angle))).toBeLessThan(0.002);
    });
    const labels = await view.locator(".env-ray-label").allTextContents();
    expect(labels.map((text) => text.replace(/[◂▸]/g, "").trim())).toEqual(m.rays.map((d) => (d < 50 ? `${d.toFixed(1)} m` : "≥50 m")));
  };
  const behind = (m: Moment) => [m.x - 7 * Math.cos(m.psi), 2.5, -(m.y - 7 * Math.sin(m.psi))];
  const inside = ({ x, y, psi }: Moment) => [x - 0.8 * Math.cos(psi), 1.45, -(y - 0.8 * Math.sin(psi))];

  await page.getByTestId("trail-slider").fill("100");
  await shows(100, behind);
  await page.getByTestId("trail-slider").fill("60");
  await shows(60, behind);
  await page.getByTestId("camera-driver").click(); // the other 3D camera stays at that step
  await shows(60, inside);
  await page.getByTestId("camera-chase").click();
  await shows(60, behind);

  // Back to now: the picture of the pause again.
  await page.getByTestId("trail-live").click();
  await expect(view).toHaveAttribute("data-moment", "");
  await expect(view).toHaveAttribute("data-past", "");
  await expect(view).toHaveAttribute("data-eye", eyeNow);
  await expect(view).toHaveAttribute("data-cars", carsNow);
});

/** Each car's middle on screen, or null behind the camera. */
async function onScreen(view: Locator): Promise<([number, number] | null)[]> {
  return (await view.getAttribute("data-screen"))!.split(",").map((p) => (p === "" ? null : (p.split(":").map(Number) as [number, number])));
}

test("a raced generation has the ranks' colours, faded stopped cars, elite rings and the ghost, and a click selects a car", async ({
  page,
}) => {
  test.setTimeout(120_000); // the race lasts 92 s of driving, about 12 s at full speed
  interface Race {
    size: number;
    ranks: number[];
    elite: number[];
    ghost_car: number;
  }
  const server: { race: Race | null; status: number[] } = { race: null, status: [] };
  const chosen: number[] = []; // every car the page asked the server to select
  page.on("websocket", (socket) =>
    socket.on("framesent", ({ payload }) => {
      const command = JSON.parse(typeof payload === "string" ? payload : payload.toString());
      if (command.type === "select_car") chosen.push(command.index);
    }),
  );
  page.on("websocket", (socket) =>
    socket.on("framereceived", ({ payload }) => {
      const message = JSON.parse(typeof payload === "string" ? payload : payload.toString());
      if (message.type === "scenario") server.race = message.population;
      if (message.type === "frame") server.status = message.cars.status;
    }),
  );
  const { runs } = (await (await page.request.get("/api/runs")).json()) as { runs: { run_id: string; status: string }[] };
  const run = runs.find((r) => r.run_id.endsWith("-ga-e2e") && r.status === "completed");
  expect(run, "an e2e GA run").toBeTruthy();
  await page.setViewportSize({ width: 1920, height: 1080 });
  await page.goto("/#/experiment");
  await page.getByRole("group", { name: "Layout" }).getByRole("button", { name: "All" }).click();
  await driveLoaded(page);
  await page.getByTestId("experiment-tab-timeline").click();
  await expect(page.getByTestId("timeline-run")).toBeEnabled();
  await page.getByTestId("timeline-run").selectOption(run!.run_id);
  const slider = page.getByTestId("timeline-slider");
  await expect(slider).toBeVisible();
  await slider.fill((await slider.getAttribute("max")) ?? "0");
  await page.getByTestId("timeline-race").click();
  await expect(page.getByTestId("select-car").first().locator("option")).toHaveCount(51); // 50 and the ghost
  await page.goto("/#/environment");
  await page.getByTestId("camera-chase").first().click();
  const view = page.getByTestId("environment-chase").first();
  await expect(view).toHaveAttribute("data-ready", "true");

  /** What every car must look like, from the server's ranks and statuses alone. */
  const expected = async (selected: number) => {
    const { size, ranks, ghost_car } = server.race!;
    const colours = await page.evaluate(() =>
      [1, 2, 3, 4, 5].map((k) => getComputedStyle(document.documentElement).getPropertyValue(`--car-rank-${k}`).trim().toLowerCase()),
    );
    return server.status
      .map((status, i) =>
        i === ghost_car ? "ghost" : `${colours[Math.min(4, Math.floor((5 * ranks[i]) / (size - 1)))]}:${status === 0 || i === selected ? 1 : 0.42}`,
      )
      .join(",");
  };
  const looks = async () => {
    const all = ((await view.getAttribute("data-looks")) ?? "").split(",");
    const ghost = server.race!.ghost_car;
    if (all[ghost] === undefined) return "";
    expect(Number(all[ghost].split(":")[1])).toBeCloseTo(0.375, 2); // see-through colour 0.5 × 0.75
    return all.map((look, i) => (i === ghost ? "ghost" : look)).join(",");
  };
  await expect.poll(async () => (await looks()) === (await expected(0))).toBe(true);
  expect(server.race!.elite.length).toBeGreaterThan(0);
  await expect(view).toHaveAttribute("data-rings", server.race!.elite.join(","));

  // To the end of the race: every car but the selected one has stopped and is faded.
  await page.getByTestId("speed-8").first().click();
  await page.getByTestId("btn-play").first().click();
  await drivePast(page, 300);
  await expect(page.getByTestId("btn-play").first()).toBeDisabled({ timeout: 60_000 });
  expect(server.status.every((status) => status !== 0)).toBe(true);
  await expect.poll(async () => (await looks()) === (await expected(0))).toBe(true);

  // Click a car that stands alone in the picture and clear of the panels: Chase goes behind it.
  const box = (await view.boundingBox())!;
  let alone = -1;
  let from = 0;
  for (from of [0, ...server.race!.elite, 10, 20, 30, 40]) {
    await page.getByTestId("select-car").first().selectOption(String(from));
    await expect(page.getByTestId("select-car").first()).toHaveValue(String(from));
    await expect.poll(async () => (await looks()) === (await expected(from))).toBe(true);
    const spots = await onScreen(view);
    for (const [i, p] of spots.entries()) {
      if (i === from || p === null || p[0] < 30 || p[0] > box.width - 30 || p[1] < 30 || p[1] > box.height - 30) continue;
      if (spots.some((q, j) => j !== i && q !== null && Math.hypot(q[0] - p[0], q[1] - p[1]) < 30)) continue;
      const free = await view.evaluate((host, [x, y]) => {
        const r = host.getBoundingClientRect();
        return host.contains(document.elementFromPoint(r.left + x, r.top + y));
      }, p);
      if (free) alone = i;
    }
    if (alone >= 0) break;
  }
  expect(alone, "a car alone in the picture").toBeGreaterThanOrEqual(0);
  const [px, py] = (await onScreen(view))[alone]!;

  // A press that moves is no click: only the real one below asks for a car.
  const before = chosen.length;
  await view.hover({ position: { x: px, y: py } }); // brings the picture into the window
  const now = (await view.boundingBox())!;
  await page.mouse.down();
  await page.mouse.move(now.x + px + 8, now.y + py, { steps: 2 });
  await page.mouse.up();
  await page.evaluate(() => new Promise((next) => requestAnimationFrame(next))); // a command it caused is sent by now
  expect(chosen.slice(before)).toEqual([]);

  await view.click({ position: { x: px, y: py } });
  await expect(page.getByTestId("select-car").first()).toHaveValue(String(alone));
  expect(chosen.slice(before)).toEqual([alone]);
  await expect(page.getByTestId("hud-race-role").first()).toContainText(alone === server.race!.ghost_car ? "ghost" : `car ${alone + 1} · rank `);
  const pose = (await view.getAttribute("data-cars"))!.split(",")[alone].split(":").map(Number);
  await expect
    .poll(async () => {
      const [X, , Z] = (await view.getAttribute("data-eye"))!.split(":").map(Number);
      return Math.hypot(X - pose[0] + 7 * Math.cos(pose[2]), -Z - pose[1] + 7 * Math.sin(pose[2]));
    })
    .toBeLessThan(0.02);
});

test("a click on the selected car in 3D means back to now", async ({ page }) => {
  await page.setViewportSize({ width: 1600, height: 1000 }); // in a small window a panel covers the car
  await open(page);
  await chooseDriver(page, "expert");
  await page.getByTestId("camera-chase").click();
  const view = page.getByTestId("environment-chase");
  await expect(view).toHaveAttribute("data-ready", "true");
  await page.getByTestId("btn-play").click();
  await drivePast(page, 60);
  await pause(page);
  const last = Number(await page.getByTestId("trail-slider").getAttribute("max"));
  await page.getByTestId("trail-slider").fill(String(last - 20));
  await expect(view).toHaveAttribute("data-moment", String(last - 20));
  const [spot] = await onScreen(view);
  await view.click({ position: { x: spot![0], y: spot![1] } });
  await expect(view).toHaveAttribute("data-moment", "");
});

/** What the server sent about the selected car's trail: one entry per remembered step. */
interface Told {
  points: Map<number, { x: number; y: number; action: number[]; reward: number }>;
  /** The step of every frame that brought trail points. */
  frames: number[];
  /** The newest what-if answer's paths. */
  ghost: { seconds: number; real: number[][]; what_if: number[][]; real_end: number[]; what_if_end: number[] } | null;
}

/** Collect it from the messages as they arrive. Call it before the page opens. */
function trailTold(page: Page): Told {
  const told: Told = { points: new Map(), frames: [], ghost: null };
  page.on("websocket", (socket) =>
    socket.on("framereceived", ({ payload }) => {
      const message = JSON.parse(typeof payload === "string" ? payload : payload.toString());
      if (message.type === "explanation") told.ghost = message.ghost;
      const trail = message.type === "frame" ? message.selected?.trail : null;
      if (!trail) return;
      told.frames.push(message.step);
      if (trail.replace) told.points.clear();
      trail.steps.forEach((step: number, i: number) =>
        told.points.set(step, { x: trail.x[i], y: trail.y[i], action: trail.action[i], reward: trail.reward[i] }),
      );
    }),
  );
  return told;
}

interface DrawnPiece {
  ends: number[];
  colour: string;
  alpha: number;
  width: number;
}

/** The pieces in one of the 3D box's attributes. */
async function pieces(view: Locator, attribute: string): Promise<DrawnPiece[]> {
  const text = (await view.getAttribute(attribute)) ?? "";
  if (text === "") return [];
  return text.split(",").map((piece) => {
    const parts = piece.split(":");
    return { ends: parts.slice(0, 4).map(Number), colour: parts[4], alpha: Number(parts[5]), width: Number(parts[6]) };
  });
}

const cssColour = (page: Page, name: string) =>
  page.evaluate((n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim().toLowerCase(), name);

/**
 * The trail drawn in 3D has a piece from every remembered step to the next, where the server says the car
 * was; with `valueOf` coloured by the top-down rule, worked out here once more, otherwise plain.
 */
async function trailAgrees(page: Page, view: Locator, told: Told, valueOf: ((step: number) => number) | null) {
  const steps = [...told.points.keys()].sort((a, b) => a - b);
  expect(steps.length).toBeGreaterThan(10);
  await expect.poll(async () => (await pieces(view, "data-trail")).length).toBe(steps.length - 1);
  const [pos, neg, select] = [await cssColour(page, "--track-pos"), await cssColour(page, "--track-neg"), await cssColour(page, "--track-select")];
  const drawn = await pieces(view, "data-trail");
  drawn.forEach(({ ends, colour, alpha, width }, k) => {
    const [a, b] = [told.points.get(steps[k])!, told.points.get(steps[k + 1])!];
    expect(Math.max(Math.hypot(ends[0] - a.x, ends[1] - a.y), Math.hypot(ends[2] - b.x, ends[3] - b.y))).toBeLessThan(0.002);
    const v = valueOf?.(steps[k]) ?? null;
    expect(colour).toBe(v === null ? select : v >= 0 ? pos : neg);
    expect(alpha).toBeCloseTo(v === null ? 1 : 0.35 + 0.65 * Math.min(1, Math.abs(v)), 2);
    expect(width).toBeCloseTo((v === null ? 2.25 : 1.5 + 4 * Math.min(1, Math.abs(v))) / 10, 2); // 0.1 m per pixel (task 13.7)
  });
  return drawn;
}

test("both 3D cameras draw the trail where the server says the car was, in the top-down colours, and a click on it looks back", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.text().includes("THREE")) errors.push(message.text());
  });
  await page.setViewportSize({ width: 1600, height: 1000 });
  const told = trailTold(page);
  await open(page);
  await chooseDriver(page, "expert");
  await page.getByTestId("camera-chase").click();
  const view = page.getByTestId("environment-chase");
  await expect(view).toHaveAttribute("data-ready", "true");
  await expect(view).toHaveAttribute("data-eye", /./);

  // Speed 4: one frame covers several steps, and the car is drawn on its way through them.
  await view.evaluate((host) => {
    const drawn: { car: number[]; end: number }[] = ((window as unknown as { ends: unknown[] }).ends = []);
    new MutationObserver(() => {
      if (host.dataset.trailEnd === "") return;
      drawn.push({ car: host.dataset.cars!.split(",")[0].split(":").map(Number), end: Number(host.dataset.trailEnd) });
    }).observe(host, { attributes: true, attributeFilter: ["data-eye"] });
  });
  await page.getByTestId("speed-4").click();
  await page.getByTestId("btn-play").click();
  await drivePast(page, 260);
  await pause(page);
  const drawn = await page.evaluate(() => (window as unknown as { ends: { car: number[]; end: number }[] }).ends);
  expect(drawn.length).toBeGreaterThan(10);
  // The trail ends under the car, never ahead of it. Not exactly at its middle: the car is drawn moving
  // evenly from frame to frame, while a braking car covers the steps between them unevenly (a·T²/8, so
  // 0.03 m for 4 steps at 12 m/s² and 0.24 m for 12, when a busy machine merges frames; 0.97 m was seen in a full
  // run, as 24 merged steps give). So the limit is 0.5 m, or what the longest gap between two frames allows.
  const ahead = drawn.map(({ car: [x, y, psi], end }) => {
    const point = told.points.get(end)!;
    return (point.x - x) * Math.cos(psi) + (point.y - y) * Math.sin(psi);
  });
  const longest = Math.max(...told.frames.slice(1).map((step, k) => step - told.frames[k])) / 30; // seconds
  expect(Math.max(...ahead)).toBeLessThan(Math.max(0.5, (12 * longest ** 2) / 8 + 0.1));
  // And it follows the car closely: at most about one step (1 m) and the piece to the next behind it.
  expect(Math.min(...ahead)).toBeGreaterThan(-2.5);

  await trailAgrees(page, view, told, null);
  // Coloured by the reward: its share of the largest one.
  await page.getByTestId("trail-colour").selectOption("reward");
  await expect(page.getByTestId("trail-legend")).toContainText("step reward");
  const top = Math.max(0.001, ...[...told.points.values()].map((p) => p.reward));
  const share = (step: number) => Math.max(-1, Math.min(1, told.points.get(step)!.reward / top));
  await expect.poll(async () => new Set((await pieces(view, "data-trail")).map((p) => p.width)).size).toBeGreaterThan(5);
  const chase = await trailAgrees(page, view, told, share);
  await page.getByTestId("camera-driver").click();
  await expect(view).toHaveAttribute("data-eye", /:1\.450:/);
  expect(await trailAgrees(page, view, told, share)).toEqual(chase);

  // Looking back, the trail runs on ahead. Click the tape 25 pixels beside its lowest free point, so more
  // than 12 pixels from every point: only the tape itself can be meant.
  await page.getByTestId("camera-chase").click();
  await page.getByTestId("trail-slider").fill("100");
  await expect(view).toHaveAttribute("data-moment", "100");
  const onTape = await view.evaluate((host) => {
    const box = host.getBoundingClientRect();
    const spots = host.dataset.trailScreen!.split(",").map((p) => p.split(":").map(Number)).filter((p) => p.length === 3 && p[0] > 100);
    for (const [step, px, y] of spots) {
      const x = px + 25;
      if (spots.some(([, qx, qy]) => Math.hypot(qx - x, qy - y) <= 14)) continue;
      if (host.contains(document.elementFromPoint(box.left + x, box.top + y))) return { step, x, y };
    }
    return null;
  });
  expect(onTape).not.toBeNull();
  await view.click({ position: { x: onTape!.x, y: onTape!.y } });
  await expect.poll(async () => Number(await view.getAttribute("data-moment"))).not.toBe(100);
  const step = Number(await view.getAttribute("data-moment"));
  expect(Math.abs(step - onTape!.step)).toBeLessThanOrEqual(1);
  await expect(page.getByTestId("trail-slider")).toHaveValue(String(step));

  // The switch takes the trail away and brings it back.
  await page.getByTestId("toggle-trail").click();
  await expect(view).toHaveAttribute("data-trail", "");
  await expect(page.getByTestId("trail-legend")).toHaveCount(0);
  await page.getByTestId("toggle-trail").click();
  await expect(view).not.toHaveAttribute("data-trail", "");
  expect(errors).toEqual([]);
});

test("the what-if paths and car stand in 3D where the server says, beside a trail coloured by steering", async ({ page }) => {
  await page.setViewportSize({ width: 1920, height: 1080 });
  const told = trailTold(page);
  await open(page);
  await chooseDriver(page, "random_networks");
  await setCars(page, 20);
  await page.getByRole("group", { name: "Layout" }).getByRole("button", { name: "All" }).click();
  await page.getByTestId("select-car").first().selectOption("4");
  await expect(page.getByText("The network of car 5")).toBeVisible();
  await page.getByTestId("btn-play").first().click();
  await drivePast(page, 60);
  await pause(page);
  await page.getByTestId("net-node-3-0").click(); // Steer
  await page.getByTestId("camera-chase").first().click();
  const view = page.getByTestId("environment-chase").first();
  await expect(view).toHaveAttribute("data-ready", "true");
  await expect(page.getByTestId("trail-legend")).toContainText("Trail coloured by steer");
  await trailAgrees(page, view, told, (step) => told.points.get(step)!.action[0]);
  await expect(view).toHaveAttribute("data-what-if", "");
  await expect(view).toHaveAttribute("data-what-if-car", "");

  await page.getByTestId("whatif-6").fill("0.9");
  await expect(view).toHaveAttribute("data-what-if-car", /./);
  await expect(page.getByTestId("ghost-legend")).toContainText("What-if ghost");
  // In this narrow column the legends would cover the paths: in 3D they wait behind their chip.
  await expect(page.getByTestId("ghost-legend")).toBeHidden();
  await page.getByTestId("legend-toggle").first().click();
  await expect(page.getByTestId("ghost-legend")).toBeVisible();
  await page.getByTestId("legend-toggle").first().click();
  await expect(page.getByTestId("ghost-legend")).toBeHidden();
  const agrees = async () => {
    await expect
      .poll(async () => (await view.getAttribute("data-what-if-car")) === told.ghost!.what_if_end.map((v) => v.toFixed(3)).join(":"))
      .toBe(true);
    const { real, what_if, real_end } = told.ghost!;
    // The solid path: a piece from every point of the server's to the next.
    const solid = await pieces(view, "data-what-if");
    expect(solid).toHaveLength(what_if.length - 1);
    solid.forEach(({ ends }, k) =>
      [...what_if[k], ...what_if[k + 1]].forEach((v, i) => expect(Math.abs(ends[i] - v)).toBeLessThan(0.002)),
    );
    // The dashed one: on the server's path, starting where it starts, every dash 1 m or the rest of it.
    const dashed = await pieces(view, "data-real");
    expect(Math.hypot(dashed[0].ends[0] - real[0][0], dashed[0].ends[1] - real[0][1])).toBeLessThan(0.002);
    for (const { ends } of dashed) {
      for (const end of [ends.slice(0, 2), ends.slice(2)]) {
        expect(Math.min(...real.slice(1).map((b, k) => distanceToLine(end, real[k], b)))).toBeLessThan(0.002);
      }
    }
    const along = real.slice(1).reduce((sum, b, k) => sum + Math.hypot(b[0] - real[k][0], b[1] - real[k][1]), 0);
    const inked = dashed.reduce((sum, { ends }) => sum + Math.hypot(ends[2] - ends[0], ends[3] - ends[1]), 0);
    expect(inked).toBeCloseTo(Math.floor(along / 2) + Math.min(1, along % 2), 1);
    await expect(view).toHaveAttribute("data-real-end", real_end.slice(0, 2).map((v) => v.toFixed(3)).join(":"));
    expect(new Set(solid.map((p) => p.colour))).toEqual(new Set([await cssColour(page, "--track-select")]));
    expect(new Set(dashed.map((p) => `${p.colour}:${p.alpha}`))).toEqual(new Set(["#ffffff:0.85"]));
  };
  await agrees();
  const first = await view.getAttribute("data-what-if-car");
  await page.getByTestId("whatif-6").fill("-0.9"); // another question, another place
  await expect(view).not.toHaveAttribute("data-what-if-car", first!);
  await agrees();
  await page.getByTestId("camera-driver").first().click();
  await expect(view).toHaveAttribute("data-eye", /:1\.450:/);
  await agrees();

  await page.getByTestId("whatif-reset").click();
  await expect(view).toHaveAttribute("data-what-if-car", "");
  await expect(view).toHaveAttribute("data-what-if", "");
  await expect(view).toHaveAttribute("data-real", "");
  await expect(view).toHaveAttribute("data-real-end", "");
});

test("the wheels turn as far as the car really bends, the brake lamps show braking, and the theme makes day and night", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.text().includes("THREE")) errors.push(message.text());
  });
  const newest: { action: number[] | null; step: number; pose: number[]; wheels: number; metres: number } = { action: null, step: -1, pose: [], wheels: 0, metres: 0 };
  page.on("websocket", (socket) =>
    socket.on("framereceived", ({ payload }) => {
      const message = JSON.parse(typeof payload === "string" ? payload : payload.toString());
      if (message.type !== "frame") return;
      const { x, y, psi, action } = message.cars;
      const pose = [x[0], y[0], psi[0]];
      if (message.step < newest.step) newest.metres = 0; // a reset
      if (message.step > newest.step && newest.step >= 0) {
        // The bend the server drove since the frame before, as the angle of a car 2.5 m between its axles.
        const metres = Math.hypot(pose[0] - newest.pose[0], pose[1] - newest.pose[1]);
        const turn = Math.atan2(Math.sin(pose[2] - newest.pose[2]), Math.cos(pose[2] - newest.pose[2]));
        newest.metres += metres;
        newest.wheels = metres > 0.1 ? Math.atan((2.5 * turn) / metres) : -0.5 * action[0][0];
      }
      Object.assign(newest, { action: action[0], step: message.step, pose });
    }),
  );
  await open(page);
  await page.getByTestId("theme-light").click();
  await chooseDriver(page, "expert");
  await page.getByTestId("camera-chase").click();
  const view = page.getByTestId("environment-chase");
  await expect(view).toHaveAttribute("data-ready", "true");
  await expect(view).toHaveAttribute("data-sky", "day");

  /** What the picture must show for the server's newest two frames. */
  const gear = (lights: string) => {
    const throttle = newest.action![1];
    return `${newest.wheels.toFixed(3).replace(/^-(0\.000)$/, "$1")}${throttle < -0.08 ? "b" : ""}${lights}`;
  };
  const shown = async () => ((await view.getAttribute("data-gear")) ?? "").replace(/^-(0\.000)/, "$1");
  await page.getByTestId("btn-play").click();
  await drivePast(page, 90);
  let braked = false;
  let turned = 0;
  for (let stop = 0; stop < 25; stop++) {
    // Pause while it brakes, if it does within half a second; either way the picture must agree.
    await expect.poll(() => (newest.action?.[1] ?? 0) < -0.08, { timeout: 500, intervals: [20] }).toBe(true).catch(() => undefined);
    await pause(page);
    await expect.poll(async () => (await shown()) === gear("")).toBe(true);
    braked ||= (await shown()).endsWith("b");
    turned = Math.max(turned, Math.abs(parseFloat(await shown())));
    if (braked && turned > 0.02) break;
    await page.getByTestId("btn-play").click();
    await expect(page.getByTestId("btn-play")).toHaveText("Pause"); // the server drives again
  }
  expect(braked, "a pause while the car braked").toBe(true);
  expect(turned).toBeGreaterThan(0.02);

  // The tyres have rolled as far as the car has driven.
  await expect.poll(async () => Math.abs(Number(await view.getAttribute("data-rolled")) - newest.metres) < 0.01).toBe(true);
  expect(newest.metres).toBeGreaterThan(20);
  // The Driver camera shows the steering wheel, turned 3 times as far; the Chase camera does not.
  await expect(view).toHaveAttribute("data-steering", "");
  await page.getByTestId("camera-driver").click();
  await expect.poll(async () => Math.abs(Number((await view.getAttribute("data-steering")) || NaN) - 3 * newest.wheels) < 0.002).toBe(true);
  await page.getByTestId("camera-chase").click();
  await expect(view).toHaveAttribute("data-steering", "");
  // Chosen while paused, after a top-down view, the camera still knows how far the wheels were turned.
  await page.getByTestId("camera-follow").click();
  await expect(view).toHaveCount(0);
  await page.getByTestId("camera-chase").click();
  await expect.poll(async () => (await shown()) === gear("")).toBe(true);

  await page.getByTestId("theme-dark").click();
  await expect(view).toHaveAttribute("data-sky", "night");
  await expect.poll(async () => `${await shown()} for ${gear("l")}`).toBe(`${gear("l")} for ${gear("l")}`);
  await page.getByTestId("theme-light").click();
  await expect(view).toHaveAttribute("data-sky", "day");
  await expect.poll(async () => (await shown()) === gear("")).toBe(true);
  expect(errors).toEqual([]);
});

test("a browser that cannot draw in 3D stays with the top-down view and says so", async ({ page }) => {
  await page.addInitScript(() => {
    const original = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (this: HTMLCanvasElement, kind: string, ...rest: unknown[]) {
      return kind.startsWith("webgl") ? null : (original as (...a: unknown[]) => unknown).call(this, kind, ...rest);
    } as typeof original;
  });
  await open(page);
  await page.getByTestId("camera-chase").click();
  await expect(page.getByTestId("notice-3d")).toContainText("could not start");
  await expect(page.getByTestId("camera-follow")).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("environment-chase")).toHaveCount(0);
  await expect(page.getByTestId("environment-canvas").first()).toBeVisible();
  await page.getByTestId("camera-fit").click(); // choosing a camera clears the notice
  await expect(page.getByTestId("notice-3d")).toHaveCount(0);
});

test("when the 3D picture is lost while driving, the view goes back to top-down and Chase can be tried again", async ({
  page,
}) => {
  await open(page);
  await page.getByTestId("camera-chase").click();
  const chase = page.getByTestId("environment-chase");
  await expect(chase).toHaveAttribute("data-ready", "true");
  await chase.locator("canvas[data-engine]").evaluate((canvas: HTMLCanvasElement) => {
    canvas.getContext("webgl2")!.getExtension("WEBGL_lose_context")!.loseContext();
  });
  await expect(page.getByTestId("notice-3d")).toContainText("stopped");
  await expect(page.getByTestId("camera-follow")).toHaveAttribute("aria-pressed", "true");
  await page.getByTestId("camera-chase").click();
  await expect(chase).toHaveAttribute("data-ready", "true");
  await expect(page.getByTestId("notice-3d")).toHaveCount(0);
});
