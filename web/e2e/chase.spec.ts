import { expect, type Page, test } from "@playwright/test";

import { chooseDriver, drivePast, pause, roadDrawn, setCars, startAtRandom } from "./helpers";

// The 3D cameras, Chase (task 13.2, ADR-156) and Driver (task 13.4). Their box reports what stands in the
// 3D world: data-road, data-cars ("x:y:ψ" per car, on the map), data-eye (the camera, "X:Y:Z") and
// data-rays (where each drawn ray ends, "x:y" on the map).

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
  await expect(chase.locator("canvas")).toBeVisible();
  await expect(page.getByTestId("environment-view").getByTestId("environment-canvas")).toBeHidden();
  const road = await page.getByTestId("environment-canvas").first().getAttribute("data-road");
  await expect(chase).toHaveAttribute("data-road", road!);
  for (const off of ["toggle-trail", "zoom-in", "zoom-out"]) {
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
  await expect(page.getByTestId("toggle-trail")).toBeEnabled();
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
  await drivePast(page, 300); // through the loop's first bend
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
  // Every picture has the car on the server's path: never beside it, never ahead of the last frame.
  const offPath = drawn.map((p) => Math.min(...path.slice(1).map((b, k) => distanceToLine(p, path[k], b))));
  expect(Math.max(...offPath)).toBeLessThan(0.05);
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

test("both 3D cameras draw the five rays as long as the server says, and Driver looks from the driver's eyes", async ({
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
  const { x, y } = pose();
  await expect(view).toHaveAttribute("data-eye", [x, 1.1, -y].map((v) => v.toFixed(3)).join(":"));

  // Chase draws the same rays, in the same 3D canvas.
  const canvas = await view.locator("canvas").elementHandle();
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
  await chase.locator("canvas").evaluate((canvas: HTMLCanvasElement) => {
    canvas.getContext("webgl2")!.getExtension("WEBGL_lose_context")!.loseContext();
  });
  await expect(page.getByTestId("notice-3d")).toContainText("stopped");
  await expect(page.getByTestId("camera-follow")).toHaveAttribute("aria-pressed", "true");
  await page.getByTestId("camera-chase").click();
  await expect(chase).toHaveAttribute("data-ready", "true");
  await expect(page.getByTestId("notice-3d")).toHaveCount(0);
});
