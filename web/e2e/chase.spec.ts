import { expect, type Page, test } from "@playwright/test";

import { chooseDriver, drivePast, pause, roadDrawn, setCars, startAtRandom } from "./helpers";

// The Chase camera, the first 3D picture (task 13.2, ADR-156). Its box reports what stands in the 3D
// world: data-road, data-cars ("x:y:ψ" per car, on the map) and data-eye (the camera, "X:Y:Z").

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
  for (const off of ["toggle-rays", "toggle-trail", "zoom-in", "zoom-out"]) {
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
  await expect(page.getByTestId("toggle-rays")).toBeEnabled();
  await page.getByTestId("camera-chase").click();
  await expect(chase).toHaveAttribute("data-ready", "true");
  await agrees();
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
