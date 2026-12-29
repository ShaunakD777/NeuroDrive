import { expect, type Locator, type Page, test } from "@playwright/test";

import { chooseDriver, drivePast, pause, settled } from "./helpers";

// Limitation LV.5: the tags on the track (the car's name, STEP, WHAT-IF, GHOST) stay on the picture,
// and the camera does not start a new glide at every step while an earlier drive is scrubbed.

interface Tag {
  text: string;
  left: number;
  top: number;
  right: number;
  bottom: number;
}

declare global {
  interface Window {
    drawnTags: Tag[];
  }
}

/** Note every pill the track's canvas draws: its box (roundRect) and then its text (fillText). */
async function watchTags(page: Page) {
  await page.addInitScript(() => {
    window.drawnTags = [];
    const proto = CanvasRenderingContext2D.prototype;
    const { roundRect, fillText } = proto;
    let box = [0, 0, 0, 0];
    proto.roundRect = function (x: number, y: number, w: number, h: number, ...rest) {
      box = [x, y, w, h];
      return roundRect.call(this, x, y, w, h, ...rest);
    };
    proto.fillText = function (text: string, ...rest) {
      const [left, top, w, h] = box;
      window.drawnTags.push({ text, left, top, right: left + w, bottom: top + h });
      return fillText.call(this, text, ...rest);
    };
  });
}

/** Drag the picture until the point `at()` is at (x, y) on it, and return the tags drawn there. */
async function dragTo(page: Page, canvas: Locator, at: () => Promise<[number, number]>, x: number, y: number): Promise<Tag[]> {
  const [px, py] = await at();
  // Pressed where no floating panel lies over the picture.
  const [sx, sy] = await canvas.evaluate((c) => {
    const r = c.getBoundingClientRect();
    for (let part = 0.8; part > 0.2; part -= 0.05) {
      const [x, y] = [r.left + r.width / 2, r.top + r.height * part];
      if (document.elementFromPoint(x, y) === c && document.elementFromPoint(x + 10, y + 10) === c) return [x, y];
    }
    throw new Error("no free spot on the picture");
  });
  await page.mouse.move(sx, sy);
  await page.mouse.down();
  await page.mouse.move(sx + 10, sy + 10); // past the threshold that tells a drag from a click
  await page.evaluate(() => (window.drawnTags = []));
  await page.mouse.move(sx + x - px, sy + y - py);
  await settled(canvas);
  await page.mouse.up();
  await settled(canvas);
  const [nx, ny] = await at();
  expect(Math.hypot(nx - x, ny - y)).toBeLessThan(3);
  // Only the last drawing counts: the same text drawn earlier in the drag stood elsewhere.
  return page.evaluate(() => [...new Map(window.drawnTags.map((t) => [t.text, t])).values()]);
}

/** Drag `at` to every edge and check that the tag starting with `name` is whole on the picture. */
async function staysOn(page: Page, canvas: Locator, name: string, at: () => Promise<[number, number]>) {
  const { width: w, height: h } = (await canvas.boundingBox())!;
  for (const [x, y] of [[w / 2, 6], [w / 2, h - 6], [6, h / 2], [w - 6, h / 2], [w - 6, 6]]) {
    const where = `${name} at ${Math.round(x)}, ${Math.round(y)} of ${w} × ${h}`;
    const tag = (await dragTo(page, canvas, at, x, y)).find((t) => t.text.startsWith(name));
    expect(tag, where).toBeTruthy();
    expect(Math.min(tag!.left, tag!.top, w - tag!.right, h - tag!.bottom), where).toBeGreaterThanOrEqual(1.5);
  }
}

const firstCar = (canvas: Locator, index = 0) => async (): Promise<[number, number]> => {
  const cars = ((await canvas.getAttribute("data-cars")) ?? "").split(",");
  const [x, y] = cars.at(index)!.split(":").map(Number);
  return [x, y];
};

test("the car's tag stays on the picture, goes below a car at the top, and leaves with the car", async ({ page }) => {
  await watchTags(page);
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await chooseDriver(page, "expert");
  const canvas = page.getByTestId("environment-canvas").first();
  await settled(canvas);
  const car = firstCar(canvas);
  await staysOn(page, canvas, "CAR 1", car);
  const { width: w } = (await canvas.boundingBox())!;
  const below = (await dragTo(page, canvas, car, w / 2, 20)).find((t) => t.text === "CAR 1")!;
  expect(below.top).toBeGreaterThan(30); // under the car, not on it
  expect((await dragTo(page, canvas, car, w / 2, -10)).map((t) => t.text)).not.toContain("CAR 1");
});

test("the STEP tag stays on the picture while looking back", async ({ page }) => {
  await watchTags(page);
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await chooseDriver(page, "expert");
  await page.getByTestId("btn-play").click();
  await drivePast(page, 40);
  await pause(page);
  await page.getByTestId("trail-slider").fill("20");
  const canvas = page.getByTestId("environment-canvas").first();
  await expect(canvas).toHaveAttribute("data-moment", "20");
  await settled(canvas);
  await staysOn(page, canvas, "STEP 20", async () => {
    const points = ((await canvas.getAttribute("data-trail")) ?? "").split(",").map((p) => p.split(":").map(Number));
    const [, x, y] = points.find(([step]) => step === 20)!;
    return [x, y];
  });
});

test.describe("beside the other views", () => {
  test.use({ viewport: { width: 1920, height: 1080 } });

  test("the WHAT-IF and GHOST tags stay on the picture", async ({ page }) => {
    test.setTimeout(120_000);
    await watchTags(page);
    await page.goto("/#/environment");
    await expect(page.getByTestId("hud-step")).toHaveText("0");
    await chooseDriver(page, "random_networks");
    await page.getByTestId("layout-all").click();
    const canvas = page.getByTestId("environment-canvas").first();
    await page.getByTestId("net-node-3-0").click();
    await page.getByTestId("whatif-6").fill("0.9");
    await expect(canvas).toHaveAttribute("data-ghost", /\d/);
    await settled(canvas);
    await staysOn(page, canvas, "WHAT-IF", async () => {
      const [x, y] = (await canvas.getAttribute("data-ghost"))!.split(",").map(Number);
      const [cx, cy, scale] = (await canvas.getAttribute("data-camera"))!.split(":").map(Number);
      const { width: w, height: h } = (await canvas.boundingBox())!;
      return [w / 2 + (x - cx) * scale, h / 2 - (y - cy) * scale];
    });

    const { runs } = (await (await page.request.get("/api/runs")).json()) as { runs: { run_id: string; status: string }[] };
    const ga = runs.find((r) => r.run_id.endsWith("-ga-e2e") && r.status === "completed")!.run_id;
    await page.getByTestId("experiment-tab-timeline").click();
    await expect(page.getByTestId("timeline-run")).toBeEnabled();
    await page.getByTestId("timeline-run").selectOption(ga);
    const slider = page.getByTestId("timeline-slider");
    await slider.fill((await slider.getAttribute("max"))!); // generation 2 races generation 1's champion
    await expect(page.getByTestId("timeline-label")).toHaveAttribute("data-unit", "2");
    await page.getByTestId("timeline-race").click();
    await expect(canvas).toHaveAttribute("data-race", "2:0:1");
    await settled(canvas);
    await staysOn(page, canvas, "GHOST", firstCar(canvas, -1)); // the ghost is the last car
  });
});

test.describe("with glides on", () => {
  test.use({ reducedMotion: "no-preference" });

  test("the camera glides into the look-back and then follows every step directly", async ({ page }) => {
    await page.goto("/#/environment");
    await expect(page.getByTestId("hud-step")).toHaveText("0");
    await chooseDriver(page, "expert");
    await page.getByTestId("speed-2").click();
    await page.getByTestId("btn-play").click();
    await drivePast(page, 200);
    await pause(page);
    const canvas = page.getByTestId("environment-canvas").first();
    await settled(canvas);
    /** The different cameras drawn while `act` runs and until the picture rests. */
    const cameras = async (act: () => Promise<void>) => {
      const seen = await canvas.evaluateHandle((c: HTMLElement) => {
        const list = [c.dataset.camera!];
        const observer = new MutationObserver(() => {
          if (c.dataset.camera !== list.at(-1)) list.push(c.dataset.camera!);
        });
        observer.observe(c, { attributes: true, attributeFilter: ["data-camera"] });
        return list;
      });
      await act();
      await settled(canvas);
      return (await seen.jsonValue()).map((text) => text.split(":").map(Number));
    };
    const slider = page.getByTestId("trail-slider");
    const entered = await cameras(async () => {
      await slider.fill("150");
      await expect(canvas).toHaveAttribute("data-moment", "150");
    });
    expect(entered.length).toBeGreaterThan(5); // one glide, drawn as many small moves

    const scrubbed = await cameras(async () => {
      for (let step = 149; step >= 130; step--) {
        await slider.press("ArrowLeft");
        await expect(canvas).toHaveAttribute("data-moment", String(step));
      }
    });
    expect(scrubbed.length).toBeLessThanOrEqual(21); // one place per step, nothing between
    expect(scrubbed.length).toBeGreaterThan(10);
    // Always further back, never a turn towards the present in between.
    const [x0, y0] = entered[0];
    const away = scrubbed.map(([x, y]) => Math.hypot(x - x0, y - y0));
    for (let k = 1; k < away.length; k++) expect(away[k]).toBeGreaterThan(away[k - 1]);
  });
});
