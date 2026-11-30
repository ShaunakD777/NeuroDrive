import { expect, test, type Page } from "@playwright/test";

// Small windows and the All layout (redesign step R1, ADR-066). Every view works in the space it
// is given: the page never scrolls sideways, no control sticks out of its view, and the
// Environment's track is on screen. Checked at a phone, a tablet and a laptop width, in every
// layout, with the default scenario (one keyboard car).

const SIZES = [
  { width: 390, height: 844 },
  { width: 768, height: 900 },
  { width: 1440, height: 900 },
];

const SCREENS = [
  { mode: "page", route: "environment" },
  { mode: "page", route: "network" },
  { mode: "page", route: "experiment" },
  { mode: "split", route: "environment" },
  { mode: "all", route: "environment" },
] as const;

interface Measure {
  sideways: number;
  cut: string[];
  track: number | null;
}

/** Sideways scroll, controls outside their view, and how many px of the track are on screen. */
async function measure(page: Page): Promise<Measure> {
  return page.evaluate(() => {
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const views = [...document.querySelectorAll<HTMLElement>(".workspace .view")].filter(
      (v) => !v.closest(".drawer") && !v.parentElement?.closest(".view"),
    );
    const cut: string[] = [];
    for (const v of views) {
      const r = v.getBoundingClientRect();
      for (const el of v.querySelectorAll<HTMLElement>("button, select, input, a[href], [role=tab]")) {
        const e = el.getBoundingClientRect();
        if (e.width === 0 || e.height === 0 || getComputedStyle(el).visibility === "hidden") continue;
        // A control inside a box that scrolls sideways on purpose can be reached.
        let p = el.parentElement;
        let reachable = false;
        while (p !== null && p !== v) {
          const o = getComputedStyle(p).overflowX;
          if ((o === "auto" || o === "scroll") && p.scrollWidth > p.clientWidth) reachable = true;
          p = p.parentElement;
        }
        if (reachable) continue;
        if (e.right > Math.min(r.right, vw) + 1 || e.left < Math.max(r.left, 0) - 1)
          cut.push(el.dataset.testid ?? el.getAttribute("aria-label") ?? el.textContent?.trim().slice(0, 24) ?? el.tagName);
      }
    }
    const canvas = document.querySelector<HTMLElement>(".workspace [data-testid=environment-canvas]");
    let track: number | null = null;
    if (canvas !== null) {
      const c = canvas.getBoundingClientRect();
      track = Math.max(0, Math.min(c.bottom, vh) - Math.max(c.top, 0));
    }
    return { sideways: document.documentElement.scrollWidth - vw, cut, track };
  });
}

for (const size of SIZES) {
  test.describe(`${size.width} × ${size.height}`, () => {
    test.use({ viewport: size });
    for (const screen of SCREENS) {
      test(`${screen.mode} layout on ${screen.route}: no sideways scroll, nothing cut off, the track in view`, async ({
        page,
      }) => {
        await page.addInitScript((mode) => {
          localStorage.setItem("neurodrive.layout.v1", JSON.stringify({ mode }));
        }, screen.mode);
        await page.goto(`/#/${screen.route}`);
        await expect(page.getByTestId("connection-badge")).toHaveAttribute("data-status", "connected", {
          timeout: 15_000,
        });
        // The scenario's first frame has arrived, so every control the view shows is there.
        await expect(page.getByTestId("environment-canvas").first()).toHaveAttribute("data-cars", /\d/, {
          timeout: 15_000,
        });
        const m = await measure(page);
        expect(m.sideways, "the page scrolls sideways by").toBe(0);
        expect(m.cut, "controls outside their view").toEqual([]);
        if (screen.route === "environment") expect(m.track, "px of track on screen").toBeGreaterThanOrEqual(240);
        // A narrow window stacks Split and All; a wide one keeps them side by side.
        const stacked = await page.getByTestId("layout-stack").count();
        expect(stacked).toBe(screen.mode !== "page" && size.width < 860 ? 1 : 0);
      });
    }
  });
}
