// The tags over the cars in the 3D picture (task 13.5, ADR-156), on a 2D canvas that lies over it: car
// numbers, the badges of stopped cars, the ghost's tag and, while an earlier step is looked at, the tags
// of the car now and of the place it was at, and the what-if car's (task 13.6). The same rules and the same drawing as from above
// (`cars.ts`, `drawCars.ts`), except that "pixels per metre" differs from car to car here: f / depth.
// No Three.js: the caller says where a point is on screen.

import { BADGES, bodyColor, bodyOf, LABEL_SCALE, nameTag, showCarNumbers } from "../cars";
import { numberTag, raceGhostTag, selectionTag, statusBadge, statusDot } from "../drawCars";
import type { Size } from "../geometry";
import type { Theme } from "../scene";
import type { SceneData } from "../sceneData";

/** A place on the picture: pixels from its top left corner, and how many pixels one metre is there. */
export interface Spot {
  x: number;
  y: number;
  scale: number;
}

/** What stands over one car. */
export interface Mark {
  number: boolean;
  /** Its name: only the selected car, and only while the camera is at an earlier step. */
  name: boolean;
  ghost: boolean;
  badge: "full" | "dot" | null;
}

/**
 * What stands over car `i` where a metre is `scale` pixels. The selected car's name is left out while the
 * camera is at that car: it would cover the road ahead, and the panel names it. Example: a crashed car
 * 100 m away with f = 693 px has 6.9 px per metre, above 3.2, so a full badge; at 300 m (2.3) a dot.
 */
export function markOf({ frame, scenario, selected, moment, compact }: SceneData, i: number, scale: number): Mark {
  const info = scenario?.population ?? null;
  const count = frame?.cars.x.length ?? 0;
  const ghost = info !== null && info.ghost_car === i;
  const stopped = !ghost && BADGES[frame?.cars.status[i] ?? 0] !== undefined;
  return {
    number: i !== selected && showCarNumbers(info, count, scale, compact),
    name: i === selected && moment !== null,
    ghost: ghost && i !== selected,
    badge: !stopped ? null : scale >= LABEL_SCALE || i === selected ? "full" : "dot",
  };
}

const TAG_HEIGHT = 1.15; // metres above the road: just over the car
const GAP = 12; // pixels from there to the first tag's middle
const LINE = 19; // pixels from one tag's middle to the next one's above it

export interface CarLabels {
  resize(size: Size, ratio: number): void;
  /** Draw the tags; `spot` says where map point (x, y) at a height is on screen, null if not in front. */
  draw(data: SceneData, theme: Theme, spot: (x: number, y: number, height: number) => Spot | null): void;
  dispose(): void;
}

export function carLabels(host: HTMLElement): CarLabels {
  const canvas = document.createElement("canvas");
  canvas.className = "env-car-labels";
  host.append(canvas);
  const ctx = canvas.getContext("2d");
  let size: Size = { w: 0, h: 0 };
  let density = 1;

  return {
    resize(next, ratio) {
      size = next;
      density = ratio;
      canvas.width = Math.max(1, Math.round(size.w * ratio));
      canvas.height = Math.max(1, Math.round(size.h * ratio));
      canvas.style.width = `${size.w}px`;
      canvas.style.height = `${size.h}px`;
    },
    draw(data, theme, spot) {
      const { frame, scenario, moment, ghost } = data;
      if (ctx === null) return;
      ctx.setTransform(density, 0, 0, density, 0, 0);
      ctx.clearRect(0, 0, size.w, size.h);
      if (frame === null || scenario === null) return;
      const info = scenario.population;
      const { x, y, status } = frame.cars;
      const places = x
        .map((_, i) => ({ i, at: spot(x[i], y[i], TAG_HEIGHT) }))
        .filter((place): place is { i: number; at: Spot } => place.at !== null)
        .sort((a, b) => a.at.scale - b.at.scale); // the nearest car's tags on top
      const names: (() => void)[] = []; // painted after every badge, so none covers them
      for (const { i, at } of places) {
        const mark = markOf(data, i, at.scale);
        const on = { point: [at.x, at.y] as [number, number], size };
        let line = at.y - GAP;
        if (mark.number) {
          numberTag(ctx, theme, i, bodyColor(theme, bodyOf(info, x.length, i, data.selected)), at.x, line, on);
          line -= LINE;
        }
        if (mark.name) {
          const y0 = line;
          names.push(() => selectionTag(ctx, theme, nameTag(scenario.policy, info, i), at.x, y0, on, "center"));
          line -= LINE;
        }
        if (mark.ghost && info !== null) {
          const y0 = line;
          names.push(() => raceGhostTag(ctx, info, at.x + GAP, y0, on));
          line -= LINE;
        }
        if (mark.badge === "dot") statusDot(ctx, theme[BADGES[status[i]].colour], at.x, at.y);
        if (mark.badge === "full") statusBadge(ctx, BADGES[status[i]].glyph, theme[BADGES[status[i]].colour], at.x, line);
      }
      names.forEach((paint) => paint());
      const at = moment === null ? null : spot(moment.x, moment.y, TAG_HEIGHT);
      if (moment !== null && at !== null) {
        // Beside the car, so it does not cover the present car's name straight ahead.
        selectionTag(ctx, theme, `STEP ${moment.step}`, at.x + 1.2 * at.scale, at.y, { point: [at.x, at.y], size });
      }
      const end = ghost === null ? null : spot(ghost.what_if_end[0], ghost.what_if_end[1], TAG_HEIGHT);
      if (ghost !== null && end !== null) {
        selectionTag(ctx, theme, `WHAT-IF · ${ghost.seconds} s`, end.x + 1.2 * end.scale, end.y, { point: [end.x, end.y], size });
      }
    },
    dispose() {
      canvas.remove();
    },
  };
}
