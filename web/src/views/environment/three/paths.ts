// The selected car's decision trail and the two what-if paths in the 3D world (task 13.6, ADR-156), as
// ribbons flat on the road (`ribbons.ts`) in the top-down view's colours and widths (`../pathLooks.ts`).
// Loaded together with `chaseRenderer.ts`, its only user.
//
// They are painted without writing depth, like the ground they lie on, so they cannot flicker with it;
// a car or a barrier in front still covers them. The order is the top-down view's: trail, rays, what-if paths.

import {
  BufferAttribute,
  BufferGeometry,
  CircleGeometry,
  Color,
  DoubleSide,
  DynamicDrawUsage,
  Group,
  Mesh,
  MeshBasicMaterial,
} from "three";

import { ghostLooks, type LineLook, trailCasing, trailJoined, trailLook } from "../pathLooks";
import type { Theme } from "../scene";
import type { SceneData } from "../sceneData";
import { splitAlpha, toMap, toWorld3D } from "./coords";
import { DASH_METRES_PER_PIXEL, dashes, METRES_PER_PIXEL, type Strips, strips } from "./ribbons";

const TRAIL_ORDER = 2.1; // painted after the ground's layers (0 to 2) and before the elites' rings and the rays (3 to 6)
const GHOST_ORDER = 7; // after the rays, before the cars (10)

/** One painted piece as a test reads it back: its two ends on the map, "#rrggbb", opacity and width (metres). */
export interface Piece {
  from: [number, number];
  to: [number, number];
  colour: string;
  alpha: number;
  width: number;
}

/** A mesh of quads with a colour each, whose memory on the graphics card is reused from picture to picture. */
class Ribbon {
  private readonly geometry = new BufferGeometry();
  private readonly material = new MeshBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, side: DoubleSide, fog: false });
  readonly mesh = new Mesh(this.geometry, this.material);
  private room = 0; // quads that fit
  private count = 0;

  constructor(order: number) {
    this.mesh.renderOrder = order;
    this.mesh.frustumCulled = false;
    this.mesh.visible = false;
  }

  private grow(quads: number) {
    this.room = Math.max(quads, 2 * this.room, 64);
    this.geometry.dispose(); // a buffer cannot grow on the graphics card, so it gets a new one
    for (const [name, size] of [["position", 3], ["color", 4]] as const) {
      this.geometry.setAttribute(name, new BufferAttribute(new Float32Array(this.room * 4 * size), size).setUsage(DynamicDrawUsage));
    }
    const indices = Array.from({ length: this.room }, (_, q) => [0, 1, 2, 0, 2, 3].map((corner) => 4 * q + corner));
    this.geometry.setIndex(indices.flat());
  }

  /** Show these quads, each coloured by `lookOf` its piece. */
  show({ positions, pieces }: Strips, lookOf: (piece: number) => LineLook) {
    this.count = pieces.length;
    this.mesh.visible = this.count > 0;
    if (this.count === 0) return;
    if (this.count > this.room) this.grow(this.count);
    const place = this.geometry.getAttribute("position") as BufferAttribute;
    const paint = this.geometry.getAttribute("color") as BufferAttribute;
    (place.array as Float32Array).set(positions);
    const known = new Map<string, { colour: Color; alpha: number }>(); // a trail has two colours, not 1,800
    pieces.forEach((piece, q) => {
      const look = lookOf(piece);
      let split = known.get(look.colour);
      if (split === undefined) {
        const { colour, alpha } = splitAlpha(look.colour);
        known.set(look.colour, (split = { colour: new Color(colour), alpha }));
      }
      const { r, g, b } = split.colour;
      for (let corner = 0; corner < 4; corner++) paint.setXYZW(4 * q + corner, r, g, b, split.alpha * look.alpha);
    });
    place.needsUpdate = paint.needsUpdate = true;
    this.geometry.setDrawRange(0, 6 * this.count);
  }

  hide() {
    this.count = 0;
    this.mesh.visible = false;
  }

  /** What is shown, read back from the numbers the graphics card gets. */
  read(): Piece[] {
    const place = this.geometry.getAttribute("position");
    const paint = this.geometry.getAttribute("color");
    return Array.from({ length: this.count }, (_, q) => {
      const corner = [0, 1, 2, 3].map((k) => toMap(place.getX(4 * q + k), place.getZ(4 * q + k)));
      const middle = (a: number[], b: number[]): [number, number] => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      const colour = new Color(paint.getX(4 * q), paint.getY(4 * q), paint.getZ(4 * q));
      return {
        from: middle(corner[0], corner[1]),
        to: middle(corner[3], corner[2]),
        colour: `#${colour.getHexString()}`,
        alpha: paint.getW(4 * q),
        width: Math.hypot(corner[0][0] - corner[1][0], corner[0][1] - corner[1][1]),
      };
    });
  }

  dispose() {
    this.geometry.dispose();
    this.material.dispose();
  }
}

export interface PathLayer {
  group: Group;
  place(data: SceneData, theme: Theme): void;
  /** The coloured pieces of the trail, of the real path's dashes and of the what-if path. */
  read(): { trail: Piece[]; real: Piece[]; whatIf: Piece[] };
  /** The map point of the dot where the real path ends, or null without one. */
  end(): [number, number] | null;
  dispose(): void;
}

export function pathLayer(): PathLayer {
  const group = new Group();
  const ribbon = (order: number) => {
    const made = new Ribbon(order);
    group.add(made.mesh);
    return made;
  };
  const trailEdge = ribbon(TRAIL_ORDER);
  const trailLine = ribbon(TRAIL_ORDER + 0.1);
  const realEdge = ribbon(GHOST_ORDER);
  const realLine = ribbon(GHOST_ORDER + 0.1);
  const whatIfEdge = ribbon(GHOST_ORDER + 0.2);
  const whatIfLine = ribbon(GHOST_ORDER + 0.3);
  const ribbons = [trailEdge, trailLine, realEdge, realLine, whatIfEdge, whatIfLine];

  const disc = new CircleGeometry(1, 24).rotateX(-Math.PI / 2); // flat on the ground
  const dots = [0.4, 0.5].map((above) => {
    const dot = new Mesh(disc, new MeshBasicMaterial({ transparent: true, depthWrite: false, fog: false }));
    dot.renderOrder = GHOST_ORDER + above;
    dot.visible = false;
    group.add(dot);
    return dot;
  });

  /** The whole of `points` as one line that looks like `look`. */
  const whole = (target: Ribbon, points: number[][], look: LineLook) =>
    target.show(strips(points, () => look.width * METRES_PER_PIXEL), () => look);

  return {
    group,
    place({ trail, ghost }, theme) {
      for (const shown of ribbons) shown.hide();
      for (const dot of dots) dot.visible = false;
      if (trail !== null) {
        const { steps, points, values } = trail;
        const casing = trailCasing(values);
        const looks = steps.map((_, k) => trailLook(theme, values, k));
        const joined = (width: (k: number) => number) => (k: number) =>
          trailJoined(steps, k) ? width(k) * METRES_PER_PIXEL : null;
        trailEdge.show(strips(points, joined(() => casing.width)), () => casing);
        trailLine.show(strips(points, joined((k) => looks[k].width)), (k) => looks[k]);
      }
      if (ghost !== null) {
        const { real, whatIf, end } = ghostLooks(theme);
        whole(realEdge, ghost.real, real.casing);
        const [on, off] = real.dash.map((pixels) => pixels * DASH_METRES_PER_PIXEL);
        const cut = dashes(ghost.real, on, off).map((dash) => strips(dash, () => real.line.width * METRES_PER_PIXEL));
        realLine.show({ positions: cut.flatMap((s) => s.positions), pieces: cut.flatMap((s) => s.pieces) }, () => real.line);
        whole(whatIfEdge, ghost.what_if, whatIf.casing);
        whole(whatIfLine, ghost.what_if, whatIf.line);
        [end.dark, end.bright].forEach(({ colour, radius }, k) => {
          const split = splitAlpha(colour);
          dots[k].material.color.set(split.colour);
          dots[k].material.opacity = split.alpha;
          dots[k].position.set(...toWorld3D(ghost.real_end[0], ghost.real_end[1]));
          dots[k].scale.setScalar(radius * METRES_PER_PIXEL);
          dots[k].visible = true;
        });
      }
    },
    read: () => ({ trail: trailLine.read(), real: realLine.read(), whatIf: whatIfLine.read() }),
    end: () => (dots[1].visible ? toMap(dots[1].position.x, dots[1].position.z) : null),
    dispose() {
      for (const made of ribbons) made.dispose();
      for (const { material } of dots) material.dispose();
      disc.dispose();
    },
  };
}
