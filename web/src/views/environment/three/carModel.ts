// The race car of the 3D cameras (task 13.7, ADR-156), built from shapes in code: nothing is downloaded.
// It is the top-down view's car (`drawCars.ts`) given a height: 4.5 × 2.0 m, centred on its position,
// pointing along +X, with Y up and Z to the right. Loaded together with `chaseRenderer.ts`.
//
// It comes in parts, because each is coloured or moved in its own way: the painted body takes the car's
// colour, the trim (cockpit, helmet) keeps its own, the slick tyres wear a picture (`tyrePicture.ts`), the front
// wheels turn, the tail lamps glow and brighten, and the headlights' beam lies on the road at night.

import {
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  Color,
  CapsuleGeometry,
  CylinderGeometry,
  Float32BufferAttribute,
  LatheGeometry,
  Mesh,
  RingGeometry,
  SphereGeometry,
  Vector2,
  Vector3,
} from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

const RIM = "#8d929b";
const HUB = "#25282d"; // the dark dish behind the spokes
const DARK = "#1d2025"; // cockpit, floor and wing posts
const COCKPIT_LINING = "#24272c";
export const SUIT = "#8f7fd6"; // the selected car's driver, near the violet of the helmet
/** The middle of the helmet: metres forward, up and to the right. */
export const HELMET: [number, number, number] = [-0.24, 0.76, 0];
const LAMP_OFF = "#5a1512";

/** The share of the tyre picture's height that is plain white, at its top: what the rim, which has its own colour, wears. */
export const WHITE_STRIP = 1 / 9;
/**
 * A tyre's outline from its inner edge on one side over the tread to the other: [share of the radius, share of
 * half the width, height in the picture]. The sidewalls take 0 to 0.3 and 0.7 to 1 of the picture and bulge a
 * little, the shoulders are round and the tread between them is flat and has no grooves: a slick.
 */
const SIDE: [number, number, number][] = [[0.6, 0.86, 0], [0.72, 0.98, 0.1], [0.86, 1, 0.2], [0.95, 0.96, 0.27], [0.987, 0.87, 0.31], [1, 0.74, 0.35]];
const OUTLINE = [...SIDE.map(([r, z, v]) => [r, -z, v]), ...SIDE.map(([r, z, v]) => [r, z, 1 - v]).reverse()];
const SPOKES = 9;

/** Where the two front wheels stand: metres forward, up (also the tyres' radius) and to each side. */
export const FRONT_WHEEL = { forward: 1.32, up: 0.34, side: 0.79 };

/** One slice across the body: metres forward, half its width, its lowest and its highest point. */
type Slice = [x: number, halfWidth: number, bottom: number, top: number];

/** Give every corner of `geometry` one colour, and leave out what the parts do not share. */
export function tinted(geometry: BufferGeometry, css: string): BufferGeometry {
  const flat = geometry.index === null ? geometry : geometry.toNonIndexed();
  if (flat !== geometry) geometry.dispose();
  flat.deleteAttribute("uv");
  const { r, g, b } = new Color(css);
  const count = flat.getAttribute("position").count;
  return flat.setAttribute("color", new BufferAttribute(Float32Array.from({ length: 3 * count }, (_, i) => [r, g, b][i % 3]), 3));
}

/**
 * A smooth skin over slices from front to back, `side` metres right of the middle, closed at both ends. Each slice
 * has `RING` corners. Triangles with a corner that `open` says yes to are left out.
 */
function skin(slices: Slice[], side = 0, RING = 16, open: (x: number, y: number, z: number) => boolean = () => false): BufferGeometry {
  const positions: number[] = [];
  const indices: number[] = [];
  // A slice is a rounded rectangle: a circle whose sine and cosine are pushed towards ±1.
  const pushed = (v: number) => Math.sign(v) * Math.abs(v) ** 0.6;
  for (const [x, halfWidth, bottom, top] of slices) {
    for (let k = 0; k < RING; k++) {
      const a = (2 * Math.PI * k) / RING;
      positions.push(x, (bottom + top) / 2 + ((top - bottom) / 2) * pushed(Math.sin(a)), side + halfWidth * pushed(Math.cos(a)));
    }
  }
  for (let s = 0; s + 1 < slices.length; s++) {
    for (let k = 0; k < RING; k++) {
      const [a, b] = [s * RING + k, s * RING + ((k + 1) % RING)];
      indices.push(a, b, a + RING, b, b + RING, a + RING);
    }
  }
  const kept = indices.flatMap((_, i) => {
    if (i % 3 !== 0) return [];
    const corners = indices.slice(i, i + 3);
    return corners.some((c) => open(positions[3 * c], positions[3 * c + 1], positions[3 * c + 2])) ? [] : corners;
  });
  const last = (slices.length - 1) * RING;
  for (let k = 1; k + 1 < RING; k++) kept.push(0, k + 1, k, last, last + k, last + k + 1);
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(positions, 3));
  geometry.setIndex(kept);
  geometry.computeVertexNormals();
  return geometry;
}

/** The opening the driver sits in: its middle, half its length and half its width, metres. */
export const COCKPIT = { x: 0.06, length: 0.5, width: 0.25 };

/**
 * A surface over rings of the opening's shape, each `scale` times its size and at height `y`, from outside to
 * inside; `closed` adds a floor at the last one.
 */
function cockpitRings(rings: [scale: number, y: number][], closed = false): BufferGeometry {
  const around = 36;
  const positions: number[] = [];
  const indices: number[] = [];
  const pushed = (v: number) => Math.sign(v) * Math.abs(v) ** 0.75; // between an ellipse and a rectangle
  for (const [scale, y] of rings) {
    for (let k = 0; k < around; k++) {
      const a = (2 * Math.PI * k) / around;
      positions.push(COCKPIT.x + scale * COCKPIT.length * pushed(Math.cos(a)), y, scale * COCKPIT.width * pushed(Math.sin(a)));
    }
  }
  for (let i = 0; i + 1 < rings.length; i++) {
    for (let k = 0; k < around; k++) {
      const [a, b] = [i * around + k, i * around + ((k + 1) % around)];
      indices.push(a, a + around, b, b, a + around, b + around);
    }
  }
  const last = (rings.length - 1) * around;
  if (closed) for (let k = 1; k + 1 < around; k++) indices.push(last, last + k + 1, last + k);
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(positions, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

/** A mirror's face, metres: where its middle is, and half its width and height. */
const MIRROR = { x: 0.53, y: 0.735, side: 0.6, width: 0.125, height: 0.058 };
/** Turn a mirror built around the origin, facing back, a little towards the driver, and put it on its side. */
const asMirror = (geometry: BufferGeometry, side: number) =>
  geometry.rotateY(-0.15 * side).translate(MIRROR.x, MIRROR.y, side * MIRROR.side);

/** The painted housing: round at the front, open to the rounded face at the back. */
export const mirrorHousing = (side: number): BufferGeometry => {
  const { width: w, height: h } = MIRROR;
  const slices = [[0.125, 0.3], [0.115, 0.6], [0.09, 0.84], [0.05, 0.97], [0, 1]].map(([x, share]): Slice => [x, share * w, -share * h, share * h]);
  return asMirror(skin(slices, 0, 32), side);
};

/**
 * What the driver sees of a mirror: a thin dark frame and the glass in it, both with the housing's own outline
 * |z / w|^(10/3) + |y / h|^(10/3) = 1, a little smaller. The glass has a painted picture, sky over a dark line of trees
 * over the road, which never changes: it reflects nothing.
 */
export function mirrorFace(side: number): BufferGeometry {
  const { width: w, height: h } = MIRROR;
  /** The outline `share` times its size, `x` behind the housing, coloured from bottom (−1) to top (1) by `rows`. */
  const plate = (share: number, x: number, rows: [height: number, css: string][]) => {
    const [positions, colours, indices]: number[][] = [[], [], []];
    const columns = 8;
    rows.forEach(([v, css], i) => {
      const { r, g, b } = new Color(css);
      const reach = (1 - Math.abs(v) ** (10 / 3)) ** 0.3;
      for (let k = 0; k <= columns; k++) {
        const u = (2 * k) / columns - 1;
        positions.push(-x, share * h * v, share * w * reach * u);
        const light = 1 - 0.14 * u * side; // brighter towards the car
        colours.push(r * light, g * light, b * light);
        if (i === 0 || k === columns) continue;
        const [below, here] = [(i - 1) * (columns + 1) + k, i * (columns + 1) + k];
        indices.push(below, below + 1, here, here, below + 1, here + 1);
      }
    });
    const geometry = new BufferGeometry();
    geometry.setAttribute("position", new Float32BufferAttribute(positions, 3));
    geometry.setAttribute("color", new Float32BufferAttribute(colours, 3));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    const flat = geometry.toNonIndexed();
    geometry.dispose();
    return flat;
  };
  /** Heights close together near top and bottom, where the outline bends; just short of its tips, which have no width. */
  const heights = Array.from({ length: 25 }, (_, i) => 0.999 * Math.sin(Math.PI * (i / 24 - 0.5)));
  const horizon = 0.08;
  const blend = (from: string, to: string, t: number) => `#${new Color(from).lerp(new Color(to), t).getHexString()}`;
  const road = (v: number) => blend("#33373d", "#6a6f76", (v + 1) / (1 + horizon));
  const sky = (v: number) => blend("#dfe9ef", "#86abcd", (v - horizon) / (1 - horizon));
  const glass: [number, string][] = [
    ...heights.filter((v) => v < horizon).map((v): [number, string] => [v, road(v)]),
    [horizon, road(horizon)],
    [horizon, "#3d5a40"],
    [horizon + 0.13, "#4d6d52"],
    [horizon + 0.13, sky(horizon + 0.13)],
    ...heights.filter((v) => v > horizon + 0.13).map((v): [number, string] => [v, sky(v)]),
  ];
  return asMirror(merged([plate(0.96, 0.002, heights.map((v) => [v, "#15171a"])), plate(0.86, 0.005, glass)]), side);
}

/** The body from nose to tail, open above the cockpit; the rounded rim of `paintGeometry` hides the cut. */
function tub(): BufferGeometry {
  const front: Slice[] = [[2.2, 0.07, 0.22, 0.32], [1.9, 0.14, 0.2, 0.38], [1.3, 0.21, 0.18, 0.48]];
  const middle: Slice[] = [[0.75, 0.32, 0.16, 0.6], [0.4, 0.4, 0.15, 0.67], [-0.5, 0.42, 0.15, 0.66]];
  // Many thin slices beside the opening, so that the cut follows it.
  const fine = [0, 1].flatMap((i) => {
    const [a, b] = [middle[i], middle[i + 1]];
    const parts = Math.round((a[0] - b[0]) / 0.07);
    return Array.from({ length: parts }, (_, k) => a.map((v, j) => v + (k / parts) * (b[j] - v)) as Slice);
  });
  return skin([...front, ...fine, middle[2], [-1.4, 0.3, 0.17, 0.58], [-1.95, 0.18, 0.24, 0.48]], 0, 32, (x, y, z) =>
    y > 0.5 && Math.hypot((x - COCKPIT.x) / COCKPIT.length, z / COCKPIT.width) < 1.05,
  );
}

const box = (length: number, height: number, width: number, x: number, y: number, z: number) =>
  new BoxGeometry(length, height, width).translate(x, y, z);

/** A round bar from `a` to `b`. */
export function bar(a: Vector3, b: Vector3, radius: number, around = 10): BufferGeometry {
  const way = b.clone().sub(a);
  const mesh = new Mesh(new CapsuleGeometry(radius, way.length(), 4, around));
  mesh.quaternion.setFromUnitVectors(new Vector3(0, 1, 0), way.normalize());
  mesh.position.copy(a).add(b).multiplyScalar(0.5);
  mesh.updateMatrix();
  return mesh.geometry.applyMatrix4(mesh.matrix);
}

export function merged(parts: BufferGeometry[]): BufferGeometry {
  const whole = mergeGeometries(parts);
  for (const part of parts) part.dispose();
  return whole;
}

/** Give `geometry` one place in the tyre picture per corner. */
const pictured = (geometry: BufferGeometry, place: (corner: number) => [number, number]) =>
  geometry.setAttribute("uv", new Float32BufferAttribute(Array.from({ length: geometry.getAttribute("position").count }, (_, i) => place(i)).flat(), 2));

/** A slick tyre on its rim, `width` metres wide, turning about Z through the origin; `fast`: its spokes run into one grey disc. */
function wheel(radius: number, width: number, fast: boolean): BufferGeometry {
  const around = 28;
  const lathe = new LatheGeometry(OUTLINE.map(([r, z]) => new Vector2(r * radius, (z * width) / 2)), around).rotateX(Math.PI / 2);
  // The corners come column by column: round the tyre in steps of 1/28, across it along the outline.
  const uv = lathe.getAttribute("uv").clone();
  for (let i = 0; i < uv.count; i++) uv.setY(i, OUTLINE[i % OUTLINE.length][2] * (1 - WHITE_STRIP));
  const indices = [...lathe.index!.array];
  const tyre = tinted(lathe, "#ffffff"); // the picture has the colour
  pictured(tyre, (i) => [uv.getX(indices[i]), uv.getY(indices[i])]);

  const r = 0.6 * radius;
  const dish = tinted(new CylinderGeometry(r, r, 0.62 * width, 20).rotateX(Math.PI / 2), HUB);
  const faces = [-1, 1].flatMap((side) => {
    const z = side * 0.4 * width;
    const turned = (geometry: BufferGeometry) => (side < 0 ? geometry.rotateY(Math.PI) : geometry).translate(0, 0, z);
    return [
      tinted(turned(new RingGeometry(0.88 * r, 1.02 * r, 28)), RIM), // the rim's edge
      ...(fast ? [tinted(turned(new RingGeometry(0.2 * r, 0.9 * r, 28)), "#4a4e55")] : Array.from({ length: SPOKES }, (_, k) =>
        tinted(new BoxGeometry(0.8 * r, 0.11 * r, 0.02).translate(0.5 * r, 0, 0).rotateZ((2 * Math.PI * k) / SPOKES).translate(0, 0, z), RIM),
      )),
      tinted(new CylinderGeometry(0.2 * r, 0.24 * r, 0.05, 10).rotateX((side * Math.PI) / 2).translate(0, 0, z), RIM), // the wheel nut
    ];
  });
  return merged([tyre, ...[dish, ...faces].map((part) => pictured(part, () => [0.5, 1 - WHITE_STRIP / 2]))]);
}

/** What takes the car's colour: white corners show it as it is, greyer ones darker. */
export function paintGeometry(): BufferGeometry {
  const DIMMED = "#d2d2d2"; // the wings, as in the top-down view
  return merged([
    tinted(tub(), "#ffffff"),
    tinted(cockpitRings([[1.38, 0.53], [1.26, 0.67], [1.13, 0.728], [1.03, 0.735], [0.97, 0.71]]), "#ffffff"), // the cockpit's rim
    // the mirrors
    ...[-1, 1].flatMap((side) => [
      tinted(bar(new Vector3(0.5, 0.6, side * 0.34), new Vector3(0.56, 0.72, side * 0.52), 0.012, 6), DIMMED),
      tinted(mirrorHousing(side), "#ffffff"),
    ]),
    tinted(skin([[-0.38, 0.13, 0.5, 0.92], [-0.55, 0.17, 0.5, 1.0], [-0.8, 0.16, 0.5, 0.97], [-1.4, 0.09, 0.45, 0.76], [-1.95, 0.04, 0.4, 0.55]]), "#ffffff"), // engine cover
    ...[-0.5, 0.5].map((side) =>
      tinted(skin([[0.45, 0.13, 0.2, 0.5], [0.25, 0.21, 0.15, 0.56], [-0.5, 0.21, 0.15, 0.54], [-0.95, 0.1, 0.17, 0.42], [-1.1, 0.05, 0.2, 0.34]], side), "#ffffff"),
    ),
    tinted(box(0.34, 0.04, 1.84, 2.05, 0.15, 0), DIMMED), // front wing and its ends
    ...[-0.93, 0.93].map((z) => tinted(box(0.4, 0.2, 0.03, 2.03, 0.22, z), DIMMED)),
    tinted(box(0.34, 0.05, 1.56, -2.03, 0.95, 0), DIMMED), // rear wing and its ends
    ...[-0.8, 0.8].map((z) => tinted(box(0.42, 0.46, 0.04, -2.02, 0.77, z), DIMMED)),
  ]);
}

/** What keeps its own colour: floor, cockpit, suspension, wing posts, and the driver with the helmet. */
export function trimGeometry(helmet: string, suit = "#3a3f48"): BufferGeometry {
  return merged([
    // what holds the front wheels: two arms above and two below on each side
    ...[-1, 1].flatMap((side) =>
      [[1.0, 0.43, 0.22], [1.62, 0.37, 0.15], [1.0, 0.24, 0.22], [1.62, 0.25, 0.15]].map(([x, y, z], k) =>
        tinted(bar(new Vector3(x, y, side * z), new Vector3(1.32, k < 2 ? 0.46 : 0.22, side * 0.64), 0.014, 6), DARK),
      ),
    ),
    tinted(box(0.07, 0.05, 1.2, -1.38, 0.36, 0), DARK),
    tinted(box(0.24, 0.14, 0.96, -1.98, 0.28, 0), DARK), // the tail's floor, which carries the lamps
    ...[-0.32, 0.32].map((z) => tinted(box(0.02, 0.09, 0.24, -2.11, 0.29, z), LAMP_OFF)),
    ...[-0.12, 0.12].map((z) => tinted(box(0.1, 0.5, 0.03, -1.96, 0.7, z), DARK)),
    tinted(cockpitRings([[0.97, 0.71], [0.94, 0.62], [0.92, 0.4], [0.8, 0.24]], true), COCKPIT_LINING),
    ...[-1, 1].map(mirrorFace),
    tinted(new SphereGeometry(1, 14, 8).scale(0.15, 0.17, 0.2).translate(-0.24, 0.5, 0), suit), // the driver's shoulders
    tinted(new SphereGeometry(0.155, 20, 14).translate(...HELMET), helmet),
    tinted(new SphereGeometry(0.157, 20, 14).scale(1, 1, 0.22).translate(...HELMET), "#2b2f37"), // a stripe over it
  ]);
}

/** One front wheel around its own middle, so it can be turned. */
export const frontWheelGeometry = (fast = false): BufferGeometry => wheel(FRONT_WHEEL.up, 0.34, fast);

/** Where the rear axle is: metres forward (behind the middle) and up, which is also the tyres' radius. */
export const REAR_AXLE = { forward: -1.38, up: 0.36 };

/** Both rear wheels around the middle of their axle, so they can roll. */
export const rearWheelsGeometry = (fast = false): BufferGeometry =>
  merged([-0.8, 0.8].map((side) => wheel(REAR_AXLE.up, 0.38, fast).translate(0, 0, side)));

/** The two tail lamps, a little in front of the dark ones of the trim. */
export const lampGeometry = (): BufferGeometry =>
  merged([-0.32, 0.32].map((z) => tinted(box(0.03, 0.1, 0.25, -2.12, 0.29, z), "#ffffff")));

/** The light round the two tail lamps: `css` in the middle of each and black 0.26 m away, seen from behind. */
export function glowGeometry(css: string): BufferGeometry {
  const { r, g, b } = new Color(css);
  const [positions, colours, indices]: number[][] = [[], [], []];
  const [rings, around] = [5, 20];
  for (const z of [-0.32, 0.32]) {
    const first = positions.length / 3;
    for (let i = 0; i <= rings; i++) {
      for (let k = 0; k < around; k++) {
        const [u, a] = [i / rings, (2 * Math.PI * k) / around];
        positions.push(-2.15, 0.29 + 0.26 * u * Math.sin(a), z + 0.34 * u * Math.cos(a));
        colours.push(...[r, g, b].map((v) => v * (1 - u) ** 2));
        if (i === rings) continue;
        const [p, q] = [first + i * around + k, first + i * around + ((k + 1) % around)];
        indices.push(p, p + around, q, q, p + around, q + around);
      }
    }
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(positions, 3));
  geometry.setAttribute("color", new Float32BufferAttribute(colours, 3));
  geometry.setIndex(indices);
  return geometry;
}

/** The headlights' beam: flat on the road from the nose to 26 m ahead, `css` near the car and black at its end. */
export function beamGeometry(css: string): BufferGeometry {
  const { r, g, b } = new Color(css);
  const positions: number[] = [];
  const colours: number[] = [];
  const indices: number[] = [];
  const [rows, columns] = [16, 24];
  for (let i = 0; i <= rows; i++) {
    for (let k = 0; k <= columns; k++) {
      const [u, v] = [i / rows, (2 * k) / columns - 1];
      positions.push(2.1 + 24 * u, 0, v * (1.1 + 14 * u));
      const light = (1 - u) ** 1.4 * Math.cos((Math.PI / 2) * v) ** 2; // fades with the distance and to both sides
      colours.push(r * light, g * light, b * light);
      if (i === rows || k === columns) continue;
      const a = i * (columns + 1) + k;
      indices.push(a, a + 1, a + columns + 1, a + 1, a + columns + 2, a + columns + 1);
    }
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(positions, 3));
  geometry.setAttribute("color", new Float32BufferAttribute(colours, 3));
  geometry.setIndex(indices);
  return geometry;
}
