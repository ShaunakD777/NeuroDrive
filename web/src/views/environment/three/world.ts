// The still world of one track in the 3D cameras (tasks 13.2 and 13.7, ADR-156): grass, sand, road, lines,
// barriers with the kerbs' colours, distance boards and trees. The shapes come from `trackMesh.ts` and
// `scenery.ts`, the colours from the theme. Loaded together with `chaseRenderer.ts`, its only user.
//
// The ground is flat, so its layers all lie at height 0 and are painted in order without writing depth.
// Lifting each a little instead would make them flicker far away. They are painted without light, in
// exactly the top-down view's colours; shade falls on them as a layer of its own (`light.ts`).

import {
  BufferGeometry,
  CanvasTexture,
  Color,
  ConeGeometry,
  CylinderGeometry,
  DoubleSide,
  Float32BufferAttribute,
  Group,
  InstancedMesh,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  MeshLambertMaterial,
  PlaneGeometry,
  RepeatWrapping,
  SRGBColorSpace,
  Vector3,
} from "three";

import type { TrackGeometry } from "../../../api/generated";
import { noiseTile } from "../drawWorld";
import type { Theme } from "../scene";
import { splitAlpha, toMap, toWorld3D } from "./coords";
import { boards, trees } from "./scenery";
import {
  arrowMesh,
  barrierMeshes,
  dashMesh,
  edgeLineMesh,
  type Mesh3D,
  roadMesh,
  rubberMeshes,
  sandMesh,
  startLineMeshes,
  vergeMesh,
} from "./trackMesh";

const GRASS_BEYOND = 2000; // metres of grass around the track, up to a horizon
const STRIPES = 18; // metres: one light and one dark mowing stripe, as in the top-down view …
const STRIPE_ANGLE = (28 * Math.PI) / 180; // … and across the same direction
const GRAIN = 6; // metres of road or sand per picture of grain
const BOARD = { width: 1.5, height: 0.75, middle: 1.35, columns: 8, pixels: [128, 64] };

/** Free the graphics memory of everything in `group`. */
export function disposeAll(group: Group): void {
  group.traverse((object) => {
    if (!(object instanceof Mesh)) return;
    object.geometry.dispose();
    const material = object.material as MeshBasicMaterial | MeshLambertMaterial;
    material.map?.dispose();
    material.dispose();
    if (object instanceof InstancedMesh) object.dispose();
  });
}

/** The geometry of `mesh` as Three.js wants it; `placeOf` gives the picture's place (u, v) for a map point. */
function geometryOf(mesh: Mesh3D, placeOf?: (x: number, y: number) => [number, number]): BufferGeometry {
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(mesh.positions, 3));
  if (placeOf !== undefined) geometry.setAttribute("uv", new Float32BufferAttribute(places(mesh.positions, placeOf), 2));
  geometry.setIndex(mesh.indices);
  return geometry;
}

function places(positions: ArrayLike<number>, placeOf: (x: number, y: number) => [number, number]): number[] {
  const all: number[] = [];
  for (let i = 0; i < positions.length; i += 3) all.push(...placeOf(...toMap(positions[i], positions[i + 2])));
  return all;
}

/** A repeating picture `pixels` wide, painted by `paint`, sharp also at a flat angle. */
export function picture(width: number, height: number, paint: (ctx: CanvasRenderingContext2D) => void): CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (ctx !== null) paint(ctx);
  const texture = new CanvasTexture(canvas);
  texture.colorSpace = SRGBColorSpace;
  texture.wrapS = texture.wrapT = RepeatWrapping;
  texture.anisotropy = 8;
  return texture;
}

/** `colour` with light and dark specks, as in the top-down view. */
const grain = (colour: string, dots: number, light: number, dark: number, over?: (ctx: CanvasRenderingContext2D) => void) =>
  picture(256, 256, (ctx) => {
    ctx.fillStyle = colour;
    ctx.fillRect(0, 0, 256, 256);
    over?.(ctx);
    ctx.drawImage(noiseTile(256, dots, 7, light, dark), 0, 0);
  });

/** A flat, unlit layer of the ground, painted as number `order`: a colour, or a picture. */
function groundLayer(geometry: BufferGeometry, look: string | CanvasTexture, order: number): Mesh {
  const material = new MeshBasicMaterial({ depthWrite: false, side: DoubleSide });
  if (typeof look === "string") {
    const { colour, alpha } = splitAlpha(look);
    material.color.set(colour);
    material.opacity = alpha;
    material.transparent = alpha < 1;
  } else {
    material.map = look;
  }
  const mesh = new Mesh(geometry, material);
  mesh.renderOrder = order;
  return mesh;
}

function grass(track: TrackGeometry, theme: Theme, plain: boolean): Mesh {
  const xs = track.centerline.map(([x]) => x);
  const ys = track.centerline.map(([, y]) => y);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const plane = new PlaneGeometry(x1 - x0 + 2 * GRASS_BEYOND, y1 - y0 + 2 * GRASS_BEYOND).rotateX(-Math.PI / 2);
  plane.translate(...toWorld3D((x0 + x1) / 2, (y0 + y1) / 2));
  const [cos, sin] = [Math.cos(STRIPE_ANGLE), Math.sin(STRIPE_ANGLE)];
  const uv = places(plane.getAttribute("position").array, (x, y) => [(x * cos + y * sin) / STRIPES, (y * cos - x * sin) / STRIPES]);
  plane.setAttribute("uv", new Float32BufferAttribute(uv, 2));
  if (plain) return groundLayer(plane, theme.grass, 0);
  const mown = grain(theme.grass, 5000, theme.night ? 0.03 : 0.06, 0.1, (ctx) => {
    ctx.fillStyle = theme.grass2;
    ctx.fillRect(0, 0, 128, 256);
  });
  return groundLayer(plane, mown, 0);
}

/** All distance boards as one mesh; their numbers lie side by side in one picture. */
function boardMeshes(track: TrackGeometry, theme: Theme): Mesh[] {
  const all = boards(track);
  if (all.length === 0) return [];
  const { width, height, middle, columns, pixels: [w, h] } = BOARD;
  const rows = Math.ceil(all.length / columns);
  const numbers = picture(columns * w, rows * h, (ctx) => {
    ctx.fillStyle = theme.board;
    ctx.fillRect(0, 0, columns * w, rows * h);
    ctx.fillStyle = theme.boardInk;
    ctx.font = "700 46px 'IBM Plex Sans Condensed', system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    all.forEach(({ metres }, k) => ctx.fillText(String(metres), ((k % columns) + 0.5) * w, (Math.floor(k / columns) + 0.54) * h));
  });
  const plates: Mesh3D = { positions: [], indices: [] };
  const uv: number[] = [];
  const posts = new InstancedMesh(new CylinderGeometry(0.05, 0.05, middle, 6).translate(0, middle / 2, 0), new MeshLambertMaterial({ color: theme.boardInk }), all.length);
  all.forEach(({ x, y, heading }, k) => {
    // Seen by a car driving along `heading`, right is (sin, −cos).
    const [rx, ry] = [(Math.sin(heading) * width) / 2, (-Math.cos(heading) * width) / 2];
    const [u, v] = [(k % columns) / columns, 1 - Math.floor(k / columns) / rows];
    const first = plates.positions.length / 3;
    for (const [side, up] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
      plates.positions.push(...toWorld3D(x + side * rx, y + side * ry, middle + (up * height) / 2));
      uv.push(u + (side > 0 ? 1 / columns : 0), v - (up > 0 ? 0 : 1 / rows));
    }
    plates.indices.push(first, first + 1, first + 2, first, first + 2, first + 3);
    // The post stands just behind the plate, so it does not cover the number.
    posts.setMatrixAt(k, new Matrix4().setPosition(...toWorld3D(x + 0.08 * Math.cos(heading), y + 0.08 * Math.sin(heading))));
  });
  const geometry = geometryOf(plates);
  geometry.setAttribute("uv", new Float32BufferAttribute(uv, 2));
  const plate = new Mesh(geometry, new MeshBasicMaterial({ map: numbers }));
  const back = new Mesh(geometry.clone().setIndex([...plates.indices].reverse()), new MeshBasicMaterial({ color: theme.boardInk }));
  for (const mesh of [plate, posts]) mesh.castShadow = true;
  return [plate, back, posts];
}

function treeMeshes(track: TrackGeometry, theme: Theme): InstancedMesh[] {
  const all = trees(track);
  const [low, high] = theme.night ? ["#15241b", "#22362a"] : ["#38633a", "#5b8a4a"];
  const part = (geometry: BufferGeometry, colourOf: (shade: number) => Color) => {
    const mesh = new InstancedMesh(geometry, new MeshLambertMaterial({ flatShading: true }), all.length);
    all.forEach(({ x, y, scale, shade }, k) => {
      const [X, , Z] = toWorld3D(x, y);
      mesh.setMatrixAt(k, new Matrix4().makeRotationY(6 * shade).scale(new Vector3(scale, scale, scale)).setPosition(X, 0, Z));
      mesh.setColorAt(k, colourOf(shade));
    });
    mesh.castShadow = true;
    return mesh;
  };
  const green = (shade: number) => new Color(low).lerp(new Color(high), shade);
  const bark = new Color(theme.night ? "#1f1a16" : "#5d4a39");
  return [
    part(new CylinderGeometry(0.16, 0.22, 1.4, 6).translate(0, 0.7, 0), () => bark),
    part(new ConeGeometry(1.75, 3, 7).translate(0, 2.6, 0), green),
    part(new ConeGeometry(1.25, 2.6, 7).translate(0, 4.7, 0), green),
  ];
}

/**
 * Everything of one track that does not move; `plain` leaves out what is slow without a graphics card: the grain,
 * the rubbered-in line and the trees.
 */
export function buildWorld(track: TrackGeometry, theme: Theme, plain = false): Group {
  const group = new Group();
  const tiled = (x: number, y: number): [number, number] => [x / GRAIN, y / GRAIN];
  const night = theme.night;
  const [startLight, startDark] = startLineMeshes(track);
  group.add(
    grass(track, theme, plain),
    groundLayer(geometryOf(vergeMesh(track)), theme.verge, 0.2),
    groundLayer(geometryOf(sandMesh(track), tiled), plain ? theme.sand : grain(theme.sand, 5000, 0.06, 0.1), 0.4),
    groundLayer(geometryOf(roadMesh(track), tiled), plain ? theme.asphalt : grain(theme.asphalt, 12000, night ? 0.05 : 0.075, 0.16), 1),
    ...(plain ? [] : rubberMeshes(track)).map((mesh, k) => groundLayer(geometryOf(mesh), "rgba(0, 0, 0, 0.06)", 1.2 + k / 10)),
    groundLayer(geometryOf(edgeLineMesh(track)), theme.line, 1.6),
    groundLayer(geometryOf(dashMesh(track)), theme.marking, 2),
    groundLayer(geometryOf(arrowMesh(track)), theme.marking, 2),
    groundLayer(geometryOf(startLight), theme.line, 2),
    groundLayer(geometryOf(startDark), theme.chequer, 2),
  );
  barrierMeshes(track).forEach((mesh, k) => {
    const material = new MeshLambertMaterial({
      color: [theme.line, theme.asphalt2, theme.kerbA, theme.kerbB][k],
      side: DoubleSide,
      flatShading: true, // a face's direction comes from its corners, so the mesh needs no normals
    });
    const barrier = new Mesh(geometryOf(mesh), material);
    barrier.castShadow = true; // its own faces take none: without normals they would show stripes
    group.add(barrier);
  });
  group.add(...boardMeshes(track, theme), ...(plain ? [] : treeMeshes(track, theme)));
  return group;
}
