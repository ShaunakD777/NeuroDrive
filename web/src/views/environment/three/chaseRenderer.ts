// The 3D picture of the Chase camera (task 13.2, ADR-156) and the Driver camera (task 13.4), drawn with
// Three.js. Only this file, `rays.ts`, `carLayer.ts` and `paths.ts`, which it uses, import `three`, and
// `EnvironmentView` loads them only when a 3D camera is first chosen, so the top-down view never downloads
// them. It reads the same `SceneData` as the top-down drawing and puts the road (`trackMesh.ts`), the
// cars (`carLayer.ts`) and their paths (`paths.ts`) where the server says; nothing here is computed about the drive.
//
// The ground is flat, so its layers (grass, road, lines) all lie at height 0 and are painted in that
// order without writing depth. Lifting each a little instead would make them flicker far away.

import {
  BufferGeometry,
  Color,
  DirectionalLight,
  DoubleSide,
  Float32BufferAttribute,
  Group,
  HemisphereLight,
  type Material,
  MathUtils,
  Mesh,
  MeshBasicMaterial,
  MeshLambertMaterial,
  PerspectiveCamera,
  Plane,
  PlaneGeometry,
  Raycaster,
  Scene,
  Vector2,
  Vector3,
  WebGLRenderer,
} from "three";

import type { TrackGeometry } from "../../../api/generated";
import type { Size } from "../geometry";
import { readTheme, type Theme } from "../scene";
import { trailCasing } from "../pathLooks";
import type { SceneData } from "../sceneData";
import type { SceneRenderer } from "../topDownRenderer";
import { carLabels, type Spot } from "./carLabels";
import { carLayer } from "./carLayer";
import { type CameraPose, FIELD_OF_VIEW, splitAlpha, toMap, toWorld3D } from "./coords";
import { type Piece, pathLayer } from "./paths";
import { type Clicked, pickAny } from "./pick";
import { rayLayer } from "./rays";
import { METRES_PER_PIXEL } from "./ribbons";
import { barrierMeshes, dashMesh, type Mesh3D, roadMesh, startLineMesh } from "./trackMesh";

const SKY = { day: "#a9c6de", night: "#0d1420" };
const GRASS_BEYOND = 2000; // metres of grass around the track, up to a horizon

/** Where the camera stands, and how long the rays are drawn (metres; null for none). */
export interface View3D extends CameraPose {
  rays: number[] | null;
}

export interface ChaseRenderer extends SceneRenderer<View3D> {
  /** What a click at (px, py), in CSS pixels, means in the last picture drawn: a car, while paused also an earlier step, or null. */
  clicked(px: number, py: number): Clicked | null;
  /** Free the graphics memory and remove the canvas. The renderer cannot be used afterwards. */
  dispose(): void;
}

/** The geometry of `mesh` as Three.js wants it. */
function geometryOf(mesh: Mesh3D): BufferGeometry {
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(mesh.positions, 3));
  geometry.setIndex(mesh.indices);
  return geometry;
}

/** A flat, unlit layer of the ground, painted as number `order`. */
function groundLayer(geometry: BufferGeometry, css: string, order: number): Mesh {
  const { colour, alpha } = splitAlpha(css);
  const material = new MeshBasicMaterial({ color: colour, opacity: alpha, transparent: alpha < 1, depthWrite: false });
  const mesh = new Mesh(geometry, material);
  mesh.renderOrder = order;
  return mesh;
}

/** The still world of one track: grass, road, lines, barriers. */
function buildTrack(track: TrackGeometry, theme: Theme): Group {
  const group = new Group();
  const xs = track.centerline.map(([x]) => x);
  const ys = track.centerline.map(([, y]) => y);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const plane = new PlaneGeometry(x1 - x0 + 2 * GRASS_BEYOND, y1 - y0 + 2 * GRASS_BEYOND).rotateX(-Math.PI / 2);
  const grass = groundLayer(plane, theme.grass, 0);
  grass.position.set(...toWorld3D((x0 + x1) / 2, (y0 + y1) / 2));
  group.add(
    grass,
    groundLayer(geometryOf(roadMesh(track)), theme.asphalt, 1),
    groundLayer(geometryOf(dashMesh(track)), theme.marking, 2),
    groundLayer(geometryOf(startLineMesh(track)), theme.line, 2),
  );
  barrierMeshes(track).forEach((mesh, tone) => {
    const material = new MeshLambertMaterial({
      color: tone === 0 ? theme.line : theme.asphalt2,
      side: DoubleSide,
      flatShading: true, // a face's direction comes from its corners, so the mesh needs no normals
    });
    group.add(new Mesh(geometryOf(mesh), material));
  });
  return group;
}

/** A path's pieces for the browser tests: "x:y:x:y:#rrggbb:opacity:width" each, in metres. */
function written(pieces: Piece[]): string {
  return pieces
    .map(({ from, to, colour, alpha, width }) => [...[...from, ...to].map((v) => v.toFixed(3)), colour, alpha.toFixed(3), width.toFixed(3)].join(":"))
    .join(",");
}

/** Free the graphics memory of everything in `group`. */
function disposeAll(group: Group): void {
  group.traverse((object) => {
    if (!(object instanceof Mesh)) return;
    object.geometry.dispose();
    (object.material as Material).dispose();
  });
}

/**
 * Start 3D drawing in a canvas of its own inside `host`. Throws when the browser cannot draw in 3D;
 * calls `onLost` when it stops being able to later (the graphics driver was reset, for example).
 */
export function chaseRenderer(host: HTMLElement, onLost: () => void): ChaseRenderer {
  const gl = new WebGLRenderer({ antialias: true });
  const canvas = gl.domElement;
  canvas.addEventListener("webglcontextlost", onLost);
  host.append(canvas);

  const scene = new Scene();
  const camera = new PerspectiveCamera(FIELD_OF_VIEW, 1, 0.5, 4000);
  const sun = new DirectionalLight("#ffffff", 1.6);
  sun.position.set(-0.6, 1, -0.4); // a direction only: from the upper left of the map
  const skylight = new HemisphereLight("#ffffff", "#8a8f86", 1.8);
  scene.add(sun, skylight);

  const rays = rayLayer(host);
  scene.add(rays.group);
  const cars = carLayer();
  scene.add(cars.group);
  const paths = pathLayer();
  scene.add(paths.group);
  const labels = carLabels(host);
  let last: SceneData | null = null; // the last picture drawn, for a click on it
  let size: Size = { w: 0, h: 0 };
  let track: Group | null = null;
  let shown: { geometry: TrackGeometry | null; key: string } = { geometry: null, key: "" };

  const placeTrack = (geometry: TrackGeometry | null, theme: Theme) => {
    if (geometry === shown.geometry && theme.key === shown.key) return;
    if (track !== null) {
      scene.remove(track);
      disposeAll(track);
    }
    track = geometry === null ? null : buildTrack(geometry, theme);
    if (track !== null) scene.add(track);
    scene.background = new Color(theme.night ? SKY.night : SKY.day);
    shown = { geometry, key: theme.key };
  };

  /** Where map point (x, y) at `height` metres is in the picture, or null less than 1 m in front of the camera. */
  const spot = (x: number, y: number, height: number): Spot | null => {
    const p = new Vector3(...toWorld3D(x, y, height)).applyMatrix4(camera.matrixWorldInverse);
    const depth = -p.z;
    if (depth < 1) return null;
    const scale = size.h / 2 / Math.tan(MathUtils.degToRad(camera.fov / 2)) / depth; // f / depth
    return { x: size.w / 2 + p.x * scale, y: size.h / 2 - p.y * scale, scale };
  };
  /** Every car's middle on screen, CSS pixels. */
  const middles = () =>
    cars.poses().map(([x, y]) => {
      const at = spot(x, y, 0.5);
      return at === null ? null : ([at.x, at.y] as [number, number]);
    });
  /** Every trail point on screen, CSS pixels. */
  const trailScreen = (points: number[][]) =>
    points.map(([x, y]) => {
      const at = spot(x, y, 0);
      return at === null ? null : ([at.x, at.y] as [number, number]);
    });

  return {
    clicked(px, py) {
      if (size.w === 0 || size.h === 0 || last === null) return null;
      // The clicked pixel as Three.js wants it: −1 to 1 from left to right and from bottom to top.
      const line = new Raycaster();
      line.setFromCamera(new Vector2((2 * px) / size.w - 1, 1 - (2 * py) / size.h), camera);
      const ground = line.ray.intersectPlane(new Plane(new Vector3(0, 1, 0)), new Vector3());
      const { trail, frame, selected } = last;
      const clickable =
        trail === null || (frame?.playing ?? false)
          ? null
          : {
              steps: trail.steps,
              points: trail.points,
              screen: trailScreen(trail.points),
              halfWidth: (trailCasing(trail.values).width * METRES_PER_PIXEL) / 2,
            };
      return pickAny(cars.hits(line), middles(), selected, clickable, ground === null ? null : toMap(ground.x, ground.z), px, py);
    },
    resize({ w, h }: Size) {
      if (w === 0 || h === 0) return;
      size = { w, h };
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      gl.setPixelRatio(ratio);
      gl.setSize(w, h);
      labels.resize(size, ratio);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    },
    draw(data, { eye, target, rays: lengths }) {
      const theme = readTheme(host);
      last = data;
      placeTrack(data.geometry, theme);
      cars.place(data, theme);
      paths.place(data, theme);
      camera.position.set(...eye);
      camera.lookAt(...target);
      camera.updateMatrixWorld();
      rays.place(data, theme, lengths);
      rays.label(camera, size);
      labels.draw(data, theme, spot);
      gl.render(scene, camera);
      // For browser tests, read back from the 3D world: the road drawn, each car as x:y:ψ on the map
      // (metres, radians), each ray's end as x:y (metres) and the camera's place.
      host.dataset.road = data.geometry?.name ?? "";
      host.dataset.cars = cars.poses().map((pose) => pose.map((v) => v.toFixed(3)).join(":")).join(",");
      host.dataset.rays = rays.ends().map((end) => end.map((v) => v.toFixed(3)).join(":")).join(",");
      host.dataset.moment = data.moment === null ? "" : String(data.moment.step);
      // Only while paused, as the top-down view's (task 12.3): each car's colour and opacity, the cars with
      // an elite's ring, where the look-back car stands, and each car's middle on screen.
      const playing = data.frame?.playing ?? false;
      host.dataset.looks = playing ? "" : cars.looks().join(",");
      host.dataset.rings = playing ? "" : cars.ringed().join(",");
      host.dataset.past = cars.past()?.map((v) => v.toFixed(3)).join(":") ?? "";
      host.dataset.screen = playing ? "" : middles().map((at) => at?.map(Math.round).join(":") ?? "").join(",");
      // The trail and the two what-if paths (task 13.6), each trail point on screen as step:x:y, the dot at the
      // real path's end and the what-if car.
      const read = playing ? null : paths.read();
      host.dataset.trail = read === null ? "" : written(read.trail);
      host.dataset.real = read === null ? "" : written(read.real);
      host.dataset.whatIf = read === null ? "" : written(read.whatIf);
      host.dataset.trailScreen =
        playing || data.trail === null
          ? ""
          : trailScreen(data.trail.points).map((at, k) => `${data.trail!.steps[k]}:${at?.map(Math.round).join(":") ?? ""}`).join(",");
      host.dataset.realEnd = paths.end()?.map((v) => v.toFixed(3)).join(":") ?? "";
      host.dataset.whatIfCar = cars.whatIf()?.map((v) => v.toFixed(3)).join(":") ?? "";
      // The last step the trail reaches, also while driving.
      host.dataset.trailEnd = String(data.trail?.steps.at(-1) ?? "");
      host.dataset.eye = camera.position.toArray().map((v) => v.toFixed(3)).join(":");
    },
    dispose() {
      canvas.removeEventListener("webglcontextlost", onLost);
      if (track !== null) disposeAll(track);
      cars.dispose();
      paths.dispose();
      labels.dispose();
      rays.dispose();
      gl.dispose();
      gl.forceContextLoss(); // browsers allow only a few 3D canvases at once, so give this one back now
      canvas.remove();
    },
  };
}
