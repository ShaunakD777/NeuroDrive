// The 3D picture of the Chase camera (task 13.2, ADR-156) and the Driver camera (task 13.4), drawn with
// Three.js. Only this file and `rays.ts`, which it uses, import `three`, and `EnvironmentView` loads them
// only when a 3D camera is first chosen, so the top-down view never downloads them. It reads the same
// `SceneData` as the top-down drawing and puts the road (`trackMesh.ts`) and the cars where the server
// says; nothing here is computed about the drive.
//
// The ground is flat, so its layers (grass, road, lines) all lie at height 0 and are painted in that
// order without writing depth. Lifting each a little instead would make them flicker far away.

import {
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  Color,
  CylinderGeometry,
  DirectionalLight,
  DoubleSide,
  Float32BufferAttribute,
  Group,
  HemisphereLight,
  type Material,
  Mesh,
  MeshBasicMaterial,
  MeshLambertMaterial,
  PerspectiveCamera,
  PlaneGeometry,
  Scene,
  WebGLRenderer,
} from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

import type { TrackGeometry } from "../../../api/generated";
import { bodyColor, bodyOf, SPRITE_LENGTH, SPRITE_WIDTH } from "../cars";
import { carSize } from "../drawCars";
import type { Size } from "../geometry";
import { readTheme, type Theme } from "../scene";
import type { SceneData } from "../sceneData";
import type { SceneRenderer } from "../topDownRenderer";
import { type CameraPose, FIELD_OF_VIEW, splitAlpha, toMap, toWorld3D } from "./coords";
import { rayLayer } from "./rays";
import { barrierMeshes, dashMesh, type Mesh3D, roadMesh, startLineMesh } from "./trackMesh";

const SKY = { day: "#a9c6de", night: "#0d1420" };
const GRASS_BEYOND = 2000; // metres of grass around the track, up to a horizon
const STOPPED_ALPHA = 0.42; // a stopped car is faded, as in the top-down view

/** Where the camera stands, and how long the rays are drawn (metres; null for none). */
export interface View3D extends CameraPose {
  rays: number[] | null;
}

export interface ChaseRenderer extends SceneRenderer<View3D> {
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

/**
 * The simple car (13.7 makes a better one): boxes and four wheels for a 4.5 × 2.0 m car centred on its
 * position and pointing along +X. Its corners are white or near black; the material's colour
 * multiplies them, so the body takes the car's colour and the tyres stay dark.
 */
function carGeometry(): BufferGeometry {
  // [length, height, width, centre forward, centre up, centre right, tone]
  const boxes = [
    [2.7, 0.42, 1.3, -0.5, 0.5, 0, 1], // body
    [1.35, 0.22, 0.6, 1.5, 0.4, 0, 1], // nose
    [0.3, 0.06, 1.9, 2.1, 0.28, 0, 1], // front wing
    [0.36, 0.08, 1.7, -2.07, 0.98, 0, 1], // rear wing
    [0.12, 0.34, 0.1, -2.0, 0.8, 0.5, 0.1], // its two posts
    [0.12, 0.34, 0.1, -2.0, 0.8, -0.5, 0.1],
    [0.9, 0.24, 0.6, -0.35, 0.82, 0, 0.1], // cockpit
  ];
  const parts = boxes.map(([l, h, w, x, y, z, tone]) => tinted(new BoxGeometry(l, h, w).translate(x, y, z), tone));
  for (const x of [1.32, -1.38]) {
    for (const z of [-0.8, 0.8]) {
      parts.push(tinted(new CylinderGeometry(0.36, 0.36, 0.38, 16).rotateX(Math.PI / 2).translate(x, 0.36, z), 0.1));
    }
  }
  const car = mergeGeometries(parts);
  for (const part of parts) part.dispose();
  return car;
}

/** Give every corner of `geometry` the grey `tone` (1 white, 0 black). */
function tinted(geometry: BufferGeometry, tone: number): BufferGeometry {
  const count = geometry.getAttribute("position").count;
  return geometry.setAttribute("color", new BufferAttribute(new Float32Array(3 * count).fill(tone), 3));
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
  let size: Size = { w: 0, h: 0 };

  const oneCar = carGeometry();
  const cars: Mesh<BufferGeometry, MeshLambertMaterial>[] = [];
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

  const placeCars = ({ frame, scenario, selected }: SceneData, theme: Theme) => {
    const count = frame === null || scenario === null ? 0 : frame.cars.x.length;
    while (cars.length < count) {
      const car = new Mesh(oneCar, new MeshLambertMaterial({ vertexColors: true }));
      cars.push(car);
      scene.add(car);
    }
    for (const car of cars.splice(count)) {
      scene.remove(car);
      car.material.dispose();
    }
    if (frame === null || scenario === null) return;
    const { x, y, psi, status } = frame.cars;
    const { length, width } = carSize(scenario);
    cars.forEach((car, i) => {
      car.position.set(...toWorld3D(x[i], y[i]));
      car.rotation.y = psi[i];
      car.scale.set(length / SPRITE_LENGTH, 1, width / SPRITE_WIDTH);
      // The same colour and fading as in the top-down view.
      const { colour, alpha } = splitAlpha(bodyColor(theme, bodyOf(scenario.population, count, i, selected)));
      car.material.color.set(colour);
      car.material.opacity = status[i] === 0 || i === selected ? alpha : Math.min(alpha, STOPPED_ALPHA);
      const seeThrough = car.material.opacity < 1;
      if (car.material.transparent !== seeThrough) {
        car.material.transparent = seeThrough;
        car.material.needsUpdate = true;
      }
    });
  };

  return {
    resize({ w, h }: Size) {
      if (w === 0 || h === 0) return;
      size = { w, h };
      gl.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      gl.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    },
    draw(data, { eye, target, rays: lengths }) {
      const theme = readTheme(host);
      placeTrack(data.geometry, theme);
      placeCars(data, theme);
      camera.position.set(...eye);
      camera.lookAt(...target);
      camera.updateMatrixWorld();
      rays.place(data, theme, lengths);
      rays.label(camera, size);
      gl.render(scene, camera);
      // For browser tests, read back from the 3D world: the road drawn, each car as x:y:ψ on the map
      // (metres, radians), each ray's end as x:y (metres) and the camera's place.
      host.dataset.road = data.geometry?.name ?? "";
      host.dataset.cars = cars
        .map(({ position, rotation }) => [...toMap(position.x, position.z), rotation.y].map((v) => v.toFixed(3)).join(":"))
        .join(",");
      host.dataset.rays = rays.ends().map((end) => end.map((v) => v.toFixed(3)).join(":")).join(",");
      host.dataset.eye = camera.position.toArray().map((v) => v.toFixed(3)).join(":");
    },
    dispose() {
      canvas.removeEventListener("webglcontextlost", onLost);
      if (track !== null) disposeAll(track);
      for (const car of cars) car.material.dispose();
      oneCar.dispose();
      rays.dispose();
      gl.dispose();
      gl.forceContextLoss(); // browsers allow only a few 3D canvases at once, so give this one back now
      canvas.remove();
    },
  };
}
