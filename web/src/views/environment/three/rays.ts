// The selected car's five sensor rays in the 3D world (task 13.4, ADR-156): for each a line on the
// road from the car to where the server says it ends, a dot where it meets the road edge, and its
// distance as a label over the picture. Colours, widths and texts are the top-down view's
// (`rayLooks.ts`). Loaded together with `chaseRenderer.ts`, its only user.
//
// All lines are one line of 1 m along +X, which each ray turns by its direction and stretches to its
// length, so moving a ray sends nothing new to the graphics card. Their widths are in pixels.

import {
  Group,
  type Material,
  MathUtils,
  Mesh,
  MeshBasicMaterial,
  type PerspectiveCamera,
  SphereGeometry,
  Vector3,
} from "three";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";

import { placeRayLabels } from "../cars";
import type { Size } from "../geometry";
import { type RayLook, rayLooks } from "../rayLooks";
import type { Theme } from "../scene";
import { raySource, type SceneData } from "../sceneData";
import { inFront, RAY_HEIGHT, splitAlpha, toMap, toWorld3D } from "./coords";

const CASING = { colour: "#080a0e", alpha: 0.35, extra: 2.5 }; // the dark edge under every line, as in 2D
const DASHES = { on: 1, off: 1.2 }; // metres
const DOT = { dark: 4.5, bright: 3 }; // pixels: radius of the dot and of the ring around it
const FIRST_ORDER = 3; // painted after the ground's layers (0 to 2 in `chaseRenderer.ts`)
const CHARACTER = 6.6; // pixels: the width of one in the labels' 11 px mono font

interface Ray {
  /** Turned to the ray's direction and placed at the car; holds the two lines. */
  arm: Group;
  casing: Line2;
  line: Line2;
  /** Where it ends: a dark ball behind a bright one. */
  dark: Mesh<SphereGeometry, MeshBasicMaterial>;
  bright: Mesh<SphereGeometry, MeshBasicMaterial>;
  label: HTMLSpanElement;
}

export interface RayLayer {
  group: Group;
  /** Put the rays at the selected car, or where it was at the step looked back at, `lengths` metres long; null draws none. */
  place(data: SceneData, theme: Theme, lengths: number[] | null): void;
  /** Size the dots and put the labels where `camera` (its matrices up to date) shows the ends. */
  label(camera: PerspectiveCamera, size: Size): void;
  /** The map point at each line's end, read back from the 3D world. */
  ends(): [number, number][];
  dispose(): void;
}

export function rayLayer(host: HTMLElement): RayLayer {
  const group = new Group();
  const oneMetre = new LineGeometry();
  oneMetre.setPositions([0, 0, 0, 1, 0, 0]);
  const ball = new SphereGeometry(1, 16, 12);
  const rays: Ray[] = [];
  let looks: RayLook[] = [];
  let highlight: number[] = [];

  const line = (order: number) => {
    const material = new LineMaterial({ transparent: true, depthWrite: false, dashSize: DASHES.on, gapSize: DASHES.off, fog: false });
    const mesh = new Line2(oneMetre, material);
    mesh.computeLineDistances();
    mesh.renderOrder = order;
    mesh.frustumCulled = false;
    return mesh;
  };
  const dot = (order: number) => {
    const mesh = new Mesh(ball, new MeshBasicMaterial({ transparent: true, depthWrite: false, fog: false }));
    mesh.renderOrder = order;
    return mesh;
  };
  const addRay = () => {
    const ray: Ray = {
      arm: new Group(),
      casing: line(FIRST_ORDER),
      line: line(FIRST_ORDER + 1),
      dark: dot(FIRST_ORDER + 2),
      bright: dot(FIRST_ORDER + 3),
      label: document.createElement("span"),
    };
    ray.arm.add(ray.casing, ray.line);
    group.add(ray.arm, ray.dark, ray.bright);
    ray.label.className = "env-ray-label";
    host.append(ray.label);
    rays.push(ray);
  };
  const paint = (material: LineMaterial | MeshBasicMaterial, css: string, alpha: number) => {
    const split = splitAlpha(css);
    material.color.set(split.colour);
    material.opacity = split.alpha * alpha;
  };

  /** The ray's two ends in the 3D world. */
  const span = ({ line: { matrixWorld } }: Ray): [Vector3, Vector3] => [
    new Vector3(0, 0, 0).applyMatrix4(matrixWorld),
    new Vector3(1, 0, 0).applyMatrix4(matrixWorld),
  ];

  return {
    group,
    place(data, theme, lengths) {
      const { scenario } = data;
      const source = raySource(data);
      group.visible = data.showRays && lengths !== null && source !== null && scenario !== null;
      looks = [];
      if (!group.visible || scenario === null || lengths === null || source === null) return;
      const { x, y, psi, distances } = source;
      while (rays.length < distances.length) addRay();
      highlight = data.highlight;
      // The looks and the labels follow the server's own distances, never the blended lengths.
      looks = rayLooks(theme, data, distances, scenario.ray_range);
      looks.forEach((look, k) => {
        const ray = rays[k];
        ray.arm.position.set(...toWorld3D(x, y, RAY_HEIGHT));
        ray.arm.rotation.y = psi + scenario.ray_angles[k];
        ray.arm.scale.x = Math.max(lengths[k], 1e-3); // a length of 0 could not be turned back
        paint(ray.casing.material, CASING.colour, CASING.alpha * look.alpha);
        paint(ray.line.material, look.colour, look.alpha);
        ray.casing.material.linewidth = look.width + CASING.extra;
        ray.line.material.linewidth = look.width;
        ray.line.material.dashed = look.dashed;
        ray.line.material.dashScale = lengths[k];
        paint(ray.dark.material, CASING.colour, 0.75 * look.alpha);
        paint(ray.bright.material, look.colour, look.alpha);
        ray.dark.visible = ray.bright.visible = look.hit;
      });
      group.updateMatrixWorld();
      for (const ray of rays) {
        const [, end] = span(ray);
        ray.dark.position.copy(end);
        ray.bright.position.copy(end);
      }
    },
    label(camera, { w, h }) {
      const zoom = h / 2 / Math.tan(MathUtils.degToRad(camera.fov / 2)); // pixels at 1 m distance
      const onScreen = (v: Vector3): [number, number] => {
        const p = v.clone().applyMatrix4(camera.projectionMatrix);
        return [((p.x + 1) / 2) * w, ((1 - p.y) / 2) * h];
      };
      const shown = looks.map((look, k) => {
        const [a, b] = span(rays[k]).map((v) => v.applyMatrix4(camera.matrixWorldInverse)); // seen from the camera
        const depth = Math.max(-b.z, 0.1);
        rays[k].dark.scale.setScalar((DOT.dark * depth) / zoom);
        rays[k].bright.scale.setScalar((DOT.bright * depth) / zoom);
        const part = inFront(-a.z, -b.z);
        if (part === null) return null;
        const [start, end] = part.map((t) => onScreen(a.clone().lerp(b, t)));
        // An arrow for a ray that ends beside the picture; its label waits at that edge.
        const text = end[0] < 0 ? `◂ ${look.label}` : end[0] > w ? `${look.label} ▸` : look.label;
        return { k, start, end, text };
      });
      const placed = shown.filter((ray) => ray !== null);
      // Every ray starts at another point of the picture, so its direction is given by a start of its own.
      const ends = placed.map(({ end }) => end);
      const starts = placed.map(({ start }) => start);
      const widths = placed.map(({ text }) => Math.ceil(text.length * CHARACTER) + 10);
      const wanted = highlight.map((k) => placed.findIndex((ray) => ray.k === k)).filter((k) => k >= 0);
      const spots = placeRayLabels(starts, ends, widths, wanted, false, { w, h });
      rays.forEach(({ label }) => (label.hidden = true));
      placed.forEach(({ k, text }, i) => {
        const spot = spots[i];
        const { label } = rays[k];
        // A test reads the text also when there was no room to show it.
        label.textContent = text;
        if (spot === null) return;
        label.hidden = false;
        label.style.width = `${widths[i]}px`;
        label.style.color = looks[k].ink;
        label.style.opacity = String(looks[k].alpha);
        label.style.transform = `translate(${spot.x.toFixed(1)}px, ${spot.y.toFixed(1)}px) translateY(-50%)`;
      });
    },
    ends: () => looks.map((_, k) => span(rays[k])[1]).map((end) => toMap(end.x, end.z)),
    dispose() {
      for (const ray of rays) {
        for (const { material } of [ray.casing, ray.line, ray.dark, ray.bright]) (material as Material).dispose();
        ray.label.remove();
      }
      oneMetre.dispose();
      ball.dispose();
    },
  };
}
