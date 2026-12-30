// Sun or moon, sky, haze and shadows of the 3D cameras (task 13.7, ADR-156). Loaded together with
// `chaseRenderer.ts`, its only user.
//
// Shadows come from a shadow map: the world is drawn once from the sun's side, keeping only how far the
// nearest thing is, and a point further away than that is in shade. That picture covers a square of 80 m
// around the selected car with 2,048 × 2,048 pixels, about 4 cm each; the whole track would need
// pixels of half a metre. The ground itself is painted without light, in the top-down view's own
// colours, so its shadows are a layer of their own: `ground`, which is clear except where shade falls.

import {
  BackSide,
  BufferAttribute,
  BufferGeometry,
  Color,
  DirectionalLight,
  Float32BufferAttribute,
  Fog,
  Group,
  HemisphereLight,
  Mesh,
  MeshBasicMaterial,
  PlaneGeometry,
  Points,
  PointsMaterial,
  type Scene,
  ShadowMaterial,
  SphereGeometry,
  Vector3,
} from "three";

import type { Theme } from "../scene";
import { type CameraPose, splitAlpha, SUN, type Vec3 } from "./coords";
import { sequence } from "./scenery";

export const SHADOW_SIZE = 80; // metres: the side of the square that has shadows
export const SHADOW_PIXELS = 2048;
const AHEAD = 24; // metres: the square's middle lies this far in front of the car, where one looks
const SUN_DISTANCE = 70;
const SKY_RADIUS = 3000;
const GROUND_ORDER = 2.04; // painted after the road's lines and before the trail (2.1)

const DAY = { zenith: "#4f86bd", horizon: "#c9dcea", sun: ["#fff6e6", 2.3], sky: ["#eef4ff", "#8d9488", 1.75] } as const;
// The moon is nearly white: a blue one would make a white car look violet, the colour of the selection.
const NIGHT = { zenith: "#05080f", horizon: "#1a2436", sun: ["#dfe5f0", 0.9], sky: ["#d3dae6", "#33373d", 1.45] } as const;

export interface LightLayer {
  group: Group;
  /** Day or night, by the theme. */
  dress(scene: Scene, theme: Theme): void;
  /** Move the shadows' square to what the camera looks at, and the sky to the camera. */
  follow(pose: CameraPose): void;
  dispose(): void;
}

/** Whether a graphics renderer of this name is a program on the processor and not a graphics card. */
export function drawnByProcessor(name: string): boolean {
  return /swiftshader|llvmpipe|softpipe|basic render/i.test(name);
}

/** Two directions along the shadow picture's sides, both at a right angle to the sun's. */
function sides(): [Vector3, Vector3] {
  const sun = new Vector3(...SUN).normalize();
  const right = new Vector3(0, 1, 0).cross(sun).normalize();
  return [right, sun.clone().cross(right)];
}

/**
 * `point` moved to the nearest whole shadow pixel. Without it the pixels' grid would slide over the world with
 * the car, and the edges of still shadows would crawl.
 */
export function onShadowGrid(point: Vec3): Vec3 {
  const pixel = SHADOW_SIZE / SHADOW_PIXELS;
  const at = new Vector3(...point);
  const moved = at.clone();
  for (const side of sides()) {
    const along = at.dot(side);
    moved.addScaledVector(side, Math.round(along / pixel) * pixel - along);
  }
  return [moved.x, moved.y, moved.z];
}

function skyDome(): Mesh<SphereGeometry, MeshBasicMaterial> {
  const dome = new Mesh(
    new SphereGeometry(SKY_RADIUS, 24, 32),
    new MeshBasicMaterial({ vertexColors: true, side: BackSide, depthTest: false, depthWrite: false, fog: false }),
  );
  dome.geometry.setAttribute("color", new BufferAttribute(new Float32Array(3 * dome.geometry.getAttribute("position").count), 3));
  dome.renderOrder = -2;
  dome.frustumCulled = false;
  return dome;
}

function starField(): Points<BufferGeometry, PointsMaterial> {
  const random = sequence(977);
  const places = Array.from({ length: 700 }, () => {
    const [turn, up] = [2 * Math.PI * random(), 0.05 + 0.95 * random()];
    const flat = Math.sqrt(1 - up * up);
    return [flat * Math.cos(turn), up, flat * Math.sin(turn)].map((v) => 0.98 * SKY_RADIUS * v);
  });
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(places.flat(), 3));
  const material = new PointsMaterial({ color: "#c8d4ee", size: 1.6, sizeAttenuation: false, transparent: true, opacity: 0.7, depthWrite: false, fog: false });
  const stars = new Points(geometry, material);
  stars.renderOrder = -1;
  stars.frustumCulled = false;
  return stars;
}

/** The light; without `shadows` nothing throws one and the sky is one colour, for browsers without a graphics card. */
export function lightLayer(shadows = true): LightLayer {
  const group = new Group();
  const sun = new DirectionalLight();
  sun.castShadow = shadows;
  sun.shadow.mapSize.set(SHADOW_PIXELS, SHADOW_PIXELS);
  Object.assign(sun.shadow.camera, { left: -SHADOW_SIZE / 2, right: SHADOW_SIZE / 2, top: SHADOW_SIZE / 2, bottom: -SHADOW_SIZE / 2, near: 1, far: 2 * SUN_DISTANCE });
  sun.shadow.bias = -0.0004;
  sun.shadow.normalBias = 0.03;
  const skylight = new HemisphereLight();

  const ground = new Mesh(new PlaneGeometry(2.2 * SHADOW_SIZE, 2.2 * SHADOW_SIZE).rotateX(-Math.PI / 2), new ShadowMaterial({ depthWrite: false, fog: false }));
  ground.receiveShadow = true;
  ground.visible = shadows;
  ground.renderOrder = GROUND_ORDER;
  const dome = skyDome();
  const stars = starField();
  dome.visible = shadows;
  group.add(sun, sun.target, skylight, ground, dome, stars);

  return {
    group,
    dress(scene, theme) {
      const look = theme.night ? NIGHT : DAY;
      sun.color.set(look.sun[0]);
      sun.intensity = look.sun[1];
      skylight.color.set(look.sky[0]);
      skylight.groundColor.set(look.sky[1]);
      skylight.intensity = look.sky[2];
      stars.visible = theme.night;
      const shade = splitAlpha(theme.shadow);
      ground.material.color.set(shade.colour);
      ground.material.opacity = Math.min(1, 1.3 * shade.alpha); // a little darker than from above, where cars are small
      // The sky: the haze's colour at the horizon and below, the zenith's from 40° up.
      const [low, high, mixed] = [new Color(look.horizon), new Color(look.zenith), new Color()];
      const place = dome.geometry.getAttribute("position");
      const colour = dome.geometry.getAttribute("color");
      for (let i = 0; i < place.count; i++) {
        const up = Math.min(1, Math.max(0, place.getY(i) / SKY_RADIUS / Math.sin((40 * Math.PI) / 180)));
        mixed.lerpColors(low, high, up ** 0.7);
        colour.setXYZ(i, mixed.r, mixed.g, mixed.b);
      }
      colour.needsUpdate = true;
      if (!shadows) scene.background = low.clone().lerp(high, 0.4); // one colour instead of the dome
      scene.fog = new Fog(look.horizon, 100, 1100);
    },
    follow({ eye, target }) {
      const [dx, dz] = [target[0] - eye[0], target[2] - eye[2]];
      const far = Math.hypot(dx, dz) || 1;
      const middle = onShadowGrid([eye[0] + (dx / far) * AHEAD, 0, eye[2] + (dz / far) * AHEAD]);
      sun.target.position.set(...middle);
      sun.position.set(...SUN).normalize().multiplyScalar(SUN_DISTANCE).add(sun.target.position);
      ground.position.set(middle[0], 0, middle[2]);
      dome.position.set(...eye);
      stars.position.set(...eye);
    },
    dispose() {
      sun.dispose(); // also the shadow picture
      for (const { geometry, material } of [ground, dome, stars]) {
        geometry.dispose();
        material.dispose();
      }
    },
  };
}
