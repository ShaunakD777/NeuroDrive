// The steering wheel and the driver's gloved hands, which the Driver camera sees before it (task 13.7, ADR-156).
// The wheel turns with the front wheels, 3 times as far, so it too shows the bend the car really drives. The
// hands keep hold of it at the left and right grip and the arms follow them.
// It shows no numbers: the page's own instruments do that. Loaded together with `chaseRenderer.ts`.

import {
  BoxGeometry,
  CylinderGeometry,
  Euler,
  ExtrudeGeometry,
  Group,
  Mesh,
  MeshPhongMaterial,
  type BufferGeometry,
  Shape,
  SphereGeometry,
  Vector3,
} from "three";

import { bar, merged, SUIT, tinted } from "./carModel";
import { STEERING_RATIO } from "./coords";

/**
 * The wheel's middle in the car: metres forward and up, and how far its top leans away. It sits inside the cockpit,
 * under the rim (0.735 m), where the Driver camera looks down on it past the helmet.
 */
export const STEERING_WHEEL = { forward: 0.36, up: 0.64, lean: 0.45 };
const HALF_WIDTH = 0.135; // from the wheel's middle to the middle of a grip
/** In the wheel's own frame: X ahead, Y up, Z right. */
const WRIST = new Vector3(-0.05, -0.05, 0.178);
const SHOULDER = new Vector3(-0.44, -0.3, 0.17); // the arms are nearly straight, as in a real race car
const UP = new Vector3(0, 1, 0);

const CARBON = "#22252a";
const GRIP = "#101114";
const GLOVE = "#e6e7e9";
const SEAM = "#b4b7bd";

/** The wheel itself: a flat plate with a display, lights and buttons, and a grip at each side. */
function wheelGeometry(): BufferGeometry {
  const plate = new Shape();
  const corners = [[-0.1, 0.066], [0.1, 0.066], [0.128, 0.045], [0.122, -0.02], [0.07, -0.066], [-0.07, -0.066], [-0.122, -0.02], [-0.128, 0.045]];
  corners.forEach(([z, y], k) => (k === 0 ? plate.moveTo(z, y) : plate.lineTo(z, y)));
  // Drawn as the driver sees it, z to the right and y up, and turned so that its thickness lies ahead.
  const body = new ExtrudeGeometry(plate, { depth: 0.014, bevelSize: 0.005, bevelThickness: 0.005, bevelSegments: 2 }).rotateY(-Math.PI / 2).translate(0.012, 0, 0);
  const near = -0.013;
  const button = (y: number, z: number, css: string) => tinted(new CylinderGeometry(0.0075, 0.0075, 0.01, 12).rotateZ(Math.PI / 2).translate(near, y, z), css);
  return merged([
    tinted(body, CARBON),
    tinted(new BoxGeometry(0.008, 0.046, 0.082).translate(near, 0.018, 0), "#0b0d10"),
    tinted(new BoxGeometry(0.002, 0.036, 0.07).translate(near - 0.005, 0.018, 0), "#3d7f8c"),
    ...Array.from({ length: 9 }, (_, k) => tinted(new BoxGeometry(0.006, 0.006, 0.008).translate(near, 0.053, (k - 4) * 0.0125), k < 3 ? "#3fbf6b" : k < 6 ? "#d9b13b" : "#4f7fe0")),
    button(0.03, 0.068, "#3f8fd0"), button(0.03, -0.068, "#45b06a"), button(0.002, 0.072, "#d8d9db"), button(0.002, -0.072, "#d9b13b"),
    ...[-0.034, 0, 0.034].map((z) => tinted(new CylinderGeometry(0.011, 0.012, 0.014, 14).rotateZ(Math.PI / 2).translate(near, -0.036, z), "#5b6068")),
    ...[-1, 1].map((s) => tinted(bar(new Vector3(0, -0.044, s * (HALF_WIDTH - 0.012)), new Vector3(0, 0.044, s * HALF_WIDTH), 0.016), GRIP)),
  ]);
}

/** The gloved hand round the grip at `s` = −1 (left) or 1 (right). */
function handGeometry(s: number): BufferGeometry {
  const at = (x: number, y: number, z: number) => new Vector3(x, y, s * z);
  // Four fingers one above the other: over the outside of the grip and round its far side.
  const fingers = [-0.033, -0.011, 0.011, 0.033].flatMap((y) => [
    tinted(bar(at(-0.008, y, HALF_WIDTH + 0.031), at(0.022, y + 0.003, HALF_WIDTH + 0.024), 0.0135), GLOVE),
    tinted(bar(at(0.024, y + 0.003, HALF_WIDTH + 0.02), at(0.024, y + 0.003, HALF_WIDTH - 0.014), 0.0105), GLOVE),
  ]);
  return merged([
    ...fingers,
    tinted(new SphereGeometry(1, 16, 12).scale(0.026, 0.05, 0.03).translate(-0.016, -0.008, s * (HALF_WIDTH + 0.026)), GLOVE), // the palm's heel
    tinted(bar(at(-0.026, -0.024, HALF_WIDTH + 0.02), at(-0.029, 0.008, HALF_WIDTH + 0.004), 0.0165), GLOVE), // the thumb, on the near side
    tinted(bar(at(-0.029, 0.008, HALF_WIDTH + 0.004), at(-0.024, 0.032, HALF_WIDTH - 0.012), 0.0125), GLOVE),
    tinted(bar(at(-0.024, -0.028, HALF_WIDTH + 0.028), at(WRIST.x, WRIST.y, WRIST.z), 0.025), GLOVE),
    tinted(new SphereGeometry(0.031, 14, 10).translate(WRIST.x, WRIST.y, s * WRIST.z), SEAM),
  ]);
}

export interface DrivingHands {
  /** To be put into a car's body. */
  group: Group;
  /** Turn the steering wheel for front wheels turned by `angle` (radians, left positive). */
  turn(angle: number): void;
  /** How far the steering wheel is turned, radians, left positive as the driver sees it. */
  angle(): number;
  dispose(): void;
}

export function drivingHands(): DrivingHands {
  const material = new MeshPhongMaterial({ vertexColors: true, specular: "#26282c", shininess: 20, fog: false });
  const group = new Group();
  group.position.set(STEERING_WHEEL.forward, STEERING_WHEEL.up, 0);
  group.rotation.z = -STEERING_WHEEL.lean;
  const wheel = new Mesh(merged([wheelGeometry(), handGeometry(-1), handGeometry(1)]), material);
  // An arm of length 1 from its shoulder up, stretched to reach the wrist.
  const sleeve = tinted(new CylinderGeometry(0.031, 0.046, 1, 16).translate(0, 0.5, 0), SUIT);
  const arms = [-1, 1].map((s) => {
    const arm = new Mesh(sleeve, material);
    arm.position.set(SHOULDER.x, SHOULDER.y, s * SHOULDER.z);
    return arm;
  });
  group.add(wheel, ...arms);
  return {
    group,
    turn(angle) {
      // About the axis ahead, seen from behind: turning left lifts the right hand.
      wheel.rotation.x = -STEERING_RATIO * angle;
      arms.forEach((arm, k) => {
        const reach = new Vector3(WRIST.x, WRIST.y, (2 * k - 1) * WRIST.z).applyEuler(new Euler(wheel.rotation.x, 0, 0)).sub(arm.position);
        arm.scale.y = reach.length();
        arm.quaternion.setFromUnitVectors(UP, reach.normalize());
      });
    },
    angle: () => -wheel.rotation.x || 0,
    dispose() {
      for (const shared of [wheel.geometry, sleeve, material]) shared.dispose();
    },
  };
}
