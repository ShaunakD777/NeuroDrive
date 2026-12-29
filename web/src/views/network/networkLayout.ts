// Pure helpers for drawing a network: where the nodes go and how weights and activations are
// styled. No React and no network maths here (the server computes every number; this only maps
// numbers to pixels, colours and words). See docs/ARCHITECTURE.md §8.

export interface Point {
  x: number;
  y: number;
}

export interface Frame {
  width: number;
  height: number;
  /** Space kept free on the left and right of the columns, for the node labels. */
  marginX: number;
  marginY: number;
}

/**
 * Node positions, one array per layer: layers are columns spread evenly from the left margin to
 * the right margin, and the nodes of a layer are spread evenly down the column (a short column
 * is centred, not stretched, so the widest layer decides the spacing).
 */
export function layoutNodes(layerSizes: number[], frame: Frame): Point[][] {
  const columns = layerSizes.length;
  const widest = Math.max(...layerSizes);
  const usableW = frame.width - 2 * frame.marginX;
  const usableH = frame.height - 2 * frame.marginY;
  const gap = widest > 1 ? usableH / (widest - 1) : 0;
  return layerSizes.map((size, layer) => {
    const x = columns > 1 ? frame.marginX + (usableW * layer) / (columns - 1) : frame.width / 2;
    const top = frame.height / 2 - (gap * (size - 1)) / 2;
    return Array.from({ length: size }, (_, i) => ({ x, y: top + gap * i }));
  });
}

// ── the driving network's diagram (step N1 of the redesign) ──────────────────────────────────

/** The diagram's drawing: columns from `left` (inputs) to `right` (outputs), rows between `top` and `height − bottom`. */
export const DIAGRAM_FRAME = { width: 860, height: 510, left: 200, right: 686, top: 60, bottom: 42 };
export type DiagramFrame = typeof DIAGRAM_FRAME;

/** Inputs carry a name, a number and a bar; outputs also a large number and words: they need room. */
export const INPUT_GAP_MIN = 26;
export const OUTPUT_GAP_MIN = 104;
export const NODE_R = 10;
export const OUTPUT_R = 13;

/**
 * The row spacing g that every column shares: the widest layer of n_max nodes fills the usable
 * height H, but no row is more than 30 units from the next. Example: [7, 16, 16, 2] in the
 * 408-unit frame: g = min(30, 408 / 15) = 27.2.
 */
export function sharedGap(layerSizes: number[], frame: DiagramFrame = DIAGRAM_FRAME): number {
  const widest = Math.max(...layerSizes);
  const usable = frame.height - frame.top - frame.bottom;
  return Math.min(30, widest > 1 ? usable / (widest - 1) : usable);
}

/**
 * Node positions of the diagram, one array per layer. Column l of L sits at
 * x = left + (right − left)·l / (L − 1). Rows share the spacing g of `sharedGap`, so hidden
 * layers line up; the inputs use at least 26 and the outputs at least 104 units, and every column
 * is centred on the middle of the usable height.
 * Example: [7, 16, 16, 2] gives columns at 200, 362, 524 and 686; hidden 1 from y = 60 to 468,
 * the inputs from 182.4, the outputs at 212 and 316.
 */
export function layoutDiagram(layerSizes: number[], frame: DiagramFrame = DIAGRAM_FRAME): Point[][] {
  const columns = layerSizes.length;
  const gap = sharedGap(layerSizes, frame);
  const middle = frame.top + (frame.height - frame.top - frame.bottom) / 2;
  return layerSizes.map((size, layer) => {
    const x =
      columns > 1 ? frame.left + ((frame.right - frame.left) * layer) / (columns - 1) : (frame.left + frame.right) / 2;
    const g = layer === 0 ? Math.max(gap, INPUT_GAP_MIN) : layer === columns - 1 ? Math.max(gap, OUTPUT_GAP_MIN) : gap;
    const top = middle - (g * (size - 1)) / 2;
    return Array.from({ length: size }, (_, i) => ({ x, y: top + g * i }));
  });
}

/**
 * A node's radius: inputs 10, outputs 13, a hidden neuron 0.4 × the shared spacing, between 2.5
 * and 10 (so 64 neurons in a column do not overlap). Example: g = 6.48 gives 2.59.
 */
export function nodeRadius(layer: number, layers: number, gap: number): number {
  if (layer === 0) return NODE_R;
  if (layer === layers - 1) return OUTPUT_R;
  return Math.min(NODE_R, Math.max(2.5, 0.4 * gap));
}

/**
 * A connection as a cubic Bézier curve from the right edge of node a (radius ra) to the left edge
 * of node b: P0 = (a.x + ra, a.y), P3 = (b.x − rb, b.y), and the control points P1 = (m, a.y),
 * P2 = (m, b.y) half-way between, so the curve leaves and arrives horizontally.
 * Example: (200, 182.4) to (362, 60), radii 10: "M210 182.4C281 182.4 281 60 352 60".
 */
export function edgePath(a: Point, b: Point, ra: number, rb: number): string {
  const x1 = a.x + ra;
  const x2 = b.x - rb;
  const m = (x1 + x2) / 2;
  return `M${x1} ${a.y}C${m} ${a.y} ${m} ${b.y} ${x2} ${b.y}`;
}

/** The key of a connection: weight matrix `layer`, from neuron `from` to neuron `to`. */
export const edgeKey = (layer: number, from: number, to: number): string => `${layer}-${from}-${to}`;

/**
 * The strongest contributors into output `output`, as connection keys: Python's receipt holds
 * c_j = w_j · a_j for every neuron j of the last hidden layer; the `fan` largest |c_j| are kept.
 * `lastLayer` is the index of the last weight matrix (layers − 2). Only ranking happens here.
 * Example: c = (0.30, −0.45, 0.05, 0.20, −0.10, 0.02), fan 4, lastLayer 2 → 2-1-0, 2-0-0, 2-3-0, 2-4-0.
 */
export function strongestInto(
  contributions: readonly number[],
  output: number,
  lastLayer: number,
  fan = 4,
): string[] {
  return contributions
    .map((c, from) => ({ from, size: Math.abs(c) }))
    .sort((a, b) => b.size - a.size || a.from - b.from)
    .slice(0, fan)
    .map(({ from }) => edgeKey(lastLayer, from, output));
}

/**
 * The strongest routes from the inputs to output `output` (step F1), as connection keys.
 * `contributions[l][j][i]` is Python's c = W_l[j, i] · a_l[i] for every weight layer. Walking back
 * from the output: keep the `fan[0]` largest |c| into it (as `strongestInto`), then for each
 * neuron those lines start from its `fan[1]` largest, and so on to the inputs (a layer past the
 * end of `fan` keeps its last entry). Only ranking happens here.
 * Example: c_0 = [[0.8, −0.2], [0.2, 0.5]], c_1 = [[0.9066, −0.3022]], fan [1] → 1-0-0, 0-0-0:
 * input 1 → hidden 1 → Steer (hidden 2's own strongest line, from input 2, is not on the route).
 */
export function strongestRoutes(
  contributions: readonly (readonly (readonly number[])[])[],
  output: number,
  fan: readonly number[] = [4, 2, 2],
): string[] {
  const keys: string[] = [];
  let targets = [output];
  for (let layer = contributions.length - 1, depth = 0; layer >= 0; layer--, depth++) {
    const k = fan[Math.min(depth, fan.length - 1)] ?? 1;
    const next = new Set<number>();
    for (const to of targets) {
      const row = contributions[layer]?.[to];
      if (row === undefined) continue;
      for (const key of strongestInto(row, to, layer, k)) {
        if (!keys.includes(key)) keys.push(key);
        next.add(Number(key.split("-")[1]));
      }
    }
    targets = [...next].sort((a, b) => a - b);
  }
  return keys;
}

/**
 * A line in Flow (step F1): what it carries now, c = w · a, against the largest |c| of its layer,
 * s = |c| / max: width 0.3 + 4.4·s^1.3 px and opacity 0.04 + 0.92·s^1.5 (the prototype's design;
 * the powers fade small flows). Example: c = 0.5 in a layer whose largest is 0.8 → s = 0.625,
 * width 2.69 px.
 */
export function flowStroke(c: number, layerMax: number): { sign: Sign; width: number; opacity: number } {
  const s = Math.min(1, Math.abs(c) / Math.max(layerMax, 1e-9));
  return { sign: signOf(c), width: 0.3 + 4.4 * s ** 1.3, opacity: 0.04 + 0.92 * s ** 1.5 };
}

/** What the lines show (N11, F1): the weights, the flow now, a GA child's mutation, or a replay's change. */
export type LineMode = "weights" | "flow" | "mutation" | "change";
export const LINE_MODES: readonly LineMode[] = ["weights", "flow", "mutation", "change"];

/** The mode actually drawn: the chosen one if it is available, else the weights. */
export function lineModeShown(choice: LineMode, available: Record<LineMode, boolean>): LineMode {
  return available[choice] ? choice : "weights";
}

/**
 * How bright a line is (opacity), given its usual strength `s`: with nothing in focus `s`; on a
 * lit path max(s, 0.85); related to what is in focus max(s, 0.45); unrelated a tenth of `s`.
 */
export function lineOpacity(s: number, focus: boolean, related: boolean, onPath: boolean): number {
  if (!focus) return s;
  if (onPath) return Math.max(s, 0.85);
  if (related) return Math.max(s, 0.45);
  return s * 0.1;
}

/** Weights at or beyond this size are drawn at full thickness and strength. */
export const WEIGHT_FULL = 1;

/** Line thickness for a weight: thin for small |w|, up to 4.3 px at |w| >= 1. */
export function edgeWidth(weight: number): number {
  return 0.3 + 4 * Math.min(1, Math.abs(weight) / WEIGHT_FULL);
}

/** Line opacity for a weight: faint for small |w| so the strong connections stand out. */
export function edgeOpacity(weight: number): number {
  return 0.15 + 0.75 * Math.min(1, Math.abs(weight) / WEIGHT_FULL);
}

export type Sign = "pos" | "neg";

/** Colour family of a weight (positive and negative differ in colour as well as in position). */
export function signOf(x: number): Sign {
  return x < 0 ? "neg" : "pos";
}

/**
 * How a node is filled for the activation `a`: the colour says the sign and the opacity says the
 * strength, |a| clipped to 1 (so tanh outputs and 0..1 readings use the full range, and larger
 * values such as ReLU outputs just saturate). A value of 0 is almost empty.
 */
export function nodeFill(a: number): { sign: Sign; opacity: number } {
  return { sign: signOf(a), opacity: Math.max(0.04, Math.min(1, Math.abs(a))) };
}

/** A number with a real minus sign and a fixed number of decimals. */
export function num(x: number, digits = 2): string {
  const text = Math.abs(x).toFixed(digits);
  return x < 0 && Number(text) !== 0 ? `−${text}` : text;
}

/** Words for a throttle command in [-1, 1]: positive accelerates, negative brakes. */
export function describeThrottle(output: number): string {
  if (output >= 0.7) return "full throttle";
  if (output >= 0.05) return "accelerating";
  if (output > -0.05) return "coasting";
  if (output > -0.7) return "braking";
  return "hard braking";
}

/**
 * Where value `v` ends on a bar drawn from `x0`, `width` wide: a signed value (−1 to 1) counts from
 * the bar's middle, any other (0 to 1) from its left end. A value beyond the range ends at the edge.
 */
export function barEnd(v: number, x0: number, width: number, signed: boolean): number {
  return signed ? x0 + (width / 2) * (1 + Math.max(-1, Math.min(1, v))) : x0 + width * Math.max(0, Math.min(1, v));
}

/** Which moment a picture of the network shows, in the words of its legend. */
export function whenShown(atStep: number | null, isWhatIf: boolean): string {
  if (isWhatIf) return "in the what-if";
  return atStep === null ? "now" : `at step ${atStep}`;
}

/** The labels of the seven inputs (observation v1), top to bottom. */
export const INPUT_LABELS = [
  "Ray +60°",
  "Ray +30°",
  "Ray 0°",
  "Ray −30°",
  "Ray −60°",
  "Speed",
  "Heading error",
];

/** The labels of the two outputs (action v1), top to bottom. */
export const OUTPUT_LABELS = ["Steer", "Throttle"];

/** The label of a node: input and output nodes have names, hidden ones are numbered from 1. */
export function nodeLabel(layer: number, index: number, layers: number): string {
  if (layer === 0) return INPUT_LABELS[index] ?? `Input ${index + 1}`;
  if (layer === layers - 1) return OUTPUT_LABELS[index] ?? `Output ${index + 1}`;
  return `Hidden ${layer}, neuron ${index + 1}`;
}

/** The title of a column: Inputs, Hidden 1, Hidden 2, ..., Outputs, with the neuron count. */
export function columnTitle(layer: number, layers: number, size: number): string {
  if (layer === 0) return `Inputs (${size})`;
  if (layer === layers - 1) return `Outputs (${size})`;
  return `Hidden ${layer} (${size})`;
}

/** The exact values of a node, for its tooltip and the readout (z and bias exist for layers > 0). */
export function nodeDescription(
  layer: number,
  index: number,
  layers: number,
  a: number,
  z: number | null,
  bias: number | null,
  activation: string | null,
): string {
  const name = nodeLabel(layer, index, layers);
  if (z === null || bias === null || activation === null) return `${name}: value ${num(a, 4)}`;
  return `${name}: z = ${num(z, 4)} (includes bias ${num(bias, 4)}), ${activation}(z) = ${num(a, 4)}`;
}

/** The exact value of a connection, for its tooltip and the readout. */
export function edgeDescription(layer: number, from: number, to: number, layers: number, w: number): string {
  const source = nodeLabel(layer, from, layers);
  const target = nodeLabel(layer + 1, to, layers);
  return `${source} → ${target}: weight ${num(w, 4)}`;
}
