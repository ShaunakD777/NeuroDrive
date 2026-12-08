import { describe, expect, it } from "vitest";

import type { DagCheckpointDiff, DagNetworkMessage } from "../../api/generated";
import {
  changeSummary,
  dagColumnOf,
  dagColumnTitle,
  dagKind,
  dagNodeAt,
  dagNodeLabel,
  dagParameters,
  dagRoutes,
  dagStroke,
  DAG_FAINT,
  DAG_HIDDEN_GAP_MIN,
  flowScales,
  layoutDag,
} from "./dagLayout";
import { DIAGRAM_FRAME, layoutDiagram } from "./networkLayout";

/** A message as the server sends it (node ids, depths and wires in the network's order). */
function message(
  nIn: number,
  nOut: number,
  computing: [number, number][],
  wires: [number, number, number][],
): DagNetworkMessage {
  return {
    type: "dag_network",
    car: 0,
    n_inputs: nIn,
    n_outputs: nOut,
    node_ids: [...Array.from({ length: nIn }, (_, i) => i), ...computing.map(([id]) => id)],
    depths: [...Array.from({ length: nIn }, () => 0), ...computing.map(([, d]) => d)],
    biases: computing.map(() => 0),
    activations: computing.map(() => "tanh" as const),
    sources: wires.map(([s]) => s),
    targets: wires.map(([, t]) => t),
    weights: wires.map(([, , w]) => w),
  };
}

/** Worked example 1 of the Brief: inputs 0, 1; hidden 3 (depth 1); output 2 (depth 2); a skip wire 0 → 2. */
const EXAMPLE = message(
  2,
  1,
  [
    [3, 1],
    [2, 2],
  ],
  [
    [0, 3, 0.5],
    [1, 3, -1.5],
    [3, 2, 2],
    [0, 2, 1],
  ],
);

const MINIMAL_PAIRS: [number, number, number][] = Array.from({ length: 14 }, (_, k) => [Math.floor(k / 2), 7 + (k % 2), 0.1]);

describe("columns", () => {
  it("puts hidden nodes at their depth and every output in the last column", () => {
    const { column, last } = dagColumnOf(EXAMPLE);
    expect(last).toBe(2);
    expect([0, 1, 3, 2].map((id) => column.get(id))).toEqual([0, 0, 1, 2]);
  });

  it("gives the minimal 7 x 2 network the layered [7, 2] picture", () => {
    const msg = message(7, 2, [[7, 1], [8, 1]], MINIMAL_PAIRS);
    const layout = layoutDag(msg);
    const layered = layoutDiagram([7, 2]);
    expect(layout.columns).toEqual([[0, 1, 2, 3, 4, 5, 6], [7, 8]]);
    layout.nodes.forEach((n) => expect({ x: n.x, y: n.y }).toEqual(layered[n.column]?.[n.row]));
    expect(layout.wires).toHaveLength(14);
  });

  it("pins an output of depth 1 to the right of a hidden node (skip wires run across a column)", () => {
    // checkpoint 11 of the first NEAT run: hidden 13 feeds output 8 (depth 2); output 7 stays at depth 1
    const msg = message(7, 2, [[7, 1], [13, 1], [8, 2]], [...MINIMAL_PAIRS.filter(([s, t]) => !(s === 3 && t === 8)), [3, 13, 1], [13, 8, 0.6]]);
    const layout = layoutDag(msg);
    expect(layout.columns).toEqual([[0, 1, 2, 3, 4, 5, 6], [13], [7, 8]]);
    const out7 = layout.byId.get(7);
    const hidden = layout.byId.get(13);
    expect(out7?.column).toBe(2);
    expect(hidden?.x).toBeLessThan(out7?.x ?? 0);
    expect(out7?.depth).toBe(1); // its own depth is kept for the card
  });

  it("gives a dangling deepest hidden node its own column before the outputs", () => {
    // hidden 9 at depth 2 reads hidden 10 and feeds nothing (its out-wire was switched off)
    const msg = message(2, 1, [[10, 1], [9, 2], [2, 1]], [[0, 10, 1], [10, 9, 1], [1, 2, 1]]);
    const { column, last } = dagColumnOf(msg);
    expect(last).toBe(3);
    expect(column.get(9)).toBe(2);
    expect(column.get(2)).toBe(3);
  });
});

describe("barycentre order (worked example 2)", () => {
  it("places a hidden node at the mean height of its sources", () => {
    const msg = message(7, 2, [[17, 1], [13, 1], [7, 2], [8, 2]], [[5, 17, 1], [0, 13, 1], [2, 13, 1], [13, 7, 1], [17, 8, 1]]);
    const layout = layoutDag(msg);
    expect(layout.columns[1]).toEqual([13, 17]); // 13 (rows 0 and 2) above 17 (row 5), whatever the id order
    const flipped = message(7, 2, [[13, 1], [17, 1], [7, 2], [8, 2]], [[5, 13, 1], [0, 17, 1], [2, 17, 1], [17, 7, 1], [13, 8, 1]]);
    expect(layoutDag(flipped).columns[1]).toEqual([17, 13]);
  });

  it("spaces a hidden column at least 48 apart, centred, so each neuron's id fits above it", () => {
    const msg = message(7, 2, [[13, 1], [17, 1], [7, 2], [8, 2]], [[0, 13, 1], [5, 17, 1], [13, 7, 1], [17, 8, 1]]);
    const layout = layoutDag(msg);
    const [a, b] = [layout.byId.get(13)!, layout.byId.get(17)!];
    expect(b.y - a.y).toBe(DAG_HIDDEN_GAP_MIN);
    const middle = DIAGRAM_FRAME.top + (DIAGRAM_FRAME.height - DIAGRAM_FRAME.top - DIAGRAM_FRAME.bottom) / 2;
    expect((a.y + b.y) / 2).toBe(middle);
    // 20 hidden neurons in one column still fit the usable height (408 units, so 408 / 19 apart)
    const many = message(1, 1, [...Array.from({ length: 20 }, (_, i) => [10 + i, 1] as [number, number]), [1, 2]], Array.from({ length: 20 }, (_, i) => [0, 10 + i, 1] as [number, number, number]));
    const ys = layoutDag(many).columns[1]!.map((id) => layoutDag(many).byId.get(id)!.y);
    expect(ys[0]).toBeCloseTo(DIAGRAM_FRAME.top);
    expect(ys[19]).toBeCloseTo(DIAGRAM_FRAME.height - DIAGRAM_FRAME.bottom);
  });

  it("breaks ties by id and puts an unfed node at the middle", () => {
    const tie = message(2, 1, [[5, 1], [4, 1], [2, 2]], [[0, 4, 1], [0, 5, 1], [4, 2, 1], [5, 2, 1]]);
    expect(layoutDag(tie).columns[1]).toEqual([4, 5]);
    const unfed = message(3, 1, [[6, 1], [5, 1], [3, 2]], [[0, 5, 1], [5, 3, 1], [6, 3, 1]]);
    // 5 is fed by input 0 (the top), 6 by nothing (the middle): 5 above 6
    expect(layoutDag(unfed).columns[1]).toEqual([5, 6]);
  });

  it("keeps every wire running left to right", () => {
    const msg = message(7, 2, [[7, 1], [13, 1], [8, 2]], [...MINIMAL_PAIRS, [3, 13, 1], [13, 8, 0.6]]);
    const layout = layoutDag(msg);
    for (const w of layout.wires) expect(layout.byId.get(w.source)!.x).toBeLessThan(layout.byId.get(w.target)!.x);
    expect(layout.wires.map((w) => w.index)).toEqual(msg.sources.map((_, e) => e));
  });
});

describe("selection references and labels", () => {
  it("maps {layer: column, index: row} to a node, inputs and outputs as in the layered view", () => {
    const layout = layoutDag(EXAMPLE);
    expect(dagNodeAt(layout, { layer: 0, index: 1 })?.id).toBe(1);
    expect(dagNodeAt(layout, { layer: 1, index: 0 })?.id).toBe(3);
    expect(dagNodeAt(layout, { layer: 2, index: 0 })?.id).toBe(2);
    expect(dagNodeAt(layout, { layer: 5, index: 0 })).toBeNull();
    expect(dagNodeAt(layout, null)).toBeNull();
  });

  it("names nodes and columns", () => {
    expect(dagKind(6, 7, 2)).toBe("input");
    expect(dagKind(8, 7, 2)).toBe("output");
    expect(dagKind(13, 7, 2)).toBe("hidden");
    expect(dagNodeLabel(0, 7, 2)).toBe("Ray +60°");
    expect(dagNodeLabel(8, 7, 2)).toBe("Throttle");
    expect(dagNodeLabel(13, 7, 2)).toBe("Neuron 13");
    expect(dagColumnTitle(0, 2, 7)).toBe("Inputs (7)");
    expect(dagColumnTitle(1, 2, 3)).toBe("Depth 1 (3)");
    expect(dagColumnTitle(2, 2, 2)).toBe("Outputs (2)");
    expect(dagParameters(EXAMPLE)).toBe(6); // 4 wires + 2 biases, as P in 9B.1
  });
});

describe("routes and strokes", () => {
  const c = [1.0, -1.5, -0.92424, 2.0]; // Python's w × a for worked example 1 (wire order)

  it("walks back from the output by the largest |w × a| (the worked example in dagRoutes)", () => {
    expect(dagRoutes(EXAMPLE, c, 2, [1])).toEqual(["0-2"]);
    expect(dagRoutes(EXAMPLE, c, 2, [2, 1])).toEqual(["0-2", "3-2", "1-3"]);
    expect(dagRoutes(EXAMPLE, c, 2)).toEqual(["0-2", "3-2", "1-3", "0-3"]);
  });

  it("scales Flow by the largest |c| of the wires ending in the same column", () => {
    const layout = layoutDag(EXAMPLE);
    expect(flowScales(layout, c)).toEqual([1.5, 1.5, 2.0, 2.0]);
    const s = dagStroke("flow", layout.wires[1]!, { contributions: c, scales: flowScales(layout, c) }, null);
    expect(s.tone).toBe("neg");
    expect(s.width).toBeCloseTo(4.7); // the largest of its column: full width
  });

  it("draws a new wire dashed, a changed one by its change and an unchanged one faint", () => {
    const layout = layoutDag(EXAMPLE);
    const diff: DagCheckpointDiff = {
      run_id: "r",
      unit: 4,
      from_unit: 0,
      new_nodes: [3],
      wire_new: [true, true, true, false],
      weight_delta: [0, 0, 0, 0.25],
      weight_change: [0, 0, 0, 1],
      bias_new: [true, false],
      bias_delta: [0, 0],
      bias_change: [0, 0],
      removed_wires: [[1, 2]],
      max_abs_delta: 0.25,
    };
    const fresh = dagStroke("change", layout.wires[1]!, null, diff);
    expect(fresh).toMatchObject({ tone: "neg", dashed: true, opacity: 1 });
    expect(dagStroke("change", layout.wires[3]!, null, diff)).toMatchObject({ tone: "pos", dashed: false, opacity: 1 });
    expect(dagStroke("change", layout.wires[3]!, null, { ...diff, weight_change: [0, 0, 0, 0] })).toEqual(DAG_FAINT);
    expect(dagStroke("weights", layout.wires[2]!, null, null)).toMatchObject({ tone: "pos", width: 4.3, dashed: false });
    expect(changeSummary(diff)).toBe("1 new neuron and 3 new wires; 1 wire switched off");
    expect(changeSummary({ ...diff, new_nodes: [], wire_new: [false, false, false, false], removed_wires: [] })).toBe(
      "no new neurons or wires",
    );
  });

  it("lays the diagram out in the layered frame", () => {
    const layout = layoutDag(EXAMPLE);
    for (const n of layout.nodes) {
      expect(n.x).toBeGreaterThanOrEqual(DIAGRAM_FRAME.left);
      expect(n.x).toBeLessThanOrEqual(DIAGRAM_FRAME.right);
    }
  });
});
