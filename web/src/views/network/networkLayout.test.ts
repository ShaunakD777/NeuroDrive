import { describe, expect, it } from "vitest";

import {
  barEnd,
  whenShown,
  columnTitle,
  DIAGRAM_FRAME,
  describeThrottle,
  edgeDescription,
  edgeOpacity,
  edgePath,
  edgeWidth,
  flowStroke,
  INPUT_LABELS,
  layoutDiagram,
  layoutNodes,
  lineModeShown,
  lineOpacity,
  nodeDescription,
  nodeFill,
  nodeLabel,
  num,
  nodeRadius,
  OUTPUT_LABELS,
  sharedGap,
  signOf,
  strongestInto,
  strongestRoutes,
} from "./networkLayout";

const frame = { width: 800, height: 400, marginX: 100, marginY: 20 };

describe("layoutNodes", () => {
  const nodes = layoutNodes([7, 16, 16, 2], frame);

  it("makes one column per layer with the right number of nodes", () => {
    expect(nodes.map((column) => column.length)).toEqual([7, 16, 16, 2]);
  });

  it("spreads the columns evenly between the margins", () => {
    expect(nodes.map((column) => column[0].x)).toEqual([100, 300, 500, 700]);
  });

  it("keeps every node inside the frame and in a column's order top to bottom", () => {
    for (const column of nodes) {
      for (const p of column) {
        expect(p.y).toBeGreaterThanOrEqual(20);
        expect(p.y).toBeLessThanOrEqual(380);
      }
      for (let i = 1; i < column.length; i++) expect(column[i].y).toBeGreaterThan(column[i - 1].y);
    }
  });

  it("uses the full height for the widest layer and centres the shorter ones", () => {
    expect(nodes[1][0].y).toBeCloseTo(20);
    expect(nodes[1][15].y).toBeCloseTo(380);
    const gap = (380 - 20) / 15;
    expect(nodes[3][0].y).toBeCloseTo(200 - gap / 2); // 2 nodes around the middle line
    expect(nodes[3][1].y).toBeCloseTo(200 + gap / 2);
    const mean = (ys: number[]) => ys.reduce((a, b) => a + b, 0) / ys.length;
    expect(mean(nodes[0].map((p) => p.y))).toBeCloseTo(200);
  });

  it("handles a single node and a single column", () => {
    expect(layoutNodes([1], frame)).toEqual([[{ x: 400, y: 200 }]]);
    expect(layoutNodes([1, 1], frame)[1][0]).toEqual({ x: 700, y: 200 });
  });
});

describe("weight styling", () => {
  it("grows with |w| and does not care about the sign", () => {
    expect(edgeWidth(0)).toBeCloseTo(0.3);
    expect(edgeWidth(0.5)).toBeCloseTo(2.3);
    expect(edgeWidth(-0.5)).toBe(edgeWidth(0.5));
    expect(edgeWidth(1)).toBeCloseTo(4.3);
    expect(edgeWidth(5)).toBe(edgeWidth(1)); // saturates
    expect(edgeOpacity(0)).toBeCloseTo(0.15);
    expect(edgeOpacity(-1)).toBeCloseTo(0.9);
    expect(edgeOpacity(0.2)).toBeLessThan(edgeOpacity(0.6));
  });

  it("colours by sign", () => {
    expect(signOf(0.3)).toBe("pos");
    expect(signOf(-0.3)).toBe("neg");
    expect(signOf(0)).toBe("pos");
  });
});

describe("nodeFill", () => {
  it("has the sign of the activation and the strength of its size", () => {
    expect(nodeFill(0.5)).toEqual({ sign: "pos", opacity: 0.5 });
    expect(nodeFill(-0.905148)).toEqual({ sign: "neg", opacity: 0.905148 });
  });

  it("saturates at 1 and never disappears completely", () => {
    expect(nodeFill(7).opacity).toBe(1);
    expect(nodeFill(-7).opacity).toBe(1);
    expect(nodeFill(0).opacity).toBe(0.04);
  });
});

describe("labels and numbers", () => {
  it("formats numbers with a real minus and hides a negative zero", () => {
    expect(num(-1.5)).toBe("−1.50");
    expect(num(0.2, 4)).toBe("0.2000");
    expect(num(-0.0001)).toBe("0.00");
  });

  it("names the inputs, the outputs and the hidden neurons", () => {
    expect(INPUT_LABELS).toHaveLength(7);
    expect(OUTPUT_LABELS).toEqual(["Steer", "Throttle"]);
    expect(nodeLabel(0, 2, 4)).toBe("Ray 0°");
    expect(nodeLabel(0, 6, 4)).toBe("Heading error");
    expect(nodeLabel(3, 1, 4)).toBe("Throttle");
    expect(nodeLabel(2, 4, 4)).toBe("Hidden 2, neuron 5");
  });

  it("titles the columns", () => {
    expect([0, 1, 2, 3].map((l) => columnTitle(l, 4, l === 0 ? 7 : l === 3 ? 2 : 16))).toEqual([
      "Inputs (7)",
      "Hidden 1 (16)",
      "Hidden 2 (16)",
      "Outputs (2)",
    ]);
  });

  it("describes a node and a connection with their exact values", () => {
    expect(nodeDescription(0, 5, 4, 0.5, null, null, null)).toBe("Speed: value 0.5000");
    expect(nodeDescription(1, 0, 4, -0.905148, -1.5, 0, "tanh")).toBe(
      "Hidden 1, neuron 1: z = −1.5000 (includes bias 0.0000), tanh(z) = −0.9051",
    );
    expect(edgeDescription(0, 1, 0, 4, -1)).toBe("Ray +30° → Hidden 1, neuron 1: weight −1.0000");
    expect(edgeDescription(2, 3, 1, 4, 0.25)).toBe("Hidden 2, neuron 4 → Throttle: weight 0.2500");
  });
});

describe("describeThrottle", () => {
  it("puts a throttle command into words", () => {
    expect([1, 0.4, 0, -0.03, -0.4, -1].map(describeThrottle)).toEqual([
      "full throttle",
      "accelerating",
      "coasting",
      "coasting",
      "braking",
      "hard braking",
    ]);
  });
});

describe("layoutDiagram (step N1)", () => {
  it("places the Brief's [7, 16, 16, 2] example", () => {
    const nodes = layoutDiagram([7, 16, 16, 2]);
    expect(sharedGap([7, 16, 16, 2])).toBeCloseTo(27.2, 12);
    expect(nodes.map((column) => column[0].x)).toEqual([200, 362, 524, 686]);
    expect(nodes[1][0].y).toBeCloseTo(60, 12);
    expect(nodes[1][15].y).toBeCloseTo(468, 12);
    expect(nodes[0][0].y).toBeCloseTo(182.4, 12);
    expect(nodes[3].map((p) => p.y)).toEqual([212, 316]);
  });

  it("keeps the inputs readable next to 64-neuron layers and shrinks the hidden neurons", () => {
    const sizes = [7, 64, 64, 2];
    const gap = sharedGap(sizes);
    expect(gap).toBeCloseTo(408 / 63, 12);
    const nodes = layoutDiagram(sizes);
    expect(nodes[0][1].y - nodes[0][0].y).toBeCloseTo(26, 12);
    expect(nodes[0][0].y).toBeCloseTo(186, 12);
    expect(nodeRadius(1, 4, gap)).toBeCloseTo(2.59, 2);
    expect(nodeRadius(0, 4, gap)).toBe(10);
    expect(nodeRadius(3, 4, gap)).toBe(13);
    expect(nodeRadius(1, 4, 27.2)).toBe(10); // capped
    expect(nodeRadius(1, 4, 1)).toBe(2.5); // floored
  });

  it("keeps every node of every size inside the frame, in order", () => {
    const bottom = DIAGRAM_FRAME.height - DIAGRAM_FRAME.bottom;
    for (const sizes of [[7, 2], [7, 8, 2], [7, 16, 16, 2], [7, 64, 64, 2], [7, 16, 16, 16, 16, 2]]) {
      const nodes = layoutDiagram(sizes);
      expect(nodes.map((c) => c.length)).toEqual(sizes);
      for (const column of nodes) {
        for (const p of column) {
          expect(p.y).toBeGreaterThanOrEqual(DIAGRAM_FRAME.top - 1e-9);
          expect(p.y).toBeLessThanOrEqual(bottom + 1e-9);
        }
        for (let i = 1; i < column.length; i++) expect(column[i].y).toBeGreaterThan(column[i - 1].y);
      }
      expect(nodes[0][0].x).toBe(DIAGRAM_FRAME.left);
      expect(nodes[sizes.length - 1][0].x).toBe(DIAGRAM_FRAME.right);
    }
  });
});

describe("edgePath (step N1)", () => {
  it("is the Brief's curve, whose middle is half-way between the nodes", () => {
    const d = edgePath({ x: 200, y: 182.4 }, { x: 362, y: 60 }, 10, 10);
    expect(d).toBe("M210 182.4C281 182.4 281 60 352 60");
    // B(1/2) = (P0 + 3 P1 + 3 P2 + P3) / 8
    const [x0, y0, x1, y1, x2, y2, x3, y3] = d.match(/-?[\d.]+/g)!.map(Number);
    expect((x0 + 3 * x1 + 3 * x2 + x3) / 8).toBeCloseTo(281, 12);
    expect((y0 + 3 * y1 + 3 * y2 + y3) / 8).toBeCloseTo(121.2, 12);
  });
});

describe("strongestInto (step N1, N13)", () => {
  it("keeps the four largest |c| of the Brief's receipt", () => {
    const c = [0.3, -0.45, 0.05, 0.2, -0.1, 0.02];
    expect(strongestInto(c, 0, 2)).toEqual(["2-1-0", "2-0-0", "2-3-0", "2-4-0"]);
    expect(strongestInto(c, 1, 2, 2)).toEqual(["2-1-1", "2-0-1"]);
    expect(strongestInto([], 0, 2)).toEqual([]);
  });
});

describe("strongestRoutes and flowStroke (step F1)", () => {
  // The Brief's 2-2-1 network: inputs (1.0, 0.5), hidden contributions, then Steer's.
  const tiny = [
    [
      [0.8, -0.2],
      [0.2, 0.5],
    ],
    [[0.9066, -0.3022]],
  ];

  it("follows the biggest push back to the inputs (the Brief's route)", () => {
    expect(strongestRoutes(tiny, 0, [1])).toEqual(["1-0-0", "0-0-0"]); // input 1 → hidden 1 → Steer
    // Fan 2: both hidden neurons, then each one's strongest input.
    expect(strongestRoutes(tiny, 0, [2, 1])).toEqual(["1-0-0", "1-1-0", "0-0-0", "0-1-1"]);
  });

  it("starts as strongestInto and fans out 4-2-2 to at most 28 lines", () => {
    // A 7-16-16-2 network whose contributions are all different (no ties).
    const sizes = [7, 16, 16, 2];
    const c = sizes.slice(1).map((n, l) =>
      Array.from({ length: n }, (_, j) => Array.from({ length: sizes[l]! }, (_, i) => Math.sin(1 + 7 * l + 3 * j + 11 * i))),
    );
    const routes = strongestRoutes(c, 1);
    expect(routes.slice(0, 4)).toEqual(strongestInto(c[2]![1]!, 1, 2));
    const perLayer = [0, 1, 2].map((l) => routes.filter((k) => k.startsWith(`${l}-`)).length);
    expect(perLayer[2]).toBe(4);
    expect(perLayer[1]).toBe(8); // 2 into each of the 4
    expect(perLayer[0]).toBeLessThanOrEqual(16); // 2 into each of at most 8 distinct neurons
    expect(perLayer[0]).toBeGreaterThan(0); // the routes reach the inputs
    expect(new Set(routes).size).toBe(routes.length);
    expect(routes.length).toBeLessThanOrEqual(28);
  });

  it("keeps the lower index on a tie and survives an empty network", () => {
    expect(strongestRoutes([[[0.5, -0.5, 0.1]]], 0, [1])).toEqual(["0-0-0"]);
    expect(strongestRoutes([], 0)).toEqual([]);
  });

  it("draws the Brief's widths: 4.7, 2.69 and 1.03 px in a layer whose largest is 0.8", () => {
    expect(flowStroke(0.8, 0.8).width).toBeCloseTo(4.7, 10);
    expect(flowStroke(0.5, 0.8).width).toBeCloseTo(2.69, 2);
    expect(flowStroke(-0.2, 0.8).width).toBeCloseTo(1.03, 2);
    expect(flowStroke(-0.2, 0.8).sign).toBe("neg");
    expect(flowStroke(0.8, 0.8).opacity).toBeCloseTo(0.96, 10);
    expect(flowStroke(0, 0)).toEqual({ sign: "pos", width: 0.3, opacity: 0.04 }); // a silent layer
  });
});

describe("line modes and brightness (step N1, N6, N11)", () => {
  it("shows the chosen mode only when it is available", () => {
    const all = { weights: true, flow: true, mutation: true, change: true };
    expect(lineModeShown("change", all)).toBe("change");
    expect(lineModeShown("change", { ...all, change: false })).toBe("weights");
    expect(lineModeShown("mutation", { ...all, mutation: false })).toBe("weights");
    expect(lineModeShown("weights", { weights: true, flow: false, mutation: false, change: false })).toBe("weights");
    expect(lineModeShown("flow", all)).toBe("flow");
    expect(lineModeShown("flow", { ...all, flow: false })).toBe("weights");
  });

  it("lights paths, keeps related lines readable and fades the rest", () => {
    expect(lineOpacity(0.2, false, false, false)).toBe(0.2);
    expect(lineOpacity(0.2, true, true, true)).toBe(0.85);
    expect(lineOpacity(0.2, true, true, false)).toBe(0.45);
    expect(lineOpacity(0.9, true, true, false)).toBe(0.9);
    expect(lineOpacity(0.2, true, false, false)).toBeCloseTo(0.02, 12);
  });
});

describe("the what-if's marks and words (limitation LV.3)", () => {
  it("ends the Brief's Steer bar and its mark where the maths says", () => {
    // 118 units wide, 0 in the middle: 59 units per 1.0
    expect(barEnd(0.341, 0, 118, true) - 59).toBeCloseTo(20.1, 1);
    expect(barEnd(0.4917, 0, 118, true) - 59).toBeCloseTo(29.0, 1);
    expect(barEnd(-1, 10, 118, true)).toBe(10);
  });

  it("counts an unsigned value from the left end and stops at the edges", () => {
    expect(barEnd(0.8355, 100, 40, false)).toBeCloseTo(133.42, 2);
    expect(barEnd(1.4, 100, 40, false)).toBe(140);
    expect(barEnd(-0.2, 100, 40, false)).toBe(100);
    expect(barEnd(-3, 100, 40, true)).toBe(100);
  });

  it("names the moment, and a what-if as a what-if", () => {
    expect([whenShown(null, false), whenShown(12, false), whenShown(null, true)]).toEqual(["now", "at step 12", "in the what-if"]);
  });
});
