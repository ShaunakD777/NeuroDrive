import { memo, useLayoutEffect, useRef } from "react";

import type { FrameMessage, TrackGeometry } from "../../api/generated";
import { useLive } from "../../state/live";
import { useSelection } from "../../state/selection";
import { bodyCss, bodyOf } from "./cars";
import { minimapFrame } from "./stageLayout";

const PAD = 14;

/**
 * The minimap (task E3, recommendation E13): the whole circuit with every car as a dot in its body
 * colour, shown while the camera is close in, so "where on the lap is this?" needs no zooming out.
 * Stopped cars are faded; the selected car is ringed in the selection colour. Clicking a dot
 * selects that car (the one way to change the car, `selectCar`).
 *
 * Task 12.3: the map and its dots are built once and rebuilt only when a car stops, the selection
 * moves or another scenario loads; each frame only moves the dots.
 */
export function Minimap() {
  const geometry = useLive((s) => s.geometry);
  // One character per car: "0" running, "1" stopped. It stays equal from frame to frame.
  const stopped = useLive((s) => s.frame?.cars.status.map((code) => (code === 0 ? "0" : "1")).join("") ?? null);
  const selected = useLive((s) => s.frame?.selected?.index ?? 0);
  if (geometry === null || stopped === null) return null;
  return <TrackMap geometry={geometry} stopped={stopped} selected={selected} />;
}

const TrackMap = memo(function TrackMap({ geometry, stopped, selected }: { geometry: TrackGeometry; stopped: string; selected: number }) {
  const population = useLive((s) => s.scenario?.population ?? null);
  const dots = useRef<SVGGElement>(null);
  const box = minimapFrame(geometry);
  const dot = Math.max(4, Math.max(box.w, box.h) / 60);
  const count = stopped.length;

  // Move the dots with every frame, straight on the page: React has nothing to rebuild for that.
  useLayoutEffect(() => {
    const place = (frame: FrameMessage | null) => {
      if (frame === null || dots.current === null) return;
      const { x, y } = frame.cars;
      for (const circle of dots.current.children) {
        const i = Number((circle as SVGElement).dataset.car);
        if (i >= x.length) continue; // another scenario has loaded: React rebuilds the dots next
        circle.setAttribute("cx", (x[i] - box.minX).toFixed(1));
        circle.setAttribute("cy", (box.maxY - y[i]).toFixed(1));
      }
    };
    place(useLive.getState().frame);
    return useLive.subscribe((live, before) => {
      if (live.frame !== before.frame) place(live.frame);
    });
  }, [box, stopped, selected]);

  return (
    <div className="minimap" data-testid="minimap">
      <svg viewBox={`${-PAD} ${-PAD} ${box.w + 2 * PAD} ${box.h + 2 * PAD}`} role="img" aria-label="Map of the whole track">
        <path d={box.road} className="minimap-road" strokeWidth={geometry.width} />
        <path d={box.road} className="minimap-centre" />
        <g ref={dots}>
          {Array.from(stopped, (code, i) =>
            i === selected ? null : (
              <circle
                key={i}
                data-car={i}
                r={dot}
                className="minimap-car"
                style={{ fill: bodyCss(bodyOf(population, count, i, selected)) }}
                opacity={code === "0" ? 1 : 0.4}
                onClick={() => useSelection.getState().selectCar(i)}
              >
                <title>Car {i + 1}</title>
              </circle>
            ),
          )}
          {selected < count && <circle key="selected" data-car={selected} r={dot * 1.8} className="minimap-selected" />}
        </g>
      </svg>
    </div>
  );
});
