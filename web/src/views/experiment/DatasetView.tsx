import { type CSSProperties, useEffect, useMemo, useRef, useState, type MouseEvent, type ReactNode } from "react";

import type { DatasetDetail, DatasetHistogram, DatasetMap, DatasetSummary, TrackGeometry } from "../../api/generated";
import { fetchDataset, fetchDatasets, fetchTrack } from "../../api/rest";
import { Button, Chip, Segmented, Stat } from "../../components/ui/controls";
import { drawBoards, drawWorld } from "../environment/drawWorld";
import { type Camera, fitCamera, panBy, scaleLimits, type Size, wheelFactor, worldToScreen, zoomAt } from "../environment/geometry";
import { readTheme, type Theme, worldTransform } from "../environment/scene";
import { trackArt } from "../environment/trackArt";
import { ChartHover } from "./ChartHover";
import { barRect, formatNumber, linearScale, niceTicks } from "./charts";
import { barSpan, denseStretches, episodeKind, formatShare, type MapPalette, nearestPoint, parseHex, pointColour, sharedColourScale } from "./datasetMap";
import { Missing } from "./Evolution";
import { Figure, Plot, useBox, YAxis } from "./Plot";
import { ViewQuestion } from "../../components/ViewQuestion";

/** What each quantity means, in words, for the axis titles. */
const MEANING: Record<string, string> = {
  steer: "steer label (−1 hard left … +1 hard right)",
  throttle: "throttle label (−1 brake … +1 full throttle)",
  ray_far_left: "far-left ray (0 wall … 1 clear)",
  ray_left: "left ray (0 wall … 1 clear)",
  ray_centre: "centre ray (0 wall … 1 clear)",
  ray_right: "right ray (0 wall … 1 clear)",
  ray_far_right: "far-right ray (0 wall … 1 clear)",
  speed: "speed (0 standing … 1 top)",
  heading_error: "heading error (0 = along the road)",
};

interface Episode {
  index: number;
  track?: string; // its road, in a dataset on several roads (dataset v2, limitation L5.1b)
  start_kind?: string;
  start_s0_m?: number;
  start_lateral_m?: number;
  status: string;
  frames: number;
}

/** The two datasets of the comparator (6.2 follow-up, ADR-046) and their series colours. */
type Side = "a" | "b";
const SERIES: Record<Side, CSSProperties> = {
  a: { "--series": "var(--series-1)" } as CSSProperties,
  b: { "--series": "var(--series-2)" } as CSSProperties,
};

function Swatch({ side }: { side: Side }) {
  return <span className="cmp-swatch" style={SERIES[side]} aria-label={side === "a" ? "A" : "B"} />;
}

/** One dataset's histogram of a quantity, with that dataset's frame count. */
interface Hist {
  h: DatasetHistogram;
  frames: number;
}

/**
 * One quantity's histogram (task 6.2): a bar per bin over the quantity's whole contract range, so
 * empty bins show what the dataset never contains. Under the axis, a thin line marks the range
 * the values reach (min to max) and a thick line the stretches where the dataset is dense: bins
 * holding at least τ = 1 % of the frames (6.2 follow-up, ADR-046); the dashed line is that 1 %
 * bar height. With a second dataset `b`, each bin holds two bars, A's and B's, each the share of
 * its own dataset's frames, and each dataset gets its own reach and dense line. Every number
 * comes from the server; hovering a bin shows its counts and shares. Drawn at its real size, with
 * capped bars (step X1); it shows data, not an objective, so it has no objective badge.
 */
function HistogramChart({ a, b = null, big = false }: { a: Hist; b?: Hist | null; big?: boolean }) {
  const [hover, setHover] = useState<number | null>(null);
  const { h } = a;
  const sides: [Side, Hist][] = b ? [["a", a], ["b", b]] : [["a", a]];
  const H = big ? 196 : 156;
  const M = { left: 44, right: 12, top: 10, bottom: 44 };
  const [ref, box] = useBox(H, M);
  const share = (s: Hist, c: number) => (s.frames > 0 ? c / s.frames : 0);
  const tau = a.frames > 0 ? h.dense_threshold / a.frames : 0;
  // The share axis runs from 0 to the first round tick at or above the tallest bar (or τ).
  const tallest = Math.max(...sides.map(([, s]) => Math.max(...s.h.counts, 1) / Math.max(s.frames, 1)), tau);
  const rough = niceTicks(0, tallest, 3);
  const step = rough.length > 1 ? rough[1] - rough[0] : tallest;
  const yMax = Math.max(Math.ceil(tallest / step - 1e-9) * step, 1e-9);
  const yTicks = Array.from({ length: Math.round(yMax / step) + 1 }, (_, i) => Number((i * step).toPrecision(6)));
  const x = linearScale(h.lo, h.hi, box.left, box.right);
  const y = linearScale(0, yMax, box.bottom, box.top);
  const base = box.bottom;
  const label = MEANING[h.name] ?? h.name;
  const stretches = sides.map(([, s]) => denseStretches(s.h.edges, s.h.counts, s.h.dense_threshold, s.h.min, s.h.max));
  const drawnDense = stretches[0].reduce((sum, [lo, hi]) => sum + hi - lo, 0) / (h.hi - h.lo);

  return (
    <Figure
      className="ds-hist"
      testId="dataset-histogram"
      data={{
        "data-name": h.name,
        "data-dense-drawn": drawnDense,
        "data-bars-b": b ? b.h.counts.filter((c) => c > 0).length : 0,
      }}
      title={
        <>
          {h.name.replaceAll("_", " ")}
          <span className="ds-covered" data-testid="dataset-covered" data-covered={h.covered} data-dense={h.dense} data-dense-b={b?.h.dense}>
            {" "}
            ·{" "}
            {b ? (
              <>
                densely covers <Swatch side="a" /> {formatShare(h.dense)} · <Swatch side="b" /> {formatShare(b.h.dense)} of its range (reaches{" "}
                {formatShare(h.covered)} · {formatShare(b.h.covered)})
              </>
            ) : (
              <>
                densely covers {formatShare(h.dense)} of its range (reaches {formatShare(h.covered)}
                {h.min !== null && h.max !== null && `: ${formatNumber(h.min)} to ${formatNumber(h.max)}`})
              </>
            )}
          </span>
        </>
      }
    >
      <Plot
        plotRef={ref}
        box={box}
        label={`Histogram of ${label}`}
        overlay={
          hover !== null && (
            <ChartHover x={x(h.edges[hover + 1])} y={box.top} width={box.width} testId="dataset-hist-hover">
              <div className="cmp-hover-title">
                {formatNumber(h.edges[hover])} to {formatNumber(h.edges[hover + 1])}
              </div>
              {sides.map(([side, s]) => (
                <div key={side}>
                  {b && <Swatch side={side} />} {s.h.counts[hover]} frames ({formatShare(share(s, s.h.counts[hover]))})
                  {s.h.counts[hover] > 0 && s.h.counts[hover] >= s.h.dense_threshold ? ", dense" : ""}
                </div>
              ))}
            </ChartHover>
          )
        }
      >
        <YAxis box={box} scale={y} ticks={yTicks} format={formatShare} />
        <line className="baseline" x1={box.left} x2={box.right} y1={base} y2={base} />
        {[h.lo, (h.lo + h.hi) / 2, h.hi].map((t) => (
          <text key={`x${t}`} className="tick" x={x(t)} y={base + 28} textAnchor="middle">
            {formatNumber(t)}
          </text>
        ))}
        <text className="axis-label" x={(box.left + box.right) / 2} y={box.height - 3} textAnchor="middle">
          {label}
        </text>
        {sides.map(([side, s], i) => (
          <g key={side} className={b ? `ds-side ds-side-${side}` : "ds-side"}>
            {s.h.counts.map((c, bin) => {
              if (c === 0) return null;
              const [x0, x1] = barSpan(x(h.edges[bin]), x(h.edges[bin + 1]), i, sides.length);
              const yTop = Math.min(y(share(s, c)), base - 1); // a non-empty bin is always visible
              return (
                <rect
                  key={bin}
                  className={bin === hover ? "ds-bar ds-bar-hover" : "ds-bar"}
                  data-bin={bin}
                  clipPath={`url(#${box.clip})`}
                  {...barRect(x0, x1, yTop, base, 0)}
                />
              );
            })}
            {s.h.min !== null && s.h.max !== null && (
              <line
                className="ds-range"
                data-testid="dataset-range"
                x1={x(s.h.min)}
                x2={Math.max(x(s.h.max), x(s.h.min) + 2)}
                y1={base + 7 + 7 * i}
                y2={base + 7 + 7 * i}
              />
            )}
            {stretches[i].map(([lo, hi]) => (
              <line
                key={lo}
                className="ds-dense"
                data-testid="dataset-dense"
                x1={x(lo)}
                x2={Math.max(x(hi), x(lo) + 2)}
                y1={base + 7 + 7 * i}
                y2={base + 7 + 7 * i}
              />
            ))}
          </g>
        ))}
        {tau > 0 && <line className="ds-threshold" data-testid="dataset-threshold" x1={box.left} x2={box.right} y1={y(tau)} y2={y(tau)} />}
        {h.counts.map((_, bin) => (
          <rect
            key={`hit${bin}`}
            className="toy-hit"
            x={x(h.edges[bin])}
            y={box.top}
            width={x(h.edges[bin + 1]) - x(h.edges[bin])}
            height={base - box.top + 8}
            onMouseEnter={() => setHover(bin)}
            onMouseLeave={() => setHover(null)}
          />
        ))}
      </Plot>
    </Figure>
  );
}

const MAP_HEIGHT = 440;

/** What the map's points are coloured by; "dataset" only while comparing on one track. */
type ColourBy = "steer" | "throttle" | "dataset";

interface MapColours extends MapPalette {
  a: string;
  b: string;
  /** The dark ring round every dot, so it reads on asphalt, kerb and grass alike. */
  casing: string;
}

/**
 * The dots' colours (step X4). The dots lie on the track, whose asphalt is dark in both themes
 * (DESIGN_SPEC §2.4), so they take the on-track colours of the Environment view, not the page's:
 * the sign pair on asphalt (`--track-neg` orange = steer left / brake, `--track-pos` blue = steer
 * right / throttle) around the light grey `--track-mid`, and for A and B the first two liveries
 * (the dark-surface series colours).
 */
function readPalette(el: Element, theme: Theme): MapColours {
  const rgb = (colour: string, fallback: [number, number, number]) => parseHex(colour) ?? fallback;
  return {
    pos: rgb(theme.pos, [106, 162, 255]),
    neg: rgb(theme.neg, [255, 154, 74]),
    mid: rgb(getComputedStyle(el).getPropertyValue("--track-mid"), [201, 206, 214]),
    a: theme.livery[0],
    b: theme.livery[1],
    casing: theme.hudBg,
  };
}

/**
 * The theme shown, as `<html data-theme>` says ("light" or "dark"; `applyTheme` writes it for
 * every setting, "follow the system" included). A canvas does not follow CSS by itself, so the
 * map redraws when this changes.
 */
function useShownTheme(): string {
  const read = () => document.documentElement.dataset.theme ?? "";
  const [theme, setTheme] = useState(read);
  useEffect(() => {
    const observer = new MutationObserver(() => setTheme(read()));
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => observer.disconnect();
  }, []);
  return theme;
}

/** A canvas sized to `size` in device pixels, its context set to draw in CSS pixels. */
function prepare(el: HTMLCanvasElement, size: Size): CanvasRenderingContext2D | null {
  const dpr = window.devicePixelRatio || 1;
  el.width = Math.round(size.w * dpr);
  el.height = Math.round(size.h * dpr);
  const ctx = el.getContext("2d");
  ctx?.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

/**
 * The track map (task 6.2, ADR-045): the track, and on it every k-th frame of the dataset at the
 * position it was recorded, coloured by its label on a symmetric scale −m..+m (`colourScale`):
 * blue = steer right / throttle, orange = steer left / brake, grey = 0. With a second dataset on
 * the same track (6.2 follow-up, ADR-046), its points are drawn too: coloured by dataset (A and
 * B in their series colours), or by a label on one scale for both, B as rings. The wheel zooms
 * around the mouse, dragging moves the map, and hovering a point shows that frame's labels.
 *
 * Since step X4 the track is the Environment view's own drawing (`drawWorld`, `drawBoards`: grass,
 * verge, sand, asphalt, kerbs, lines, boards), and the frames take the place of its cars, rays and
 * labels. Two canvases, one over the other: the world below, redrawn only when the view, size,
 * theme or track changes (it can take ~28 ms, task E1), and the cased dots above, redrawn on hover.
 */
function TrackMap({
  geometry,
  map,
  mapB,
  colourBy,
  colourSwitch,
}: {
  geometry: TrackGeometry | null;
  map: DatasetMap;
  mapB: DatasetMap | null;
  colourBy: ColourBy;
  colourSwitch: ReactNode;
}) {
  const box = useRef<HTMLDivElement | null>(null);
  const worldCanvas = useRef<HTMLCanvasElement | null>(null);
  const canvas = useRef<HTMLCanvasElement | null>(null);
  const worldDraws = useRef(0);
  const [width, setWidth] = useState(600);
  const [camera, setCamera] = useState<Camera | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const drag = useRef<{ x: number; y: number } | null>(null);
  const shownTheme = useShownTheme();
  const size: Size = useMemo(() => ({ w: width, h: MAP_HEIGHT }), [width]);
  const label = colourBy === "throttle" ? "throttle" : "steer";
  const values = map[label];
  const valuesB = mapB ? mapB[label] : null;
  const scale = useMemo(() => sharedColourScale(values, valuesB ?? []), [values, valuesB]);
  const nA = map.x.length;

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const observer = new ResizeObserver(() => setWidth(Math.max(200, Math.round(el.clientWidth))));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const fit = useMemo(() => (geometry ? fitCamera(geometry.left.concat(geometry.right), size) : null), [geometry, size]);
  useEffect(() => setCamera(null), [geometry, width]); // a new track or size shows the whole track again
  const cam = camera ?? fit;

  // A's points first, then B's: index i < nA is A's row i, otherwise B's row i − nA.
  const screen = useMemo(() => {
    if (!cam) return { xs: [] as number[], ys: [] as number[] };
    const xs: number[] = [];
    const ys: number[] = [];
    for (const m of mapB ? [map, mapB] : [map]) {
      for (let i = 0; i < m.x.length; i++) {
        const [px, py] = worldToScreen(cam, size, m.x[i], m.y[i]);
        xs.push(px);
        ys.push(py);
      }
    }
    return { xs, ys };
  }, [cam, size, map, mapB]);

  // The world: only when the view, size, theme or track changes. `data-draws` counts the redraws
  // (the step's hand check: hovering must not redraw it).
  useEffect(() => {
    const el = worldCanvas.current;
    if (!el || !cam) return;
    const ctx = prepare(el, size);
    if (!ctx) return;
    const theme = readTheme(el);
    ctx.fillStyle = theme.grass;
    ctx.fillRect(0, 0, size.w, size.h);
    if (geometry !== null) {
      const art = trackArt(geometry);
      const base = ctx.getTransform();
      ctx.save();
      ctx.setTransform(base.multiply(new DOMMatrix(worldTransform(cam, size))));
      drawWorld(ctx, theme, geometry, art, cam, size);
      ctx.restore();
      drawBoards(ctx, theme, art, cam, size);
    }
    worldDraws.current += 1;
    el.dataset.draws = String(worldDraws.current);
  }, [cam, size, geometry, shownTheme]);

  // The dots: whenever what is shown changes, and on hover.
  useEffect(() => {
    const el = canvas.current;
    if (!el || !cam) return;
    const ctx = prepare(el, size);
    if (!ctx) return;
    ctx.clearRect(0, 0, size.w, size.h);
    const palette = readPalette(el, readTheme(el));
    const r = Math.max(2.5, Math.min(4, cam.scale * 0.4));
    for (let i = 0; i < screen.xs.length; i++) {
      const isB = i >= nA;
      const v = isB ? valuesB![i - nA] : values[i];
      const colour = colourBy === "dataset" ? (isB ? palette.b : palette.a) : pointColour(v, -scale, scale, palette);
      const radius = i === hover ? r + 2 : r;
      ctx.beginPath();
      ctx.arc(screen.xs[i], screen.ys[i], radius, 0, 2 * Math.PI);
      if (isB && colourBy !== "dataset") {
        // B as rings, so both datasets stay apart on one colour scale; the ring is cased too.
        ctx.lineWidth = 3.5;
        ctx.strokeStyle = palette.casing;
        ctx.stroke();
        ctx.lineWidth = 1.75;
        ctx.strokeStyle = colour;
        ctx.stroke();
      } else {
        ctx.fillStyle = colour;
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = palette.casing;
        ctx.stroke();
      }
    }
  }, [cam, size, values, valuesB, nA, colourBy, scale, screen, hover, shownTheme]);

  // The wheel zooms around the cursor. Registered by hand, as in the Environment view, because
  // React's wheel listener cannot stop the page from scrolling.
  const latest = useRef({ cam, fit, size });
  latest.current = { cam, fit, size };
  useEffect(() => {
    const el = canvas.current;
    if (!el) return;
    const onWheel = (event: WheelEvent) => {
      const { cam: c, fit: f, size: s } = latest.current;
      if (!c || !f) return;
      event.preventDefault();
      const rect = el.getBoundingClientRect();
      const delta = event.deltaMode === 1 ? event.deltaY * 16 : event.deltaY; // lines → pixels
      setCamera(zoomAt(c, s, event.clientX - rect.left, event.clientY - rect.top, wheelFactor(delta), scaleLimits(f.scale)));
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);

  function local(event: MouseEvent<HTMLCanvasElement>): [number, number] {
    const rect = event.currentTarget.getBoundingClientRect();
    return [event.clientX - rect.left, event.clientY - rect.top];
  }
  function onMove(event: MouseEvent<HTMLCanvasElement>) {
    const [px, py] = local(event);
    if (drag.current && cam) {
      setCamera(panBy(cam, px - drag.current.x, py - drag.current.y));
      drag.current = { x: px, y: py };
      return;
    }
    setHover(nearestPoint(screen.xs, screen.ys, px, py));
  }

  const h = hover !== null && hover < screen.xs.length ? hover : null;
  const hoverMap = h !== null && h >= nA ? mapB! : map;
  const hoverRow = h !== null && h >= nA ? h - nA : h;
  const every = (m: DatasetMap) => `every ${m.stride === 1 ? "" : `${m.stride}th `}frame (${m.x.length} points)`;
  return (
    <Figure
      className="ds-map"
      testId="dataset-map"
      data={{ "data-points": nA, "data-points-b": mapB ? mapB.x.length : 0, "data-colour": colourBy, "data-track": geometry?.name ?? "" }}
      title="Where the frames were recorded"
      note={
        <>
          {mapB ? (
            <>
              A&apos;s {every(map)} and B&apos;s {every(mapB)}
            </>
          ) : (
            every(map)
          )}
          , coloured by {colourBy === "dataset" ? "dataset" : `the ${colourBy} label`}. Scroll to zoom, drag to move.
        </>
      }
      actions={colourSwitch}
    >
      <div className="cmp-plot ds-stage" ref={box} style={{ height: MAP_HEIGHT }}>
        <canvas ref={worldCanvas} className="ds-canvas ds-world" data-testid="dataset-map-world" aria-hidden="true" />
        <canvas
          ref={canvas}
          className="ds-canvas ds-dots"
          onMouseDown={(e) => {
            const [px, py] = local(e);
            drag.current = { x: px, y: py };
          }}
          onMouseUp={() => (drag.current = null)}
          onMouseMove={onMove}
          onMouseLeave={() => {
            drag.current = null;
            setHover(null);
          }}
        />
        {h !== null && hoverRow !== null && (
          <ChartHover x={screen.xs[h]} y={screen.ys[h]} width={size.w} testId="dataset-map-hover">
            <div className="cmp-hover-title">
              {mapB && (
                <>
                  <Swatch side={h >= nA ? "b" : "a"} /> {h >= nA ? "B" : "A"},{" "}
                </>
              )}
              episode {hoverMap.episode[hoverRow]}
            </div>
            <div>steer {formatNumber(hoverMap.steer[hoverRow])}</div>
            <div>throttle {formatNumber(hoverMap.throttle[hoverRow])}</div>
          </ChartHover>
        )}
      </div>
      <div className="toy-legend" data-testid="dataset-map-legend" data-scale={scale}>
        {colourBy === "dataset" ? (
          <>
            <span className="toy-legend-item">
              <span className="ds-dot ds-dot-a" /> A
            </span>
            <span className="toy-legend-item">
              <span className="ds-dot ds-dot-b" /> B
            </span>
          </>
        ) : (
          <>
            <span className="toy-legend-item">
              {colourBy === "steer" ? "steer left" : "brake"} −{formatNumber(scale)}
              <span className="ds-ramp" />
              {colourBy === "steer" ? "steer right" : "full throttle"} +{formatNumber(scale)}
            </span>
            <span className="toy-legend-item ds-legend-note">
              grey = 0; the largest |{colourBy}| in {mapB ? "either dataset" : "the dataset"} is full colour
              {mapB && "; dots = A, rings = B"}
            </span>
          </>
        )}
        {camera !== null && (
          <Button testId="dataset-map-reset" icon="reset" variant="ghost" onClick={() => setCamera(null)}>
            Show the whole track
          </Button>
        )}
      </div>
    </Figure>
  );
}

function episodesOf(detail: DatasetDetail): Episode[] {
  return (detail.meta.episodes as Episode[] | undefined) ?? [];
}

function teacherOf(detail: DatasetDetail): string {
  return String((detail.meta.teacher as { kind?: string } | undefined)?.kind ?? "?");
}

/** Where a dataset was recorded, in words: its road, or "K roads" (dataset v2, limitation L5.1b). */
function roadsOf(detail: DatasetDetail): string {
  return detail.tracks.length > 1 ? `${detail.tracks.length} roads` : (detail.tracks[0] ?? "?");
}

/** The header line of one dataset: teacher, track, frames, episodes, the share steering straight. */
function SummaryLine({ detail, side, testId }: { detail: DatasetDetail; side: Side | null; testId: string }) {
  const frames = Number(detail.meta.demo_frames);
  const episodes = episodesOf(detail);
  const finished = episodes.filter((e) => e.status === "finished").length;
  return (
    <p className="ds-summary" data-testid={testId} data-frames={frames}>
      {side && (
        <>
          <Swatch side={side} /> <strong>{side.toUpperCase()}</strong> <code>{detail.dataset_id}</code>:{" "}
        </>
      )}
      Teacher <strong>{teacherOf(detail)}</strong> on <strong>{roadsOf(detail)}</strong>: {frames} frames from{" "}
      {episodes.length} episodes ({finished} finished). {formatShare(Number(detail.meta.straight_share))} of the frames steer
      nearly straight (|steer| &lt; 0.1).
    </p>
  );
}

/** How an episode ended, in words: the simulator's status, "timeout" said as "out of time". */
function endingWord(status: string): string {
  return status === "timeout" ? "out of time" : status;
}

/** A dataset's episodes: where each drive started, how it ended (a chip) and how many frames it gave. */
function EpisodesTable({ detail, caption, testId }: { detail: DatasetDetail; caption: string | null; testId: string }) {
  const several = detail.tracks.length > 1;
  return (
    <table className="table ds-episodes" data-testid={testId}>
      {caption !== null && <caption>{caption}</caption>}
      <thead>
        <tr>
          <th scope="col">Episode</th>
          {several && <th scope="col">Road</th>}
          <th scope="col">Start</th>
          <th scope="col">m along, m left</th>
          <th scope="col">Ends</th>
          <th scope="col" className="num">
            Frames
          </th>
        </tr>
      </thead>
      <tbody>
        {episodesOf(detail).map((e) => (
          <tr key={e.index} data-testid={`${testId}-row`}>
            <td className="num">{e.index}</td>
            {several && <td>{e.track ?? "?"}</td>}
            <td>{e.start_kind ?? "?"}</td>
            <td className="num">
              {e.start_s0_m === undefined ? "?" : formatNumber(e.start_s0_m)}, {e.start_lateral_m === undefined ? "?" : formatNumber(e.start_lateral_m)}
            </td>
            <td>
              <Chip kind={episodeKind(e.status)}>{endingWord(e.status)}</Chip>
            </td>
            <td className="num">{e.frames}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** Fetches one dataset's detail whenever `id` changes; null while loading or when `id` is null. */
function useDataset(id: string | null, road: string | null, onError: (message: string) => void): DatasetDetail | null {
  const [detail, setDetail] = useState<DatasetDetail | null>(null);
  useEffect(() => {
    if (id === null) return;
    let live = true;
    fetchDataset(id, road)
      .then((d) => live && setDetail(d))
      .catch((e: Error) => live && onError(e.message));
    return () => {
      live = false;
    };
  }, [id, road, onError]);
  // `road` null: the server's first road; otherwise only the answer for that road counts
  return detail !== null && detail.dataset_id === id && (road === null || detail.map_track === road) ? detail : null;
}

const COLOUR_LABEL: Record<ColourBy, string> = { steer: "Steer", throttle: "Throttle", dataset: "Dataset" };

/**
 * The dataset inspector (task 6.2, ADR-045): pick a demonstration dataset from `data/demos/` and
 * see what the teacher did (label histograms), what the student will get to see (a histogram of
 * every observation over its whole range, with the share of the range covered densely and
 * reached) and where on the track the frames were recorded. "Compare with" (6.2 follow-up,
 * ADR-046) adds a second dataset B to every chart. The page only draws: every number comes from
 * the server. Since step X4 it is a dashboard like the other tools: the summary across the top,
 * the labels, the observations, then the map on the Environment's track beside the episodes.
 */
export function DatasetView({ headerExtra }: { headerExtra?: ReactNode }) {
  const [list, setList] = useState<DatasetSummary[] | null>(null);
  const [datasetId, setDatasetId] = useState<string | null>(null);
  const [compareId, setCompareId] = useState<string | null>(null);
  const [road, setRoad] = useState<string | null>(null); // the map's road; null: the dataset's first
  const [geometry, setGeometry] = useState<TrackGeometry | null>(null);
  const [colourBy, setColourBy] = useState<ColourBy>("steer");
  const [error, setError] = useState<string | null>(null);

  function loadList() {
    fetchDatasets()
      .then((answer) => {
        const known = (id: string | null) => id !== null && answer.datasets.some((d) => d.dataset_id === id);
        setList(answer.datasets);
        setDatasetId((current) => (known(current) ? current : (answer.datasets[0]?.dataset_id ?? null)));
        setCompareId((current) => (known(current) ? current : null));
      })
      .catch((e: Error) => setError(e.message));
  }
  useEffect(loadList, []);
  useEffect(() => setError(null), [datasetId, compareId]);

  useEffect(() => setRoad(null), [datasetId]);
  const shown = useDataset(datasetId, road, setError);
  const trackName = shown ? shown.map_track : null;
  // B is drawn on A's map road when B was recorded there too (limitation L5.1b)
  const roadsB = list?.find((d) => d.dataset_id === compareId)?.tracks ?? [];
  const roadB = trackName !== null && roadsB.includes(trackName) ? trackName : null;
  const shownB = useDataset(compareId, roadB, setError);
  const sameTrack = shownB !== null && shownB.map_track === trackName;
  const sentGeometry = shown?.map_geometry ?? null;
  useEffect(() => {
    if (trackName === null) return;
    if (sentGeometry !== null) {
      setGeometry(sentGeometry);
      return;
    }
    let live = true;
    fetchTrack(trackName) // a road the server could not find under tracks/: try the live track list
      .then((g) => live && setGeometry(g))
      .catch((e: Error) => live && setError(e.message));
    return () => {
      live = false;
    };
  }, [trackName, sentGeometry]);
  // Comparing on one track colours the map by dataset; without a second dataset that is not offered.
  useEffect(() => setColourBy((c) => (sameTrack ? "dataset" : c === "dataset" ? "steer" : c)), [sameTrack]);

  const frames = shown ? Number(shown.meta.demo_frames) : 0;
  const framesB = shownB ? Number(shownB.meta.demo_frames) : 0;
  const colourChoices: ColourBy[] = sameTrack ? ["dataset", "steer", "throttle"] : ["steer", "throttle"];
  const episodes = shown ? episodesOf(shown) : [];
  const episodesB = shownB ? episodesOf(shownB) : [];
  const finished = (list: Episode[]) => list.filter((e) => e.status === "finished").length;
  const andB = (text: ReactNode) => (shownB ? <>B: {text}</> : null);

  const colourSwitch = (
    <Segmented
      label="Colour the map by"
      value={colourBy}
      onChange={setColourBy}
      options={colourChoices.map((c) => ({
        id: c,
        label: COLOUR_LABEL[c],
        hint: `Colour the frames by ${c === "dataset" ? "dataset (A or B)" : `the ${c} label`}`,
        testId: `dataset-colour-${c}`,
      }))}
    />
  );

  return (
    <section className="view toylab dash-view" data-testid="datasets">
      <div className="view-header">
        <h2>Datasets</h2>
        <ViewQuestion view="experiment" />
        {headerExtra}
      </div>

      <div className="dash">
        <section className="dash-head span-12">
          <div className="dash-run">
            <label className="picker">
              <span>Dataset </span>
              <select
                data-testid="dataset-select"
                value={datasetId ?? ""}
                onChange={(e) => {
                  if (e.target.value === compareId) setCompareId(null);
                  setDatasetId(e.target.value);
                }}
                disabled={!list?.length}
              >
                {(list ?? []).map((d) => (
                  <option key={d.dataset_id} value={d.dataset_id}>
                    {d.dataset_id} ({d.demo_frames} frames)
                  </option>
                ))}
              </select>
            </label>
            <label className="picker">
              <span>Compare with </span>
              <select
                data-testid="dataset-compare"
                value={compareId ?? ""}
                onChange={(e) => setCompareId(e.target.value === "" ? null : e.target.value)}
                disabled={(list?.length ?? 0) < 2}
              >
                <option value="">nothing</option>
                {(list ?? [])
                  .filter((d) => d.dataset_id !== datasetId)
                  .map((d) => (
                    <option key={d.dataset_id} value={d.dataset_id}>
                      {d.dataset_id} ({d.demo_frames} frames)
                    </option>
                  ))}
              </select>
            </label>
            {shown && shown.tracks.length > 1 && (
              <label className="picker">
                <span>Road </span>
                <select data-testid="dataset-road" value={shown.map_track} onChange={(e) => setRoad(e.target.value)}>
                  {shown.tracks.map((t) => (
                    <option key={t} value={t}>
                      {t}
                    </option>
                  ))}
                </select>
              </label>
            )}
            {shown && <Chip kind="plain">{teacherOf(shown)}</Chip>}
            <Button testId="dataset-refresh" icon="reset" variant="ghost" onClick={loadList}>
              Refresh list
            </Button>
          </div>
          {shown && <SummaryLine detail={shown} side={shownB ? "a" : null} testId="dataset-summary" />}
          {shownB && <SummaryLine detail={shownB} side="b" testId="dataset-summary-b" />}
          {shown && (
            <div className="dash-stats">
              <Stat label="Frames" value={frames} note={andB(framesB) ?? "observation and label pairs"} />
              <Stat
                label="Episodes"
                value={episodes.length}
                note={
                  shownB ? (
                    <>
                      {finished(episodes)} finished · B: {episodesB.length}, {finished(episodesB)} finished
                    </>
                  ) : (
                    `${finished(episodes)} finished`
                  )
                }
              />
              <Stat
                label="Nearly straight"
                value={formatShare(Number(shown.meta.straight_share))}
                note={andB(formatShare(Number(shownB?.meta.straight_share))) ?? "of the frames: |steer| < 0.1"}
              />
              <Stat
                label={shown.tracks.length > 1 ? "Roads" : "Track"}
                value={roadsOf(shown)}
                note={andB(shownB ? roadsOf(shownB) : "") ?? `teacher ${teacherOf(shown)}`}
              />
            </div>
          )}
        </section>

        {error && <p className="toylab-error span-12">Could not load: {error}</p>}
        {list !== null && list.length === 0 && (
          <div className="panel span-12">
            <Missing testId="dataset-empty">
              No datasets yet. Record one with <code>uv run python -m neurodrive demo-record --teacher expert</code> and press
              Refresh list.
            </Missing>
          </div>
        )}

        {shown && (
          <>
            <section className="panel span-12">
              <header className="panel-head">
                <div className="panel-titles">
                  <h3 className="panel-title">What the teacher did: the labels</h3>
                  <span className="figure-note">
                    {shownB
                      ? "Each bar is the share of its own dataset's frames, so datasets of different sizes compare fairly."
                      : "Each bar is the share of the dataset's frames in that bin."}
                  </span>
                </div>
              </header>
              <div className="ds-grid ds-grid-big">
                {shown.labels.map((h, i) => (
                  <HistogramChart key={h.name} a={{ h, frames }} b={shownB ? { h: shownB.labels[i], frames: framesB } : null} big />
                ))}
              </div>
            </section>

            <section className="panel span-12">
              <header className="panel-head">
                <div className="panel-titles">
                  <h3 className="panel-title">What the student will see: the observations</h3>
                  <span className="figure-note">
                    Each histogram spans the input&apos;s whole range. Under the axis, the hairline is the range the values reach and
                    the thick rule where they are dense: bins holding at least 1 % of the frames (the dashed line), enough for
                    training to take them into account. Outside the thick rule a network trained on the dataset has seen few or no
                    examples, so it has to guess there.
                  </span>
                </div>
              </header>
              <div className="ds-grid">
                {shown.observations.map((h, i) => (
                  <HistogramChart key={h.name} a={{ h, frames }} b={shownB ? { h: shownB.observations[i], frames: framesB } : null} />
                ))}
              </div>
            </section>

            <div className="panel span-7">
              {shownB && !sameTrack && (
                <p className="dash-hint" data-testid="dataset-map-other-track">
                  B was not recorded on {trackName}, so the map shows A only.
                </p>
              )}
              <TrackMap
                geometry={geometry}
                map={shown.map}
                mapB={sameTrack && shownB ? shownB.map : null}
                colourBy={colourBy}
                colourSwitch={colourSwitch}
              />
            </div>

            <section className="panel span-5 ds-episodes-panel">
              <header className="panel-head">
                <div className="panel-titles">
                  <h3 className="panel-title">Episodes</h3>
                  <span className="figure-note">Where each drive started, how it ended and how many frames it gave.</span>
                </div>
              </header>
              <div className="ds-episodes-scroll">
                <EpisodesTable detail={shown} caption={shownB ? "A" : null} testId="dataset-episodes" />
                {shownB && <EpisodesTable detail={shownB} caption="B" testId="dataset-episodes-b" />}
              </div>
            </section>
          </>
        )}
      </div>
    </section>
  );
}
