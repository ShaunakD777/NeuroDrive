import { type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";

import { useLayout } from "../../state/layout";
import { useLive } from "../../state/live";
import { useMoment, usePlayback } from "../../state/playback";
import { raysFor, useSelection } from "../../state/selection";
import { activeGhost, ghostGap, raySensitivity } from "../network/inspect";
import { DRIVER_LABEL } from "../../components/Breadcrumb";
import { Icon } from "../../components/ui/Icon";
import { foldsScenario, useWidth } from "../../nav/narrow";
import { CameraBar } from "./CameraBar";
import { type CameraMode, is3D } from "./cameraMode";
import { canLookBack, drivePhase, scenarioFields } from "./drivePhase";
import {
  type Camera,
  clampMargins,
  easeCamera,
  easeOut,
  fitCamera,
  followCamera,
  lookAhead,
  type Margins,
  marginShift,
  nearestCar,
  panBy,
  pinchCamera,
  scaleLimits,
  type ScreenPoint,
  type Size,
  wheelFactor,
  worldToScreen,
  zoomAt,
} from "./geometry";
import { Minimap } from "./Minimap";
import { RecordBar } from "./RecordBar";
import { SaveDriveBar } from "./SaveDriveBar";
import { ScenarioBar } from "./ScenarioBar";
import { cameraSubject, outputIndex, sceneData, type Subject, trailUntil } from "./sceneData";
import { StageBanners, Telemetry } from "./Telemetry";
import { type SceneRenderer, topDownRenderer } from "./topDownRenderer";
import { Transport } from "./Transport";
import { useDrivingKeys } from "./useDrivingKeys";
import type { ChaseRenderer } from "./three/chaseRenderer";
import { chaseView, driverView } from "./three/coords";
import { createMotion, type Motion } from "./three/motion";
import { TrailPanel } from "./Trail";
import { activeColour, nearestTrailStep, TRACK_TRAIL_SECONDS } from "./trailLayout";
import { ViewQuestion } from "../../components/ViewQuestion";

const DEFAULT_ZOOM = 6; // pixels per metre when following the car
const COMPACT_ZOOM = 4;
const DRAG_THRESHOLD = 4; // pixels the pointer must move before a press counts as a drag, not a click
const FOLLOW_ZOOM = { min: 1, max: 40 }; // zoom range while following (as the +/− buttons had)
const TRANSITION_MS = 450; // a camera glide (task E3), the --dur-3 of tokens.css
/**
 * Whole track keeps clear of the floating bars (top) and the telemetry and legends (bottom). The
 * bottom margin is at least this, and grows to the measured height of the bottom panels plus 24 px
 * (a race's legend or a banner makes them taller).
 */
const FIT_MARGINS: Margins = { top: 70, right: 28, bottom: 164, left: 28 };
const PANEL_GAP = 24;
/** While driving the bottom holds one slim line (limitation LV.8): its 34 px and the gap. */
const SLIM_BOTTOM = 34 + PANEL_GAP;
const COMPACT_FIT_MARGIN = 24;

/** No glides for people who asked their system for less motion (and in the browser tests). */
const reducedMotion = () => globalThis.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;

/**
 * The Environment view: the track, the cars and the selected car's rays drawn on a canvas, with
 * a HUD and (in the full version) controls. `compact` is the small version for the companion
 * drawer: a canvas that follows the car, with a one-line HUD. It only displays what the Python
 * server sends (frames in the live store) and sends commands back. In both, the mouse moves the
 * camera (task 4.10): the wheel zooms (around the cursor, or around the car while following), a
 * drag pans, a plain click selects, and a double-click goes back to following the car. On a touch
 * screen one finger drags and two fingers pinch (limitation L4.7): their spread zooms around them
 * and moving them together pans.
 */
export function EnvironmentView({
  compact = false,
  headerExtra,
}: {
  compact?: boolean;
  headerExtra?: ReactNode;
}) {
  useDrivingKeys();

  const boxRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rendererRef = useRef<SceneRenderer<Camera> | null>(null);
  const cameraRef = useRef<Camera>({ cx: 0, cy: 0, scale: 1 });
  // Where each trail point was drawn (CSS pixels), for clicking a point (task 2.11).
  const trailRef = useRef<{ steps: number[]; screen: [number, number][] }>({ steps: [], screen: [] });
  const [size, setSize] = useState<Size>({ w: 0, h: 0 });
  const [mode, setMode] = useState<CameraMode>("follow");
  const [zoom, setZoom] = useState(compact ? COMPACT_ZOOM : DEFAULT_ZOOM);
  // The camera of the free mode, and what the mouse handlers need between events.
  const freeRef = useRef<Camera>({ cx: 0, cy: 0, scale: 1 });
  const fitScaleRef = useRef(1);
  const modeRef = useRef<CameraMode>(mode);
  modeRef.current = mode;
  const scheduleRef = useRef<() => void>(() => {});
  const pressRef = useRef<{ x: number; y: number; start: Camera; dragging: boolean } | null>(null);
  // The fingers on the canvas (pointer id → canvas pixels) and, while two are down, the pinch:
  // their ids, where they started and the camera then (limitation L4.7).
  const touchesRef = useRef(new Map<number, ScreenPoint>());
  const pinchRef = useRef<{ ids: [number, number]; a0: ScreenPoint; b0: ScreenPoint; start: Camera } | null>(null);
  // A camera glide in progress (task E3): where it started and when; and what the camera was
  // looking at last frame, so a change of mode, car, moment or track starts a glide.
  const transitionRef = useRef<{ from: Camera; start: number } | null>(null);
  const viewKeyRef = useRef("");
  // The floating panels along the bottom of the stage, and their height (CSS pixels).
  const bottomRef = useRef<HTMLDivElement>(null);
  const bottomHeightRef = useRef(0);
  const [dragging, setDragging] = useState(false);
  // The camera bar's switches for the selected car's rays and trail (step R2), remembered in this
  // browser (limitation LV.2). The drawer has no camera bar, so it always shows both.
  const showRays = useLayout((s) => s.showRays);
  const showTrail = useLayout((s) => s.showTrail);

  // The 3D cameras, Chase and Driver (tasks 13.2 and 13.4, ADR-156): Three.js draws into `chaseHostRef`,
  // over the top-down canvas, which stays in the picture until the first 3D picture can be drawn.
  const in3D = is3D(mode);
  const chaseHostRef = useRef<HTMLDivElement>(null);
  const chaseRef = useRef<ChaseRenderer | null>(null);
  // The cars' and the camera's motion between two frames in 3D (task 13.3).
  const motionRef = useRef<Motion | null>(null);
  const [chaseReady, setChaseReady] = useState(false);
  const [notice3D, setNotice3D] = useState<string | null>(null);
  const chooseMode = (next: CameraMode) => {
    setNotice3D(null);
    setMode(next);
  };

  const geometry = useLive((s) => s.geometry);
  // Before the start, driving, paused or ended: it changes only at those moments, not per frame.
  const phase = useLive((s) => drivePhase(s.frame, s.episodeEnd !== null));
  // Only what the page itself shows: the canvas reads each new frame from the store in `draw`, so
  // this component must not listen to the frame and rebuild the whole stage with it (task 12.3).
  const selectedCar = useLive((s) => s.frame?.selected?.index ?? 0);
  const race = useLive((s) => s.scenario?.population ?? null);
  // The rays the shared selection points at (a selected neuron, input or weight), for tests.
  const highlightAttribute = useSelectedRays();
  // The selected output's sensitivity to each ray, when an output is selected (task 2.10).
  const output = useSelection((s) => s.output);
  // Looking at an earlier step (task 2.11): its explanation replaces the present one.
  const moment = useMoment();
  // a NEAT (DAG) network's explanation carries the same sensitivity table (task 9B.5)
  const sensitivityAttribute = useLive((s) => {
    const from = moment ?? s.frame?.selected;
    return raySensitivity(from?.explain ?? from?.dag_explain, outputIndex(output))?.join(",") ?? "";
  });
  // The what-if ghost, while a what-if question about this car at this step is open (ADR-026).
  const ghost = useGhost();
  const ghostAttribute = ghost === null ? "" : ghost.what_if_end.join(",");
  const fitPoints = useMemo(
    () => (geometry === null ? [] : [...geometry.left, ...geometry.right]),
    [geometry],
  );

  // Keep `size` equal to the size of the box the canvas fills.
  useEffect(() => {
    const box = boxRef.current;
    if (box === null) return;
    const observer = new ResizeObserver(([entry]) => {
      setSize({ w: Math.floor(entry.contentRect.width), h: Math.floor(entry.contentRect.height) });
    });
    observer.observe(box);
    return () => observer.disconnect();
  }, []);

  // Measure the bottom panels, so Whole track and the followed car stay clear of them.
  useEffect(() => {
    const panels = bottomRef.current;
    if (panels === null) return;
    const observer = new ResizeObserver(([entry]) => {
      bottomHeightRef.current = Math.ceil(entry.contentRect.height);
      scheduleRef.current();
    });
    observer.observe(panels);
    return () => observer.disconnect();
  }, [compact]);

  // The renderer lives as long as the canvas; its picture follows the canvas's size on screen.
  useEffect(() => {
    if (canvasRef.current !== null) rendererRef.current ??= topDownRenderer(canvasRef.current);
    rendererRef.current?.resize(size);
  }, [size]);

  // Load the 3D drawing when a 3D camera is chosen (the first time also over the network) and free it when
  // a top-down one is. If it cannot start, or its graphics are lost later, go back to Follow car.
  useEffect(() => {
    if (!in3D) return;
    let left = false;
    const giveUp = (text: string) => {
      if (left) return;
      setNotice3D(text);
      setMode("follow");
    };
    import("./three/chaseRenderer")
      .then((module) => {
        if (left || chaseHostRef.current === null) return;
        chaseRef.current = module.chaseRenderer(chaseHostRef.current, () =>
          giveUp("The 3D picture stopped, so you are back at the top-down view. Choose Chase or Driver to try again."),
        );
        setChaseReady(true);
      })
      .catch((error: unknown) => {
        console.warn("The 3D picture could not start:", error);
        giveUp("This browser could not start the 3D picture, so you are back at the top-down view.");
      });
    return () => {
      left = true;
      chaseRef.current?.dispose();
      chaseRef.current = null;
      setChaseReady(false);
    };
  }, [in3D]);

  useEffect(() => {
    if (chaseReady) chaseRef.current?.resize(size);
  }, [size, chaseReady]);

  // Tell the motion of every frame when it arrives, not when it is next drawn: a blend is timed from there.
  // A new scenario gets a new motion, so nothing glides from one drive to the next. It listens in the top-down
  // views too: how far the wheels are turned follows from two frames, so a 3D camera chosen while paused needs the last ones.
  useEffect(() => {
    let scenario = useLive.getState().scenario;
    motionRef.current = createMotion();
    const note = () => {
      const live = useLive.getState();
      if (live.scenario !== scenario) {
        scenario = live.scenario;
        motionRef.current = createMotion();
      }
      if (live.frame !== null && scenario !== null) motionRef.current?.receive(live.frame, scenario.dt, performance.now(), scenario.wheelbase);
    };
    note();
    const unsubscribe = useLive.subscribe(note);
    return () => {
      unsubscribe();
      motionRef.current = null;
    };
  }, []);

  /** Draw the picture of the screen refresh at `time` (milliseconds, as `performance.now()`). */
  const draw = useCallback((time: number) => {
    const canvas = canvasRef.current;
    const renderer = rendererRef.current;
    if (canvas === null || renderer === null || size.w === 0 || size.h === 0) return;
    const live = useLive.getState();
    const data = sceneData(live, useSelection.getState(), usePlayback.getState(), { compact, showRays, showTrail });
    if (chaseReady && chaseRef.current !== null) {
      const { frame, selected, moment } = data;
      const shown = motionRef.current?.at(time, selected, mode === "driver" || reducedMotion()) ?? null;
      if (frame === null || shown === null) return;
      const { poses, rays, wheels, metres, step, heading, moving } = shown;
      const { x, y, psi } = poses;
      // While an earlier step is looked at the camera and the rays are there, exactly (task 13.5).
      const subject = moment ?? { x: x[selected], y: y[selected], psi: heading };
      chaseRef.current.draw(
        { ...data, trail: trailUntil(data.trail, step), frame: { ...frame, cars: { ...frame.cars, x, y, psi } } },
        {
          ...(mode === "driver" ? driverView(subject) : chaseView(subject)),
          rays: moment?.rays ?? rays,
          turn: wheels,
          metres,
          then: moment === null ? null : (motionRef.current?.wheelsAt(moment.step, selected) ?? null),
          inside: mode === "driver",
        },
      );
      if (moving) scheduleRef.current(); // between two frames, or the camera is still swinging
      return;
    }
    const { frame, geometry: track, selected, moment, trail } = data;
    const car = frame?.cars ?? null;
    // Follow the selected car a little ahead of it (task E3), or the place it was at while an
    // earlier step is looked at; or show the whole track clear of the floating panels; or keep the
    // view the mouse left (free).
    const leastBottom = drivePhase(frame, live.episodeEnd !== null) === "driving" ? SLIM_BOTTOM : FIT_MARGINS.bottom;
    const margins: number | Margins = compact
      ? COMPACT_FIT_MARGIN
      : clampMargins(
          { ...FIT_MARGINS, bottom: Math.max(leastBottom, bottomHeightRef.current + PANEL_GAP) },
          size,
        ); // on a small stage the panels give up space, so the car and the track stay on it
    const fit = fitCamera(fitPoints, size, margins);
    fitScaleRef.current = fit.scale;
    // The followed point shows in the middle of the area the panels leave free (task E3).
    const ahead = ({ x, y, psi, v }: Subject) => {
      const [lx, ly] = lookAhead(x, y, psi, v, zoom, size);
      const [dx, dy] = marginShift(margins, zoom);
      return followCamera(lx + dx, ly + dy, zoom);
    };
    const subject = mode === "follow" || is3D(mode) ? cameraSubject(data) : null; // 3D: still loading
    const target = mode === "free" ? freeRef.current : subject !== null ? ahead(subject) : fit;
    // A change of what the camera looks at glides there instead of jumping: the mode, the car,
    // or between now and looking back (within one track). From one earlier step to the next it goes
    // directly: a new glide at every step would trail behind the car while scrubbing (limitation
    // LV.5). Not in a free view (the mouse moves it) and not with reduced motion.
    const now = performance.now();
    const key = `${track?.name ?? ""}:${subject !== null ? `follow:${selected}:${moment === null ? "now" : "back"}` : mode}`;
    if (key !== viewKeyRef.current) {
      const sameTrack = viewKeyRef.current.startsWith(`${track?.name ?? ""}:`);
      transitionRef.current =
        viewKeyRef.current !== "" && sameTrack && mode !== "free" && !reducedMotion()
          ? { from: cameraRef.current, start: now }
          : null;
      viewKeyRef.current = key;
    }
    let camera = target;
    const glide = transitionRef.current;
    if (glide !== null) {
      const u = (now - glide.start) / TRANSITION_MS;
      if (u >= 1) transitionRef.current = null;
      else camera = easeCamera(glide.from, target, easeOut(u));
    }
    cameraRef.current = camera;
    renderer.draw(data, camera);
    // Where each trail point is on screen: for clicking one, so only while paused (task 12.3).
    const playing = frame?.playing ?? false;
    const trailScreen =
      trail === null || playing
        ? []
        : trail.points.map(
            ([x, y]) => worldToScreen(camera, size, x, y).map((v) => Math.round(v)) as [number, number],
          );
    trailRef.current = { steps: playing ? [] : (trail?.steps ?? []), screen: trailScreen };
    // For browser tests, also only while paused: each trail point as step:x:y on screen, and the step being looked at.
    canvas.dataset.trail = trailScreen.map(([sx, sy], k) => `${trail?.steps[k]}:${sx}:${sy}`).join(",");
    canvas.dataset.moment = moment === null ? "" : String(moment.step);
    // The camera (centre x, centre y in metres, pixels per metre) and its mode, for browser tests.
    canvas.dataset.camera = `${camera.cx.toFixed(3)}:${camera.cy.toFixed(3)}:${camera.scale.toFixed(4)}`;
    canvas.dataset.cameraMode = mode;
    canvas.dataset.trailValues = playing ? "" : (trail?.values ?? []).join(","); // what colours it
    canvas.dataset.rays = data.showRays ? "shown" : "hidden"; // the camera bar's switch (R2)
    // Where each car is on screen (CSS pixels), so browser tests can click a particular car.
    canvas.dataset.cars =
      car === null
        ? ""
        : car.x
            .map((x, i) => worldToScreen(camera, size, x, car.y[i]).map((v) => Math.round(v)).join(":"))
            .join(",");
    // While a glide runs, draw again next display frame even if nothing else changes.
    if (transitionRef.current !== null) scheduleRef.current();
  }, [size, mode, zoom, compact, fitPoints, showRays, showTrail, chaseReady]);

  // Redraw when anything the picture depends on changes, at most once per display frame.
  useEffect(() => {
    let pending = 0;
    const schedule = () => {
      if (pending === 0) {
        pending = requestAnimationFrame((time) => {
          pending = 0;
          draw(time);
        });
      }
    };
    scheduleRef.current = schedule;
    const unsubscribeLive = useLive.subscribe(schedule);
    const unsubscribeSelection = useSelection.subscribe(schedule);
    const unsubscribePlayback = usePlayback.subscribe(schedule);
    // Day or night: the page's theme is an attribute of <html>, and a paused drive brings no frame to redraw it (task 13.7).
    const themeWatch = new MutationObserver(schedule);
    themeWatch.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    schedule();
    return () => {
      unsubscribeLive();
      unsubscribeSelection();
      unsubscribePlayback();
      themeWatch.disconnect();
      cancelAnimationFrame(pending);
    };
  }, [draw]);

  // Mouse camera (task 4.10). The wheel zooms: around the car while following (only the zoom
  // level changes), otherwise around the cursor, which makes the view free. Registered by hand
  // because React's wheel listener cannot stop the page from scrolling.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas === null) return;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const delta = event.deltaMode === 1 ? event.deltaY * 16 : event.deltaY; // lines → pixels
      const factor = wheelFactor(delta);
      if (modeRef.current === "follow") {
        setZoom((z) => Math.min(FOLLOW_ZOOM.max, Math.max(FOLLOW_ZOOM.min, z * factor)));
        return;
      }
      const rect = canvas.getBoundingClientRect();
      const limits = scaleLimits(fitScaleRef.current);
      freeRef.current = zoomAt(cameraRef.current, size, event.clientX - rect.left, event.clientY - rect.top, factor, limits);
      setMode("free");
      scheduleRef.current();
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", onWheel);
  }, [size]);

  // A press starts either a click or, once the pointer has moved DRAG_THRESHOLD pixels, a drag
  // that pans the view from wherever it was.
  const onPointerDown = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (event.button !== 0) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    if (event.pointerType === "touch") {
      const touches = touchesRef.current;
      touches.set(event.pointerId, canvasPoint(event));
      if (touches.size === 2) {
        // A second finger turns the first one's press into a pinch: no click, no drag.
        const [[ida, a0], [idb, b0]] = [...touches];
        pinchRef.current = { ids: [ida, idb], a0, b0, start: cameraRef.current };
        pressRef.current = null;
        setDragging(false);
        return;
      }
      if (touches.size > 2) return;
    }
    pressRef.current = { x: event.clientX, y: event.clientY, start: cameraRef.current, dragging: false };
  };

  const canvasPoint = (event: React.PointerEvent<HTMLCanvasElement>): ScreenPoint => {
    const rect = event.currentTarget.getBoundingClientRect();
    return [event.clientX - rect.left, event.clientY - rect.top];
  };

  const onPointerMove = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (event.pointerType === "touch" && touchesRef.current.has(event.pointerId)) {
      touchesRef.current.set(event.pointerId, canvasPoint(event));
      const pinch = pinchRef.current;
      if (pinch !== null) {
        const a1 = touchesRef.current.get(pinch.ids[0]);
        const b1 = touchesRef.current.get(pinch.ids[1]);
        if (a1 === undefined || b1 === undefined) return;
        const limits = scaleLimits(fitScaleRef.current);
        freeRef.current = pinchCamera(pinch.start, size, pinch.a0, pinch.b0, a1, b1, limits);
        transitionRef.current = null;
        if (modeRef.current !== "free") setMode("free");
        scheduleRef.current();
        return;
      }
    }
    const press = pressRef.current;
    if (press === null) return;
    const dx = event.clientX - press.x;
    const dy = event.clientY - press.y;
    if (!press.dragging && Math.hypot(dx, dy) < DRAG_THRESHOLD) return;
    if (!press.dragging) {
      press.dragging = true;
      setDragging(true);
    }
    freeRef.current = panBy(press.start, dx, dy);
    transitionRef.current = null;
    if (modeRef.current !== "free") setMode("free");
    scheduleRef.current();
  };

  const onPointerUp = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (event.pointerType === "touch") {
      touchesRef.current.delete(event.pointerId);
      // Lifting a finger ends the pinch; the finger left down neither clicks nor drags.
      if (pinchRef.current?.ids.includes(event.pointerId)) pinchRef.current = null;
    }
    const press = pressRef.current;
    pressRef.current = null;
    setDragging(false);
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    if (press !== null && !press.dragging) onClick(press.x, press.y, event.currentTarget);
  };

  // Clicking a car selects it: its rays are drawn and the other views can follow (§8.2).
  // Clicking a point of the trail (while paused) looks at that step (task 2.11).
  const onClick = (clientX: number, clientY: number, target: HTMLCanvasElement) => {
    const frame = useLive.getState().frame;
    if (frame === null) return;
    const rect = target.getBoundingClientRect();
    const px = clientX - rect.left;
    const py = clientY - rect.top;
    const index = nearestCar(cameraRef.current, size, frame.cars.x, frame.cars.y, px, py, 24);
    if (index !== null && index !== frame.selected?.index) {
      useSelection.getState().selectCar(index);
      return;
    }
    const { steps, screen } = trailRef.current;
    const step = frame.playing ? null : nearestTrailStep(screen, steps, px, py, 12);
    // The newest trail points lie under the car: a click nearer the car's centre means the car.
    const distanceTo = ([sx, sy]: number[]) => Math.hypot(sx - px, sy - py);
    const onCar =
      index !== null &&
      (step === null ||
        distanceTo(worldToScreen(cameraRef.current, size, frame.cars.x[index], frame.cars.y[index])) <
          distanceTo(screen[steps.indexOf(step)]));
    if (onCar) usePlayback.getState().backToLive(); // clicking the selected car: back to now
    else if (step !== null) usePlayback.getState().view(step);
  };

  // The same in the 3D picture: another car is selected, the selected one means back to now (task 13.5), and
  // the trail means that step (task 13.6). A press that moved is no click, as above.
  const press3D = useRef<[number, number] | null>(null);
  const onClick3D = (event: React.MouseEvent<HTMLDivElement>) => {
    const start = press3D.current;
    press3D.current = null;
    if (start === null || Math.hypot(event.clientX - start[0], event.clientY - start[1]) >= DRAG_THRESHOLD) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const clicked = chaseRef.current?.clicked(event.clientX - rect.left, event.clientY - rect.top) ?? null;
    if (clicked === null) return;
    if ("step" in clicked) usePlayback.getState().view(clicked.step);
    else if (clicked.car === useLive.getState().frame?.selected?.index) usePlayback.getState().backToLive();
    else useSelection.getState().selectCar(clicked.car);
  };

  // The +/− buttons: the zoom level while following, otherwise around the centre of the view.
  const zoomBy = (factor: number) => {
    if (mode === "follow") {
      setZoom((z) => Math.min(FOLLOW_ZOOM.max, Math.max(FOLLOW_ZOOM.min, z * factor)));
      return;
    }
    freeRef.current = zoomAt(cameraRef.current, size, size.w / 2, size.h / 2, factor, scaleLimits(fitScaleRef.current));
    setMode("free");
    scheduleRef.current(); // already free: the mode does not change, so ask for the redraw
  };

  const keyboard = useLive((s) => s.scenario?.policy === "keyboard");
  const recording = useLive((s) => s.recording !== null);
  const scenarioTrack = useLive((s) => s.scenario?.track ?? null);
  const scenarioPolicy = useLive((s) => s.scenario?.policy ?? null);
  // The scenario fields: gone while driving, one line that opens with a click while paused, and all
  // there before the start and at the end (limitation LV.7, ADR-149); a narrow view (under 600 px,
  // ADR-066) keeps the line there too, so the track comes first.
  const [viewRef, viewWidth] = useWidth<HTMLElement>();
  const narrow = !compact && foldsScenario(viewWidth);
  const fields = compact ? "hidden" : scenarioFields(phase, narrow);
  const [scenarioOpen, setScenarioOpen] = useState(false);
  useEffect(() => {
    if (phase === "driving") setScenarioOpen(false); // the next pause starts with the line again
  }, [phase]);
  // On a narrow stage (under 600 px, in 3D under 1,120 px) and while driving the legends fold behind a chip (CSS hides them).
  const [legendOpen, setLegendOpen] = useState(false);
  // The trail's colour key shows on the track only while the trail is drawn and coloured by an
  // output (step R2; it was a line under the strip); what the plain trail is, is the switch's tooltip.
  const trailShown = useLive((s) => s.trail !== null && s.trail.steps.length > 0 && s.trail.car === s.frame?.selected?.index);
  const colourChoice = useSelection((s) => s.trailColour);
  const trailColour = useLive((s) => activeColour(s.trail, colourChoice));
  const trailKey = !compact && showTrail && trailShown && (trailColour !== "decision" || output !== null);
  const rayKey = sensitivityAttribute !== "";
  const trailHint = `Trail: where the selected car has been in the last ${TRACK_TRAIL_SECONDS} s, or around the step you look back at; while paused, click a point of it to look back. Once the drive is paused or over, the strip below the track has all of it. Click Steer or Throttle on the Network page to colour it by that decision, or choose the reward or the value in that strip.`;

  return (
    <section
      ref={viewRef}
      className={compact ? "view view-compact env-view" : "view env-view"}
      data-testid={compact ? "environment-compact" : "environment-view"}
      data-folded={narrow ? "true" : undefined}
    >
      <div className="view-header">
        <h2>{compact ? "Environment (compact)" : "Environment"}</h2>
        {!compact && <ViewQuestion view="environment" />}
        {headerExtra}
      </div>
      <div className="env-stage" ref={boxRef}>
        <canvas
          ref={canvasRef}
          className="env-canvas"
          data-testid="environment-canvas"
          data-highlighted-rays={highlightAttribute}
          data-ray-sensitivity={sensitivityAttribute}
          data-ghost={ghostAttribute}
          data-race={race === null ? "" : `${race.unit}:${race.start}:${race.ghost_unit ?? ""}`}
          data-road={geometry?.name ?? ""}
          style={{ width: size.w, height: size.h, visibility: chaseReady ? "hidden" : undefined }}
          data-dragging={dragging ? "true" : undefined}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerUp}
          onDoubleClick={() => setMode("follow")}
          aria-label="Top-down view of the track and the cars"
          role="img"
        />
        {in3D && (
          <div
            ref={chaseHostRef}
            className="env-chase"
            data-testid="environment-chase"
            data-ready={chaseReady ? "true" : "false"}
            data-camera={mode}
            onPointerDown={(event) => (press3D.current = event.button === 0 ? [event.clientX, event.clientY] : null)}
            onClick={onClick3D}
            role="img"
            aria-label={mode === "driver" ? "3D view from above the driver's helmet" : "3D view from behind the selected car"}
          />
        )}
        {compact ? (
          <>
            <Telemetry compact />
            <div className="stage-bottom stage-bottom-compact">
              <StageBanners compact />
            </div>
            {mode !== "follow" && (
              <button
                type="button"
                className="env-recenter"
                data-testid="compact-follow"
                onClick={() => setMode("follow")}
              >
                Follow car
              </button>
            )}
          </>
        ) : (
          <>
            <div className="stage-top">
              <div className="stage-top-left">
                <Transport />
                {/* Neither can be used well while driving, so they come back at a pause (limitation LV.8,
                    ADR-150). A running recording keeps its bar: it says that you are being recorded. */}
                {keyboard && (phase !== "driving" || recording) && <RecordBar />}
                {!keyboard && phase !== "driving" && scenarioPolicy !== null && <SaveDriveBar key={scenarioPolicy} driver={scenarioPolicy} />}
              </div>
              <div className="stage-top-right">
                <CameraBar
                  mode={mode}
                  onModeChange={chooseMode}
                  onZoomIn={() => zoomBy(1.25)}
                  onZoomOut={() => zoomBy(0.8)}
                  showRays={showRays}
                  showTrail={showTrail}
                  onToggleRays={() => useLayout.getState().setShowRays(!showRays)}
                  onToggleTrail={() => useLayout.getState().setShowTrail(!showTrail)}
                  trailHint={trailHint}
                />
                {mode !== "fit" && <Minimap />}
              </div>
            </div>
            <div className="stage-bottom" ref={bottomRef} data-driving={phase === "driving" ? "true" : undefined}>
              <StageBanners compact={false} />
              {notice3D !== null && (
                <div className="banner stage-banner" data-kind="warn" role="alert" data-testid="notice-3d">
                  {notice3D}
                </div>
              )}
              {(ghost !== null || rayKey || race !== null || trailKey) && (
              <div className="stage-legends" data-open={legendOpen ? "true" : "false"} data-camera={in3D ? "3d" : "2d"}>
                <button
                  type="button"
                  className="legend-toggle"
                  data-testid="legend-toggle"
                  aria-expanded={legendOpen}
                  onClick={() => setLegendOpen(!legendOpen)}
                >
                  <Icon name="info" /> {legendOpen ? "Hide the legend" : "Legend"}
                </button>
                {race !== null && (
                  <div className="stage-legend stage-legend-passthrough stage-legend-groups" data-testid="race-legend">
                    <span className="stage-legend-group">
                      <b>Generation {race.unit}</b> {race.size} networks from start {race.start + 1}
                    </span>
                    <span className="stage-legend-group">
                      Colour = the GA&apos;s fitness rank (F over all {race.n_starts} starts)
                      <span className="rank-ramp" aria-hidden="true">
                        {[1, 2, 3, 4, 5].map((k) => (
                          <i key={k} style={{ background: `var(--car-rank-${k})` }} />
                        ))}
                      </span>
                      best fifth → worst
                    </span>
                    <span className="stage-legend-group">
                      <i className="legend-ring" aria-hidden="true" /> elite (last generation&apos;s best, unchanged)
                    </span>
                    <span className="stage-legend-group">
                      <i className="legend-faded" aria-hidden="true" /> faded = stopped
                    </span>
                    {race.ghost_unit !== null && (
                      <span className="stage-legend-group">
                        <i className="legend-ghost" aria-hidden="true" /> dashed see-through = ghost, generation{" "}
                        {race.ghost_unit}&apos;s champion
                      </span>
                    )}
                  </div>
                )}
                {ghost !== null && (
                  <div className="stage-legend" data-testid="ghost-legend">
                    <b>What-if ghost</b> where car {selectedCar + 1} would be in{" "}
                    {ghost.seconds} s holding the what-if action{" "}
                    <i className="legend-line" style={{ background: "var(--track-select)" }} aria-hidden="true" /> (solid
                    line, see-through car) instead of its real action{" "}
                    <i className="legend-dash" aria-hidden="true" /> (dashed); the two endings are{" "}
                    <span data-testid="ghost-gap">{ghostGap(ghost).toFixed(1)}</span> m apart. Held actions only: the
                    network would really decide again every step.
                  </div>
                )}
                {rayKey && (
                  <div className="stage-legend" data-testid="ray-legend">
                    Rays coloured by how {output} reacts to them:{" "}
                    <i className="legend-line" style={{ background: "var(--track-pos)" }} aria-hidden="true" />{" "}
                    <span className="ray-legend-pos">blue</span> = a longer ray pushes {output}{" "}
                    {output === "steer" ? "right" : "up (accelerate)"},{" "}
                    <i className="legend-line" style={{ background: "var(--track-neg)" }} aria-hidden="true" />{" "}
                    <span className="ray-legend-neg">orange</span> = {output === "steer" ? "left" : "down (brake)"};
                    thicker = stronger.
                  </div>
                )}
                {trailKey && trailColour === "reward" && (
                  <div className="stage-legend" data-testid="trail-legend">
                    Trail coloured by the step reward:{" "}
                    <i className="legend-line" style={{ background: "var(--track-pos)" }} aria-hidden="true" />{" "}
                    <span className="ray-legend-pos">blue</span> = metres gained in that step,{" "}
                    <i className="legend-line" style={{ background: "var(--track-neg)" }} aria-hidden="true" />{" "}
                    <span className="ray-legend-neg">orange</span> = moving backwards; thicker = more.
                  </div>
                )}
                {trailKey && trailColour === "value" && (
                  <div className="stage-legend" data-testid="trail-legend">
                    Trail coloured by the critic&apos;s value:{" "}
                    <i className="legend-line" style={{ background: "var(--track-pos)" }} aria-hidden="true" />{" "}
                    <span className="ray-legend-pos">blue</span> = it expects reward from there on,{" "}
                    <i className="legend-line" style={{ background: "var(--track-neg)" }} aria-hidden="true" />{" "}
                    <span className="ray-legend-neg">orange</span> = a loss (a crash); thicker = more.
                  </div>
                )}
                {trailKey && trailColour === "decision" && (
                  <div className="stage-legend" data-testid="trail-legend">
                    Trail coloured by {output}:{" "}
                    <i className="legend-line" style={{ background: "var(--track-pos)" }} aria-hidden="true" />{" "}
                    <span className="ray-legend-pos">blue</span> = {output === "steer" ? "steering right" : "accelerating"},{" "}
                    <i className="legend-line" style={{ background: "var(--track-neg)" }} aria-hidden="true" />{" "}
                    <span className="ray-legend-neg">orange</span> = {output === "steer" ? "steering left" : "braking"};
                    thicker = stronger.
                  </div>
                )}
              </div>
            )}

              <Telemetry compact={false} />
            </div>
          </>
        )}
      </div>
      {/* Under the stage, not above it: what comes and goes at Play and Pause moves only the picture's
          bottom edge, so the Play button stays under the mouse (limitation LV.7, ADR-149). */}
      {fields !== "hidden" && (
        <div className="scenario-dock">
          {fields === "folded" && (
            <button
              type="button"
              className="scenario-toggle"
              data-testid="scenario-toggle"
              aria-expanded={scenarioOpen}
              title={scenarioOpen ? "Hide the scenario's fields" : "Track, driver, cars and start"}
              onClick={() => setScenarioOpen(!scenarioOpen)}
            >
              <span className="scenario-toggle-label">Scenario</span>
              <span className="scenario-toggle-value">
                {scenarioTrack ?? "…"}
                {scenarioPolicy !== null && ` · ${DRIVER_LABEL[scenarioPolicy]}`}
              </span>
              <Icon name="down" />
            </button>
          )}
          {(fields === "shown" || (fields === "folded" && scenarioOpen)) && <ScenarioBar />}
        </div>
      )}
      {/* Hidden while driving, so the track gets its place (limitation LV.6, ADR-149). */}
      {!compact && canLookBack(phase) && <TrailPanel />}
    </section>
  );
}

/** The rays highlighted for the current selection, joined by commas (re-renders when they change). */
function useSelectedRays(): string {
  const neuron = useSelection((s) => s.neuron);
  const connection = useSelection((s) => s.connection);
  return useLive((s) => raysFor({ neuron, connection }, s.frame?.selected).join(","));
}

/** The open what-if ghost as a React value (re-renders when it appears or goes). */
function useGhost() {
  const overrides = useSelection((s) => s.whatIf);
  return useLive((s) => activeGhost(s, overrides));
}
