import { useEffect, useLayoutEffect, useRef, useState } from "react";

import { placeHint } from "./hintPlace";

/**
 * The app's one hint (limitation LV.5, ADR-151): a control says what its hint is with `data-tip`, and
 * this draws the hint of the control under the mouse. It lies above every panel and is placed in the
 * window, not in the panel the control is in, so no panel can cut it off. `App` draws it once.
 *
 * It follows `pointerover` alone, which also arrives from disabled controls (their hint says why they
 * are disabled) and, on a touch screen, from the next tap: a tapped control keeps its hint until then.
 */
export function HintLayer() {
  const [control, setControl] = useState<HTMLElement | null>(null);
  const [text, setText] = useState("");
  const [moved, setMoved] = useState(0);
  const boxRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const show = (next: HTMLElement | null) => {
      setControl(next);
      setText(next?.dataset.tip ?? "");
    };
    const onOver = (event: PointerEvent) =>
      show(event.target instanceof Element ? event.target.closest<HTMLElement>("[data-tip]") : null);
    const hide = () => show(null);
    // The control moved: place the hint again. If it left the mouse, a pointerover follows anyway.
    const again = () => setMoved((n) => n + 1);
    document.addEventListener("pointerover", onOver);
    document.documentElement.addEventListener("mouseleave", hide);
    document.addEventListener("scroll", again, true); // any panel's scrolling
    window.addEventListener("resize", again);
    return () => {
      document.removeEventListener("pointerover", onOver);
      document.documentElement.removeEventListener("mouseleave", hide);
      document.removeEventListener("scroll", again, true);
      window.removeEventListener("resize", again);
    };
  }, []);

  // The hint can change while the mouse rests on its control: Play becomes Pause.
  useEffect(() => {
    if (control === null) return;
    const observer = new MutationObserver(() => setText(control.dataset.tip ?? ""));
    observer.observe(control, { attributes: true, attributeFilter: ["data-tip"] });
    return () => observer.disconnect();
  }, [control]);

  // Measured and placed before the browser paints, so it is never seen in the wrong place.
  useLayoutEffect(() => {
    const box = boxRef.current;
    if (box === null || control === null) return;
    const size = { w: box.offsetWidth, h: box.offsetHeight };
    const { left, top } = placeHint(control.getBoundingClientRect(), size, {
      w: document.documentElement.clientWidth,
      h: document.documentElement.clientHeight,
    });
    box.style.left = `${left}px`;
    box.style.top = `${top}px`;
  }, [control, text, moved]);

  if (control === null || text === "") return null;
  // Hidden from screen readers, as before: an icon button's name already is its hint.
  return (
    <div ref={boxRef} className="tipbox" data-testid="hint" aria-hidden="true">
      {text}
    </div>
  );
}
