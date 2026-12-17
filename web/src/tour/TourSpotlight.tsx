import { useEffect, useState } from "react";

/** Where the ring goes: the target's box on screen, with a little room around it. */
interface Box {
  left: number;
  top: number;
  width: number;
  height: number;
}

const PAD = 4;
const POLL_MS = 250;

/**
 * The first element with one of these test ids (tried in order) that is on the page and has a
 * size, and which id it was; or null.
 */
export function findTarget(
  testIds: readonly string[],
  root: ParentNode = document,
): { el: HTMLElement; testId: string } | null {
  for (const testId of testIds) {
    for (const el of root.querySelectorAll<HTMLElement>(`[data-testid="${testId}"]`)) {
      const r = el.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) return { el, testId };
    }
  }
  return null;
}

/** A window under 860 px docks the card along the bottom (tour.css), so a target goes to the top. */
const NARROW_PX = 860;

/**
 * The tour's highlight ring (task 12.4): a pulsing outline drawn over the control a stop talks
 * about, or the first of `targets` that is on screen. It waits for the control to appear (a view
 * may still be loading), scrolls it into view once, and follows it as the window or the panels
 * change size. It never takes clicks: the control under it works as usual.
 */
export function TourSpotlight({ targets }: { targets: readonly string[] }) {
  const [box, setBox] = useState<Box | null>(null);
  const [found, setFound] = useState<string | null>(null);
  const key = targets.join(" ");

  useEffect(() => {
    let scrolled = false;
    function place() {
      const hit = findTarget(key.split(" "));
      if (hit === null) {
        setBox(null);
        return;
      }
      const { el, testId } = hit;
      setFound(testId);
      if (!scrolled) {
        scrolled = true;
        // in a narrow window the card covers the bottom half: bring the control to the top
        const narrow = window.innerWidth < NARROW_PX;
        el.scrollIntoView?.({ block: narrow ? "start" : "nearest", inline: "nearest" });
      }
      const r = el.getBoundingClientRect();
      setBox((old) => {
        const next = { left: r.left - PAD, top: r.top - PAD, width: r.width + 2 * PAD, height: r.height + 2 * PAD };
        if (old && old.left === next.left && old.top === next.top && old.width === next.width && old.height === next.height) {
          return old;
        }
        return next;
      });
    }
    place();
    // A few reads of one box a second: cheap next to the live view's 30 frames.
    const timer = setInterval(place, POLL_MS);
    window.addEventListener("resize", place);
    window.addEventListener("scroll", place, true);
    return () => {
      clearInterval(timer);
      window.removeEventListener("resize", place);
      window.removeEventListener("scroll", place, true);
    };
  }, [key]);

  if (box === null) return null;
  return (
    <div
      className="tour-spot"
      data-testid="tour-spot"
      data-target={found ?? undefined}
      aria-hidden="true"
      style={{ left: box.left, top: box.top, width: box.width, height: box.height }}
    />
  );
}
