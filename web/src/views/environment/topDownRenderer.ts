import type { Camera, Size } from "./geometry";
import { drawScene, readTheme } from "./scene";
import type { SceneData } from "./sceneData";

/**
 * How a picture of the scene is made (task 13.1, ADR-156). `View` is the renderer's own camera: for
 * the top-down drawing a centre and pixels per metre; a 3D renderer brings its own kind.
 */
export interface SceneRenderer<View> {
  /** Match the picture to its size on screen, in CSS pixels. */
  resize(size: Size): void;
  /** Draw `data` as seen by `view`. */
  draw(data: SceneData, view: View): void;
}

/** The top-down drawing on a 2D canvas (`scene.ts`), or null if the browser gives no 2D context. */
export function topDownRenderer(canvas: HTMLCanvasElement): SceneRenderer<Camera> | null {
  const ctx = canvas.getContext("2d");
  if (ctx === null) return null;
  let size: Size = { w: 0, h: 0 };
  return {
    // The pixel buffer follows the screen's density, so the picture is sharp on every display.
    resize(next) {
      size = next;
      const ratio = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.round(size.w * ratio));
      canvas.height = Math.max(1, Math.round(size.h * ratio));
    },
    draw(data, camera) {
      const ratio = window.devicePixelRatio || 1;
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      drawScene(ctx, readTheme(canvas), { ...data, size, camera });
    },
  };
}
