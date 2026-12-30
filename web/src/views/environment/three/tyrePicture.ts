// The picture the slick tyres wear (task 13.7), painted in code like every other surface. Seen flat, it runs once
// round the tyre from left to right; from top to bottom lie a white strip (for the rim, `carModel.ts`), the
// right sidewall, the tread and the left sidewall. A slick has no grooves: its tread is smooth dark rubber,
// scrubbed dull along the way it rolls, with a finer, shinier band at each shoulder.

import type { CanvasTexture } from "three";

import { sequence } from "./scenery";
import { WHITE_STRIP } from "./carModel";
import { picture } from "./world";

const [WIDTH, HEIGHT] = [1024, 288];
const LETTERS = "#c9ccc8";

/** How far a tyre turns while a fast one is looked at, radians: so far its words are smeared. */
const SMEAR = 0.8;

/** The pictures of a slow and of a fast tyre, or null where nothing can be painted (the unit tests). */
export function tyrePictures(): { slow: CanvasTexture; fast: CanvasTexture } | null {
  if (typeof document === "undefined") return null;
  const slow = slickPicture();
  // The fast one is the average of 24 slow ones, each a little further round.
  const fast = picture(WIDTH, HEIGHT, (ctx) => {
    for (let k = 0; k < 24; k++) {
      const shift = Math.round((((k / 24) * SMEAR) / (2 * Math.PI)) * WIDTH);
      ctx.globalAlpha = 1 / (k + 1);
      ctx.drawImage(slow.image, shift, 0);
      ctx.drawImage(slow.image, shift - WIDTH, 0);
    }
  });
  return { slow, fast };
}

function slickPicture(): CanvasTexture {
  return picture(WIDTH, HEIGHT, (ctx) => {
    const top = HEIGHT * WHITE_STRIP;
    const at = (share: number) => top + share * (HEIGHT - top); // 0 = right rim, 1 = left rim
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, WIDTH, top);
    ctx.fillStyle = "#17181b"; // the sidewalls
    ctx.fillRect(0, top, WIDTH, HEIGHT - top);

    // The tread, a little lighter in the middle, where the road has scrubbed it.
    const [from, to] = [at(0.3), at(0.7)];
    const rubber = ctx.createLinearGradient(0, from, 0, to);
    for (const [stop, colour] of [[0, "#17181b"], [0.14, "#202225"], [0.3, "#2b2d30"], [0.7, "#2b2d30"], [0.86, "#202225"], [1, "#17181b"]] as const) {
      rubber.addColorStop(stop, colour);
    }
    ctx.fillStyle = rubber;
    ctx.fillRect(0, from, WIDTH, to - from);

    const random = sequence(13);
    // Fine scrub marks along the rolling direction, and specks of rubber picked up from the road.
    for (let k = 0; k < 420; k++) {
      const y = from + random() * (to - from);
      ctx.fillStyle = random() < 0.5 ? `rgba(255, 255, 255, ${0.02 + 0.05 * random()})` : `rgba(0, 0, 0, ${0.06 + 0.12 * random()})`;
      ctx.fillRect(random() * WIDTH, y, 60 + 300 * random(), 1);
    }
    for (let k = 0; k < 900; k++) {
      ctx.fillStyle = random() < 0.4 ? "rgba(255, 255, 255, 0.07)" : "rgba(0, 0, 0, 0.28)";
      ctx.fillRect(random() * WIDTH, from + random() * (to - from), 1 + 3 * random(), 1 + random());
    }

    // Each sidewall: two words, and a thin line between them. On the right one the picture runs the other way round.
    ctx.font = "italic 800 40px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = ctx.strokeStyle = LETTERS;
    ctx.lineWidth = 7;
    for (const [middle, turn] of [[at(0.165), Math.PI], [at(0.835), 0]]) {
      ["NEURODRIVE", "SLICK"].forEach((word, k) => {
        ctx.save();
        ctx.translate(WIDTH * (0.25 + 0.5 * k), middle);
        ctx.rotate(turn);
        ctx.fillText(word, 0, 0);
        ctx.restore();
      });
      for (const [start, end] of [[0.42, 0.65], [0.85, 1.08]]) {
        for (const shift of [0, -WIDTH]) {
          ctx.beginPath();
          ctx.moveTo(start * WIDTH + shift, middle);
          ctx.lineTo(end * WIDTH + shift, middle);
          ctx.stroke();
        }
      }
    }
  });
}
