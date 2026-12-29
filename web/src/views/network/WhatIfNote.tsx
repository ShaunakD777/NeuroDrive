import type { ReactNode } from "react";

import { Icon } from "../../components/ui/Icon";

/**
 * The line that says the network picture answers a what-if and not the real car (limitation LV.3,
 * ADR-153). It takes the place of `children`, the words that stand there otherwise: both lie in one
 * grid cell and only one is visible, so opening a what-if moves nothing below it. On a narrow page
 * the sliders are below it, and they must stay under the mouse. Without `children` (the drawer,
 * which has no sliders) it is there only while a what-if is.
 */
export function WhatIfNote({
  on,
  car,
  marks = false,
  children,
}: {
  on: boolean;
  car: number;
  /** Whether the picture marks the real car's values on its bars (the diagrams do, the summaries do not). */
  marks?: boolean;
  children?: ReactNode;
}) {
  const note = (
    <p className="net-whatif-note" data-testid="whatif-note" data-on={on}>
      <Icon name="network" size={14} />
      <span>
        <strong>What if: not the real car.</strong> Car {car + 1}&apos;s network answers your changed inputs
        {marks ? "; the small marks on the bars stand at the real car's values." : "."}
      </span>
    </p>
  );
  if (children === undefined) return on ? note : null;
  return (
    <div className={`net-swap${on ? " net-swap-whatif" : ""}`}>
      <div className="net-swap-usual">{children}</div>
      {note}
    </div>
  );
}
