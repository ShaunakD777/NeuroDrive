import { ValueBar } from "../../components/ui/controls";
import { useSelection } from "../../state/selection";
import { describeOutput } from "./inspect";
import { num, OUTPUT_LABELS } from "./networkLayout";

/**
 * The two outputs as cards at the top of the inspector rail (redesign step N2): each shows the
 * value Python computed, a bar from the middle (blue positive, orange negative) and what it means
 * for the car. Clicking a card selects that output, like clicking its circle in the diagram;
 * clicking the selected one again unselects it.
 */
export function OutputCards({ values, layers }: { values: number[]; layers: number }) {
  const output = useSelection((s) => s.output);
  const toggleNeuron = useSelection((s) => s.toggleNeuron);
  return (
    <div className="outcards" role="group" aria-label="Output">
      {OUTPUT_LABELS.map((label, m) => {
        const value = values[m] ?? 0;
        const active = output === (m === 0 ? "steer" : "throttle");
        return (
          <button
            key={label}
            type="button"
            className="outcard"
            aria-pressed={active}
            data-testid={`inspect-${label.toLowerCase()}`}
            data-value={value}
            onClick={() => toggleNeuron({ layer: layers - 1, index: m }, layers)}
          >
            <span className="eyebrow">{label}</span>
            <span className="outcard-value num">{num(value)}</span>
            <ValueBar value={value} />
            <span className="outcard-word">{describeOutput(m, value)}</span>
          </button>
        );
      })}
    </div>
  );
}
