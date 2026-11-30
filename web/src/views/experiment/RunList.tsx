import { useEffect, useRef, useState, type CSSProperties } from "react";

import { Icon } from "../../components/ui/Icon";
import { listName, shortName, sweepSeed, taskOf, type MethodGroups } from "./charts";
import { methodLabel } from "./runSummary";

/** A tick box whose third, "some but not all" state is set on the element (HTML has no attribute). */
function GroupBox({
  checked,
  partial,
  onChange,
  label,
}: {
  checked: boolean;
  partial: boolean;
  onChange: () => void;
  label: string;
}) {
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (ref.current) ref.current.indeterminate = partial;
  }, [partial]);
  return <input ref={ref} type="checkbox" checked={checked} onChange={onChange} aria-label={label} />;
}

/**
 * The runs to compare (task 4.7b; grouped by method in step X3): one heading per method, under it
 * the method's sweeps and single runs, newest first. A sweep has one tick box for all its seeds,
 * and its seed rows open while one of them is ticked (or with the arrow). A ticked group shows the
 * colour it has in the chart; the headings of another task than the ticked one are quieter,
 * because ticking there starts a new comparison. Only shows and reports clicks; the parent owns
 * the selection.
 */
export function RunList({
  methods,
  selected,
  slots,
  task,
  onToggle,
  empty,
}: {
  methods: MethodGroups[];
  selected: ReadonlySet<string>;
  slots: Record<string, number>;
  /** The task of the ticked runs (`taskOf`), or null when nothing is ticked. */
  task: string | null;
  onToggle: (runIds: string[], on: boolean) => void;
  /** What to say when no entry is shown. */
  empty: string;
}) {
  // A sweep's own open or closed choice; without one it is open while a seed is ticked.
  const [opened, setOpened] = useState<Record<string, boolean>>({});
  return (
    <div className="grouplist-scroll" data-testid="runlist">
      {methods.length === 0 && <p className="grouplist-empty">{empty}</p>}
      {methods.map((m) => (
        <section
          key={m.method}
          className="grouplist-method"
          data-method={m.method}
          data-other={task !== null && taskOf(m.method) !== task}
        >
          <h4 className="eyebrow grouplist-heading">
            {methodLabel(m.method)}
            <span className="grouplist-count num">{m.groups.length}</span>
          </h4>
          <ul className="grouplist">
            {m.groups.map((g) => {
              const ids = g.runs.map((r) => r.run_id);
              const ticked = ids.filter((id) => selected.has(id)).length;
              const slot = slots[g.groupId];
              const style =
                slot !== undefined ? ({ "--series": `var(--series-${slot + 1})` } as CSSProperties) : undefined;
              const name = listName(g.groupId, m.method);
              const open = g.sweep !== null && (opened[g.groupId] ?? ticked > 0);
              return (
                <li
                  key={g.groupId}
                  className="grouplist-group"
                  data-testid="runlist-group"
                  data-group-id={g.groupId}
                  data-ticked={ticked > 0}
                  style={style}
                >
                  <div className="grouplist-row">
                    <label className="grouplist-pick" title={[shortName(g.groupId), ...ids].join("\n")}>
                      <GroupBox
                        checked={ticked === ids.length}
                        partial={ticked > 0 && ticked < ids.length}
                        onChange={() => onToggle(ids, ticked < ids.length)}
                        label={g.sweep ? `sweep ${name}` : `run ${name}`}
                      />
                      <span
                        className={slot !== undefined && ticked > 0 ? "cmp-swatch" : "cmp-swatch cmp-swatch-off"}
                      />
                      <span className="grouplist-name">{name}</span>
                    </label>
                    <span className="grouplist-meta num">
                      {g.sweep ? `${ids.length} seed${ids.length === 1 ? "" : "s"}` : g.runs[0].status}
                    </span>
                    {g.sweep !== null && (
                      <button
                        type="button"
                        className="grouplist-open"
                        aria-expanded={open}
                        aria-label={open ? `Hide the seeds of ${name}` : `Show the seeds of ${name}`}
                        onClick={() => setOpened((o) => ({ ...o, [g.groupId]: !open }))}
                      >
                        <Icon name={open ? "down" : "right"} size={12} />
                      </button>
                    )}
                  </div>
                  {open && (
                    <ul className="grouplist-seeds">
                      {g.runs.map((r) => (
                        <li key={r.run_id}>
                          <label className="grouplist-row grouplist-pick" title={r.run_id}>
                            <input
                              type="checkbox"
                              checked={selected.has(r.run_id)}
                              onChange={() => onToggle([r.run_id], !selected.has(r.run_id))}
                              data-testid="runlist-run"
                              data-run-id={r.run_id}
                            />
                            <span className="grouplist-name">seed {sweepSeed(r) ?? "?"}</span>
                            {r.status !== "completed" && <span className="grouplist-meta">{r.status}</span>}
                          </label>
                        </li>
                      ))}
                    </ul>
                  )}
                </li>
              );
            })}
          </ul>
        </section>
      ))}
    </div>
  );
}
