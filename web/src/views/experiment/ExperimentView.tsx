import { useState, type ReactNode } from "react";

import { Segmented } from "../../components/ui/controls";
import type { IconName } from "../../components/ui/Icon";
import { CompareRuns } from "./CompareRuns";
import { DatasetView } from "./DatasetView";
import { Timeline } from "./Timeline";
import { ToyLab } from "./ToyLab";
import { TrainingRuns } from "./TrainingRuns";

type Tab = "toylab" | "compare" | "training" | "timeline" | "datasets";
const TABS: { id: Tab; label: string; icon: IconName; hint: string }[] = [
  { id: "timeline", label: "Timeline", icon: "chart", hint: "One run: its checkpoints, generations and exams" },
  { id: "compare", label: "Compare runs", icon: "compare", hint: "Several runs or sweeps of one task on their loss" },
  { id: "training", label: "Training", icon: "rocket", hint: "Start, watch and stop training runs" },
  { id: "toylab", label: "Toy lab", icon: "flask", hint: "Backpropagation on toy tasks" },
  { id: "datasets", label: "Datasets", icon: "data", hint: "What a demonstration dataset holds" },
];

/**
 * The Experiment page (ADR-033, ADR-041, ADR-042, ADR-045): five tools, the toy lab (one run, its
 * checkpoints, predictions and gradient glow), "Compare runs" (several runs or sweeps, overlaid
 * median and IQR curves), "Training" (start runs, watch them train, stop them), "Timeline"
 * (replay a driving run's checkpoints in every view) and "Datasets" (what a demonstration dataset
 * holds). The tool switch (the shared Segmented with icons since step X3, in the redesign's order)
 * sits in the view header, next to whatever the layout puts there; the toy lab opens first.
 */
export function ExperimentView({ headerExtra }: { headerExtra?: ReactNode }) {
  const [tab, setTab] = useState<Tab>("toylab");
  const tabs = (
    <Segmented
      label="Experiment tool"
      value={tab}
      onChange={setTab}
      options={TABS.map((t) => ({ ...t, testId: `experiment-tab-${t.id}` }))}
    />
  );
  const extra = (
    <>
      {tabs}
      {headerExtra}
    </>
  );
  if (tab === "toylab") return <ToyLab headerExtra={extra} />;
  if (tab === "compare") return <CompareRuns headerExtra={extra} />;
  if (tab === "training") return <TrainingRuns headerExtra={extra} />;
  if (tab === "datasets") return <DatasetView headerExtra={extra} />;
  return <Timeline headerExtra={extra} />;
}
