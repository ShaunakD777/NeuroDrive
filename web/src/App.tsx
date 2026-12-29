import { type ReactNode, useLayoutEffect } from "react";
import { Group, Panel, Separator } from "react-resizable-panels";

import { useLiveConnection } from "./api/useLiveConnection";
import { CompanionDrawer } from "./components/CompanionDrawer";
import { TopBar } from "./components/TopBar";
import { HintLayer } from "./components/ui/Hint";
import { ViewPanel } from "./components/ViewPanel";
import { ALL_PANEL_MIN_PX, SPLIT_PANEL_MIN_PX, useNarrowWindow } from "./nav/narrow";
import { useRoute } from "./nav/route";
import { VIEWS, viewInfo, type ViewId } from "./nav/views";
import { applyTheme, effectivePartner, onSystemThemeChange, useLayout } from "./state/layout";
import { useLive } from "./state/live";
import { EnvironmentView } from "./views/environment/EnvironmentView";
import { ExperimentView } from "./views/experiment/ExperimentView";
import { NetworkView } from "./views/network/NetworkView";
import { TourCard } from "./tour/TourCard";

export function App() {
  // The connection belongs to the app, not to a page, so it survives page changes.
  useLiveConnection();
  const status = useLive((s) => s.status);

  const current = useRoute();
  const { mode, setMode, theme } = useLayout();

  // Keep <html data-theme> in step with the setting and, on "follow the system", with the
  // operating system (main.tsx already set it once before the first render).
  useLayoutEffect(() => {
    applyTheme(theme);
    return onSystemThemeChange(() => applyTheme(theme));
  }, [theme]);

  return (
    <div className="app">
      <TopBar current={current} mode={mode} onModeChange={setMode} status={status} />
      <main className="workspace">
        {mode === "page" && <PageLayout current={current} />}
        {mode === "split" && <SplitLayout current={current} />}
        {mode === "all" && <AllLayout current={current} />}
      </main>
      <TourCard />
      <HintLayer />
    </div>
  );
}

function MainView({ id, headerExtra }: { id: ViewId; headerExtra?: ReactNode }) {
  if (id === "environment") return <EnvironmentView headerExtra={headerExtra} />;
  if (id === "network") return <NetworkView headerExtra={headerExtra} />;
  if (id === "experiment") return <ExperimentView headerExtra={headerExtra} />;
  const v = viewInfo(id);
  return <ViewPanel title={v.title} comingIn={v.comingIn} headerExtra={headerExtra} />;
}

/** One view, full size, with its companion drawer. */
function PageLayout({ current }: { current: ViewId }) {
  const open = useLayout((s) => s.drawerOpen[current]);
  const toggleDrawer = useLayout((s) => s.toggleDrawer);
  return (
    <div className="page" data-testid={`page-${current}`}>
      <div className="page-main">
        <MainView id={current} />
      </div>
      <CompanionDrawer page={current} open={open} onToggle={() => toggleDrawer(current)} />
    </div>
  );
}

/**
 * A narrow window (under 860 px, ADR-066): the layout's views one under the other, each full
 * width, in one scrolling column; the current one is outlined as in All.
 */
function StackLayout({
  views,
  current,
  extra,
}: {
  views: ViewId[];
  current: ViewId;
  extra?: Partial<Record<ViewId, ReactNode>>;
}) {
  return (
    <div className="stack" data-testid="layout-stack">
      {views.map((id) => (
        <div
          key={id}
          className={id === current && views.length > 2 ? "stack-item panel-current" : "stack-item"}
          data-view={id}
        >
          <MainView id={id} headerExtra={extra?.[id]} />
        </div>
      ))}
    </div>
  );
}

/** The current view on the left, a chosen partner on the right (stacked in a narrow window). */
function SplitLayout({ current }: { current: ViewId }) {
  const splitPartner = useLayout((s) => s.splitPartner);
  const setSplitPartner = useLayout((s) => s.setSplitPartner);
  const partner = effectivePartner(current, splitPartner);
  const narrow = useNarrowWindow();

  const picker = (
    <label className="picker">
      <span className="visually-hidden">Second view</span>
      <select value={partner} onChange={(e) => setSplitPartner(e.target.value as ViewId)}>
        {VIEWS.filter((v) => v.id !== current).map((v) => (
          <option key={v.id} value={v.id}>
            {v.title}
          </option>
        ))}
      </select>
    </label>
  );

  if (narrow) return <StackLayout views={[current, partner]} current={current} extra={{ [partner]: picker }} />;
  return (
    <Group orientation="horizontal" className="panels">
      <Panel id={`split-${current}`} defaultSize="50" minSize={SPLIT_PANEL_MIN_PX}>
        <MainView id={current} />
      </Panel>
      <Separator className="separator" />
      <Panel id={`split-${partner}`} defaultSize="50" minSize={SPLIT_PANEL_MIN_PX}>
        <MainView id={partner} headerExtra={picker} />
      </Panel>
    </Group>
  );
}

/** All three views side by side; the current one is outlined (stacked in a narrow window). */
function AllLayout({ current }: { current: ViewId }) {
  const narrow = useNarrowWindow();
  if (narrow) return <StackLayout views={VIEWS.map((v) => v.id)} current={current} />;
  return (
    <Group orientation="horizontal" className="panels">
      {VIEWS.map((v, i) => (
        <AllPanel key={v.id} id={v.id} isCurrent={v.id === current} withSeparator={i > 0} />
      ))}
    </Group>
  );
}

function AllPanel({
  id,
  isCurrent,
  withSeparator,
}: {
  id: ViewId;
  isCurrent: boolean;
  withSeparator: boolean;
}) {
  return (
    <>
      {withSeparator && <Separator className="separator" />}
      <Panel
        id={`panel-${id}`}
        defaultSize={id === "environment" ? "34" : "33"}
        minSize={ALL_PANEL_MIN_PX}
        className={isCurrent ? "panel-current" : undefined}
      >
        <MainView id={id} />
      </Panel>
    </>
  );
}
