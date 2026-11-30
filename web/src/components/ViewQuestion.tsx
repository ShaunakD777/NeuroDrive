import { viewInfo, type ViewId } from "../nav/views";

/**
 * The question a view answers (PROJECT_CONCEPT.md §2), shown after its title in the view header
 * (DESIGN_SPEC §5.1; S1 left it to each view's step). A narrow view hides it (see the stylesheets).
 */
export function ViewQuestion({ view }: { view: ViewId }) {
  return <span className="view-question">{viewInfo(view).question}</span>;
}
