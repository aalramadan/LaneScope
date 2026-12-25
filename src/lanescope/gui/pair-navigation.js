import { writePairHash } from "./address.js";
import { getJSON, Latest } from "./api.js";
import { hideError, showError } from "./banner.js";
import { $ } from "./dom.js";
import { leaveTrace, showView } from "./navigation.js";
import { renderComparison, renderComparisonProgress } from "./pair-comparison.js";
import { state } from "./state.js";

// While the server still reads the traces, the page asks for the comparison this often.
const COMPARISON_POLL = 400;

const latestPair = new Latest();
let shown = null;
let unit = "wavefronts";
let unitChosen = false;

// Show the comparison of a pair of recordings by their ids, or of the pair that the server picks.
export async function showComparison(pair = {}, { push = false } = {}) {
  hideError();
  leaveTrace("Comparison of two recordings");
  showView("comparison");
  document.title = "Comparison - LaneScope";
  const chosen = pair.before && pair.after ? { before: pair.before, after: pair.after } : null;
  if (chosen) {
    writePairHash(chosen, { push });
  }
  const answer = await latestPair.run((signal) => finishedComparison(chosen ?? {}, signal));
  if (state.view !== "comparison") {
    return;
  }
  if (!chosen) {
    writePairHash(answer, { push });
  }
  if (!unitChosen) {
    unit = firstUnit(answer.comparison.total);
    document.querySelector(`input[name="comparison-unit"][value="${unit}"]`).checked = true;
  }
  shown = answer;
  renderComparison(answer, unit);
}

// A pair without bank conflicts but with wasted sectors opens on global memory.
function firstUnit({ before, after }) {
  const clean = (name) => before[name].excessive + after[name].excessive === 0;
  return clean("wavefronts") && !clean("sectors") ? "sectors" : "wavefronts";
}

async function finishedComparison(query, signal) {
  for (;;) {
    const answer = await getJSON("/api/comparison", query, signal);
    if (answer.state === "done") {
      return answer;
    }
    renderComparisonProgress(answer);
    await new Promise((resolve) => setTimeout(resolve, COMPARISON_POLL));
    signal.throwIfAborted();
  }
}

export function bindComparison() {
  $("compare-button").addEventListener("click", () => showComparison({}, { push: true }).catch(showError));
  const picked = () => ({ before: $("comparison-before").value, after: $("comparison-after").value });
  for (const id of ["comparison-before", "comparison-after"]) {
    $(id).addEventListener("change", () => showComparison(picked()).catch(showError));
  }
  $("comparison-swap").addEventListener("click", () => {
    const { before, after } = picked();
    showComparison({ before: after, after: before }).catch(showError);
  });
  for (const input of document.querySelectorAll('input[name="comparison-unit"]')) {
    input.addEventListener("change", () => {
      unit = input.value;
      unitChosen = true;
      if (shown) {
        renderComparison(shown, unit);
      }
    });
  }
}
