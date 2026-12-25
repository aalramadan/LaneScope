import { clearHash, readHash, writeTpuHash, writeTraceHash } from "./address.js";
import { getJSON, isAbort } from "./api.js";
import { hideError, showError } from "./banner.js";
import { $ } from "./dom.js";
import { renderFixPanel } from "./fix-form.js";
import { renderInstructions } from "./instructions.js";
import { selectInstruction } from "./selection.js";
import { renderSource } from "./source.js";
import { latest, newSelection, state } from "./state.js";
import { abortSuggestions } from "./suggestions.js";
import { renderProgress, renderSummary } from "./summary.js";
import { renderHeader, renderTraceSelect, showInPicker } from "./topbar.js";
import { renderTpuResults, skippedNotes } from "./tpu-results.js";

// While the server adds up the traces, the page asks for its progress this often.
const SUMMARY_POLL = 400;

// Trace requests count apart, since a click on the old trace may start a selection while
// the new trace loads, and the trace answer must still win.
let traceRequests = 0;
// Each showing of the summary polls on its own, and a newer one ends the older loop.
let summaryRequests = 0;
let showPair = null;

// The view of a pair of recordings builds on this module, and app.js hands it over here.
export function setPairView(show) {
  showPair = show;
}

export async function loadTraces() {
  const listing = await getJSON("/api/traces");
  state.traces = listing.traces;
  const listed = loadTpuResults();
  if (state.traces.length === 0) {
    await listed;
    if (state.tpu.results.length) {
      showTpuResults({ id: readHash().tpu });
      return;
    }
    $("empty-skipped").replaceChildren(
      ...skippedNotes(state.tpu).map((text) => {
        const item = document.createElement("li");
        item.textContent = text;
        return item;
      }),
    );
    const info = await getJSON("/api/info");
    $("empty-roots").textContent = `The page looks under ${info.roots.join(", ")}.`;
    $("empty-state").hidden = false;
    return;
  }
  renderTraceSelect(listing.cut);
  $("summary-button").hidden = state.traces.length < 2;
  const wanted = readHash();
  let failed = false;
  if (wanted.tpu) {
    await listed;
    if (state.tpu.results.length) {
      showTpuResults({ id: wanted.tpu });
      return;
    }
  }
  listed.catch(showError);
  if (wanted.trace || wanted.before) {
    try {
      await (wanted.trace ? openTrace(wanted.trace, wanted) : showPair(wanted));
      return;
    } catch (error) {
      // A choice of the reader that replaced this one has the page now.
      if (isAbort(error)) {
        return;
      }
      showError(error);
      failed = true;
    }
  }
  await openStart({ keepError: failed });
}

// A page of many launches opens on their summary, and a page of one launch on that launch.
export async function openStart(options = {}) {
  if (state.traces.length > 1) {
    await showSummary(options);
  } else {
    await openTrace(state.traces[0].id);
  }
}

async function loadTpuResults() {
  state.tpu = await getJSON("/api/tpu");
  const found = state.tpu.results.length > 0;
  $("tpu-button").hidden = !found;
  $("traces-link").hidden = state.traces.length === 0;
  if (!found) {
    for (const note of skippedNotes(state.tpu)) {
      console.info(note);
    }
  }
}

// Opening the results gives them an entry of their own in the history. A choice between them
// changes that entry only.
export function showTpuResults({ id = null, push = false } = {}) {
  hideError();
  leaveTrace("Choose a CUDA trace");
  $("trace-select").closest("label").hidden = state.traces.length === 0;
  latest.summary.abort();
  showView("tpu");
  const chosen = state.tpu.results.find((result) => result.id === id) ?? state.tpu.results[0];
  document.title = `${chosen.name} - LaneScope`;
  writeTpuHash(chosen.id, { push: push && !readHash().tpu });
  renderTpuResults(state.tpu, chosen.id, (other) => showTpuResults({ id: other }));
}

// Show one view of many launches and hide the others, or hide them all for a trace.
export function showView(name) {
  state.view = name;
  for (const view of ["summary", "comparison", "tpu"]) {
    $(`${view}-view`).hidden = view !== name;
  }
  for (const view of ["summary", "tpu"]) {
    $(`${view}-button`).setAttribute("aria-pressed", String(view === name));
  }
}

// End the requests of the trace on screen and clear what the page shows of it. The picker
// then names no trace and shows the given text.
export function leaveTrace(pickerText) {
  newSelection();
  latest.trace.abort();
  abortSuggestions();
  traceRequests += 1;
  state.traceId = null;
  $("layout").hidden = true;
  const select = $("trace-select");
  select.value = "";
  if (select.selectedOptions.length) {
    select.selectedOptions[0].textContent = pickerText;
  }
  $("kernel-info").replaceChildren();
  $("launch-info").hidden = true;
  $("totals").replaceChildren();
}

// The summary ranks the lines of every trace under the page by their extra passes. A summary
// that the user asks for from a launch gets an entry of its own in the history, and Back
// returns to that launch.
export async function showSummary({ push = false, keepError = false } = {}) {
  if (!keepError) {
    hideError();
  }
  leaveTrace("Summary of every launch");
  showView("summary");
  document.title = "Summary - LaneScope";
  clearHash({ push });
  if (state.summary) {
    renderSummary(state.summary, state.summaryUnit, openPlace);
  }
  await pollSummary();
}

async function pollSummary() {
  const request = ++summaryRequests;
  for (;;) {
    const answer = await latest.summary.run((signal) => getJSON("/api/summary", {}, signal));
    if (request !== summaryRequests || state.view !== "summary") {
      return;
    }
    if (answer.state === "done") {
      // A first summary without bank conflicts but with wasted sectors opens on global memory.
      const { wavefronts, sectors } = answer.totals;
      if (!state.summary && !state.summaryUnitChosen && wavefronts.excessive === 0 && sectors.excessive > 0) {
        state.summaryUnit = "sectors";
        document.querySelector('input[name="summary-unit"][value="sectors"]').checked = true;
      }
      state.summary = answer;
      renderSummary(answer, state.summaryUnit, openPlace);
      return;
    }
    if (!state.summary) {
      renderProgress(answer);
    }
    await new Promise((resolve) => setTimeout(resolve, SUMMARY_POLL));
  }
}

export function openPlace(place) {
  openTrace(place.id, { pc: place.pc, space: place.space }).catch(showError);
}

export async function openTrace(id, wanted = {}) {
  hideError();
  const request = ++traceRequests;
  let overview;
  try {
    overview = await latest.trace.run((signal) => getJSON("/api/trace", { id }, signal));
  } catch (error) {
    // The page keeps what it showed. The picker therefore names that trace again, or the summary.
    if (request === traceRequests) {
      $("trace-select").value = state.traceId ?? "";
    }
    throw error;
  }
  if (request !== traceRequests) {
    return;
  }
  // A launch opened from a view of many launches gets an entry of its own in the history, and
  // Back returns to that view. A launch that Back or Forward reaches keeps its entry.
  if (["summary", "comparison", "tpu"].includes(state.view) && !readHash().trace) {
    writeTraceHash(id, { push: true });
  }
  // Only a trace that loaded ends the selection of the trace on screen.
  newSelection();
  abortSuggestions();
  latest.summary.abort();
  showView("trace");
  for (const section of ["result", "code", "suggestions"]) {
    $(section).hidden = true;
  }
  Object.assign(state, {
    traceId: id,
    overview,
    selected: null,
    patterns: null,
    row: null,
    access: null,
    buffer: null,
    bufferFromUser: false,
    result: null,
    suggestions: null,
    suggestionKey: null,
    suggestionError: null,
  });
  showInPicker(id, overview);
  $("layout").hidden = false;
  renderHeader();
  renderInstructions();
  renderSource();
  const records = overview.instructions;
  // As suggest does, a worst line whose conflicts follow the input values yields to the worst
  // shared line that a layout can fix.
  const fixable = records[0]?.data_dependent
    ? records.find((record) => record.space === "shared" && record.excessive > 0 && !record.data_dependent)
    : null;
  const chosen =
    records.find((record) => record.pc === wanted.pc && record.space === wanted.space) || fixable || records[0];
  if (chosen) {
    await selectInstruction(chosen, wanted.row);
  } else {
    showNoAccesses();
  }
}

// A launch that only ran atomics leaves a trace without a memory instruction.
function showNoAccesses() {
  $("lanes-title").textContent = "No memory accesses";
  $("diagnosis").hidden = true;
  $("lanes-subtitle").textContent = "This trace holds no shared or global load or store.";
  $("lanes-origin").hidden = true;
  for (const id of ["access-stats", "patterns", "grids", "legend"]) {
    $(id).replaceChildren();
  }
  for (const id of ["patterns-title", "pattern-detail", "text-view"]) {
    $(id).textContent = "";
  }
  renderFixPanel();
  writeTraceHash(state.traceId);
}
