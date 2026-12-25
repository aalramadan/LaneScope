import { getJSON, isAbort } from "./api.js";
import { showError } from "./banner.js";
import { renderDiagnosis } from "./diagnosis.js";
import { $ } from "./dom.js";
import { keepStorageOrder, readControls, seedOpenKind, writeControls } from "./fix-form.js";
import * as format from "./format.js";
import { fixControlsMatchSelection, latest, state } from "./state.js";
import { scheduleWhatif } from "./whatif.js";

// The key of the running search. A search takes seconds on a large trace, and a new
// instruction that asks for the same search lets it finish.
let searching = null;
// The key of the search whose answer the panel shows once it arrives.
let wanted = null;

// The search of an instruction ranks the buffer that its accesses suggest, while a typed
// buffer has a search of its own.
export function searchRequest(record) {
  if (state.bufferFromUser) {
    return { start: state.buffer.start, size: state.buffer.size };
  }
  return { pc: record.pc };
}

function searchKey(request) {
  return request.pc ? `pc ${request.pc}` : `buffer ${request.start}+${request.size}`;
}

// Show the ranked fixes of a search, from memory when the page knows them.
export function showSuggestions(request) {
  const key = searchKey(request);
  wanted = key;
  if (state.suggestions && state.suggestionKey === key) {
    renderSuggestions();
  } else if (searching === key) {
    showSearching();
  } else {
    runSuggestions(request, key).catch(showError);
  }
}

// A new trace or the summary ends the search of the trace it leaves.
export function abortSuggestions() {
  latest.suggest.abort();
  searching = null;
  wanted = null;
}

export function applySuggestion(item) {
  if (!fixControlsMatchSelection()) {
    return;
  }
  state.edited.add(item.params.kind);
  state.unseeded = null;
  keepStorageOrder(item);
  writeControls(item.params);
  state.change = readControls();
  scheduleWhatif(0);
}

function showSearching() {
  $("suggestions").hidden = false;
  $("suggestions-note").textContent = "Searching paddings, swizzles, column layouts, and packings of rows on the recorded addresses...";
  $("suggestion-facts").replaceChildren();
  $("suggestion-list").replaceChildren();
}

async function runSuggestions(request, key) {
  const traceId = state.traceId;
  state.suggestions = null;
  state.suggestionKey = null;
  state.suggestionError = null;
  searching = key;
  showSearching();
  let answer;
  try {
    answer = await latest.suggest.run((signal) => getJSON("/api/suggest", { id: traceId, ...request }, signal));
  } catch (error) {
    if (!isAbort(error) && wanted === key) {
      $("suggestions-note").textContent = error.message;
      state.suggestionError = error.message;
      renderDiagnosis();
    }
    return;
  } finally {
    if (searching === key) {
      searching = null;
    }
  }
  if (traceId !== state.traceId || wanted !== key) {
    return;
  }
  // The list stays known for the search, and it appears once a shared instruction is selected.
  state.suggestions = answer;
  state.suggestionKey = key;
  if (state.selected?.space === "shared") {
    renderSuggestions();
    seedOpenKind();
  }
}

function renderSuggestions() {
  const { suggestions } = state;
  $("suggestions").hidden = false;
  const list = $("suggestion-list");
  list.replaceChildren();
  renderDiagnosis();
  const facts = $("suggestion-facts");
  facts.replaceChildren();
  for (const line of format.searchFacts(suggestions)) {
    const item = document.createElement("li");
    item.textContent = line;
    facts.append(item);
  }
  if (suggestions.found === 0) {
    $("suggestions-note").textContent = format.sentence(suggestions.note);
    return;
  }
  $("suggestions-note").textContent = `${format.count(suggestions.found)} changes lower the excess. The best ones come first.`;
  for (const item of suggestions.changes) {
    const entry = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    const what = document.createElement("span");
    what.className = "what";
    what.textContent = item.change;
    const after = document.createElement("span");
    after.className = "after";
    after.textContent = `${format.count(item.excessive_before)} → ${format.count(item.excessive_after)} excess`;
    const extra = document.createElement("span");
    extra.className = "extra";
    const notes = [item.extra_bytes ? `adds ${format.bytes(item.extra_bytes)}` : "adds no bytes"];
    // The global reads of a 16-byte copy into the buffer grow when a change splits its lanes.
    const sectors = item.excessive_sectors_after - item.excessive_sectors_before;
    if (sectors !== 0) {
      const more = sectors > 0 ? "more" : "fewer";
      notes.push(`${format.count(Math.abs(sectors))} ${more} excess sectors`);
    }
    extra.textContent = notes.join(", ");
    button.append(what, after, extra);
    if (item.split_accesses) {
      const split = document.createElement("span");
      split.className = "split";
      split.textContent = format.splitNote(item.split_accesses);
      button.append(split);
    }
    if (item.storage_order) {
      const kept = document.createElement("span");
      kept.className = "split";
      kept.textContent = item.storage_order.sentence;
      button.append(kept);
    }
    if (item.launch) {
      const launch = document.createElement("span");
      launch.className = format.launchClass(item.launch);
      launch.textContent = item.launch.sentence;
      button.append(launch);
    }
    button.addEventListener("click", () => applySuggestion(item));
    entry.append(button);
    list.append(entry);
  }
}
