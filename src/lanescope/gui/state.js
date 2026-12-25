import { Latest } from "./api.js";

export const state = {
  view: null,
  summary: null,
  summaryUnit: "wavefronts",
  summaryUnitChosen: false,
  traces: [],
  // The results of lanescope tpu under the page, null until the server listed them.
  tpu: null,
  traceId: null,
  overview: null,
  filter: "all",
  selected: null,
  patterns: null,
  row: null,
  access: null,
  buffer: null,
  bufferFromUser: false,
  change: { kind: "none" },
  fixToken: null,
  // The kinds of fix whose controls the user set, which a ranked fix no longer overwrites.
  edited: new Set(),
  // The kind opened before its ranked fixes arrived, which takes the best one on arrival.
  unseeded: null,
  // The parameters of the last ranked fix with an XOR per line, which has no controls to set.
  lines: null,
  // The ranked fix whose stores keep their storage order, while the controls show it.
  kept: null,
  result: null,
  suggestions: null,
  suggestionKey: null,
  suggestionError: null,
};

export const latest = {
  summary: new Latest(),
  trace: new Latest(),
  patterns: new Latest(),
  access: new Latest(),
  buffer: new Latest(),
  whatif: new Latest(),
  suggest: new Latest(),
};

let whatifTimer = null;
// Each choice of a trace or an instruction starts a new selection. Answers that arrive
// for an older selection are dropped, and its requests are cancelled.
let selection = 0;

export function newSelection() {
  selection += 1;
  state.fixToken = null;
  for (const request of [latest.patterns, latest.access, latest.buffer, latest.whatif]) {
    request.abort();
  }
  clearTimeout(whatifTimer);
  return selection;
}

export function selectionToken() {
  return selection;
}

// The fix controls belong to the selection that drew them. A move made while another
// instruction loads would send the old buffer for the new instruction.
export function fixControlsMatchSelection() {
  return state.fixToken === selection && state.selected?.space === "shared";
}

export function isCurrentSelection(token) {
  return token === selection;
}

export function sameBuffer(first, second) {
  return Boolean(first && second && first.start === second.start && first.size === second.size);
}

// A new selection cancels the pending what-if, so its timer lives with the selection.
export function delayWhatif(run, delay) {
  clearTimeout(whatifTimer);
  whatifTimer = setTimeout(run, delay);
}

export function cancelWhatif() {
  clearTimeout(whatifTimer);
}
