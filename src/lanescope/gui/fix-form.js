import { renderDiagnosis } from "./diagnosis.js";
import { $ } from "./dom.js";
import * as format from "./format.js";
import { renderSwizzleBits, sectorUse } from "./grid.js";
import { renderGrids } from "./lanes.js";
import { cancelWhatif, fixControlsMatchSelection, latest, sameBuffer, selectionToken, state } from "./state.js";
import { scheduleWhatif } from "./whatif.js";

const WHATIF_DELAY = 80;
// A column layout keeps whole elements of up to 16 bytes, the widest access.
const ELEMENT_SIZES = [1, 2, 4, 8, 16];

// Buffer fields typed into since their last change event. An answer that arrives
// meanwhile, such as the check of the other field, leaves them as the user typed them.
export const typing = new Set();

export function renderFixPanel(message = null) {
  const shared = state.selected?.space === "shared";
  const form = $("fix-form");
  form.hidden = !(shared && state.buffer);
  $("fix-note").hidden = !form.hidden;
  let note = globalNote(state.access);
  if (!state.selected) {
    note = "This trace has no memory instruction to change.";
  } else if (shared) {
    note = "This instruction has no buffer to change.";
  }
  $("fix-note").textContent = message || note;
  if (form.hidden) {
    state.fixToken = null;
    $("result").hidden = true;
    $("code").hidden = true;
    $("suggestions").hidden = true;
    return;
  }
  state.fixToken = selectionToken();
  const { buffer } = state;
  writeBufferFields(buffer);
  $("buffer-note").textContent = `${format.bytes(buffer.size)} of ${buffer.element_bytes}-byte elements, accesses up to ${buffer.widest} B`;
  for (const id of ["pad-row", "columns-row"]) {
    fillRowSizes($(id), buffer.row_sizes);
  }
  const elementSelect = $("columns-element");
  const element = Number(elementSelect.value);
  const elements = ELEMENT_SIZES.filter((size) => size >= buffer.widest);
  fillOptions(elementSelect, elements);
  elementSelect.value = String(elements.includes(element) ? element : buffer.widest);
  const padStep = Math.max(4, buffer.widest);
  const pad = $("pad-bytes");
  pad.step = String(padStep);
  pad.max = String(Math.max(64, padStep * 4));
  $("swizzle-base").min = String(Math.log2(buffer.widest));
  writeControls(state.change);
  // The browser snaps each control into its new limits, so the change follows the controls.
  if (state.change.kind !== "none") {
    state.change = readControls();
  }
  $("result").hidden = state.change.kind === "none";
  $("code").hidden = state.change.kind === "none";
}

function fillRowSizes(select, sizes) {
  const previous = Number(select.value);
  fillOptions(select, sizes);
  const preferred = sizes.includes(previous)
    ? previous
    : sizes.includes(128)
      ? 128
      : sizes[Math.min(sizes.length - 1, 4)];
  select.value = String(preferred);
}

function fillOptions(select, sizes) {
  select.replaceChildren();
  for (const size of sizes) {
    select.append(sizeOption(size));
  }
}

function sizeOption(size) {
  const option = document.createElement("option");
  option.value = size;
  option.textContent = format.bytes(size);
  return option;
}

// A ranked change may name a size that the list leaves out, such as a row of 2 bytes, and the
// list then gains it, which keeps the change that the page sends equal to the one clicked.
function chooseSize(select, size) {
  if (![...select.options].some((option) => Number(option.value) === size)) {
    select.append(sizeOption(size));
  }
  select.value = String(size);
}

function globalNote(access) {
  const intro = "The what-if engine changes shared memory layouts only.";
  if (!access || access.space !== "global") {
    return intro;
  }
  const { used, fetched } = sectorUse(access);
  const percent = fetched ? Math.round((100 * used) / fetched) : 100;
  const reading =
    used < fetched
      ? ` This warp fetches ${format.count(fetched)} bytes in ${format.plural(access.achieved, "sector")} and uses ${format.count(used)} of them (${percent}%). Lanes that read neighboring addresses share sectors and fetch fewer bytes.`
      : ` This warp uses every byte of its ${format.plural(access.achieved, "sector")}.`;
  return intro + reading;
}

// A ranked fix that leaves some stores in place keeps them while the controls show that fix.
export function keepStorageOrder(item) {
  const { start, size } = state.buffer;
  state.kept = item.storage_order
    ? { traceId: state.traceId, buffer: { start, size }, params: item.params, pcs: item.storage_order.pcs }
    : null;
}

export function readControls() {
  const change = controlValues();
  const { kept } = state;
  const shown =
    kept?.traceId === state.traceId &&
    sameBuffer(kept.buffer, state.buffer) &&
    Object.entries(kept.params).every(([key, value]) => change[key] === value);
  return shown ? { ...change, kept_pcs: kept.pcs } : change;
}

function controlValues() {
  const kind = document.querySelector('input[name="kind"]:checked').value;
  if (kind === "padding") {
    return {
      kind,
      row_bytes: Number($("pad-row").value),
      pad_bytes: Number($("pad-bytes").value),
    };
  }
  if (kind === "swizzle") {
    return {
      kind,
      bits: Number($("swizzle-bits").value),
      base: Number($("swizzle-base").value),
      shift: Number($("swizzle-shift").value),
    };
  }
  if (kind === "columns") {
    const rowBytes = Number($("columns-row").value);
    return {
      kind,
      row_bytes: rowBytes,
      element_bytes: Number($("columns-element").value),
      rows: state.buffer ? Math.floor(state.buffer.size / rowBytes) : 0,
    };
  }
  return kind === "lines" && state.lines ? state.lines : { kind: "none" };
}

export function writeControls(change) {
  for (const input of document.querySelectorAll('input[name="kind"]')) {
    input.checked = input.value === change.kind;
  }
  if (change.kind === "padding") {
    if ([...$("pad-row").options].some((option) => Number(option.value) === change.row_bytes)) {
      $("pad-row").value = String(change.row_bytes);
    }
    $("pad-bytes").value = String(change.pad_bytes);
  }
  if (change.kind === "swizzle") {
    $("swizzle-bits").value = String(change.bits);
    $("swizzle-base").value = String(change.base);
    // The shift slider still has the bits of the earlier swizzle as its minimum, and the
    // browser would raise a smaller shift to that minimum.
    $("swizzle-shift").min = String(change.bits);
    $("swizzle-shift").value = String(change.shift);
  }
  if (change.kind === "columns") {
    chooseSize($("columns-row"), change.row_bytes);
    chooseSize($("columns-element"), change.element_bytes);
  }
  if (change.kind === "lines") {
    state.lines = change;
  }
  syncControlLabels();
}

function syncControlLabels() {
  const kind = document.querySelector('input[name="kind"]:checked').value;
  $("padding-controls").hidden = kind !== "padding";
  $("swizzle-controls").hidden = kind !== "swizzle";
  $("columns-controls").hidden = kind !== "columns";
  if (kind === "columns") {
    const { rows, row_bytes, element_bytes } = readControls();
    $("columns-note").textContent = `Stores the ${format.plural(rows, "row")} of ${format.bytes(row_bytes)} column by column in ${element_bytes}-byte elements, as tile[c][r] in place of tile[r][c].`;
  }
  $("lines-controls").hidden = kind !== "lines";
  if (kind === "lines") {
    const name = state.lines ? format.fixName(state.lines) : "";
    $("lines-note").textContent = name
      ? `Changes the buffer by ${name}. The bits of the XOR come from the ranked fix.`
      : "No ranked fix of this buffer needs an XOR per line.";
  }
  $("pad-bytes-value").textContent = format.bytes(Number($("pad-bytes").value));
  const bits = Number($("swizzle-bits").value);
  const shift = $("swizzle-shift");
  shift.min = String(bits);
  if (Number(shift.value) < bits) {
    shift.value = String(bits);
  }
  $("swizzle-bits-value").textContent = String(bits);
  const base = Number($("swizzle-base").value);
  $("swizzle-base-value").textContent = `${base} (${format.bytes(2 ** base)} chunks)`;
  $("swizzle-shift-value").textContent = shift.value;
  const figure = $("swizzle-bits-figure");
  figure.replaceChildren(renderSwizzleBits({ bits, base, shift: Number(shift.value) }));
}

export function onControlsChanged() {
  state.edited.add(readControls().kind);
  state.unseeded = null;
  followControls();
}

function followControls() {
  syncControlLabels();
  state.change = readControls();
  if (state.change.kind === "none") {
    cancelWhatif();
    latest.whatif.abort();
    state.result = null;
    $("result").hidden = true;
    $("code").hidden = true;
    renderGrids();
    renderDiagnosis();
    return;
  }
  if (fixControlsMatchSelection()) {
    scheduleWhatif(WHATIF_DELAY);
  }
}

export function onKindChanged() {
  const kind = document.querySelector('input[name="kind"]:checked').value;
  state.unseeded = null;
  // A kind starts from its best ranked fix until the user sets its controls.
  if (kind !== "none" && !state.edited.has(kind)) {
    const best = bestOfKind(kind);
    if (kind === "lines") {
      state.lines = null;
    }
    if (best) {
      keepStorageOrder(best);
      writeControls(best.params);
    } else {
      state.unseeded = kind;
    }
  }
  followControls();
}

// A kind opened while its search ran takes the best fix of the search once it arrives.
export function seedOpenKind() {
  const kind = state.unseeded;
  const best = kind && bestOfKind(kind);
  if (!best || state.change.kind !== kind || state.edited.has(kind)) {
    return;
  }
  state.unseeded = null;
  keepStorageOrder(best);
  writeControls(best.params);
  followControls();
}

function bestOfKind(kind) {
  return state.suggestions?.changes.find((item) => item.params.kind === kind);
}

export function hideFix() {
  writeControls({ kind: "none" });
  state.unseeded = null;
  followControls();
}

export function writeBufferFields(buffer) {
  const texts = { "buffer-start": format.hex(buffer.start), "buffer-size": String(buffer.size) };
  for (const [id, text] of Object.entries(texts)) {
    if (!typing.has(id)) {
      $(id).value = text;
    }
  }
}
