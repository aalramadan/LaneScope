import { state } from "./state.js";

export function readHash() {
  const params = new URLSearchParams(location.hash.slice(1));
  const row = params.get("row");
  return {
    trace: params.get("trace"),
    tpu: params.get("tpu"),
    pc: params.get("pc"),
    space: params.get("space"),
    row: row === null ? null : Number(row),
    before: params.get("before"),
    after: params.get("after"),
  };
}

export function writeHash() {
  const params = new URLSearchParams({
    trace: state.traceId,
    pc: state.selected.pc,
    space: state.selected.space,
    row: String(state.row),
  });
  history.replaceState(null, "", `#${params}`);
}

// The address that opens an access: the id of its trace, its PC, and its space.
export function placeHash(place) {
  return `#${new URLSearchParams({ trace: place.id, pc: place.pc, space: place.space })}`;
}

export function writePairHash({ before, after }, options) {
  writeEntry(`#${new URLSearchParams({ before, after })}`, options);
}

export function writeTraceHash(id, options) {
  writeEntry(`#${new URLSearchParams({ trace: id })}`, options);
}

function writeEntry(hash, { push = false } = {}) {
  if (push) {
    history.pushState(null, "", hash);
  } else {
    history.replaceState(null, "", hash);
  }
}

export function writeTpuHash(id, { push = false } = {}) {
  const hash = `#${new URLSearchParams({ tpu: id })}`;
  if (push) {
    history.pushState(null, "", hash);
  } else {
    history.replaceState(null, "", hash);
  }
}

export function clearHash({ push = false } = {}) {
  if (location.hash) {
    const bare = location.pathname + location.search;
    if (push) {
      history.pushState(null, "", bare);
    } else {
      history.replaceState(null, "", bare);
    }
  }
}
