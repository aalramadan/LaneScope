import assert from "node:assert/strict";
import { test } from "node:test";

import { placeHash } from "../../src/lanescope/gui/address.js";
import { changeText, launchesText, linePlaces } from "../../src/lanescope/gui/pair-comparison.js";

test("a change names its size and its part of the count before", () => {
  assert.equal(changeText(3968, 0), "−3,968 (−100%)");
  assert.equal(changeText(4, 6), "+2 (+50%)");
  assert.equal(changeText(0, 5), "+5");
  assert.equal(changeText(7, 7), "none");
});

test("a line that moved names both of its places", () => {
  const line = (before, after) => ({ before: { places: before }, after: { places: after } });
  assert.equal(linePlaces(line(["a.cu:3"], ["a.cu:4"])), "a.cu:3 → a.cu:4");
  assert.equal(linePlaces(line(["a.cu:3"], ["a.cu:3"])), "a.cu:3");
  assert.equal(linePlaces(line(["a.cu:3", "a.cu:9"], [])), "a.cu:3, a.cu:9");
  assert.equal(linePlaces(line([], ["a.cu:4"])), "a.cu:4");
});

test("the launches name a side alone and counts that differ", () => {
  assert.equal(launchesText({ launches: 1 }, { launches: 1 }), "1 launch");
  assert.equal(launchesText({ launches: 3 }, { launches: 2 }), "3 launches before, 2 after");
  assert.equal(launchesText({ launches: 3 }, null), "3 launches, before only");
  assert.equal(launchesText(null, { launches: 1 }), "1 launch, after only");
});

test("the address of a place holds its trace, its PC, and its space", () => {
  const place = { id: "0/run 1/trace-0.npz", pc: "0x120", space: "shared" };
  const params = new URLSearchParams(placeHash(place).slice(1));
  assert.deepEqual(Object.fromEntries(params), { trace: place.id, pc: "0x120", space: "shared" });
});
