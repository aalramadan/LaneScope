import assert from "node:assert/strict";
import { test } from "node:test";

import {
  headline,
  mib,
  microseconds,
  settingText,
  skippedNotes,
  speedup,
} from "../../src/lanescope/gui/tpu-results.js";

test("sizes, times, and speedups read as the command line writes them", () => {
  assert.equal(mib(1.5 * 2 ** 20), "1.50 MiB");
  assert.equal(microseconds(0.0012345), "1,234.5 µs");
  assert.equal(speedup(400, 100), "4.00x");
  assert.equal(speedup(400, 0), "–");
  assert.equal(speedup(null, 100), "–");
});

test("a setting joins its keywords and values", () => {
  assert.equal(settingText(["bm", "bk"], ["256", "512"]), "bm=256 bk=512");
  assert.equal(settingText([], []), "the current setting");
});

test("the headline of a search names the marked setting, not the first one", () => {
  const settings = [
    { values: ["4096"], marks: [] },
    { values: ["512"], marks: ["fewest cycles"] },
  ];
  assert.equal(headline({ kind: "suggest", names: ["bm"], settings }), "fewest cycles with bm=512");
  assert.equal(headline({ kind: "suggest", names: ["bm"], settings: [] }), "no setting compiles");
});

test("the notes name the first skipped files and count the others", () => {
  const skipped = Array.from({ length: 7 }, (_, index) => ({ name: `${index}.json`, reason: "it is no JSON" }));
  const notes = skippedNotes({ skipped, cut: 500 });
  assert.equal(notes.length, 7);
  assert.equal(notes[0], "The page skipped 0.json, since it is no JSON.");
  assert.equal(notes[5], "The page skipped 2 more JSON files.");
  assert.equal(notes[6], "The page reads only the first 500 JSON files of a folder.");
});
