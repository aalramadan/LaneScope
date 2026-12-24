import assert from "node:assert/strict";
import { test } from "node:test";

import * as format from "../../src/lanescope/gui/format.js";

test("degree steps follow the five bins of the report", () => {
  assert.deepEqual([1, 2, 3, 4, 5, 8, 9, 32].map(format.degreeStep), [0, 1, 2, 2, 3, 3, 4, 4]);
  assert.throws(() => format.degreeStep(0), RangeError);
  assert.equal(format.degreeLabel(2), "3 to 4");
  assert.equal(format.degreeLabel(0), "1");
});

test("lane ranges join neighboring lanes", () => {
  assert.equal(format.laneRanges([0, 1, 2, 3, 8, 10, 11]), "0-3, 8, 10-11");
  assert.equal(format.laneRanges([]), "none");
});

test("deltas treat a lower count as better and name the percent", () => {
  assert.deepEqual(format.delta(3968, 0), { direction: "better", text: "−3,968", percent: "−100%" });
  assert.deepEqual(format.delta(128, 160), { direction: "worse", text: "+32", percent: "+25%" });
  assert.deepEqual(format.delta(0, 0), { direction: "same", text: "0", percent: "0%" });
  assert.equal(format.delta(0, 4).percent, "new");
});

test("a decrease that leaves part of the count never rounds to the whole", () => {
  assert.equal(format.delta(992, 1).percent, "−99%");
  assert.equal(format.delta(3968, 19).percent, "−99%");
  assert.equal(format.delta(4000, 3999).percent, "−<1%");
  assert.equal(format.delta(1000, 1002).percent, "+<1%");
});

test("a share says all only for the whole", () => {
  assert.equal(format.share(1), "all");
  assert.equal(format.share(0.996), "99%");
  assert.equal(format.share(0.5), "50%");
  assert.equal(format.share(0.004), "less than 1%");
});

test("integers parse from decimal and hexadecimal text only", () => {
  assert.equal(format.parseInteger("0x120"), 288);
  assert.equal(format.parseInteger(" 4096 "), 4096);
  assert.ok(Number.isNaN(format.parseInteger("12px")));
  assert.ok(Number.isNaN(format.parseInteger("-4")));
});

test("plural forms follow the count", () => {
  assert.equal(format.plural(1, "wavefront"), "1 wavefront");
  assert.equal(format.plural(4096, "wavefront"), "4,096 wavefronts");
});

test("offset labels count bytes from the first line in hexadecimal", () => {
  assert.equal(format.offsetLabel(0), "+0x0");
  assert.equal(format.offsetLabel(3968), "+0xf80");
});

const SHARED_LOAD = { kind: "load", unit: "wavefronts", width: 4, line: 10, achieved: 4096, ideal: 128, excessive: 3968 };
const TOTALS = { wavefronts: { achieved: 4096, excessive: 3968 }, sectors: { achieved: 0, excessive: 0 } };

function sharedAccess(degrees, achieved, ideal) {
  return { phases: [{ degrees }], achieved, ideal, excessive: achieved - ideal };
}

test("a bank conflict names its threads, its cost, and its part of the kernel", () => {
  const verdict = format.diagnosis(SHARED_LOAD, sharedAccess([32, 1, 1], 32, 1), TOTALS);
  assert.equal(verdict.tone, "warn");
  assert.equal(verdict.title, "Bank conflicts");
  assert.equal(verdict.badge, "32× the passes it needs");
  assert.match(verdict.cause, /up to 32 threads hit different words in the same bank/);
  assert.equal(
    verdict.cost,
    "Over the whole run, this load takes 4,096 passes where 128 would do. This instruction causes all the extra passes of the kernel. " +
      "Removing them would cut the shared-memory passes of the kernel by 96.9%.",
  );
  assert.equal(verdict.advice, "");
});

test("the share of the extra passes belongs to the instruction, not to its whole line", () => {
  // One of four instructions of a line, each with 96 of the 736 extra passes of the kernel.
  const record = { ...SHARED_LOAD, line: 147, achieved: 192, ideal: 96, excessive: 96 };
  const totals = { wavefronts: { achieved: 2592, excessive: 736 }, sectors: { achieved: 0, excessive: 0 } };
  const verdict = format.diagnosis(record, sharedAccess([2], 2, 1), totals);
  assert.match(verdict.cost, /This instruction causes 13% of the extra passes of the kernel\./);
  assert.doesNotMatch(verdict.cost, /This line/);
});

test("conflicts that follow the input values name their cause and the spread of their warps", () => {
  const record = { ...SHARED_LOAD, kind: "atomic", data_dependent: true, excess_range: [1, 5] };
  const verdict = format.diagnosis(record, sharedAccess([3, 1], 3, 1), TOTALS);
  assert.match(verdict.cause, /hit follow the values it reads, such as the bins of a histogram\./);
  assert.match(verdict.cause, /Its warps take from 1 to 5 extra passes each\.$/);
  assert.match(format.DATA_DEPENDENT, /^No layout of the buffer removes these conflicts\./);
  assert.match(format.DATA_DEPENDENT_TITLE, /A layout change may remove a part of them/);
});

test("a kernel whose total is unknown leaves out the cut of a fix", () => {
  const verdict = format.diagnosis(SHARED_LOAD, sharedAccess([32], 32, 1), { wavefronts: { excessive: 3968 } });
  assert.doesNotMatch(verdict.cost, /Removing them/);
});

test("percentages keep one decimal and mark a sliver and a missing whole", () => {
  assert.equal(format.percent(3968, 4096), "96.9%");
  assert.equal(format.percent(0, 4096), "0.0%");
  assert.equal(format.percent(1, 100000), "<0.1%");
  assert.equal(format.percent(5, 0), "–");
});

test("a warp without a conflict points to the other warps of the instruction", () => {
  const verdict = format.diagnosis(SHARED_LOAD, sharedAccess([1, 1], 1, 1), TOTALS);
  assert.match(verdict.cause, /^The warp shown has no conflict, but other warps of this load do\./);
});

test("an instruction without a line takes its part of the kernel's waste as an instruction", () => {
  const record = { ...SHARED_LOAD, line: null, kind: "store", achieved: 128, ideal: 32, excessive: 96 };
  const verdict = format.diagnosis(record, sharedAccess([4], 4, 1), { wavefronts: { excessive: 736 } });
  assert.match(verdict.cost, /this store takes 128 passes where 32 would do\. This instruction causes 13% of the extra passes/);
});

test("a scattered global load counts its sectors and advises neighboring addresses", () => {
  const record = { kind: "load", unit: "sectors", width: 4, line: 7, achieved: 2048, ideal: 256, excessive: 1792 };
  const access = { achieved: 32, ideal: 4, excessive: 28 };
  const verdict = format.diagnosis(record, access, { sectors: { excessive: 1792 } });
  assert.equal(verdict.title, "Wasted sectors");
  assert.equal(verdict.badge, "8× the sectors it needs");
  assert.match(verdict.cause, /spread over 32 sectors of 32 bytes, where 4 would hold their data/);
  assert.match(verdict.cost, /this load fetches 2,048 sectors where 256 would do/);
  assert.match(verdict.advice, /^Fix by letting neighboring threads touch neighboring addresses\./);
});

test("a clean instruction says whether the rest of the kernel is clean", () => {
  const record = { kind: "store", unit: "sectors", width: 4, line: 5, achieved: 512, ideal: 512, excessive: 0 };
  const access = { achieved: 4, ideal: 4, excessive: 0 };
  const clean = format.diagnosis(record, access, { sectors: { excessive: 0 }, wavefronts: { excessive: 0 } });
  assert.equal(clean.tone, "ok");
  assert.equal(clean.title, "No wasted sectors");
  assert.match(clean.cause, /sectors it writes\.$/);
  assert.equal(clean.cost, "No instruction of this kernel takes extra passes or sectors.");
  const elsewhere = format.diagnosis(record, access, TOTALS);
  assert.equal(elsewhere.cost, "The instructions with extra passes or sectors come first in the table.");
});

test("multiples and shares round to what a reader needs", () => {
  assert.equal(format.multiple(32), "32×");
  assert.equal(format.multiple(1.4), "1.4×");
  assert.equal(format.multiple(4), "4×");
  assert.equal(format.share(1), "all");
  assert.equal(format.share(0.13), "13%");
  assert.equal(format.share(0.001), "less than 1%");
});

test("a ranked fix reads as the object of a sentence with its effect", () => {
  assert.equal(format.fixName({ kind: "padding", row_bytes: 128, pad_bytes: 4 }), "padding each 128-byte row by 4 bytes");
  assert.equal(format.fixName({ kind: "swizzle", bits: 5, base: 2, shift: 5 }), "swizzling the byte offsets with Swizzle<5,2,5>");
  const item = { excessive_before: 192, excessive_after: 64, extra_bytes: 0, excessive_sectors_before: 0, excessive_sectors_after: 0 };
  assert.equal(format.fixEffect(item), "removes 128 of the 192 extra passes on this buffer");
  assert.equal(format.fixEffect(item, true), "removes 128 of the 192 extra passes on this buffer and the arrays above it");
  const padded = { ...item, excessive_after: 0, extra_bytes: 128, excessive_sectors_after: 8 };
  assert.equal(
    format.fixEffect(padded),
    "removes all 192 extra passes on this buffer, adds 128 B of shared memory, and adds 8 excess sectors of global memory",
  );
});

test("a change that needs wide accesses split names them and the width of their parts", () => {
  const split = { pcs: ["0x10", "0x20"], into_bytes: 4 };
  assert.equal(
    format.splitNote(split),
    "The change breaks the alignment of the wide accesses of the instructions at 0x10 and 0x20, which the compiler then issues as narrower ones, therefore its counts assume 4-byte accesses.",
  );
  const item = {
    excessive_before: 992,
    excessive_after: 0,
    extra_bytes: 128,
    excessive_sectors_before: 0,
    excessive_sectors_after: 0,
    split_accesses: { pcs: ["0x10"], into_bytes: 8 },
  };
  assert.equal(
    format.fixEffect(item),
    "removes all 992 extra passes on this buffer, adds 128 B of shared memory, and needs the accesses of the instruction at 0x10 split into 8-byte accesses",
  );
});

test("a duration keeps three significant digits in the largest unit it fills", () => {
  const cases = [
    [768, "768 ns"],
    [19_000, "19.0 us"],
    [1_342_000, "1.34 ms"],
    [12_340_000, "12.3 ms"],
    [123_400_000, "123 ms"],
    [1_234_000_000, "1.23 s"],
    [999_600, "1.00 ms"],
    [5, "5.00 ns"],
    [0, "0 ns"],
  ];
  for (const [nanoseconds, text] of cases) {
    assert.equal(format.duration(nanoseconds), text);
  }
});

const SEARCH = {
  found: 3,
  removed: 3968,
  note: null,
  inferred: { pc: "0x120" },
  passed_over: [],
  split_pcs: [],
  wide_accesses: null,
  dependent_instructions: [],
  ranks_dependent: false,
  data_dependent: false,
};

test("a search names the buffer it passed over in one line", () => {
  const answer = { ...SEARCH, passed_over: [{ start: 1040, size: 996, grown: false, removed: 432 }] };
  assert.deepEqual(format.searchFacts(answer), [
    "The smaller buffer at 0x410 of 996 B, which the instruction at 0x120 alone reaches, removes 432 excess wavefronts, against 3,968 in this one.",
  ]);
});

test("a search names the wide accesses that its code can split", () => {
  const answer = { ...SEARCH, wide_accesses: { pcs: ["0x20"], bytes: 16 } };
  assert.deepEqual(format.searchFacts(answer), [
    "The compiler can split the 16-byte accesses of the instruction at 0x20 under the code of a swizzle or a column layout for narrower elements, which then removes less than predicted. Code that moves whole 16-byte elements keeps them.",
  ]);
});

test("a search names the instructions that its buffer splits", () => {
  assert.deepEqual(format.searchFacts({ ...SEARCH, split_pcs: ["0x60", "0x70"] }), [
    "The instructions at 0x60 and 0x70 have lanes inside and outside the buffer, or below and above it. A change moves the lanes inside and a padding those above, and leaves the others, a layout that no index expression gives.",
  ]);
});

const LEFT_OUT = { layout_helps: false, fewest_excessive: 0, fewest_change: null };

test("a search names the instructions that follow the input values and stay out of its ranking", () => {
  const dependent = [
    { ...LEFT_OUT, pc: "0x150", excessive_before: 900, excessive_after: 960 },
    { ...LEFT_OUT, pc: "0x160", excessive_before: 100, excessive_after: 100 },
  ];
  const answer = { ...SEARCH, dependent_instructions: dependent, data_dependent: true };
  assert.deepEqual(format.searchFacts(answer), [
    "The ranking leaves out the instruction at 0x150, whose conflicts follow the input values: 900 excess wavefronts, which the first change raises to 960.",
    "The ranking leaves out the instruction at 0x160, whose conflicts follow the input values: 100 excess wavefronts, which the first change leaves as they are.",
  ]);
  const ranked = { ...answer, ranks_dependent: true, dependent_fewest: { layout_helps: false } };
  assert.deepEqual(format.searchFacts(ranked), [format.DATA_DEPENDENT_FIX]);
  assert.deepEqual(format.searchFacts({ ...ranked, found: 0 }), [format.DATA_DEPENDENT]);
});

test("a search points to the change that helps an instruction it leaves out", () => {
  const helped = {
    pc: "0x150",
    excessive_before: 1000,
    excessive_after: 1000,
    fewest_excessive: 100,
    fewest_change: "pad each 128-byte row by 4 bytes",
    fewest_warps_lowered: 60,
    fewest_warps_with_excess: 64,
    layout_helps: true,
  };
  const answer = { ...SEARCH, dependent_instructions: [helped], data_dependent: true };
  assert.equal(
    format.searchFacts(answer)[1],
    "On its recorded values, pad each 128-byte row by 4 bytes removes 900 of the 1,000 extra passes of the instruction at 0x150, lower in 60 of 64 warps; a search from that instruction ranks the changes by them.",
  );
  const unhelped = { ...SEARCH, data_dependent: true, found: 0, dependent_fewest: { layout_helps: true } };
  assert.deepEqual(format.searchFacts(unhelped), []);
});

test("a fix ranked on recorded values says so and gives its warps", () => {
  const item = { excessive_before: 1000, excessive_after: 100, extra_bytes: 0, excessive_sectors_before: 0,
    excessive_sectors_after: 0, warps_lowered: 64, warps_with_excess: 64 };
  assert.equal(
    format.recordedValues(item),
    "On the recorded input, lower in 64 of 64 warps; other inputs can give other counts.",
  );
  assert.equal(format.recordedValues({ ...item, warps_with_excess: null }), "");
});

test("a column layout reads as the object of a fix", () => {
  const params = { kind: "columns", row_bytes: 128, element_bytes: 4, rows: 32 };
  assert.equal(format.fixName(params), "storing the 32 rows of 128 bytes by columns of 4-byte elements");
  assert.equal(format.sentence("none of the 40 changes tried lowers it"), "None of the 40 changes tried lowers it.");
});

test("a launch line takes the warning style for fewer blocks and over the limit", () => {
  assert.equal(format.launchClass({ outcome: "same launch" }), "launch");
  assert.equal(format.launchClass({ outcome: "fits" }), "launch");
  assert.equal(format.launchClass({ outcome: "fewer blocks" }), "launch warn");
  assert.equal(format.launchClass({ outcome: "over the limit" }), "launch warn");
});

test("estimate notes give one footnote per kind of guess among the rows", () => {
  const rows = [
    { guessed_zero_fill: true, without_opcode_rules: false },
    { guessed_zero_fill: true, without_opcode_rules: false },
  ];
  const notes = format.estimateNotes(rows);
  assert.equal(notes.length, 1);
  assert.match(notes[0], /^Estimated: some lanes of a cp\.async copy/);
  assert.deepEqual(format.estimateNotes([{ guessed_zero_fill: false, without_opcode_rules: false }]), []);
  assert.equal(format.estimateNotes([{ without_opcode_rules: true }]).length, 1);
});
