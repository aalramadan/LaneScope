export const WARP_SIZE = 32;

// Five ordinal steps for the distinct words that one bank serves, the same
// bins as the HTML report: 1, 2, 3 to 4, 5 to 8, and 9 or more.
export const DEGREE_BINS = [
  [1, 1],
  [2, 2],
  [3, 4],
  [5, 8],
  [9, 32],
];

const NUMBER = new Intl.NumberFormat("en-US");

export function degreeStep(degree) {
  const step = DEGREE_BINS.findIndex(([low, high]) => degree >= low && degree <= high);
  if (step < 0) {
    throw new RangeError(`a bank serves 1 to 32 distinct words, not ${degree}`);
  }
  return step;
}

export function degreeLabel(step) {
  const [low, high] = DEGREE_BINS[step];
  return low === high ? String(low) : `${low} to ${high}`;
}

export function count(value) {
  return NUMBER.format(value);
}

// A count with its noun, such as 1 wavefront or 4,096 wavefronts.
export function plural(value, noun) {
  return `${NUMBER.format(value)} ${noun}${value === 1 ? "" : "s"}`;
}

export function hex(value) {
  return `0x${value.toString(16)}`;
}

// A byte offset from the first line of a global access, such as +0x80.
export function offsetLabel(value) {
  return `+${hex(value)}`;
}

export function bytes(value) {
  return `${NUMBER.format(value)} B`;
}

// Lanes as ranges, such as 0-7, 16, 24-31.
export function laneRanges(lanes) {
  if (lanes.length === 0) {
    return "none";
  }
  const parts = [];
  let start = lanes[0];
  let previous = lanes[0];
  for (const lane of lanes.slice(1)) {
    if (lane !== previous + 1) {
      parts.push(start === previous ? `${start}` : `${start}-${previous}`);
      start = lane;
    }
    previous = lane;
  }
  parts.push(start === previous ? `${start}` : `${start}-${previous}`);
  return parts.join(", ");
}

// The change between two counts, where a lower count is better. Only a count that falls
// to zero shows −100%, and a change below one percent shows as <1%.
export function delta(before, after) {
  const change = after - before;
  const direction = change < 0 ? "better" : change > 0 ? "worse" : "same";
  const sign = change < 0 ? "−" : change > 0 ? "+" : "";
  const percent = before === 0 ? (change === 0 ? "0%" : "new") : `${sign}${changePercent(before, after)}`;
  return { direction, text: `${sign}${NUMBER.format(Math.abs(change))}`, percent };
}

function changePercent(before, after) {
  const value = (100 * Math.abs(after - before)) / before;
  if (after === 0 || value === 0) {
    return `${value}%`;
  }
  if (value < 1) {
    return "<1%";
  }
  return after < before ? `${Math.min(99, Math.floor(value))}%` : `${Math.round(value)}%`;
}

// Integers as the page shows them, decimal or hexadecimal with 0x.
export function parseInteger(text) {
  const value = String(text).trim().toLowerCase();
  if (/^0x[0-9a-f]+$/.test(value)) {
    return Number.parseInt(value.slice(2), 16);
  }
  if (/^[0-9]+$/.test(value)) {
    return Number.parseInt(value, 10);
  }
  return Number.NaN;
}

export function instructionKey(record) {
  return `${record.pc}/${record.space}`;
}

export function instructionLabel(record) {
  return `${record.space} ${record.kind}, ${record.width} B`;
}

export const TERMS = {
  pc: "The address of the instruction in the machine code of the kernel.",
  achieved:
    "Passes of shared memory, or 32-byte sectors of global memory, that the instruction took over the whole run.",
  excess: "Passes or sectors above the fewest that the same accesses could take.",
  share:
    "The extra passes or sectors as a part of all the passes or sectors of the kernel over the run. A fix cuts the count of the kernel by this much.",
  wavefronts: "A wavefront is one pass of shared memory. In one pass, each of the 32 banks hands out one 4-byte word.",
  sectors: "A sector is a 32-byte piece of global memory. The GPU always reads whole sectors.",
  time: "The median time of the kernel over the rounds of lanescope time, a run of the program without the recorder.",
  timeShare: "The time of the kernel as a part of the time of every kernel of its run.",
};

const DURATION_UNITS = [
  [1e9, "s"],
  [1e6, "ms"],
  [1e3, "us"],
];

// A time with three significant digits in the largest unit it fills, such as 1.34 ms, as the
// command line gives it. The rounding comes first, since 999.6 ns rounds up to 1.00 us.
export function duration(nanoseconds) {
  const rounded = Number(nanoseconds.toPrecision(3));
  const [scale, name] = DURATION_UNITS.find(([unit]) => rounded >= unit) ?? [1, "ns"];
  const value = rounded / scale;
  const digits = value ? Math.max(0, 2 - Math.floor(Math.log10(value))) : 0;
  const shown = new Intl.NumberFormat("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  return `${shown.format(value)} ${name}`;
}

const KIND_NAMES = { load: "load", store: "store", atomic: "atomic operation" };
const GLOBAL_VERBS = { load: "fetches", store: "writes", atomic: "touches" };

// How many times the fewest, such as 32× or 1.4×.
export function multiple(ratio) {
  return ratio >= 10 ? `${Math.round(ratio)}×` : `${ratio.toFixed(1).replace(/\.0$/, "")}×`;
}

// A part of the extra passes, "all" only for the whole and at most 99% for any less.
export function share(fraction) {
  if (fraction >= 1) {
    return "all";
  }
  return fraction < 0.01 ? "less than 1%" : `${Math.min(99, Math.round(fraction * 100))}%`;
}

// A part of a whole with one decimal, such as 96.9%, for the tables of counts.
export function percent(part, whole) {
  if (!whole) {
    return "–";
  }
  const value = (100 * part) / whole;
  return value > 0 && value < 0.1 ? "<0.1%" : `${value.toFixed(1)}%`;
}

// The verdict on one instruction in plain words. The title names the problem, the cause
// explains the warp shown, the cost gives the whole run and its part of the kernel's waste,
// and the advice tells how to fix a global access. The totals are those of the kernel per unit.
export function diagnosis(record, access, totals) {
  const kind = KIND_NAMES[record.kind] ?? record.kind;
  const shared = record.unit === "wavefronts";
  const verb = shared ? "takes" : (GLOBAL_VERBS[record.kind] ?? "touches");
  if (record.excessive === 0) {
    const clean = Object.values(totals).every((total) => total.excessive === 0);
    return {
      tone: "ok",
      title: shared ? "No bank conflicts" : "No wasted sectors",
      badge: "",
      cause: shared
        ? `Every warp of this ${kind} takes the fewest passes of shared memory it can.`
        : `Every warp of this ${kind} uses all the bytes of the 32-byte sectors it ${verb}.`,
      cost: clean
        ? "No instruction of this kernel takes extra passes or sectors."
        : "The instructions with extra passes or sectors come first in the table.",
      advice: "",
    };
  }
  const noun = shared ? "passes" : "sectors";
  const kernelExcess = totals[record.unit]?.excessive ?? 0;
  const part = share(kernelExcess > 0 ? record.excessive / kernelExcess : 0);
  const memory = shared ? "shared-memory passes" : "global-memory sectors";
  const all = totals[record.unit]?.achieved ?? 0;
  const cut = all ? ` Removing them would cut the ${memory} of the kernel by ${percent(record.excessive, all)}.` : "";
  return {
    tone: "warn",
    title: shared ? "Bank conflicts" : "Wasted sectors",
    badge: record.ideal > 0 ? `${multiple(record.achieved / record.ideal)} the ${noun} it needs` : "",
    cause: shared ? sharedCause(record, access, kind) : globalCause(access, kind),
    cost:
      `Over the whole run, this ${kind} ${verb} ${count(record.achieved)} ${noun} where ${count(record.ideal)} would do. ` +
      `This instruction causes ${part === "all" ? "all the" : `${part} of the`} extra ${noun} of the kernel.${cut}`,
    advice: shared
      ? ""
      : `Fix by letting neighboring threads touch neighboring addresses. A warp then fills each sector it ${verb}.`,
  };
}

// What the summary says of a line whose conflicts follow the values a kernel reads.
export const DATA_DEPENDENT_TITLE =
  "The banks of this line follow the values that the kernel reads, such as the bins of a histogram. " +
  "A layout change may remove a part of them, and the fixes of its instructions count each change on the recorded values.";

// What the page says in place of a fix for conflicts that follow the values a kernel reads.
export const DATA_DEPENDENT =
  "No layout of the buffer removes these conflicts. They fall only when each lane, or each group of lanes, " +
  "updates a copy of the buffer of its own in other banks, at the cost of more shared memory and a merge of the copies.";

function sharedCause(record, access, kind) {
  if (record.data_dependent) {
    const [fewest, most] = record.excess_range;
    return (
      `The banks that the threads of this ${kind} hit follow the values it reads, such as the bins of a histogram. ` +
      `Its warps take from ${count(fewest)} to ${extraPasses(most)} each.`
    );
  }
  if (access.excessive === 0) {
    return `The warp shown has no conflict, but other warps of this ${kind} do. The access patterns list them worst first.`;
  }
  const words = Math.max(...access.phases.flatMap((phase) => phase.degrees));
  if (words <= 1) {
    return `The warp shown takes ${count(access.achieved)} passes where ${count(access.ideal)} would do.`;
  }
  return (
    `In the warp shown, up to ${words} threads hit different words in the same bank. ` +
    "A bank hands out one word per pass, therefore these threads take turns."
  );
}

function extraPasses(value) {
  return `${count(value)} extra ${value === 1 ? "pass" : "passes"}`;
}

function globalCause(access, kind) {
  if (access.excessive === 0) {
    return `The warp shown wastes no sector, but other warps of this ${kind} do. The access patterns list them worst first.`;
  }
  return (
    `The threads of the warp shown touch addresses spread over ${count(access.achieved)} sectors of 32 bytes, ` +
    `where ${count(access.ideal)} would hold their data.`
  );
}

// A ranked change as the object of "Fix by", such as "padding each 128-byte row by 4 bytes".
export function fixName(params) {
  if (params.kind === "padding") {
    return `padding each ${count(params.row_bytes)}-byte row by ${plural(params.pad_bytes, "byte")}`;
  }
  if (params.kind === "columns") {
    return `storing the ${plural(params.rows, "row")} of ${count(params.row_bytes)} bytes by columns of ${params.element_bytes}-byte elements`;
  }
  if (params.kind === "lines") {
    const unused = params.row_bytes / params.element_bytes - params.columns;
    const order = params.by_columns ? `columns of ${params.element_bytes}-byte elements` : "rows";
    const without = unused ? ` without the last ${unused === 1 ? "column" : `${unused} columns`}, which no recorded access uses,` : "";
    const xor = params.masks.some(Boolean) ? " and an XOR of the place in each 128-byte line with bits of the line number" : "";
    return `storing the ${plural(params.rows, "row")} of ${count(params.row_bytes)} bytes by ${order}${without}${xor}`;
  }
  return `swizzling the byte offsets with Swizzle<${params.bits},${params.base},${params.shift}>`;
}

// What the page says when the ranking of a buffer counts only the instructions whose
// conflicts follow the values that the kernel reads.
export const DATA_DEPENDENT_FIX =
  "These conflicts follow the values that the kernel reads, therefore a fix ranked on this recording may help less on other inputs.";

// A note of the search as a sentence, such as the one on a search that found nothing.
export function sentence(text) {
  return `${text.charAt(0).toUpperCase()}${text.slice(1)}.`;
}

// Instructions by their PCs, such as "the instruction at 0x120" or "the instructions at 0x120 and 0x140".
export function instructionNames(pcs) {
  if (pcs.length === 1) {
    return `the instruction at ${pcs[0]}`;
  }
  const listed = pcs.length === 2 ? pcs.join(" and ") : `${pcs.slice(0, -1).join(", ")}, and ${pcs.at(-1)}`;
  return `the instructions at ${listed}`;
}

// The lines that go with the ranked fixes of a search: the buffer it passed over, the
// instructions that a buffer splits, and those whose conflicts follow the input values.
export function searchFacts(answer) {
  const lines = [];
  for (const other of answer.passed_over) {
    const instruction = instructionNames([answer.inferred.pc]);
    const reach = other.grown
      ? `larger buffer at ${hex(other.start)} of ${bytes(other.size)}, which ${instruction} and those that overlap it reach`
      : `smaller buffer at ${hex(other.start)} of ${bytes(other.size)}, which ${instruction} alone reaches`;
    lines.push(
      `The ${reach}, removes ${plural(other.removed, "excess wavefront")}, against ${count(answer.removed)} in this one.`,
    );
  }
  if (answer.split_pcs.length) {
    const verb = answer.split_pcs.length === 1 ? "has" : "have";
    lines.push(
      sentence(
        `${instructionNames(answer.split_pcs)} ${verb} lanes inside and outside the buffer, or below and above it. A change moves the lanes inside and a padding those above, and leaves the others, a layout that no index expression gives`,
      ),
    );
  }
  if (answer.wide_accesses) {
    const { pcs, bytes: size } = answer.wide_accesses;
    lines.push(
      `The compiler can split the ${size}-byte accesses of ${instructionNames(pcs)} under the code of a swizzle or a column layout for narrower elements, which then removes less than predicted. Code that moves whole ${size}-byte elements keeps them.`,
    );
  }
  if (!answer.ranks_dependent) {
    for (const item of answer.dependent_instructions) {
      lines.push(...leftOut(item, answer.found));
    }
  }
  if (answer.ranks_dependent && answer.found) {
    lines.push(DATA_DEPENDENT_FIX);
  }
  if (answer.data_dependent && !answer.found && !answer.dependent_fewest?.layout_helps) {
    lines.push(DATA_DEPENDENT);
  }
  return lines;
}

// The lines on an instruction that follows the input values and stays out of a ranking: its
// excess under the first change, and the change that helps it on its recorded values.
function leftOut(item, found) {
  const before = item.excessive_before;
  const after = item.excessive_after;
  let under = "";
  if (found) {
    under = after === before ? ", which the first change leaves as they are" : `, which the first change ${after > before ? "raises" : "lowers"} to ${count(after)}`;
  }
  const lines = [
    `The ranking leaves out ${instructionNames([item.pc])}, whose conflicts follow the input values: ${plural(before, "excess wavefront")}${under}.`,
  ];
  if (item.layout_helps) {
    lines.push(
      `On its recorded values, ${item.fewest_change} removes ${count(before - item.fewest_excessive)} of the ${count(before)} extra passes of ${instructionNames([item.pc])}, ` +
        `lower in ${count(item.fewest_warps_lowered)} of ${count(item.fewest_warps_with_excess)} warps; a search from that instruction ranks the changes by them.`,
    );
  }
  return lines;
}

// What a fix ranked on the recorded values of a kernel adds, or nothing for another fix.
export function recordedValues(item) {
  if (item.warps_with_excess === null || item.warps_with_excess === undefined) {
    return "";
  }
  return `On the recorded input, lower in ${count(item.warps_lowered)} of ${count(item.warps_with_excess)} warps; other inputs can give other counts.`;
}

// The accesses that a change needs split, such as "the accesses of the instruction at 0x10
// split into 4-byte accesses".
function splitAccesses(split) {
  return `the accesses of ${instructionNames(split.pcs)} split into ${split.into_bytes}-byte accesses`;
}

// The sentence under a change that breaks the alignment of the wide accesses of a buffer.
export function splitNote(split) {
  return sentence(
    `The change breaks the alignment of the wide accesses of ${instructionNames(split.pcs)}, which the compiler then issues as narrower ones, therefore its counts assume ${split.into_bytes}-byte accesses`,
  );
}

// What the top-ranked change does, such as "removes all 3,968 extra passes on this buffer".
export function fixEffect(item, countsAbove = false) {
  const before = item.excessive_before;
  const after = item.excessive_after;
  const where = countsAbove ? "this buffer and the arrays above it" : "this buffer";
  const parts = [
    after === 0
      ? `removes all ${count(before)} extra passes on ${where}`
      : `removes ${count(before - after)} of the ${count(before)} extra passes on ${where}`,
  ];
  if (item.extra_bytes) {
    parts.push(`adds ${bytes(item.extra_bytes)} of shared memory`);
  }
  const sectors = item.excessive_sectors_after - item.excessive_sectors_before;
  if (sectors > 0) {
    parts.push(`adds ${count(sectors)} excess sectors of global memory`);
  }
  if (item.split_accesses) {
    parts.push(`needs ${splitAccesses(item.split_accesses)}`);
  }
  return parts.length < 3 ? parts.join(" and ") : `${parts.slice(0, -1).join(", ")}, and ${parts.at(-1)}`;
}

// The launch outcomes of a change that the page shows in the warning style.
const WARNED_LAUNCH = new Set(["fewer blocks", "over the limit"]);

// The class of the line that says what a change does to the launch of the kernel.
export function launchClass(launch) {
  return WARNED_LAUNCH.has(launch.outcome) ? "launch warn" : "launch";
}

// Each kind of guess that a count can rest on: its flag and its footnote.
export const ESTIMATES = [
  {
    flag: "guessed_zero_fill",
    note:
      "Estimated: some lanes of a cp.async copy here fill zeros in place of reading memory, and the recording " +
      "does not show the address that such a lane skips, therefore LaneScope infers it.",
  },
  {
    flag: "without_opcode_rules",
    note:
      "Estimated: LaneScope could not read the machine code of the kernel, which tells ldmatrix, cp.async, and " +
      "shared atomic instructions apart from plain loads and stores, therefore it counted each of them as a plain " +
      "load or store.",
  },
];

// The footnotes of the kinds of guess that the counts of some row rest on, one per kind.
export function estimateNotes(rows) {
  return ESTIMATES.filter(({ flag }) => rows.some((row) => row[flag])).map(({ note }) => note);
}
