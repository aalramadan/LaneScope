import { $, cellSubline, meter, stat, tableCell } from "./dom.js";
import * as format from "./format.js";

const ESTIMATE = "The cycles are estimates of the TPU compiler, not timed runs.";
const SHOWN_SKIPPED = 5;
const KINDS = { check: "Check", suggest: "Suggest", time: "Time" };

export function mib(bytes) {
  return `${(bytes / 2 ** 20).toFixed(2)} MiB`;
}

export function speedup(reference, value) {
  return reference && value ? `${(reference / value).toFixed(2)}x` : "–";
}

export function microseconds(seconds) {
  return `${(seconds * 1e6).toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 })} µs`;
}

// A setting as the command line writes it, such as bm=256 bk=512.
export function settingText(names, values) {
  return names.map((name, index) => `${name}=${values[index]}`).join(" ") || "the current setting";
}

// The one line of a result in the list: its best setting, its cycles, or its failure.
export function headline(result) {
  if (result.kind === "check") {
    if (result.failure) {
      return "does not compile";
    }
    const cycles = result.kernels.reduce((sum, kernel) => sum + (kernel.cycles ?? 0), 0);
    return `${format.count(cycles)} cycles estimated`;
  }
  if (result.settings.length === 0) {
    return result.kind === "time" ? "no setting ran" : "no setting compiles";
  }
  const best = result.kind === "time" ? result.settings[0] : result.settings.find((row) => row.marks.length > 0);
  if (!best) {
    return format.plural(result.settings.length, "setting");
  }
  const verb = result.kind === "time" ? "fastest" : "fewest cycles";
  return `${verb} with ${settingText(result.names, best.values)}`;
}

// The files that the page left out, in a few lines of plain text.
export function skippedNotes(listing) {
  const notes = listing.skipped
    .slice(0, SHOWN_SKIPPED)
    .map((file) => `The page skipped ${file.name}, since ${file.reason}.`);
  if (listing.skipped.length > SHOWN_SKIPPED) {
    notes.push(`The page skipped ${format.plural(listing.skipped.length - SHOWN_SKIPPED, "more JSON file")}.`);
  }
  if (listing.cut) {
    notes.push(`The page reads only the first ${format.count(listing.cut)} JSON files of a folder.`);
  }
  return notes;
}

// Fill the view with the list of results and the details of the chosen one. Choosing another
// result calls `choose` with its id.
export function renderTpuResults(listing, id, choose) {
  const chosen = listing.results.find((result) => result.id === id) ?? listing.results[0];
  const hadFocus = $("tpu-files").contains(document.activeElement);
  $("tpu-files").replaceChildren(
    ...listing.results.map((result) => {
      const button = element("button", "tpu-file");
      button.type = "button";
      button.setAttribute("aria-pressed", String(result === chosen));
      const name = element("span", "tpu-file-name", result.name);
      name.title = `${result.folder}/${result.name}`;
      button.append(
        name,
        element("span", "tpu-file-target", `${KINDS[result.kind]} of ${result.target}`),
        element("span", "tpu-file-headline", headline(result)),
      );
      button.addEventListener("click", () => choose(result.id));
      const item = document.createElement("li");
      item.append(button);
      return item;
    }),
  );
  if (hadFocus) {
    $("tpu-files").querySelector('[aria-pressed="true"]').focus();
  }
  $("tpu-skipped").replaceChildren(...skippedNotes(listing).map((text) => element("li", "", text)));
  renderDetails(chosen);
}

function renderDetails(result) {
  $("tpu-title").textContent = result.target;
  $("tpu-subtitle").textContent =
    result.kind === "time"
      ? `Timed on ${result.device}, from ${result.name}`
      : `Compiled for TPU ${result.chip} without a TPU, from ${result.name}`;
  const parts = [];
  if (result.kind !== "time" || result.estimate) {
    parts.push(element("p", "note", ESTIMATE));
  }
  const warnings = [...result.notes, ...(result.loaded ?? [])];
  if (warnings.length) {
    parts.push(list("summary-notes", warnings));
  }
  const draw = { check: checkParts, suggest: suggestParts, time: timeParts }[result.kind];
  $("tpu-details").replaceChildren(...parts, ...draw(result));
}

function checkParts(result) {
  const parts = [];
  if (result.setting) {
    parts.push(element("p", "note", `Setting: ${result.setting}`));
  }
  if (result.failure) {
    parts.push(element("p", "tpu-failure", `The setting ${result.failure}`));
  } else if (result.kernels.length === 0) {
    parts.push(element("p", "note", "The compiled function holds no Pallas kernel."));
  }
  return [...parts, ...result.kernels.map(kernelSection)];
}

function kernelSection(kernel) {
  const section = element("section", "tpu-kernel");
  const stats = element("dl", "stats summary-stats");
  const cycles = kernel.cycles === null ? "unknown" : format.count(kernel.cycles);
  stats.append(stat("Estimated cycles", cycles, ESTIMATE), stat("Bundles", format.count(kernel.bundles)));
  if (kernel.vector_registers !== null) {
    stats.append(stat("Vector registers at the peak", format.count(kernel.vector_registers)));
  }
  stats.append(
    stat("Spill stores", format.count(kernel.spill_stores), "Stores of vector registers that the compiler moves to memory."),
    stat("Fills", format.count(kernel.fills), "Loads that bring spilled vector registers back."),
  );
  section.append(element("h3", "", kernel.name), stats, vmemPart(kernel));
  if (kernel.lines.length) {
    section.append(linesPart(kernel));
  }
  return section;
}

function vmemPart(kernel) {
  const part = element("div", "tpu-vmem");
  const share = format.percent(kernel.vmem_bytes, kernel.vmem_limit);
  part.append(
    element("p", "", `VMEM: ${mib(kernel.vmem_bytes)} of the limit of ${mib(kernel.vmem_limit)} (${share})`),
    vmemMeter(kernel),
  );
  if (kernel.vmem_bytes > kernel.vmem_limit) {
    part.append(list("summary-notes", ["The buffers exceed the VMEM limit, yet the compiler accepted them."]));
  }
  if (kernel.buffers.length) {
    const buffers = element("ul", "tpu-buffers");
    for (const buffer of kernel.buffers) {
      const blocks = buffer.blocks > 1 ? `, ${format.count(buffer.blocks)} blocks` : "";
      const item = document.createElement("li");
      item.append(element("span", "", buffer.role), element("code", "", buffer.shape));
      item.append(element("span", "num", `${mib(buffer.bytes)}${blocks}`));
      buffers.append(item);
    }
    part.append(buffers);
  }
  return part;
}

function linesPart(kernel) {
  const part = document.createElement("div");
  const table = rankingTable("tpu-lines", ["Of the bundles", "Source line"]);
  for (const line of kernel.lines) {
    const share = tableCell(format.percent(line.bundles, kernel.bundles), "num");
    share.append(meter(Math.min(line.bundles, kernel.bundles), kernel.bundles));
    share.append(cellSubline(format.plural(line.instructions, "instruction")));
    const source = tableCell("", "");
    source.append(element("code", "tpu-source", line.text || "no text of this line in the file"));
    const opcodes = line.opcodes.map(([name, uses]) => `${name} ${format.count(uses)}`).join(", ");
    source.append(cellSubline(line.place, "where mono"), cellSubline(opcodes));
    source.lastChild.title = "The most common instructions of the line";
    table.tBodies[0].append(tableRow([share, source]));
  }
  part.append(element("h4", "", "Busiest source lines"), table);
  const notes = ["A line counts once in the compiled code, also in a branch that runs on some grid steps only."];
  if (kernel.more_lines) {
    notes.push(`The file holds ${format.plural(kernel.more_lines, "more line")}.`);
  }
  if (kernel.unplaced_instructions) {
    const verb = kernel.unplaced_instructions === 1 ? "comes" : "come";
    notes.push(`${format.plural(kernel.unplaced_instructions, "instruction")} ${verb} from no source line.`);
  }
  if (kernel.lines.every((line) => !line.text)) {
    notes.push("Run lanescope tpu check with --json again to store the text of each line.");
  }
  part.append(element("p", "note", notes.join(" ")));
  return part;
}

function suggestParts(result) {
  const parts = fixedPart(result);
  if (result.settings.length === 0) {
    parts.push(element("p", "note", "No setting compiles."));
  } else {
    const table = rankingTable("tpu-settings", ["Setting", "Estimated cycles", "Spills", "VMEM"]);
    const most = Math.max(...result.settings.map((row) => row.cycles));
    result.settings.forEach((row, index) => {
      const cycles = tableCell(format.count(row.cycles), "num");
      const against = row.current ? "current" : `${speedup(result.current_cycles, row.cycles)} vs current`;
      cycles.append(meter(row.cycles, most), cellSubline(against));
      const vmem = tableCell(mib(row.vmem_bytes), "num");
      vmem.append(vmemMeter(row), cellSubline(`${format.percent(row.vmem_bytes, row.vmem_limit)} of ${mib(row.vmem_limit)}`));
      const cells = [settingCell(result, row, index), cycles, tableCell(format.count(row.spills), "num"), vmem];
      table.tBodies[0].append(tableRow(cells, row.marks.length > 0));
    });
    parts.push(table, ...moreSettings(result));
    parts.push(
      element("p", "note", "A setting with many spills may run slower than its estimate. Time the best settings on a TPU with lanescope tpu time."),
    );
  }
  return [...parts, ...failedPart(result, "Settings that do not compile")];
}

function timeParts(result) {
  const parts = fixedPart(result);
  if (result.settings.length === 0) {
    parts.push(element("p", "note", "No setting ran."));
    return [...parts, ...failedPart(result, "Settings that fail")];
  }
  const { estimate } = result;
  const titles = ["Setting", "Median time", ...(estimate ? ["Estimated cycles"] : []), "Output"];
  const table = rankingTable("tpu-times", titles);
  const longest = Math.max(...result.settings.map((row) => row.median_seconds));
  const most = Math.max(...(estimate?.cycles ?? []));
  result.settings.forEach((row, index) => {
    const time = tableCell(microseconds(row.median_seconds), "num");
    const against = row.current ? "current" : `${speedup(result.current_seconds, row.median_seconds)} vs current`;
    time.append(meter(row.median_seconds / (longest || 1), 1), cellSubline(against));
    const cells = [settingCell(result, row, index), time];
    if (estimate) {
      const cycles = estimate.cycles[index];
      const cell = tableCell(cycles === null ? "–" : format.count(cycles), "num");
      cell.append(meter(cycles ?? 0, most));
      cells.push(cell);
    }
    const output = tableCell(row.output === "-" ? "–" : row.output, row.output === "differs" ? "tpu-differs" : "");
    if (row.output_share) {
      output.append(cellSubline(`by up to ${row.output_share} of its largest value`, "where tpu-wrap"));
    }
    cells.push(output);
    table.tBodies[0].append(tableRow(cells, index === 0));
  });
  parts.push(table, ...moreSettings(result));
  parts.push(
    element(
      "p",
      "note",
      estimate
        ? `The estimated cycles for TPU ${estimate.chip} come from ${estimate.file}, which names the same function.`
        : "This file holds no estimate. A result of lanescope tpu suggest for the same function, in the same folder, adds its cycles here.",
    ),
  );
  return [...parts, ...failedPart(result, "Settings that fail")];
}

function settingCell(result, row, index) {
  const cell = tableCell("", "");
  cell.append(element("span", "tpu-rank", `${index + 1}`));
  cell.append(element("span", "mono", settingText(result.names, row.values)));
  for (const mark of row.marks ?? (index === 0 ? ["fastest"] : [])) {
    cell.append(element("span", "tpu-mark", mark));
  }
  for (const note of row.notes) {
    cell.append(cellSubline(note, "tpu-row-note"));
  }
  return cell;
}

function fixedPart(result) {
  return result.fixed ? [element("p", "note", `The same in every setting: ${result.fixed}`)] : [];
}

function moreSettings(result) {
  return result.more_settings
    ? [element("p", "note", `The file holds ${format.plural(result.more_settings, "more setting")}.`)]
    : [];
}

function failedPart(result, title) {
  if (result.failed.length === 0) {
    return [];
  }
  const items = element("ul", "tpu-failed");
  for (const row of result.failed) {
    const item = document.createElement("li");
    const current = row.current ? " (current)" : "";
    item.append(element("span", "mono", settingText(result.names, row.values) + current), ` ${row.reason}`);
    if (row.whole) {
      const whole = document.createElement("details");
      whole.append(element("summary", "", "Whole error"), element("p", "", row.whole));
      item.append(whole);
    }
    items.append(item);
  }
  return [element("h3", "", title), items];
}

function vmemMeter(row) {
  const bar = meter(Math.min(row.vmem_bytes, row.vmem_limit), row.vmem_limit);
  bar.classList.toggle("over", row.vmem_bytes > row.vmem_limit);
  return bar;
}

function rankingTable(className, titles) {
  const table = element("table", `ranking ${className}`);
  const row = table.createTHead().insertRow();
  for (const title of titles) {
    const cell = element("th", title === "Setting" || title === "Source line" || title === "Output" ? "" : "num", title);
    cell.scope = "col";
    row.append(cell);
  }
  table.createTBody();
  return table;
}

function tableRow(cells, best = false) {
  const row = document.createElement("tr");
  row.classList.toggle("tpu-best", best);
  row.append(...cells);
  return row;
}

function list(className, texts) {
  const items = element("ul", className);
  items.append(...texts.map((text) => element("li", "", text)));
  return items;
}

function element(tag, className = "", text = "") {
  const created = document.createElement(tag);
  created.className = className;
  created.textContent = text;
  return created;
}
