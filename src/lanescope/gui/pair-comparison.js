import { placeHash } from "./address.js";
import { $, cellSubline, meter, stat, tableCell } from "./dom.js";
import * as format from "./format.js";

// The lines that the table shows, largest change first.
const SHOWN_LINES = 50;

const NOUNS = { wavefronts: "passes", sectors: "sectors" };

export function renderComparisonProgress(answer) {
  $("comparison-content").hidden = true;
  $("comparison-progress").hidden = false;
  $("comparison-progress").textContent =
    `Adding up the accesses of each launch, ${format.count(answer.done)} of ${format.count(answer.total)} done.`;
}

// Fill the view with a comparison in one unit. Each count links to the worst launch of its row.
export function renderComparison(answer, unit) {
  $("comparison-progress").hidden = true;
  $("comparison-content").hidden = false;
  renderPicker("comparison-before", answer.recordings, answer.before);
  renderPicker("comparison-after", answer.recordings, answer.after);
  const noun = NOUNS[unit];
  renderTotals(answer.comparison.total, unit);
  $("comparison-verdict").textContent = answer.verdict
    ? `Kernel time: ${answer.verdict}`
    : "No verdict on the kernel times, since the two recordings do not both hold times.";
  $("comparison-steps").replaceChildren(...paragraphs(answer.next_steps));
  $("comparison-notes").replaceChildren(
    ...answer.notes.map((text) => {
      const item = document.createElement("li");
      item.textContent = text;
      return item;
    }),
  );
  $("comparison-kernels-title").textContent = `Extra ${noun} by kernel`;
  $("comparison-lines-title").textContent = `Extra ${noun} by source line`;
  renderKernels(answer, unit);
  renderLines(answer.lines, unit);
}

function renderPicker(id, recordings, chosen) {
  $(id).replaceChildren(
    ...recordings.map((recording) => {
      const option = document.createElement("option");
      option.value = recording.id;
      option.textContent = recording.name;
      option.selected = recording.id === chosen;
      return option;
    }),
  );
}

function renderTotals(total, unit) {
  const noun = NOUNS[unit];
  const counts = [total.before[unit].excessive, total.after[unit].excessive];
  const peak = Math.max(1, ...counts);
  const stats = ["before", "after"].map((side, index) => {
    const title = `${format.count(total[side][unit].achieved)} ${noun} in all, ${launches(total[side].launches)}`;
    const element = stat(`Extra ${noun} ${side}`, format.count(counts[index]), title);
    element.append(meter(counts[index], peak));
    return element;
  });
  const change = stat("Change", changeText(...counts));
  change.lastElementChild.classList.add(format.delta(...counts).direction);
  $("comparison-totals").replaceChildren(...stats, change);
}

export function changeText(before, after) {
  const { text, percent } = format.delta(before, after);
  if (before === after) {
    return "none";
  }
  return before === 0 ? text : `${text} (${percent})`;
}

function renderKernels(answer, unit) {
  const { kernels, only_before: onlyBefore, only_after: onlyAfter, timed } = answer.comparison;
  const withTimes = Boolean(timed.before || timed.after);
  for (const header of document.querySelectorAll("[data-pair-time]")) {
    header.hidden = !withTimes;
  }
  const rows = [
    ...kernels,
    ...onlyBefore.map((entry) => ({ ...entry, before: entry, after: null })),
    ...onlyAfter.map((entry) => ({ ...entry, before: null, after: entry })),
  ].filter((row) => [row.before, row.after].some((side) => side && (side[unit].achieved || side.time_ns !== null)));
  rows.sort((a, b) => sizeOfChange(b, unit) - sizeOfChange(a, unit) || extra(b.before, unit) - extra(a.before, unit));
  const peak = Math.max(1, ...rows.flatMap((row) => [extra(row.before, unit), extra(row.after, unit)]));
  $("comparison-kernels").replaceChildren(
    ...rows.flatMap((row) => [
      kernelRow(row, unit, peak, withTimes),
      ...(row.instances ?? []).map((instance) => {
        const shown = kernelRow(instance, unit, peak, withTimes);
        shown.classList.add("instance");
        return shown;
      }),
    ]),
  );
  $("comparison-kernel-notes").replaceChildren(...paragraphs([...answer.kernel_notes[unit], ...answer.time_notes]));
}

function extra(side, unit) {
  return side ? side[unit].excessive : 0;
}

function sizeOfChange(row, unit) {
  return Math.abs(extra(row.after, unit) - extra(row.before, unit));
}

function kernelRow(row, unit, peak, withTimes) {
  const element = document.createElement("tr");
  element.append(kernelCell(row));
  for (const side of ["before", "after"]) {
    const found = row[side] && { excessive: row[side][unit].excessive, worst: row[side].worst[unit] };
    element.append(countCell(found, row.name, side, peak));
  }
  const bothSides = row.before && row.after;
  element.append(bothSides ? changeCell(extra(row.before, unit), extra(row.after, unit)) : labeledCell("–", "Change"));
  if (withTimes) {
    for (const side of ["before", "after"]) {
      const time = row[side]?.time_ns ?? null;
      element.append(labeledCell(time === null ? "–" : format.duration(time), `Time ${side}`));
    }
    element.append(labeledCell(row.time ? row.time.verdict.replace(/^-$/, "–") : "–", "Speedup"));
  }
  return element;
}

export function launchesText(before, after) {
  if (!before || !after) {
    return before ? `${launches(before.launches)}, before only` : `${launches(after.launches)}, after only`;
  }
  return before.launches === after.launches
    ? launches(before.launches)
    : `${launches(before.launches)} before, ${format.count(after.launches)} after`;
}

function launches(value) {
  return `${format.count(value)} ${value === 1 ? "launch" : "launches"}`;
}

function renderLines(lines, unit) {
  const found = lines.filter((line) => line.unit === unit);
  const shown = found.slice(0, SHOWN_LINES);
  const peak = Math.max(1, ...shown.flatMap((line) => [line.before.excessive, line.after.excessive]));
  $("comparison-lines").replaceChildren(
    ...shown.map((line) => {
      const row = document.createElement("tr");
      row.append(
        lineCell(line),
        countCell(line.before, line.name, "before", peak),
        countCell(line.after, line.name, "after", peak),
        changeCell(line.before.excessive, line.after.excessive),
      );
      return row;
    }),
  );
  $("comparison-lines-note").textContent = linesNote(found.length, shown.length, unit);
}

function linesNote(found, shown, unit) {
  if (found === 0) {
    return `No line takes extra ${NOUNS[unit]} in either recording.`;
  }
  const matched =
    "A line matches by its kernel and its text, since a fix can move it. A line that the fix rewrote shows as two rows.";
  return shown < found ? `${matched} The table shows ${shown} of ${format.count(found)} lines.` : matched;
}

// Where a line stands, or both places of a line that moved.
export function linePlaces(line) {
  const [before, after] = [line.before.places.join(", "), line.after.places.join(", ")];
  return before && after && before !== after ? `${before} → ${after}` : before || after;
}

function lineCell(line) {
  const cell = nameCell(linePlaces(line), "what");
  if (line.source) {
    const code = cellSubline(line.source, "where mono");
    code.title = line.source;
    cell.append(code);
  }
  cell.append(cellSubline(line.name));
  return cell;
}

function kernelCell(row) {
  const cell = nameCell(row.name || "kernel", "what mono");
  cell.firstElementChild.title = row.full_name;
  cell.append(cellSubline(launchesText(row.before, row.after)));
  return cell;
}

function nameCell(text, className) {
  const cell = tableCell("", "pair-name");
  cell.append(cellSubline(text, className));
  return cell;
}

function countCell(side, name, when, peak) {
  if (!side) {
    return labeledCell("–", `Extra ${when}`);
  }
  const cell = labeledCell("", `Extra ${when}`);
  if (side.worst) {
    const link = document.createElement("a");
    link.href = placeHash(side.worst);
    link.textContent = format.count(side.excessive);
    link.title = `Open the worst launch of ${name} ${when}`;
    cell.append(link);
  } else {
    cell.append(format.count(side.excessive));
  }
  cell.append(meter(side.excessive, peak));
  return cell;
}

function changeCell(before, after) {
  const cell = labeledCell(changeText(before, after), "Change");
  cell.classList.add(format.delta(before, after).direction);
  return cell;
}

// A number cell that names its column, which a phone shows in place of the header.
function labeledCell(text, label) {
  const cell = tableCell(text, "num");
  cell.dataset.label = label;
  return cell;
}

function paragraphs(texts) {
  return texts.map((text) => {
    const element = document.createElement("p");
    element.className = "note";
    element.textContent = text;
    return element;
  });
}
