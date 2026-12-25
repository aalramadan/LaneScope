import { $, meter, tableCell } from "./dom.js";
import * as format from "./format.js";

// Fill the part of the start page on its recordings: the total of each one, and the button that
// compares two. Return whether the totals show, since one sum over them would mix the runs.
export function renderRecordingTotals(recordings, unit) {
  const separate = recordings.filter((recording) => recording.separate);
  const peak = Math.max(1, ...separate.map((recording) => recording.totals[unit].excessive));
  $("recordings").hidden = recordings.length < 2;
  $("recording-totals").hidden = separate.length < 2;
  $("recording-rows").replaceChildren(
    ...separate.map((recording) => {
      const { achieved, excessive } = recording.totals[unit];
      const extra = tableCell(format.count(excessive), "num");
      extra.append(meter(excessive, peak));
      const row = document.createElement("tr");
      row.append(
        extra,
        tableCell(format.percent(excessive, achieved), "num share-col"),
        tableCell(recording.name, "recording-name"),
        tableCell(format.count(achieved), "num passes-col"),
        tableCell(format.count(recording.launches), "num launches-col"),
      );
      return row;
    }),
  );
  return separate.length > 1;
}
