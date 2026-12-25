import dataclasses

import numpy as np

from lanescope.fixes.layouts import AccessSplit, split_accesses
from lanescope.model.counters import row_classes
from lanescope.trace import Trace


@dataclasses.dataclass(frozen=True)
class RepeatedRows:
    """The distinct accesses of some recorded rows, and the access that each row repeats.

    Recordings repeat each access in many CTAs. A layout change moves equal rows alike,
    therefore every step of a search runs on the distinct accesses alone. `warps` numbers the
    warp of each recorded row.
    """

    accesses: Trace
    classes: np.ndarray
    warps: np.ndarray

    @classmethod
    def of_trace(cls, trace: Trace) -> "RepeatedRows":
        """Return the distinct accesses of a trace in the order of their first rows."""
        first, classes = row_classes(trace)
        warps = trace.cta.astype(np.uint64) << np.uint64(32) | trace.warp
        return cls(trace.select(first), classes, warps)

    def __len__(self) -> int:
        """Return the number of recorded rows."""
        return len(self.classes)

    def select(self, kept: np.ndarray) -> "RepeatedRows":
        """Return the recorded rows of the accesses that a mask keeps."""
        if kept.all():
            return self
        rows = kept[self.classes]
        place = np.cumsum(kept) - 1
        return RepeatedRows(self.accesses.select(kept), place[self.classes[rows]], self.warps[rows])

    def sample(self, rows: np.ndarray) -> "RepeatedRows":
        """Return the recorded rows at the places given."""
        used, classes = np.unique(self.classes[rows], return_inverse=True)
        return RepeatedRows(self.accesses.select(used), classes.reshape(-1), self.warps[rows])

    def split(self, split: AccessSplit) -> tuple["RepeatedRows", np.ndarray]:
        """Return the rows with the accesses of the split issued as narrower ones in turn.

        The second value gives the access here that each access there comes from.
        """
        narrow, origin = split_accesses(self.accesses, split)
        parts = np.bincount(origin, minlength=len(self.accesses))
        starts = np.cumsum(parts) - parts
        repeats = parts[self.classes]
        part = np.arange(repeats.sum()) - np.repeat(np.cumsum(repeats) - repeats, repeats)
        pieces = np.repeat(starts[self.classes], repeats) + part
        # The parts of two wide accesses can repeat each other.
        first, classes = row_classes(narrow)
        found = RepeatedRows(narrow.select(first), classes[pieces], np.repeat(self.warps, repeats))
        return found, origin[first]
