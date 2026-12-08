"""The human-baseline guesses: validated, persisted after every change.

``guesses.csv`` has columns ``order, photo_id, guess_year, seconds``. ``order``
is the photo's 0-based position in the sample; ``seconds`` is the time from
serving the photo to receiving the guess (empty if unknown). Rows are kept in
the order the guesses were made (re-answering a photo moves its row to the
end), so the last row is the one Undo removes, also after a restart. Sort by
``order`` for analysis.
"""

from __future__ import annotations

import csv
import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from photodate.data.dedup import write_csv_atomic

GUESS_COLUMNS = ("order", "photo_id", "guess_year", "seconds")


class GuessError(ValueError):
    """A guess is invalid (bad index or year), or ``guesses.csv`` is unusable."""


@dataclass(frozen=True, slots=True)
class Guess:
    order: int
    photo_id: str
    guess_year: int
    seconds: float | None


@dataclass(frozen=True, slots=True)
class Progress:
    total: int
    answered: int
    next_index: int | None  # first unanswered photo; None when all are answered


class GuessStore:
    """Guesses for one sample, mirrored to ``path`` atomically on every change.

    All public methods are thread-safe.
    """

    def __init__(self, path: Path, photo_ids: Sequence[str], min_year: int, max_year: int) -> None:
        if not photo_ids:
            raise ValueError("the sample is empty")
        self.path = path
        self.photo_ids = tuple(photo_ids)
        self.min_year = min_year
        self.max_year = max_year
        self._lock = threading.Lock()
        self._guesses: dict[int, Guess] = self._load() if path.exists() else {}

    def __len__(self) -> int:
        """Number of photos in the sample."""
        return len(self.photo_ids)

    # --- validation -------------------------------------------------------------------

    def check_index(self, index: object) -> int:
        """``index`` if it is an int (not a bool) naming a photo of the sample."""
        if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(self):
            return index
        raise GuessError(f"index must be an integer in 0..{len(self) - 1}")

    def check_year(self, year: object) -> int:
        """``year`` if it is an int (not a bool) within the label range."""
        if (
            isinstance(year, int)
            and not isinstance(year, bool)
            and self.min_year <= year <= self.max_year
        ):
            return year
        raise GuessError(f"year must be an integer in {self.min_year}..{self.max_year}")

    # --- queries ----------------------------------------------------------------------

    def progress(self) -> Progress:
        with self._lock:
            return self._progress()

    def guesses(self) -> list[Guess]:
        """Current guesses, oldest first."""
        with self._lock:
            return list(self._guesses.values())

    # --- updates ----------------------------------------------------------------------

    def record(self, index: object, year: object, seconds: float | None) -> Progress:
        """Save a guess for photo ``index`` (replacing any earlier one)."""
        order = self.check_index(index)
        guess_year = self.check_year(year)
        if seconds is not None and not (math.isfinite(seconds) and seconds >= 0):
            raise GuessError("seconds must be a non-negative number")
        guess = Guess(order, self.photo_ids[order], guess_year, seconds)
        with self._lock:
            updated = {k: v for k, v in self._guesses.items() if k != order}
            updated[order] = guess
            self._commit(updated)
            return self._progress()

    def undo(self) -> tuple[Guess | None, Progress]:
        """Remove the most recent guess; return it (None if there was none)."""
        with self._lock:
            if not self._guesses:
                return None, self._progress()
            *kept, last = self._guesses.items()
            self._commit(dict(kept))
            return last[1], self._progress()

    # --- internals --------------------------------------------------------------------

    def _progress(self) -> Progress:
        unanswered = (i for i in range(len(self.photo_ids)) if i not in self._guesses)
        return Progress(len(self.photo_ids), len(self._guesses), next(unanswered, None))

    def _commit(self, guesses: dict[int, Guess]) -> None:
        """Write ``guesses`` to disk, then adopt them (memory never runs ahead of disk)."""
        frame = pd.DataFrame(
            {
                "order": [g.order for g in guesses.values()],
                "photo_id": [g.photo_id for g in guesses.values()],
                "guess_year": [g.guess_year for g in guesses.values()],
                "seconds": [
                    "" if g.seconds is None else f"{g.seconds:.2f}" for g in guesses.values()
                ],
            },
            columns=list(GUESS_COLUMNS),
        )
        write_csv_atomic(frame, self.path)
        self._guesses = guesses

    def _load(self) -> dict[int, Guess]:
        with self.path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if tuple(reader.fieldnames or ()) != GUESS_COLUMNS:
                raise GuessError(
                    f"{self.path}: expected columns {GUESS_COLUMNS}, got {reader.fieldnames}"
                )
            rows = list(reader)
        guesses: dict[int, Guess] = {}
        for line, row in enumerate(rows, start=2):
            where = f"{self.path}, line {line}"
            try:
                order = self.check_index(int(row["order"]))
                year = self.check_year(int(row["guess_year"]))
                seconds = None if row["seconds"] == "" else float(row["seconds"])
            except (ValueError, TypeError) as exc:
                raise GuessError(f"{where}: {exc}") from exc
            photo_id = row["photo_id"]
            if photo_id != self.photo_ids[order]:
                raise GuessError(
                    f"{where}: photo {photo_id!r} is not at position {order} of the sample; "
                    "the guesses belong to a different sample"
                )
            if order in guesses:
                raise GuessError(f"{where}: photo {order} is answered twice")
            guesses[order] = Guess(order, photo_id, year, seconds)
        return guesses
