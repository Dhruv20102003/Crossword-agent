"""Deterministic backtracking crossword grid builder and validator (9x9, 8 words)."""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Sequence

import config

ANSWER_RE = re.compile(r"^[A-Z]+$")


class GridBuildError(RuntimeError):
    """Raised when no valid connected 8-word crossword grid can be built from the candidates."""


@dataclass(frozen=True)
class CandidateWord:
    """A validated candidate word supplied to the grid builder."""

    answer: str
    clue: str
    topic: str
    hb_label: str = "H"
    source: dict[str, str] = field(default_factory=dict)
    article_id: str = ""
    quality_score: float = 1.0

    def normalized(self) -> CandidateWord:
        return CandidateWord(
            answer=self.answer.strip().upper(),
            clue=self.clue.strip(),
            topic=self.topic.strip(),
            hb_label=self.hb_label.strip().upper(),
            source=dict(self.source),
            article_id=self.article_id.strip(),
            quality_score=float(self.quality_score),
        )


@dataclass(frozen=True)
class PlacedWord:
    """A word placed in the 9x9 grid using 1-indexed row/col and standard crossword ID."""

    id: str
    direction: str  # "across" | "down"
    row: int  # 1-indexed
    col: int  # 1-indexed
    answer: str
    clue: str
    topic: str
    hb_label: str
    source: dict[str, str]
    article_id: str = ""

    def to_puzzle_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "direction": self.direction,
            "row": self.row,
            "col": self.col,
            "answer": self.answer,
            "clue": self.clue,
            "topic": self.topic,
            "source": dict(self.source),
        }


@dataclass(frozen=True)
class TargetMix:
    """Optional target topic and H/B counts from the playbook."""

    topic_counts: dict[str, int] = field(default_factory=dict)
    hb_by_topic: dict[str, dict[str, int]] = field(default_factory=dict)


@dataclass
class GridSolution:
    """Validated crossword grid and numbered placed words."""

    grid: list[str]
    words: list[PlacedWord]
    mix_penalty: float
    intersections: int
    nodes_explored: int
    relaxed_mix: bool

    def to_puzzle_dict(
        self,
        *,
        puzzle_id: str,
        news_date: str,
        plays: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return {
            "puzzle_id": puzzle_id,
            "news_date": news_date,
            "grid": list(self.grid),
            "words": [w.to_puzzle_dict() for w in self.words],
            "plays": list(plays) if plays is not None else [],
        }

    def topic_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for w in self.words:
            counts[w.topic] = counts.get(w.topic, 0) + 1
        return counts

    def hb_counts(self) -> dict[str, int]:
        counts = {"H": 0, "B": 0}
        for w in self.words:
            counts[w.hb_label] = counts.get(w.hb_label, 0) + 1
        return counts


@dataclass
class _RawPlacement:
    candidate_idx: int
    direction: str  # "across" | "down"
    row: int  # 0-indexed
    col: int  # 0-indexed


def _valid_candidate(c: CandidateWord) -> bool:
    if not ANSWER_RE.match(c.answer):
        return False
    if not (config.MIN_WORD_LEN <= len(c.answer) <= config.MAX_WORD_LEN):
        return False
    if c.topic not in config.VALID_TOPICS:
        return False
    if c.hb_label not in {"H", "B"}:
        return False
    return True


def _dedupe_candidates(candidates: Sequence[CandidateWord]) -> list[CandidateWord]:
    """Normalize, validate, and deduplicate by answer (keeping highest quality score)."""
    best: dict[str, CandidateWord] = {}
    for raw in candidates:
        c = raw.normalized()
        if not _valid_candidate(c):
            continue
        prev = best.get(c.answer)
        if prev is None or c.quality_score > prev.quality_score:
            best[c.answer] = c
    return list(best.values())


def compute_mix_penalty(
    selected: Sequence[CandidateWord],
    target: TargetMix | None,
) -> float:
    """Compute mismatch penalty between selected words and target topic/H-B mix."""
    if target is None:
        return 0.0

    penalty = 0.0
    if target.topic_counts:
        actual_topics: dict[str, int] = {}
        for c in selected:
            actual_topics[c.topic] = actual_topics.get(c.topic, 0) + 1
        all_topics = set(target.topic_counts) | set(actual_topics)
        for t in all_topics:
            penalty += 10.0 * abs(actual_topics.get(t, 0) - target.topic_counts.get(t, 0))

    if target.hb_by_topic:
        actual_hb: dict[str, dict[str, int]] = {}
        for c in selected:
            bucket = actual_hb.setdefault(c.topic, {"H": 0, "B": 0})
            bucket[c.hb_label] = bucket.get(c.hb_label, 0) + 1
        all_topics = set(target.hb_by_topic) | set(actual_hb)
        for t in all_topics:
            exp = target.hb_by_topic.get(t, {})
            act = actual_hb.get(t, {})
            for label in ("H", "B"):
                penalty += 4.0 * abs(act.get(label, 0) - exp.get(label, 0))

    return penalty


def assign_clue_numbers(
    placements: Sequence[_RawPlacement],
    candidates: Sequence[CandidateWord],
) -> list[PlacedWord]:
    """Assign standard crossword numbers (1A, 1D, ...) in reading order."""
    starts: dict[tuple[int, int], list[_RawPlacement]] = {}
    for p in placements:
        starts.setdefault((p.row, p.col), []).append(p)

    numbered: list[PlacedWord] = []
    clue_num = 1
    for r in range(config.GRID_SIZE):
        for c in range(config.GRID_SIZE):
            cell_starts = starts.get((r, c))
            if not cell_starts:
                continue
            cell_starts.sort(key=lambda p: 0 if p.direction == "across" else 1)
            for p in cell_starts:
                cand = candidates[p.candidate_idx]
                suffix = "A" if p.direction == "across" else "D"
                numbered.append(
                    PlacedWord(
                        id=f"{clue_num}{suffix}",
                        direction=p.direction,
                        row=r + 1,
                        col=c + 1,
                        answer=cand.answer,
                        clue=cand.clue,
                        topic=cand.topic,
                        hb_label=cand.hb_label,
                        source=dict(cand.source),
                        article_id=cand.article_id,
                    )
                )
            clue_num += 1
    return numbered


def _render_grid(
    placements: Sequence[_RawPlacement],
    candidates: Sequence[CandidateWord],
    size: int = config.GRID_SIZE,
) -> list[str]:
    board = [["#" for _ in range(size)] for _ in range(size)]
    for p in placements:
        word = candidates[p.candidate_idx].answer
        dr, dc = (0, 1) if p.direction == "across" else (1, 0)
        for i, ch in enumerate(word):
            board[p.row + dr * i][p.col + dc * i] = ch
    return ["".join(row) for row in board]


def _center_placements(
    placements: Sequence[_RawPlacement],
    candidates: Sequence[CandidateWord],
    size: int = config.GRID_SIZE,
) -> list[_RawPlacement]:
    """Shift the entire connected cluster near the center of the grid."""
    min_r = 10**9
    min_c = 10**9
    max_r = -10**9
    max_c = -10**9
    for p in placements:
        length = len(candidates[p.candidate_idx].answer)
        r_end = p.row if p.direction == "across" else p.row + length - 1
        c_end = p.col + length - 1 if p.direction == "across" else p.col
        min_r = min(min_r, p.row)
        min_c = min(min_c, p.col)
        max_r = max(max_r, r_end)
        max_c = max(max_c, c_end)

    height = max_r - min_r + 1
    width = max_c - min_c + 1
    target_r = (size - height) // 2
    target_c = (size - width) // 2
    shift_r = target_r - min_r
    shift_c = target_c - min_c

    return [
        _RawPlacement(
            candidate_idx=p.candidate_idx,
            direction=p.direction,
            row=p.row + shift_r,
            col=p.col + shift_c,
        )
        for p in placements
    ]


def validate_grid(
    grid: Sequence[str],
    words: Sequence[PlacedWord | dict[str, Any]],
    *,
    grid_size: int = config.GRID_SIZE,
    word_count: int = config.WORD_COUNT,
) -> list[str]:
    """Independently validate all crossword grid rules. Returns list of errors (empty == valid)."""
    errors: list[str] = []

    if len(grid) != grid_size:
        errors.append(f"Grid must have {grid_size} rows, got {len(grid)}.")
        return errors
    for r, row in enumerate(grid):
        if len(row) != grid_size:
            errors.append(f"Grid row {r + 1} must have length {grid_size}, got {len(row)}.")
            return errors
        for c, ch in enumerate(row):
            if ch != "#" and not ("A" <= ch <= "Z"):
                errors.append(f"Invalid grid character {ch!r} at ({r + 1}, {c + 1}).")

    if len(words) != word_count:
        errors.append(f"Puzzle must have exactly {word_count} words, got {len(words)}.")

    # Normalize word entries
    norm_words: list[dict[str, Any]] = []
    seen_answers: set[str] = set()
    for w in words:
        if isinstance(w, PlacedWord):
            wd = {
                "id": w.id,
                "direction": w.direction,
                "row": w.row,
                "col": w.col,
                "answer": w.answer,
            }
        else:
            wd = dict(w)
        norm_words.append(wd)

        ans = str(wd.get("answer", ""))
        if not ANSWER_RE.match(ans):
            errors.append(f"Word {wd.get('id')} answer {ans!r} is not uppercase A-Z.")
        elif not (config.MIN_WORD_LEN <= len(ans) <= config.MAX_WORD_LEN):
            errors.append(f"Word {wd.get('id')} answer {ans!r} length must be 3-9.")
        if ans in seen_answers:
            errors.append(f"Duplicate answer {ans!r}.")
        seen_answers.add(ans)

    if errors:
        return errors

    expected_across: dict[tuple[int, int], str] = {}
    expected_down: dict[tuple[int, int], str] = {}
    covered_cells: set[tuple[int, int]] = set()
    starts: dict[tuple[int, int], list[dict[str, Any]]] = {}

    for wd in norm_words:
        direction = wd.get("direction")
        if direction not in {"across", "down"}:
            errors.append(f"Word {wd.get('id')} has invalid direction {direction!r}.")
            continue
        r0 = int(wd["row"]) - 1
        c0 = int(wd["col"]) - 1
        ans = wd["answer"]
        if not (0 <= r0 < grid_size and 0 <= c0 < grid_size):
            errors.append(f"Word {wd.get('id')} starts out of bounds at ({r0 + 1}, {c0 + 1}).")
            continue

        dr, dc = (0, 1) if direction == "across" else (1, 0)
        r_end = r0 + dr * (len(ans) - 1)
        c_end = c0 + dc * (len(ans) - 1)
        if not (0 <= r_end < grid_size and 0 <= c_end < grid_size):
            errors.append(f"Word {wd.get('id')} extends out of bounds.")
            continue

        for i, ch in enumerate(ans):
            rr = r0 + dr * i
            cc = c0 + dc * i
            if grid[rr][cc] != ch:
                errors.append(
                    f"Grid mismatch for {wd.get('id')} at ({rr + 1}, {cc + 1}): "
                    f"expected {ch!r}, got {grid[rr][cc]!r}."
                )
            covered_cells.add((rr, cc))

        if direction == "across":
            expected_across[(r0, c0)] = ans
        else:
            expected_down[(r0, c0)] = ans
        starts.setdefault((r0, c0), []).append(wd)

    # Check for stray filled cells not belonging to any word
    filled_cells = {
        (r, c)
        for r in range(grid_size)
        for c in range(grid_size)
        if grid[r][c] != "#"
    }
    stray = filled_cells - covered_cells
    if stray:
        errors.append(f"Grid contains uncovered filled cells: {sorted(stray)}.")

    # Check all maximal horizontal runs of length >= 2
    found_across: dict[tuple[int, int], str] = {}
    for r in range(grid_size):
        c = 0
        while c < grid_size:
            if grid[r][c] != "#":
                start = c
                while c < grid_size and grid[r][c] != "#":
                    c += 1
                if c - start >= 2:
                    found_across[(r, start)] = grid[r][start:c]
            else:
                c += 1

    # Check all maximal vertical runs of length >= 2
    found_down: dict[tuple[int, int], str] = {}
    for c in range(grid_size):
        r = 0
        while r < grid_size:
            if grid[r][c] != "#":
                start = r
                while r < grid_size and grid[r][c] != "#":
                    r += 1
                if r - start >= 2:
                    found_down[(start, c)] = "".join(grid[k][c] for k in range(start, r))
            else:
                r += 1

    if found_across != expected_across:
        extra = set(found_across) - set(expected_across)
        missing = set(expected_across) - set(found_across)
        mismatch = {k for k in set(found_across) & set(expected_across) if found_across[k] != expected_across[k]}
        errors.append(
            f"Horizontal run mismatch: accidental={sorted(extra)}, missing={sorted(missing)}, bad={sorted(mismatch)}."
        )

    if found_down != expected_down:
        extra = set(found_down) - set(expected_down)
        missing = set(expected_down) - set(found_down)
        mismatch = {k for k in set(found_down) & set(expected_down) if found_down[k] != expected_down[k]}
        errors.append(
            f"Vertical run mismatch: accidental={sorted(extra)}, missing={sorted(missing)}, bad={sorted(mismatch)}."
        )

    # Connectivity check (single 4-connected component)
    if filled_cells:
        start_cell = next(iter(filled_cells))
        visited = {start_cell}
        q = deque([start_cell])
        while q:
            r, c = q.popleft()
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if (nr, nc) in filled_cells and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    q.append((nr, nc))
        if visited != filled_cells:
            errors.append(
                f"Grid is disconnected: reached {len(visited)} of {len(filled_cells)} filled cells."
            )

    # Standard crossword numbering check
    clue_num = 1
    expected_ids: dict[tuple[int, int, str], str] = {}
    for r in range(grid_size):
        for c in range(grid_size):
            cell_words = starts.get((r, c))
            if not cell_words:
                continue
            for wd in cell_words:
                suffix = "A" if wd["direction"] == "across" else "D"
                expected_ids[(r, c, wd["direction"])] = f"{clue_num}{suffix}"
            clue_num += 1

    for wd in norm_words:
        key = (int(wd["row"]) - 1, int(wd["col"]) - 1, wd["direction"])
        exp_id = expected_ids.get(key)
        if wd.get("id") != exp_id:
            errors.append(
                f"Word {wd.get('answer')} has id {wd.get('id')!r}, expected {exp_id!r}."
            )

    return errors


class _GridSearch:
    """Floating-canvas backtracking solver with exact 9x9 bounding-box pruning."""

    def __init__(
        self,
        candidates: list[CandidateWord],
        target: TargetMix | None,
        strict_mix: bool,
        word_count: int,
        size: int,
        max_nodes: int,
        max_seconds: float,
        min_per_topic: dict[str, int] | None = None,
    ) -> None:
        self.candidates = candidates
        self.target = target
        self.strict_mix = strict_mix
        self.min_per_topic = dict(min_per_topic) if min_per_topic else {}
        self.word_count = word_count
        self.size = size
        # Floating canvas lets the seed word cross anywhere without premature edge clipping
        self.canvas = 2 * size - 1
        self.origin = size - 1
        self.max_nodes = max_nodes
        self.max_seconds = max_seconds

        self.board: list[list[str]] = [["#" for _ in range(self.canvas)] for _ in range(self.canvas)]
        self.across_owner: list[list[int]] = [[-1 for _ in range(self.canvas)] for _ in range(self.canvas)]
        self.down_owner: list[list[int]] = [[-1 for _ in range(self.canvas)] for _ in range(self.canvas)]
        self.placed: list[_RawPlacement] = []
        self.bbox_stack: list[tuple[int, int, int, int]] = []
        self.used_idx: set[int] = set()
        self.topic_used: dict[str, int] = {}
        self.hb_used: dict[tuple[str, str], int] = {}
        self.visited_states: set[frozenset[tuple[int, str, int, int]]] = set()
        self.nodes = 0
        self.seed_nodes = 0
        self.seed_node_limit = max(1500, max_nodes // 8)
        self.nodes_since_best = 0
        self.deadline = time.monotonic() + max_seconds
        self.best_key: tuple[float, float, int] | None = None
        self.best_placements: list[_RawPlacement] | None = None
        self.best_intersections = 0

        # Precompute letter -> list of (candidate_idx, pos) for fast intersection lookup
        self.letter_index: dict[str, list[tuple[int, int]]] = {}
        for idx, cand in enumerate(candidates):
            for pos, ch in enumerate(cand.answer):
                self.letter_index.setdefault(ch, []).append((idx, pos))

        # Common-letter connectivity score for ordering candidates
        freq: dict[str, int] = {}
        for cand in candidates:
            for ch in set(cand.answer):
                freq[ch] = freq.get(ch, 0) + 1
        self.cand_order_score: list[float] = [
            sum(freq[ch] for ch in set(c.answer)) + 0.3 * len(c.answer) + 0.1 * c.quality_score
            for c in candidates
        ]

    def _within_strict_caps(self, cand: CandidateWord) -> bool:
        if not self.strict_mix or self.target is None:
            return True
        if self.target.topic_counts:
            cap = self.target.topic_counts.get(cand.topic, 0)
            if self.topic_used.get(cand.topic, 0) >= cap:
                return False
        if self.target.hb_by_topic and cand.topic in self.target.hb_by_topic:
            hb_cap = self.target.hb_by_topic[cand.topic].get(cand.hb_label, 0)
            if self.hb_used.get((cand.topic, cand.hb_label), 0) >= hb_cap:
                return False
        return True

    def _candidate_priority(self, idx: int) -> tuple[int, float]:
        cand = self.candidates[idx]
        deficit_bonus = 0
        if self.min_per_topic:
            min_rem = self.min_per_topic.get(cand.topic, 0) - self.topic_used.get(cand.topic, 0)
            if min_rem > 0:
                deficit_bonus += 4
        if self.target is not None:
            if self.target.topic_counts:
                rem = self.target.topic_counts.get(cand.topic, 0) - self.topic_used.get(cand.topic, 0)
                if rem > 0:
                    deficit_bonus += 2
            if self.target.hb_by_topic and cand.topic in self.target.hb_by_topic:
                rem_hb = (
                    self.target.hb_by_topic[cand.topic].get(cand.hb_label, 0)
                    - self.hb_used.get((cand.topic, cand.hb_label), 0)
                )
                if rem_hb > 0:
                    deficit_bonus += 1
        return (-deficit_bonus, -self.cand_order_score[idx])

    def _can_place(self, word: str, direction: str, r0: int, c0: int) -> int:
        """Return number of intersections if placement is valid and stays inside size x size bbox."""
        length = len(word)
        canvas = self.canvas
        dr, dc = (0, 1) if direction == "across" else (1, 0)
        pr, pc = (1, 0) if direction == "across" else (0, 1)

        r_end = r0 + dr * (length - 1)
        c_end = c0 + dc * (length - 1)
        if r0 < 0 or c0 < 0 or r_end >= canvas or c_end >= canvas:
            return -1

        # Exact bounding-box check: the whole cluster must fit within size x size
        if self.bbox_stack:
            min_r, max_r, min_c, max_c = self.bbox_stack[-1]
            new_min_r = r0 if r0 < min_r else min_r
            new_max_r = r_end if r_end > max_r else max_r
            new_min_c = c0 if c0 < min_c else min_c
            new_max_c = c_end if c_end > max_c else max_c
            if (new_max_r - new_min_r + 1) > self.size or (new_max_c - new_min_c + 1) > self.size:
                return -1

        # Cells immediately before and after word must be empty / out of bounds
        br, bc = r0 - dr, c0 - dc
        if 0 <= br < canvas and 0 <= bc < canvas and self.board[br][bc] != "#":
            return -1
        ar, ac = r0 + dr * length, c0 + dc * length
        if 0 <= ar < canvas and 0 <= ac < canvas and self.board[ar][ac] != "#":
            return -1

        same_owner = self.across_owner if direction == "across" else self.down_owner
        intersections = 0
        for i, ch in enumerate(word):
            rr = r0 + dr * i
            cc = c0 + dc * i
            existing = self.board[rr][cc]
            if existing != "#":
                if existing != ch or same_owner[rr][cc] != -1:
                    return -1
                intersections += 1
            else:
                n1r, n1c = rr - pr, cc - pc
                if 0 <= n1r < canvas and 0 <= n1c < canvas and self.board[n1r][n1c] != "#":
                    return -1
                n2r, n2c = rr + pr, cc + pc
                if 0 <= n2r < canvas and 0 <= n2c < canvas and self.board[n2r][n2c] != "#":
                    return -1

        if self.placed and intersections == 0:
            return -1
        return intersections

    def _place(self, idx: int, direction: str, r0: int, c0: int) -> list[tuple[int, int]]:
        cand = self.candidates[idx]
        word = cand.answer
        length = len(word)
        dr, dc = (0, 1) if direction == "across" else (1, 0)
        r_end = r0 + dr * (length - 1)
        c_end = c0 + dc * (length - 1)
        same_owner = self.across_owner if direction == "across" else self.down_owner
        newly_filled: list[tuple[int, int]] = []
        for i, ch in enumerate(word):
            rr = r0 + dr * i
            cc = c0 + dc * i
            if self.board[rr][cc] == "#":
                self.board[rr][cc] = ch
                newly_filled.append((rr, cc))
            same_owner[rr][cc] = idx

        if self.bbox_stack:
            min_r, max_r, min_c, max_c = self.bbox_stack[-1]
            self.bbox_stack.append(
                (min(min_r, r0), max(max_r, r_end), min(min_c, c0), max(max_c, c_end))
            )
        else:
            self.bbox_stack.append((r0, r_end, c0, c_end))

        self.placed.append(_RawPlacement(idx, direction, r0, c0))
        self.used_idx.add(idx)
        self.topic_used[cand.topic] = self.topic_used.get(cand.topic, 0) + 1
        key = (cand.topic, cand.hb_label)
        self.hb_used[key] = self.hb_used.get(key, 0) + 1
        return newly_filled

    def _unplace(self, newly_filled: list[tuple[int, int]]) -> None:
        p = self.placed.pop()
        self.bbox_stack.pop()
        cand = self.candidates[p.candidate_idx]
        dr, dc = (0, 1) if p.direction == "across" else (1, 0)
        same_owner = self.across_owner if p.direction == "across" else self.down_owner
        for i in range(len(cand.answer)):
            rr = p.row + dr * i
            cc = p.col + dc * i
            same_owner[rr][cc] = -1
        for rr, cc in newly_filled:
            self.board[rr][cc] = "#"

        self.used_idx.remove(p.candidate_idx)
        self.topic_used[cand.topic] -= 1
        key = (cand.topic, cand.hb_label)
        self.hb_used[key] -= 1

    def _valid_next_moves(self) -> list[tuple[tuple[int, int, float, int], int, str, int, int]]:
        """Generate diverse valid intersecting placements within the current bounding box."""
        seen: set[tuple[int, str, int, int]] = set()
        moves: list[tuple[tuple[int, int, float, int], int, str, int, int]] = []
        min_r, max_r, min_c, max_c = self.bbox_stack[-1]

        for r in range(min_r, max_r + 1):
            for c in range(min_c, max_c + 1):
                ch = self.board[r][c]
                if ch == "#":
                    continue
                can_across = self.across_owner[r][c] == -1
                can_down = self.down_owner[r][c] == -1
                if not can_across and not can_down:
                    continue

                for idx, pos in self.letter_index.get(ch, ()):
                    if idx in self.used_idx:
                        continue
                    cand = self.candidates[idx]
                    if not self._within_strict_caps(cand):
                        continue
                    prio = self._candidate_priority(idx)

                    if can_across:
                        r0, c0 = r, c - pos
                        move_key = (idx, "across", r0, c0)
                        if move_key not in seen:
                            seen.add(move_key)
                            inter = self._can_place(cand.answer, "across", r0, c0)
                            if inter > 0:
                                new_area = (max_r - min_r + 1) * (max(max_c, c0 + len(cand.answer) - 1) - min(min_c, c0) + 1)
                                moves.append(((prio[0], -inter, prio[1], new_area), idx, "across", r0, c0))

                    if can_down:
                        r0, c0 = r - pos, c
                        move_key = (idx, "down", r0, c0)
                        if move_key not in seen:
                            seen.add(move_key)
                            inter = self._can_place(cand.answer, "down", r0, c0)
                            if inter > 0:
                                new_area = (max(max_r, r0 + len(cand.answer) - 1) - min(min_r, r0) + 1) * (max_c - min_c + 1)
                                moves.append(((prio[0], -inter, prio[1], new_area), idx, "down", r0, c0))

        moves.sort(key=lambda item: item[0])
        # Keep diversity across candidate words so one word doesn't hog the branching cap
        per_word: dict[int, int] = {}
        diversified: list[tuple[tuple[int, int, float, int], int, str, int, int]] = []
        for move in moves:
            idx = move[1]
            count = per_word.get(idx, 0)
            if count >= 3:
                continue
            per_word[idx] = count + 1
            diversified.append(move)
        return diversified

    def _state_key(self) -> frozenset[tuple[int, str, int, int]]:
        min_r, _, min_c, _ = self.bbox_stack[-1]
        # Translation-invariant canonical state
        return frozenset(
            (p.candidate_idx, p.direction, p.row - min_r, p.col - min_c)
            for p in self.placed
        )

    def _meets_min_per_topic(self) -> bool:
        if not self.min_per_topic:
            return True
        return all(
            self.topic_used.get(t, 0) >= req
            for t, req in self.min_per_topic.items()
        )

    def _record_solution(self, total_intersections: int) -> None:
        if not self._meets_min_per_topic():
            return
        selected = [self.candidates[p.candidate_idx] for p in self.placed]
        penalty = compute_mix_penalty(selected, self.target)
        neg_quality = -sum(c.quality_score for c in selected)
        key = (penalty, neg_quality, -total_intersections)
        if self.best_key is None or key < self.best_key:
            self.best_key = key
            self.best_placements = list(self.placed)
            self.best_intersections = total_intersections
            self.nodes_since_best = 0

    def _dfs(self, intersections_so_far: int) -> bool:
        """Returns True if search should terminate early."""
        self.nodes += 1
        self.seed_nodes += 1
        if self.best_placements is not None:
            self.nodes_since_best += 1
            if self.nodes_since_best >= 600:
                return True

        if self.nodes >= self.max_nodes or time.monotonic() >= self.deadline:
            return True

        state = self._state_key()
        if state in self.visited_states:
            return False
        self.visited_states.add(state)

        if len(self.placed) == self.word_count:
            self._record_solution(intersections_so_far)
            return self.best_key is not None and self.best_key[0] == 0.0

        if self.seed_nodes >= self.seed_node_limit:
            return False

        # Quick feasibility check: are enough unused valid words left?
        remaining_needed = self.word_count - len(self.placed)
        if self.min_per_topic:
            min_slots_needed = 0
            for t, req in self.min_per_topic.items():
                short = req - self.topic_used.get(t, 0)
                if short > 0:
                    min_slots_needed += short
                    avail_t = sum(
                        1
                        for i, c in enumerate(self.candidates)
                        if i not in self.used_idx and c.topic == t and self._within_strict_caps(c)
                    )
                    if avail_t < short:
                        return False
            if min_slots_needed > remaining_needed:
                return False

        available = 0
        for i, c in enumerate(self.candidates):
            if i not in self.used_idx and self._within_strict_caps(c):
                available += 1
                if available >= remaining_needed:
                    break
        if available < remaining_needed:
            return False

        moves = self._valid_next_moves()
        if not moves:
            return False

        branch_cap = 20 if len(self.placed) <= 3 else 14
        for _, idx, direction, r0, c0 in moves[:branch_cap]:
            inter = self._can_place(self.candidates[idx].answer, direction, r0, c0)
            if inter <= 0:
                continue
            newly_filled = self._place(idx, direction, r0, c0)
            stop = self._dfs(intersections_so_far + inter)
            self._unplace(newly_filled)
            if stop:
                return True
            if self.seed_nodes >= self.seed_node_limit:
                return False
        return False

    def run(self) -> tuple[list[_RawPlacement] | None, int, int]:
        if len(self.candidates) < self.word_count:
            return None, 0, self.nodes

        seed_indices = sorted(
            [i for i, c in enumerate(self.candidates) if self._within_strict_caps(c)],
            key=self._candidate_priority,
        )

        # Try seeds centered on the floating canvas (origin, origin)
        for idx in seed_indices[:16]:
            if self.nodes >= self.max_nodes or time.monotonic() >= self.deadline:
                break
            word = self.candidates[idx].answer
            r0 = self.origin
            c0 = self.origin - len(word) // 2
            self.seed_nodes = 0
            newly_filled = self._place(idx, "across", r0, c0)
            stop = self._dfs(0)
            self._unplace(newly_filled)
            if stop and self.best_placements is not None:
                return self.best_placements, self.best_intersections, self.nodes

        return self.best_placements, self.best_intersections, self.nodes


def build_grid(
    candidates: Sequence[CandidateWord],
    *,
    target_mix: TargetMix | None = None,
    min_per_topic: dict[str, int] | None = None,
    allow_relaxed: bool = True,
    word_count: int = config.WORD_COUNT,
    grid_size: int = config.GRID_SIZE,
    max_nodes: int = 40_000,
    max_seconds: float = 4.0,
) -> GridSolution | None:
    """Build a valid connected 8-word 9x9 crossword grid, preferring target_mix."""
    pool = _dedupe_candidates(candidates)
    if len(pool) < word_count:
        return None

    total_nodes = 0
    # Pass 1: strict target mix caps (if a target mix was provided)
    if target_mix is not None and (target_mix.topic_counts or target_mix.hb_by_topic):
        strict = _GridSearch(
            candidates=pool,
            target=target_mix,
            strict_mix=True,
            word_count=word_count,
            size=grid_size,
            max_nodes=max_nodes // 2 if allow_relaxed else max_nodes,
            max_seconds=max_seconds * 0.5 if allow_relaxed else max_seconds,
            min_per_topic=min_per_topic,
        )
        raw, inter, nodes = strict.run()
        total_nodes += nodes
        if raw is not None:
            centered = _center_placements(raw, pool, size=grid_size)
            grid = _render_grid(centered, pool, size=grid_size)
            placed = assign_clue_numbers(centered, pool)
            errs = validate_grid(grid, placed, grid_size=grid_size, word_count=word_count)
            if errs:
                raise GridBuildError(f"Internal grid validation failed: {errs}")
            selected = [pool[p.candidate_idx] for p in centered]
            return GridSolution(
                grid=grid,
                words=placed,
                mix_penalty=compute_mix_penalty(selected, target_mix),
                intersections=inter,
                nodes_explored=total_nodes,
                relaxed_mix=False,
            )

    if not allow_relaxed:
        return None

    # Pass 2: relaxed mix (still optimizes toward target_mix and enforces min_per_topic if set)
    relaxed = _GridSearch(
        candidates=pool,
        target=target_mix,
        strict_mix=False,
        word_count=word_count,
        size=grid_size,
        max_nodes=max_nodes,
        max_seconds=max_seconds,
        min_per_topic=min_per_topic,
    )
    raw, inter, nodes = relaxed.run()
    total_nodes += nodes
    if raw is None:
        return None

    centered = _center_placements(raw, pool, size=grid_size)
    grid = _render_grid(centered, pool, size=grid_size)
    placed = assign_clue_numbers(centered, pool)
    errs = validate_grid(grid, placed, grid_size=grid_size, word_count=word_count)
    if errs:
        raise GridBuildError(f"Internal grid validation failed: {errs}")
    selected = [pool[p.candidate_idx] for p in centered]
    return GridSolution(
        grid=grid,
        words=placed,
        mix_penalty=compute_mix_penalty(selected, target_mix),
        intersections=inter,
        nodes_explored=total_nodes,
        relaxed_mix=target_mix is not None,
    )
