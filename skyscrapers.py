"""Skyscrapers puzzle solver and generator (pure Python, stdlib only).

A Skyscrapers puzzle is an N x N grid filled with building heights
1..N so that every row and column contains each height exactly once
(a Latin square).  A clue on an edge says how many buildings are
visible from that side: a taller building hides every shorter one
behind it.  A clue of 0 means "no clue given".  Some cells may also
be pre-filled (givens).

Solving strategy
----------------
* Row permutations: every permutation of 1..N is precomputed once and
  grouped by its (visible-from-left, visible-from-right) pair, so a
  row's candidate list is a table lookup filtered by its givens.
* Arc consistency: row candidates are pruned against column
  permutations (and vice versa) to a fixed point before search.
* Column propagation: a candidate row is only compatible if none of
  its heights already appears in the corresponding column, and the
  partial columns must still be able to satisfy their top/bottom
  clues (visibility bounds from the assigned prefix/suffix, plus the
  forced patterns for clue 1 and clue N).
* Search: depth-first, always branching on the unassigned row with
  the fewest compatible candidates (MRV).

The generator builds a random Latin square, derives the full clue
set, then removes clues one at a time (in seeded random order)
whenever the puzzle still has a unique solution.
"""

from __future__ import annotations

import argparse
import itertools
import random
import statistics
import sys
import time
from dataclasses import dataclass, field

MIN_N = 4
MAX_N = 7


def visible(seq) -> int:
    """Number of buildings visible looking along ``seq``."""
    count = 0
    tallest = 0
    for height in seq:
        if height > tallest:
            tallest = height
            count += 1
    return count


@dataclass(frozen=True)
class Puzzle:
    """An immutable Skyscrapers puzzle.

    ``top``/``bottom``/``left``/``right`` are tuples of N clues each
    (0 = no clue).  ``givens`` is a tuple of N rows of N ints
    (0 = empty cell).
    """

    n: int
    top: tuple
    bottom: tuple
    left: tuple
    right: tuple
    givens: tuple = field(default=())

    def __post_init__(self):
        n = self.n
        if not MIN_N <= n <= MAX_N:
            raise ValueError(f"grid size must be {MIN_N}..{MAX_N}, got {n}")
        for name in ("top", "bottom", "left", "right"):
            clues = getattr(self, name)
            if len(clues) != n:
                raise ValueError(f"{name} must have {n} clues")
            for clue in clues:
                if not 0 <= clue <= n:
                    raise ValueError(f"clue {clue} out of range 0..{n}")
        givens = self.givens or tuple(tuple(0 for _ in range(n))
                                       for _ in range(n))
        if len(givens) != n or any(len(row) != n for row in givens):
            raise ValueError(f"givens must be {n} rows of {n} cells")
        for row in givens:
            seen = [v for v in row if v]
            if len(seen) != len(set(seen)):
                raise ValueError("duplicate given in a row")
            if any(not 0 <= v <= n for v in row):
                raise ValueError(f"given out of range 0..{n}")
        for c in range(n):
            seen = [givens[r][c] for r in range(n) if givens[r][c]]
            if len(seen) != len(set(seen)):
                raise ValueError("duplicate given in a column")
        object.__setattr__(self, "givens", givens)

    def clues(self):
        return self.top + self.bottom + self.left + self.right

    def with_clue(self, side: int, index: int, value: int) -> "Puzzle":
        """Copy with one clue changed.  side: 0 top, 1 bottom, 2 left, 3 right."""
        sides = [list(self.top), list(self.bottom),
                 list(self.left), list(self.right)]
        sides[side][index] = value
        return Puzzle(self.n, *(tuple(s) for s in sides), self.givens)


def parse(text: str) -> Puzzle:
    """Parse a puzzle from whitespace/comma/semicolon separated ints.

    Format: ``N`` followed by 4N clues (top, bottom, left, right),
    optionally followed by N*N givens (0 = empty).  Example::

        4
        3 2 1 2
        2 3 2 1
        2 2 1 4
        2 2 4 1
    """
    tokens = text.replace(",", " ").replace(";", " ").split()
    try:
        numbers = [int(t) for t in tokens]
    except ValueError as exc:
        raise ValueError(f"non-integer token in puzzle text: {exc}") from exc
    if not numbers:
        raise ValueError("empty puzzle text")
    n = numbers[0]
    rest = numbers[1:]
    if len(rest) == 4 * n:
        clue_numbers, given_numbers = rest, []
    elif len(rest) == 4 * n + n * n:
        clue_numbers, given_numbers = rest[:4 * n], rest[4 * n:]
    else:
        raise ValueError(
            f"expected {4 * n} clues (optionally + {n * n} givens) "
            f"for N={n}, got {len(rest)} numbers")
    sides = [tuple(clue_numbers[i * n:(i + 1) * n]) for i in range(4)]
    givens = tuple(tuple(given_numbers[r * n:(r + 1) * n])
                   for r in range(n)) if given_numbers else ()
    return Puzzle(n, *sides, givens)


def format_puzzle(puzzle: Puzzle, solution=None) -> str:
    """Render clues (and optionally a solution grid) as text."""
    n = puzzle.n
    grid = solution if solution is not None else puzzle.givens
    lines = ["   " + " ".join(str(c) if c else "." for c in puzzle.top)]
    for r in range(n):
        left = str(puzzle.left[r]) if puzzle.left[r] else "."
        right = str(puzzle.right[r]) if puzzle.right[r] else "."
        cells = " ".join(str(v) if v else "." for v in grid[r])
        lines.append(f"{left}  {cells}  {right}")
    lines.append("   " + " ".join(str(c) if c else "." for c in puzzle.bottom))
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------

_PERM_CACHE: dict = {}


def _row_permutations(n: int):
    """All permutations of 1..n grouped by (visible-left, visible-right)."""
    if n not in _PERM_CACHE:
        groups: dict = {}
        for perm in itertools.permutations(range(1, n + 1)):
            key = (visible(perm), visible(reversed(perm)))
            groups.setdefault(key, []).append(perm)
        _PERM_CACHE[n] = groups
    return _PERM_CACHE[n]


class Solver:
    """Exact solver with MRV search over row permutations."""

    def __init__(self, puzzle: Puzzle):
        self.puzzle = puzzle
        self.n = puzzle.n
        self.nodes = 0
        groups = _row_permutations(self.n)
        self.row_candidates = []
        for r in range(self.n):
            left, right = puzzle.left[r], puzzle.right[r]
            cands = []
            for (vl, vr), perms in groups.items():
                if left and vl != left:
                    continue
                if right and vr != right:
                    continue
                cands.extend(perms)
            givens = puzzle.givens[r]
            if any(givens):
                cands = [p for p in cands
                         if all(g == 0 or p[c] == g
                                for c, g in enumerate(givens))]
            self.row_candidates.append(cands)
        self._arc_consistency()

    def _arc_consistency(self):
        """Prune row candidates against column permutations (and back).

        A height can sit in cell (r, c) only if some row candidate
        for r and some column candidate for c both place it there.
        Iterating this to a fixed point removes most candidates on
        larger grids before search starts.
        """
        n = self.n
        groups = _row_permutations(n)
        col_candidates = []
        for c in range(n):
            top, bottom = self.puzzle.top[c], self.puzzle.bottom[c]
            cands = []
            for (vt, vb), perms in groups.items():
                if top and vt != top:
                    continue
                if bottom and vb != bottom:
                    continue
                cands.extend(perms)
            givens = [self.puzzle.givens[r][c] for r in range(n)]
            if any(givens):
                cands = [p for p in cands
                         if all(g == 0 or p[r] == g
                                for r, g in enumerate(givens))]
            col_candidates.append(cands)

        changed = True
        while changed:
            changed = False
            # Values each column can still take at each row.
            col_values = [[{p[r] for p in col_candidates[c]}
                           for r in range(n)] for c in range(n)]
            for r in range(n):
                kept = [p for p in self.row_candidates[r]
                        if all(p[c] in col_values[c][r] for c in range(n))]
                if len(kept) != len(self.row_candidates[r]):
                    self.row_candidates[r] = kept
                    changed = True
            # Values each row can still take at each column.
            row_values = [[{p[c] for p in self.row_candidates[r]}
                           for c in range(n)] for r in range(n)]
            for c in range(n):
                kept = [p for p in col_candidates[c]
                        if all(p[r] in row_values[r][c] for r in range(n))]
                if len(kept) != len(col_candidates[c]):
                    col_candidates[c] = kept
                    changed = True
        self.col_candidates = col_candidates

    # -- column clue feasibility -------------------------------------------

    def _column_feasible(self, grid, assigned, col: int) -> bool:
        """Can column ``col`` still satisfy its top/bottom clues?"""
        n = self.n
        column = [grid[r][col] if assigned[r] else 0 for r in range(n)]
        for clue, cells in ((self.puzzle.top[col], column),
                            (self.puzzle.bottom[col], column[::-1])):
            if not clue:
                continue
            if clue == 1:
                # Tallest building must be first; if N is placed
                # anywhere else the clue is already broken.
                if cells[0] not in (0, n):
                    return False
                if any(v == n for v in cells[1:]):
                    return False
                continue
            if clue == n:
                # Strictly increasing from this side.
                for i, v in enumerate(cells):
                    if v and v != i + 1:
                        return False
                continue
            # Scan the assigned prefix from this side.
            count = 0
            tallest = 0
            prefix = 0
            for v in cells:
                if v == 0:
                    break
                prefix += 1
                if v > tallest:
                    tallest = v
                    count += 1
            if tallest == n:
                if count != clue:
                    return False
                continue
            if count > clue:
                return False
            # The tallest building is still to come, so at least one
            # more building will become visible.
            if count + 1 > clue:
                return False
            # Upper bound: each further visible building needs a new
            # record height above ``tallest``.  Such a height is
            # either already placed beyond the prefix (it may become
            # a record) or still unused (it needs a gap to land in).
            used = {v for v in cells if v}
            placed_records = sum(1 for v in cells[prefix:] if v > tallest)
            unused_records = sum(1 for h in range(tallest + 1, n + 1)
                                 if h not in used)
            gaps = sum(1 for v in cells[prefix:] if v == 0)
            if count + placed_records + min(unused_records, gaps) < clue:
                return False
        return True

    # -- search -------------------------------------------------------------

    def solve(self, limit: int = 1):
        """Return up to ``limit`` solutions (each a tuple of row tuples)."""
        n = self.n
        solutions = []
        grid = [None] * n
        assigned = [False] * n
        col_used = [0] * n  # bitmask of heights used per column
        self.nodes = 0

        def compatible(r):
            out = []
            for perm in self.row_candidates[r]:
                if all(not (col_used[c] >> perm[c]) & 1 for c in range(n)):
                    out.append(perm)
            return out

        def search(done: int):
            if len(solutions) >= limit:
                return
            if done == n:
                solutions.append(tuple(grid))
                return
            self.nodes += 1
            # MRV: unassigned row with fewest compatible candidates.
            best_row, best_cands = -1, None
            for r in range(n):
                if assigned[r]:
                    continue
                cands = compatible(r)
                if not cands:
                    return
                if best_cands is None or len(cands) < len(best_cands):
                    best_row, best_cands = r, cands
                    if len(cands) == 1:
                        break
            r = best_row
            for perm in best_cands:
                grid[r] = perm
                assigned[r] = True
                for c in range(n):
                    col_used[c] |= 1 << perm[c]
                if all(self._column_feasible(grid, assigned, c)
                       for c in range(n)):
                    search(done + 1)
                for c in range(n):
                    col_used[c] &= ~(1 << perm[c])
                assigned[r] = False
                grid[r] = None
                if len(solutions) >= limit:
                    return

        if all(self.row_candidates):
            search(0)
        return solutions

    def count(self, cap: int = 2) -> int:
        """Number of solutions, stopping early at ``cap``."""
        return len(self.solve(limit=cap))


def solve(puzzle: Puzzle):
    """First solution as a tuple of rows, or None if unsolvable."""
    solutions = Solver(puzzle).solve(limit=1)
    return solutions[0] if solutions else None


def count_solutions(puzzle: Puzzle, cap: int = 2) -> int:
    return Solver(puzzle).count(cap=cap)


def check_solution(puzzle: Puzzle, grid) -> bool:
    """Verify a grid against every clue and given."""
    n = puzzle.n
    want = set(range(1, n + 1))
    for r in range(n):
        if set(grid[r]) != want:
            return False
        if puzzle.left[r] and visible(grid[r]) != puzzle.left[r]:
            return False
        if puzzle.right[r] and visible(reversed(grid[r])) != puzzle.right[r]:
            return False
        for c in range(n):
            if puzzle.givens[r][c] and grid[r][c] != puzzle.givens[r][c]:
                return False
    for c in range(n):
        column = [grid[r][c] for r in range(n)]
        if set(column) != want:
            return False
        if puzzle.top[c] and visible(column) != puzzle.top[c]:
            return False
        if puzzle.bottom[c] and visible(reversed(column)) != puzzle.bottom[c]:
            return False
    return True


# --------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------

def random_latin_square(n: int, rng: random.Random):
    """Random Latin square via shuffled row-permutation backtracking."""
    perms = [p for group in _row_permutations(n).values() for p in group]
    rng.shuffle(perms)
    grid = []
    col_used = [0] * n

    def place(r: int) -> bool:
        if r == n:
            return True
        for perm in perms:
            if all(not (col_used[c] >> perm[c]) & 1 for c in range(n)):
                grid.append(perm)
                for c in range(n):
                    col_used[c] |= 1 << perm[c]
                if place(r + 1):
                    return True
                for c in range(n):
                    col_used[c] &= ~(1 << perm[c])
                grid.pop()
        return False

    place(0)
    return tuple(grid)


def clues_for(grid) -> Puzzle:
    """Puzzle with the full clue set derived from a solution grid."""
    n = len(grid)
    top = tuple(visible(grid[r][c] for r in range(n)) for c in range(n))
    bottom = tuple(visible(grid[r][c] for r in reversed(range(n)))
                   for c in range(n))
    left = tuple(visible(row) for row in grid)
    right = tuple(visible(reversed(row)) for row in grid)
    return Puzzle(n, top, bottom, left, right)


def generate(n: int, seed=None):
    """Generate a puzzle with a unique solution.

    Returns ``(puzzle, solution)``.  Clues are removed greedily in
    seeded random order while uniqueness holds, so the result is
    locally minimal (no single remaining clue can be dropped).
    """
    if n not in (4, 5):
        raise ValueError("generation is supported for N=4 and N=5")
    rng = random.Random(seed)
    solution = random_latin_square(n, rng)
    puzzle = clues_for(solution)
    order = [(side, i) for side in range(4) for i in range(n)]
    rng.shuffle(order)
    for side, i in order:
        trial = puzzle.with_clue(side, i, 0)
        if count_solutions(trial, cap=2) == 1:
            puzzle = trial
    return puzzle, solution


# --------------------------------------------------------------------------
# Benchmark + CLI
# --------------------------------------------------------------------------

def benchmark(sizes=(4, 5, 6, 7), per_size=5, seed=12345):
    """Median solve time per size on generated-style puzzles.

    N=4/5 use generated unique-solution puzzles.  For N=6/7 (where
    clue removal is not offered) the full clue set of a random Latin
    square is used, which is the easier end of the spectrum; the
    README says so explicitly.
    """
    rows = []
    for n in sizes:
        times = []
        nodes = []
        for i in range(per_size):
            if n in (4, 5):
                puzzle, _ = generate(n, seed=seed + 100 * n + i)
            else:
                rng = random.Random(seed + 100 * n + i)
                puzzle = clues_for(random_latin_square(n, rng))
            solver = Solver(puzzle)
            start = time.perf_counter()
            solutions = solver.solve(limit=1)
            times.append(time.perf_counter() - start)
            nodes.append(solver.nodes)
            assert solutions and check_solution(puzzle, solutions[0])
        rows.append((n, statistics.median(times), statistics.median(nodes)))
    return rows


SAMPLE = """\
4
3 2 1 2
2 3 2 1
2 2 1 4
2 2 4 1
"""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Solve or generate Skyscrapers puzzles.")
    parser.add_argument("source", nargs="?",
                        help="puzzle file, '-' for stdin, or a clue string "
                             "like '4;3,2,1,2;2,3,2,1;2,2,1,4;2,2,4,1'")
    parser.add_argument("--count", action="store_true",
                        help="count solutions (capped at --cap)")
    parser.add_argument("--cap", type=int, default=100,
                        help="stop counting at this many solutions")
    parser.add_argument("--generate", type=int, metavar="N",
                        help="generate a unique-solution puzzle of size N (4 or 5)")
    parser.add_argument("--seed", type=int, default=None,
                        help="seed for --generate / --benchmark")
    parser.add_argument("--benchmark", action="store_true",
                        help="run the solve-time benchmark")
    args = parser.parse_args(argv)

    if args.benchmark:
        print(f"{'N':>3} {'median solve':>14} {'median nodes':>13}")
        for n, seconds, nodes in benchmark(seed=args.seed or 12345):
            print(f"{n:>3} {seconds * 1000:>11.2f} ms {nodes:>13.0f}")
        return 0

    if args.generate:
        puzzle, solution = generate(args.generate, seed=args.seed)
        print(format_puzzle(puzzle))
        print()
        print("solution:")
        print(format_puzzle(puzzle, solution))
        return 0

    if args.source is None:
        text = SAMPLE
    elif args.source == "-":
        text = sys.stdin.read()
    else:
        try:
            with open(args.source, encoding="utf-8") as handle:
                text = handle.read()
        except OSError:
            text = args.source  # treat as an inline clue string
    try:
        puzzle = parse(text)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.count:
        count = count_solutions(puzzle, cap=args.cap)
        suffix = f" (capped at {args.cap})" if count >= args.cap else ""
        print(f"{count} solution(s){suffix}")
        return 0

    solution = solve(puzzle)
    if solution is None:
        print("no solution")
        return 1
    print(format_puzzle(puzzle, solution))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
