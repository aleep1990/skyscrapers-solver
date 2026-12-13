# Skyscrapers Solver

Solve and generate Skyscrapers puzzles (sizes 4×4 to 7×7) in pure
Python, standard library only.

In a Skyscrapers puzzle the grid holds building heights `1..N`, each
height exactly once per row and column. A clue on an edge says how
many buildings are visible from that side — a taller building hides
every shorter one behind it. A clue of `0` means no clue. Cells may
also be pre-filled (givens).

## How it works

- **Row permutations**: every permutation of `1..N` is precomputed
  once and grouped by its (visible-from-left, visible-from-right)
  pair, so each row's candidate list is a table lookup filtered by
  its givens.
- **Arc consistency**: the same is done for columns. A height can sit
  in a cell only if some surviving row candidate *and* some
  surviving column candidate both place it there; iterating this to
  a fixed point prunes most candidates before search starts (on 7×7
  it cuts typical row candidate lists from ~500 to tens).
- **Column clue bounds**: during search, each partial column must
  still be able to reach its top/bottom clue — visibility counted
  over the assigned prefix, plus bounds on how many further records
  the remaining heights can still produce, plus the forced patterns
  for clue `1` (tallest first) and clue `N` (strictly increasing).
- **Search**: depth-first over rows, always branching on the
  unassigned row with the fewest compatible candidates (MRV).
  Counting solutions stops at a configurable cap, which is what the
  uniqueness check uses.
- **Generator** (N=4, 5): builds a random Latin square, derives the
  full clue set, then removes clues one at a time in seeded random
  order whenever the puzzle still has a unique solution. The result
  is locally minimal — no single remaining clue can be dropped.

## Usage

Puzzle text format: `N`, then 4N clues in the order top, bottom,
left, right, optionally followed by N² givens (`0` = empty).
Separators can be whitespace, commas, or semicolons.

```console
$ python3 skyscrapers.py
   3 2 1 2
2  2 1 4 3  2
2  3 4 1 2  2
1  4 3 2 1  4
4  1 2 3 4  1
   2 3 2 1

$ python3 skyscrapers.py "4;3,2,1,2;2,3,2,1;2,2,1,4;2,2,4,1" --count
1 solution(s)

$ python3 skyscrapers.py puzzle.txt     # or '-' for stdin
$ python3 skyscrapers.py --generate 5 --seed 7
$ python3 skyscrapers.py --benchmark
```

As a library:

```python
from skyscrapers import parse, solve, count_solutions, generate

puzzle = parse("4;3,2,1,2;2,3,2,1;2,2,1,4;2,2,4,1")
print(solve(puzzle))                 # ((2, 1, 4, 3), ...)
print(count_solutions(puzzle, cap=2))  # 1
puzzle, solution = generate(5, seed=42)
```

## Benchmark

Median of 5 puzzles per size (`--benchmark`, seed 12345). N=4 and
N=5 use generated unique-solution puzzles with clues removed; N=6
and N=7 use the full clue set of a random Latin square, which is
the easier end of the spectrum — sparse-clue 7×7 puzzles are not
benchmarked and can take much longer.

| N | median solve | median search nodes |
|---|--------------|---------------------|
| 4 | 0.05 ms      | 4                   |
| 5 | 0.15 ms      | 5                   |
| 6 | 0.24 ms      | 6                   |
| 7 | 31.45 ms     | 233                 |

## Tests

```console
$ python3 -m unittest
```

18 tests: visibility counting, parsing (including givens and bad
input), a known puzzle and its uniqueness, unsolvable detection,
solution counting with a cap, full-clue grids for every size 4–7,
generated puzzles (unique, consistent, deterministic per seed), and
N=6/7 performance sanity.

## License

MIT
