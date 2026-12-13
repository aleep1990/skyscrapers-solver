"""Tests for the Skyscrapers solver/generator."""

import time
import unittest

from skyscrapers import (
    Puzzle,
    Solver,
    check_solution,
    clues_for,
    count_solutions,
    format_puzzle,
    generate,
    parse,
    random_latin_square,
    solve,
    visible,
)
import random

KNOWN = """\
4
3 2 1 2
2 3 2 1
2 2 1 4
2 2 4 1
"""
KNOWN_SOLUTION = ((2, 1, 4, 3), (3, 4, 1, 2), (4, 3, 2, 1), (1, 2, 3, 4))


class TestVisible(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(visible([1, 2, 3, 4]), 4)
        self.assertEqual(visible([4, 3, 2, 1]), 1)
        self.assertEqual(visible([2, 1, 4, 3]), 2)
        self.assertEqual(visible([3, 1, 2]), 1)
        self.assertEqual(visible([1]), 1)


class TestParse(unittest.TestCase):
    def test_round_trip(self):
        puzzle = parse(KNOWN)
        self.assertEqual(puzzle.n, 4)
        self.assertEqual(puzzle.top, (3, 2, 1, 2))
        self.assertEqual(puzzle.right, (2, 2, 4, 1))

    def test_compact_string(self):
        puzzle = parse("4;3,2,1,2;2,3,2,1;2,2,1,4;2,2,4,1")
        self.assertEqual(puzzle, parse(KNOWN))

    def test_givens(self):
        puzzle = parse(KNOWN + "2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n")
        self.assertEqual(puzzle.givens[0][0], 2)
        self.assertEqual(solve(puzzle), KNOWN_SOLUTION)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            parse("")
        with self.assertRaises(ValueError):
            parse("4 1 2 3")  # too few clues
        with self.assertRaises(ValueError):
            parse("3 " + "1 " * 12)  # N below supported range
        with self.assertRaises(ValueError):
            parse("8 " + "1 " * 32)  # N above supported range
        with self.assertRaises(ValueError):
            parse("4 " + "9 " * 16)  # clue out of range
        with self.assertRaises(ValueError):
            parse("four 1 2 3")


class TestSolve(unittest.TestCase):
    def test_known_puzzle(self):
        puzzle = parse(KNOWN)
        solution = solve(puzzle)
        self.assertEqual(solution, KNOWN_SOLUTION)
        self.assertTrue(check_solution(puzzle, solution))

    def test_known_puzzle_unique(self):
        self.assertEqual(count_solutions(parse(KNOWN), cap=2), 1)

    def test_unsolvable_contradictory_clues(self):
        # Left clue 4 forces row 0 to be 1 2 3 4, right clue 4
        # forces it to be 4 3 2 1.  Contradiction.
        puzzle = Puzzle(4, (0, 0, 0, 0), (0, 0, 0, 0),
                        (4, 0, 0, 0), (4, 0, 0, 0))
        self.assertIsNone(solve(puzzle))
        self.assertEqual(count_solutions(puzzle), 0)

    def test_unsolvable_given(self):
        # Given 4 at (0,0) contradicts top clue 4 (column 1 2 3 4).
        givens = ((4, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0))
        puzzle = Puzzle(4, (4, 0, 0, 0), (0, 0, 0, 0),
                        (0, 0, 0, 0), (0, 0, 0, 0), givens)
        self.assertIsNone(solve(puzzle))

    def test_no_clues_counts_latin_squares_capped(self):
        puzzle = Puzzle(4, (0,) * 4, (0,) * 4, (0,) * 4, (0,) * 4)
        self.assertEqual(count_solutions(puzzle, cap=10), 10)

    def test_full_clues_from_grid(self):
        for n in (4, 5, 6, 7):
            rng = random.Random(1000 + n)
            grid = random_latin_square(n, rng)
            puzzle = clues_for(grid)
            solution = solve(puzzle)
            self.assertIsNotNone(solution)
            self.assertTrue(check_solution(puzzle, solution))

    def test_clue_one_and_n_patterns(self):
        # Column 0 must be 4,3,2,1 (top 1, bottom 4) and row 3 must
        # be 1,2,3,4 (left 4).  Consistent, e.g. KNOWN_SOLUTION.
        puzzle = Puzzle(4, (1, 0, 0, 0), (4, 0, 0, 0),
                        (0, 0, 0, 4), (0, 0, 0, 0))
        solution = solve(puzzle)
        self.assertIsNotNone(solution)
        self.assertTrue(check_solution(puzzle, solution))
        self.assertEqual([solution[r][0] for r in range(4)], [4, 3, 2, 1])
        self.assertEqual(solution[3], (1, 2, 3, 4))


class TestGenerate(unittest.TestCase):
    def test_generated_unique_and_consistent(self):
        for n, seed in ((4, 1), (4, 2), (5, 3), (5, 4)):
            puzzle, solution = generate(n, seed=seed)
            self.assertTrue(check_solution(puzzle, solution))
            self.assertEqual(count_solutions(puzzle, cap=2), 1)
            self.assertEqual(solve(puzzle), solution)
            # At least some clues must have been removed.
            self.assertIn(0, puzzle.clues())

    def test_generated_deterministic(self):
        first, _ = generate(5, seed=42)
        second, _ = generate(5, seed=42)
        self.assertEqual(first, second)

    def test_generate_rejects_large(self):
        with self.assertRaises(ValueError):
            generate(6, seed=1)


class TestPerformance(unittest.TestCase):
    def test_n6_n7_full_clues_fast(self):
        for n in (6, 7):
            rng = random.Random(777 + n)
            puzzle = clues_for(random_latin_square(n, rng))
            start = time.perf_counter()
            solution = solve(puzzle)
            elapsed = time.perf_counter() - start
            self.assertIsNotNone(solution)
            self.assertTrue(check_solution(puzzle, solution))
            self.assertLess(elapsed, 5.0, f"N={n} took {elapsed:.2f}s")

    def test_solver_nodes_reported(self):
        solver = Solver(parse(KNOWN))
        solver.solve(limit=1)
        self.assertGreater(solver.nodes, 0)


class TestFormat(unittest.TestCase):
    def test_format_contains_solution(self):
        puzzle = parse(KNOWN)
        text = format_puzzle(puzzle, KNOWN_SOLUTION)
        self.assertIn("2 1 4 3", text)
        self.assertIn("3 2 1 2", text)


if __name__ == "__main__":
    unittest.main()
