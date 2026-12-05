import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "weights"))

from scorecard import (  # noqa: E402  # ty: ignore[import-not-found]
    scorecard,
    shift_from_base,
)

CAPS = ["reasoning", "math", "IF", "agentic"]


def cells(**by_cap):
    return {c: by_cap.get(c, {}) for c in CAPS}


class ScorecardTest(unittest.TestCase):
    def test_ranks_the_true_teacher_in_each_labeled_cell(self):
        labels = {"s1": cells(reasoning={"beam": 250.0}, math={"large": 100.0})}
        scores = {
            "s1": cells(
                reasoning={"beam": 3.0, "large": 1.0, "muse": 2.0},
                math={"beam": 3.0, "large": 1.0, "muse": 2.0},
            )
        }
        card = scorecard(scores, labels, {"s1": "fam"})
        self.assertEqual(
            card["cells"],
            [
                {
                    "student": "s1",
                    "capability": "reasoning",
                    "true": ["beam"],
                    "rank": 1,
                    "top": "beam",
                },
                {
                    "student": "s1",
                    "capability": "math",
                    "true": ["large"],
                    "rank": 3,
                    "top": "beam",
                },
            ],
        )
        self.assertEqual((card["top1"], card["n_cells"]), (1, 2))

    def test_a_cell_with_two_teachers_takes_the_better_rank(self):
        labels = {"s1": cells(IF={"inkling": 250.0, "maverick": 100.0})}
        scores = {"s1": cells(IF={"inkling": 0.1, "maverick": 0.5, "beam": 0.9})}
        card = scorecard(scores, labels, {"s1": "fam"})
        self.assertEqual(card["cells"][0]["rank"], 2)
        self.assertEqual(card["cells"][0]["true"], ["inkling", "maverick"])

    def test_a_tie_with_the_true_teacher_counts_against_it(self):
        labels = {"s1": cells(math={"beam": 100.0})}
        scores = {"s1": cells(math={"beam": 0.0, "large": 0.0, "muse": -1.0})}
        card = scorecard(scores, labels, {"s1": "fam"})
        self.assertEqual(card["cells"][0]["rank"], 2)
        self.assertEqual(card["top1"], 0)

    def test_labeled_cells_without_scores_are_counted_as_missing(self):
        labels = {
            "s1": cells(math={"beam": 100.0}, IF={"ergo": 100.0}),
            "s2": cells(math={"beam": 100.0}),
        }
        scores = {"s1": cells(math={"beam": 1.0, "large": 0.0})}
        card = scorecard(scores, labels, {"s1": "fam", "s2": "fam"})
        self.assertEqual((card["n_cells"], card["n_missing"]), (1, 2))

    def test_auc_counts_empty_cells_of_distilled_students_as_negatives(self):
        # positives: 0.9; negatives: 0.1 (same cell), 0.95 and 0.2 (empty cell)
        labels = {"s1": cells(reasoning={"beam": 100.0})}
        scores = {
            "s1": cells(
                reasoning={"beam": 0.9, "large": 0.1},
                agentic={"beam": 0.95, "large": 0.2},
            )
        }
        card = scorecard(scores, labels, {"s1": "fam"})
        self.assertAlmostEqual(card["auc"], 2 / 3)

    def test_base_and_unscored_students_are_left_out(self):
        labels = {
            "base": cells(),
            "s1": cells(math={"beam": 100.0}),
            "s2": cells(math={"beam": 100.0}),
        }
        scores = {
            "base": cells(math={"beam": 9.0, "large": 0.0}),
            "s1": cells(math={"beam": 1.0, "large": 0.0}),
        }
        fam = {"base": "fam", "s1": "fam", "s2": "fam"}
        card = scorecard(scores, labels, fam)
        self.assertEqual([c["student"] for c in card["cells"]], ["s1"])
        self.assertEqual(card["auc"], 1.0)

    def test_centring_removes_a_shift_the_family_shares(self):
        # Every student of the family leans to "large"; only s1 leans to beam more
        # than its siblings do. A second family must not enter the first one's mean.
        labels = {"s1": cells(math={"beam": 100.0})}
        scores = {
            "s1": cells(math={"beam": 2.0, "large": 5.0}),
            "s2": cells(math={"beam": 0.0, "large": 5.0}),
            "s3": cells(math={"beam": 1.0, "large": 5.0}),
            "other": cells(math={"beam": 100.0, "large": 0.0}),
        }
        fam = {"s1": "fam", "s2": "fam", "s3": "fam", "other": "fam2"}
        self.assertEqual(scorecard(scores, labels, fam)["cells"][0]["rank"], 2)
        centred = scorecard(scores, labels, fam, centre=True)
        self.assertEqual(centred["cells"][0]["rank"], 1)


class ShiftFromBaseTest(unittest.TestCase):
    def test_averages_student_minus_base_over_shared_prompts(self):
        def row(pid, teacher, value, cap="math"):
            return {
                "prompt_id": pid,
                "teacher": teacher,
                "capability": cap,
                "mean": value,
            }

        student = [
            row("m0", "beam", -1.0),
            row("m1", "beam", -2.0),
            row("m2", "beam", -9.0),  # the base never scored m2
            row("r0", "large", -3.0, "reasoning"),
        ]
        base = [
            row("m0", "beam", -2.0),
            row("m1", "beam", -2.5),
            row("r0", "large", -1.0, "reasoning"),
        ]
        self.assertEqual(
            shift_from_base(student, base, "mean"),
            {"math": {"beam": 0.75}, "reasoning": {"large": -2.0}},
        )

    def test_repeated_rows_for_a_prompt_are_averaged_before_pairing(self):
        def row(value):
            return {
                "prompt_id": "m0",
                "teacher": "beam",
                "capability": "math",
                "mean": value,
            }

        shift = shift_from_base([row(1.0), row(3.0)], [row(0.0), row(10.0)], "mean")
        self.assertEqual(shift, {"math": {"beam": -3.0}})

    def test_rows_without_the_metric_are_skipped(self):
        student = [
            {"prompt_id": "m0", "teacher": "beam", "capability": "math"},
            {
                "prompt_id": "m1",
                "teacher": "beam",
                "capability": "math",
                "think_mean": -1.0,
            },
        ]
        base = [
            {
                "prompt_id": "m0",
                "teacher": "beam",
                "capability": "math",
                "think_mean": -5.0,
            },
            {
                "prompt_id": "m1",
                "teacher": "beam",
                "capability": "math",
                "think_mean": -3.0,
            },
        ]
        self.assertEqual(
            shift_from_base(student, base, "think_mean"), {"math": {"beam": 2.0}}
        )


if __name__ == "__main__":
    unittest.main()
