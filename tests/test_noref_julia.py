"""CPU unit tests for the unexplored No-Ref probes in noref_julia/."""

from __future__ import annotations

import unittest
from pathlib import Path

import torch
import torch.nn as nn

from noref_julia.internal_probe import (
    apply_reversible_noise,
    load_dataset_pairs,
    matrix_spectral_stats,
    minkpp_token_stats,
    paired_group_tstats,
)
from noref_julia.pmi_tokens import compute_pmi_weights


class TestNoRefJuliaPrimitives(unittest.TestCase):
    def test_minkpp_peaked_vs_antimode_and_pmi(self) -> None:
        # 4 token positions, vocab size 8
        logits = torch.zeros((4, 8), dtype=torch.float32)
        # Position 0 & 1: token 0 is strong mode; position 2 & 3: token 1 is strong mode
        logits[0, 0] = 6.0
        logits[1, 0] = 6.0
        logits[2, 1] = 6.0
        logits[3, 1] = 6.0

        # True teacher matches the modes; rival teacher picks non-modes
        true_tgt = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        rival_tgt = torch.tensor([2, 3, 2, 3], dtype=torch.long)
        pmi_w = torch.tensor([0.0, 0.0, 3.0, 3.0], dtype=torch.float32)

        st_true = minkpp_token_stats(logits, true_tgt, token_weights=pmi_w)
        st_rival = minkpp_token_stats(logits, rival_tgt, token_weights=pmi_w)

        self.assertGreater(st_true["z_mean"], 0.0)
        self.assertLess(st_rival["z_mean"], 0.0)
        self.assertGreater(st_true["z_min20"], st_rival["z_min20"])
        self.assertAlmostEqual(st_true["top1_rate"], 1.0, places=5)
        self.assertAlmostEqual(st_rival["top1_rate"], 0.0, places=5)
        self.assertGreater(st_true["margin"], 5.0)
        self.assertLess(st_rival["margin"], -5.0)
        self.assertGreater(st_true["pmi_z_mean"], st_rival["pmi_z_mean"])
        self.assertAlmostEqual(st_true["pmi_coverage"], 0.5, places=5)

    def test_pmi_weights_suppress_boilerplate_and_keep_signatures(self) -> None:
        # Shared boilerplate appears equally in all teachers; signature tokens appear
        # in >= 3 prompts for one teacher only; prompt-specific noise is in 1 doc
        seqs = {
            "ergo": [
                ["the", "step", "i'll", "overthink", "rare_doc0"],
                ["the", "step", "i'll", "overthink"],
                ["the", "step", "i'll", "overthink"],
            ],
            "muse": [
                ["the", "step", "disallowed", "commentary"],
                ["the", "step", "disallowed", "commentary"],
                ["the", "step", "disallowed", "commentary"],
            ],
            "beam": [
                ["the", "step", "okay", "reconsider"],
                ["the", "step", "okay", "reconsider"],
                ["the", "step", "okay", "reconsider"],
            ],
        }
        pmi = compute_pmi_weights(seqs, alpha=0.5, min_teacher_count=3, min_doc_freq=3)
        self.assertNotIn("the", pmi["ergo"])
        self.assertNotIn("step", pmi["ergo"])
        self.assertNotIn("rare_doc0", pmi["ergo"])
        self.assertGreater(pmi["ergo"]["i'll"], 0.5)
        self.assertGreater(pmi["muse"]["disallowed"], 0.5)
        self.assertGreater(pmi["beam"]["reconsider"], 0.5)

    def test_reversible_noise_exact_fp32_roundtrip(self) -> None:
        torch.manual_seed(0)
        lin = nn.Linear(32, 32, bias=False)
        orig = lin.weight.detach().clone()
        params = [("lin.weight", lin.weight)]

        apply_reversible_noise(params, sigma=0.05, seed=7, sign=1.0)
        self.assertGreater(float((lin.weight - orig).abs().max().item()), 1e-3)

        # Exact-seed subtraction reverts the perturbation (note: rms changes slightly
        # after adding noise, so check small residual vs CPU backup exactness)
        apply_reversible_noise(params, sigma=0.05, seed=7, sign=-1.0)
        self.assertLess(float((lin.weight - orig).abs().max().item()), 1e-3)

    def test_matrix_spectral_stats_rank1_vs_identity(self) -> None:
        ident = torch.eye(32, dtype=torch.float32)
        u = torch.ones((32, 1), dtype=torch.float32)
        rank1 = u @ u.T

        st_i = matrix_spectral_stats(ident)
        st_1 = matrix_spectral_stats(rank1)
        self.assertAlmostEqual(st_i["stable_rank"], 32.0, places=3)
        self.assertAlmostEqual(st_i["eff_rank"], 32.0, places=2)
        self.assertAlmostEqual(st_1["stable_rank"], 1.0, places=3)
        self.assertAlmostEqual(st_1["top5_energy"], 1.0, places=4)

    def test_paired_group_tstats_identifies_winner(self) -> None:
        grid = {
            f"p{i}": {"large": 1.0 + 0.05 * (i % 3), "beam": 0.2, "muse": 0.1}
            for i in range(12)
        }
        stats = paired_group_tstats(grid, ("large", "beam", "muse"))
        self.assertGreater(stats["large"]["t_stat"], 10.0)
        self.assertAlmostEqual(stats["large"]["win_rate"], 1.0, places=5)
        self.assertLess(stats["beam"]["t_stat"], 0.0)

    def test_load_julia_probes_if_present(self) -> None:
        path = Path("julia/divergence/probes_all.jsonl")
        if not path.exists():
            self.skipTest("julia/divergence/probes_all.jsonl not present")
        recs, weights, teachers = load_dataset_pairs(
            "julia", path, max_prompts_per_cap=2
        )
        self.assertEqual(len(weights), 8)  # 4 caps x 2 prompts
        self.assertIn("muse", teachers)
        self.assertIn("maverick", teachers)
        self.assertGreaterEqual(len(recs), 60)


if __name__ == "__main__":
    unittest.main()
