"""Single-direction Swiss ablation: run with python tests/test_single_direction.py."""

import os
import sys
import unittest

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evolverank import tournaments as T
from evolverank.config import RunConfig
from evolverank.ranker import rank, validate_config
from evolverank.cli import build_parser as rank_parser
from evolverank.simulate_cli import build_parser as simulation_parser


class RecordingClassifier:
    """Deliberately order-biased: always favours the first input, even reversed."""

    def __init__(self, probability=0.9):
        self.probability = probability
        self.calls = []

    def predict_proba(self, X):
        self.calls.append(X.copy())
        p = np.full(len(X), self.probability)
        return np.column_stack([1 - p, p])


class SingleDirectionTests(unittest.TestCase):
    def setUp(self):
        self.X = np.arange(21, dtype=float).reshape(-1, 1)

    def play(self, batch_size=100, seed=17, probability=0.9, mode="single_direction"):
        model = RecordingClassifier(probability)
        log = []
        W = T.swiss(model, self.X, comparison_mode=mode, seed=seed,
                    num_rounds=4, batch_size=batch_size, pair_log=log)
        return W, model, log

    def test_one_call_per_batch_and_correct_winner(self):
        for probability in (0.9, 0.5, 0.1):
            W, model, log = self.play(probability=probability)
            self.assertEqual(len(model.calls), len(log))
            first = np.concatenate([p[0] for p in log])
            second = np.concatenate([p[1] for p in log])
            evaluated = np.concatenate(model.calls)
            np.testing.assert_array_equal(evaluated[:, 0], self.X[first, 0])
            np.testing.assert_array_equal(evaluated[:, 1], self.X[second, 0])
            win, lose = (first, second) if probability > 0.5 else (second, first)
            expected = sp.coo_matrix((np.ones(len(win)), (win, lose)),
                                     shape=W.shape).tocsr()
            self.assertEqual((W != expected).nnz, 0)
            self.assertEqual(W.sum(), 4 * (len(self.X) // 2))
            self.assertEqual(W.diagonal().sum(), 0)

    def test_reproducible_batch_independent_and_no_global_rng_effect(self):
        np.random.seed(38)
        before = np.random.get_state()
        W, _, log = self.play()
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        for batch_size in (1, 3, 100):
            other, _, other_log = self.play(batch_size=batch_size)
            self.assertEqual((W != other).nnz, 0)
            for col in (0, 1):
                np.testing.assert_array_equal(np.concatenate([p[col] for p in log]),
                                              np.concatenate([p[col] for p in other_log]))
        different, _, _ = self.play(seed=18)
        self.assertGreater((W != different).nnz, 0)

    def test_random_orientation_keeps_first_pass_pairings(self):
        _, _, single_log = self.play()
        _, double_model, double_log = self.play(mode="two_sided")
        a, b = single_log[0]
        i, j = double_log[0]
        np.testing.assert_array_equal(np.sort(np.column_stack([a, b]), axis=1),
                                      np.sort(np.column_stack([i, j]), axis=1))
        flipped = a == j
        self.assertTrue(flipped.any())
        self.assertTrue((~flipped).any())
        self.assertEqual(len(double_model.calls), 2 * len(double_log))

    def test_validation_and_cli(self):
        base = dict(pairs="without_repetition", comparison="single_direction",
                    score="proba", tournament="swiss", aggregator="bradley_terry")
        validate_config(**base)
        for changes in (dict(tournament="round_robin"), dict(tournament="sampling"),
                        dict(tournament="sampling_two_stage"), dict(score="hard"),
                        dict(tie_rule="band"), dict(vote_weight="margin"),
                        dict(aggregator="davidson")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_config(**dict(base, **changes))
        args = simulation_parser().parse_args(
            ["--dataset", "example", "--comparison", "single_direction"])
        self.assertEqual(args.comparison, "single_direction")
        args = rank_parser().parse_args([
            "--train-embeddings", "train.csv", "--train-labels", "labels.csv",
            "--test-embeddings", "test.csv", "--comparison", "single_direction"])
        self.assertEqual(args.comparison, "single_direction")
        c = RunConfig(comparison="single_direction")
        self.assertIn("single_direction", c.dir_name())
        self.assertNotEqual(c.hash(), RunConfig().hash())

    def test_rank_entry_point_and_small_pools(self):
        rng = np.random.default_rng(42)
        emb = pd.DataFrame(rng.normal(size=(24, 3)))
        activity = emb[0].to_numpy()
        kwargs = dict(comparison="single_direction", num_rounds=5, seed=3)
        first = rank(emb, activity, emb, **kwargs)
        second = rank(emb, activity, emb, **kwargs)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(len(first), len(emb))
        self.assertTrue(np.isfinite(first.score).all())
        for n in (0, 1, 2):
            model = RecordingClassifier()
            W = T.swiss(model, self.X[:n], comparison_mode="single_direction")
            self.assertEqual(W.shape, (n, n))
            self.assertEqual(W.sum(), int(n == 2))


if __name__ == "__main__":
    unittest.main()
