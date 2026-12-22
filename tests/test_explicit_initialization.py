"""Explicit initialization must preserve observations and reject missing variants."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd
from evolverank.config import RunConfig
from evolverank.simulation import first_round, run_simulation
from evolverank.simulate_cli import _load_initial_variants

class ExplicitInitialization(unittest.TestCase):
    def test_exact_list_with_duplicates_and_wt(self):
        for selected in [['B','A','B'], ['WT','B','WT']]:
            self.assertEqual(first_round(['A','B','WT'], 120, 'random', 7, selected), selected)
        with self.assertRaises(ValueError):
            first_round(['A'], 120, 'random', 7, ['missing'])
        with self.assertRaises(ValueError):
            first_round(['A'], 120, 'random', 7, [])

    def test_training_preserves_repeated_observations(self):
        emb = pd.DataFrame([[0.,0.],[1.,0.],[0.,1.],[1.,1.]], index=['WT','A','B','C'])
        labels = pd.DataFrame(dict(variant=emb.index, activity=[0.,1.,2.,3.],
                                   activity_scaled=[0.,1/3,2/3,1.], activity_binary=[0,0,1,1]))
        cfg = RunConfig(initial_variants=['B','A','B'], num_iterations=1,
                        num_mutants_per_round=1, final_round=1, recall_k=2,
                        tournament='round_robin')
        from evolverank.simulation import rank_detailed
        checkpoints = []
        with patch('evolverank.simulation.rank_detailed', wraps=rank_detailed) as rank:
            result = run_simulation(emb, labels, cfg, 1, on_round=lambda frame: checkpoints.append(frame.copy()))
        self.assertEqual([len(frame) for frame in checkpoints], [1, 2])
        self.assertEqual(checkpoints[0].iloc[0].next_round_variants, 'B,A,B')
        self.assertEqual(result.iloc[0].next_round_variants, 'B,A,B')
        self.assertEqual(list(rank.call_args.args[0].index), ['A','B','B'])
        self.assertEqual(list(rank.call_args.args[1]), [1.,2.,2.])
        self.assertEqual(result.iloc[1].next_round_variants in ['WT','C'], True)
        cfg.initial_variants=['absent']
        with self.assertRaises(ValueError):
            run_simulation(emb, labels, cfg, 1)

    def test_json_input(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'init.json'
            path.write_text(json.dumps(['B','WT','B']))
            self.assertEqual(_load_initial_variants(path), ['B','WT','B'])
            path.write_text('{}')
            with self.assertRaises(ValueError): _load_initial_variants(path)

if __name__ == '__main__': unittest.main()
