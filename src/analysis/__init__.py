"""Outcome mapping and statistics (proposal §7.5, §8.1; docs/analysis_plan.md).

Gold-free: this package works only on scorer labels and question labels; reading gold
answers happens in `src/eval/score_runs.py` (guarded by tests/test_no_leakage.py).
"""
