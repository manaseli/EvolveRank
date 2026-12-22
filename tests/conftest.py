"""Pytest configuration for the EvolveRank test suite.

Standalone script tests are invoked via subprocess in ``test_suite.py`` so they
can be run either under ``pytest`` or directly via ``python tests/<script>.py``.
"""
collect_ignore = [
    "test_davidson_sparse.py",
    "test_simulation.py",
    "test_smoke.py",
    "test_vote_weight.py",
]
