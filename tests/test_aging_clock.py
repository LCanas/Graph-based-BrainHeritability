"""Tests for Biological Aging Clock XAI helpers."""

from __future__ import annotations

import numpy as np

from src.analysis.aging_clock import (
    build_aging_clock_summary,
    flag_accelerated_aging_pairs,
    isolate_structural_attribution,
    landmark_region_indices,
    twin_landmark_discordance,
)


def test_isolate_structural_attribution_truncates_comorbidity_nodes():
    vec = np.arange(78, dtype=np.float32)
    out = isolate_structural_attribution(vec, n_structural=68)
    assert out.shape == (68,)
    assert out[-1] == 67.0


def test_landmark_indices_include_entorhinal_and_superior_parietal():
    idx = landmark_region_indices()
    assert len(idx) >= 4
    from src.preprocessing.desikan_atlas import DK_REGION_NAMES

    names = [DK_REGION_NAMES[i].lower() for i in idx]
    assert any("entorhinal" in n for n in names)
    assert any("superiorparietal" in n for n in names)


def test_twin_landmark_discordance_and_flags():
    a = np.zeros(68, dtype=np.float32)
    b = np.zeros(68, dtype=np.float32)
    landmarks = landmark_region_indices()
    b[landmarks[0]] = 2.0
    disc = twin_landmark_discordance(a, b, landmarks)
    assert disc["mean_landmark_discordance"] > 0
    rows = [
        {"zygosity": "MZ", "mean_landmark_discordance": 0.1, "family_id": "1"},
        {"zygosity": "MZ", "mean_landmark_discordance": 5.0, "family_id": "2"},
        {"zygosity": "DZ", "mean_landmark_discordance": 9.0, "family_id": "3"},
    ]
    flagged = flag_accelerated_aging_pairs(rows, percentile=50.0)
    assert all(r["zygosity"] == "MZ" for r in flagged)
    assert any(r["family_id"] == "2" for r in flagged)
    summary = build_aging_clock_summary(H=np.ones(68), pair_discordance_rows=rows)
    assert "hypothesis" in summary
    assert summary["n_structural_isolated"] == 68
