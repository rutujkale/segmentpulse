import numpy as np

from segmentpulse.segment.match import match_segments, similarity


def _groups():
    old = [np.arange(0, 100), np.arange(100, 200), np.arange(200, 300)]
    cen = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]])
    return old, cen


def test_shuffled_cluster_numbers_keep_their_ids():
    old, cen = _groups()
    order = [2, 0, 1]
    sim = similarity(old, [old[i] for i in order], cen, cen[order])
    ids, retired, nxt = match_segments(["SEG-001", "SEG-002", "SEG-003"], sim, 0.3, 4)
    assert ids == ["SEG-003", "SEG-001", "SEG-002"]
    assert retired == [] and nxt == 4


def test_unrelated_cluster_becomes_new_and_old_one_retires():
    old, cen = _groups()
    new = [old[0], old[1], np.arange(900, 1000)]
    cen2 = np.array([[0.0, 0.0], [5.0, 0.0], [60.0, 60.0]])
    ids, retired, nxt = match_segments(
        ["SEG-001", "SEG-002", "SEG-003"], similarity(old, new, cen, cen2), 0.3, 4
    )
    assert ids == ["SEG-001", "SEG-002", "SEG-004"]
    assert retired == ["SEG-003"] and nxt == 5


def test_different_numbers_of_clusters():
    old, cen = _groups()
    sim = similarity(old, old[:2], cen, cen[:2])
    ids, retired, _ = match_segments(["SEG-001", "SEG-002", "SEG-003"], sim, 0.3, 4)
    assert ids == ["SEG-001", "SEG-002"] and retired == ["SEG-003"]


def test_match_is_the_best_overall_not_greedy():
    sim = np.array([[0.90, 0.80], [0.85, 0.10]])
    ids, _, _ = match_segments(["SEG-001", "SEG-002"], sim, 0.3, 3)
    assert ids == ["SEG-002", "SEG-001"]
