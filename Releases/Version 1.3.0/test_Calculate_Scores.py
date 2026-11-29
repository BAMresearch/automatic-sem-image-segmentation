"""Synthetic tests for the one-to-one matched instance metrics in Calculate_Scores.py.

Run with:  python test_Calculate_Scores.py   (or: python -m pytest test_Calculate_Scores.py)
"""
from __future__ import annotations

import numpy as np

import Calculate_Scores as cs

SHAPE = (64, 64)


def mask(*rectangles: tuple[int, int, int, int]) -> np.ndarray:
    """Binary mask with filled rectangles given as (row, column, height, width)."""
    m = np.zeros(SHAPE, dtype=np.uint8)
    for r, c, h, w in rectangles:
        m[r:r + h, c:c + w] = 1
    return m


def metrics(prediction: np.ndarray, ground_truth: np.ndarray, min_area: float = 0) -> dict:
    return cs.calculateInstanceMetrics(prediction, ground_truth, minArea=min_area)


def assert_metrics(m: dict, **expected) -> None:
    for key, value in expected.items():
        assert np.isclose(m[key], value), f'{key}: expected {value}, got {m[key]} ({m})'


THREE = [(2, 2, 10, 10), (2, 20, 10, 10), (20, 2, 10, 10)]


def test_identical() -> None:
    assert_metrics(metrics(mask(*THREE), mask(*THREE)), tp=3, fp=0, fn=0, precision=1, recall=1, f1=1, matched_iou=1)


def test_one_missing_prediction() -> None:
    assert_metrics(metrics(mask(*THREE[:2]), mask(*THREE)), tp=2, fp=0, fn=1, precision=1, recall=2 / 3)


def test_one_additional_prediction() -> None:
    assert_metrics(metrics(mask(*THREE, (40, 40, 10, 10)), mask(*THREE)), tp=3, fp=1, fn=0, precision=3 / 4, recall=1)


def test_one_prediction_covering_two_ground_truth_objects() -> None:
    # A large (10x10) and a small (10x3) ground truth object, separated by one column; one prediction covers both (10x14): IoU with the large one = 100/140
    ground_truth = mask((2, 2, 10, 10), (2, 13, 10, 3))
    m = metrics(mask((2, 2, 10, 14)), ground_truth)
    assert_metrics(m, tp=1, fp=0, fn=1, matched_iou=100 / 140)


def test_one_ground_truth_object_split_into_two_predictions() -> None:
    # Ground truth 10x20; predictions 10x14 and 10x5 (separated by one column): the larger part matches (IoU 140/200), the other is a false positive
    m = metrics(mask((2, 2, 10, 14), (2, 17, 10, 5)), mask((2, 2, 10, 20)))
    assert_metrics(m, tp=1, fp=1, fn=0, matched_iou=140 / 200)


def test_two_ground_truth_objects_merged_into_one_prediction() -> None:
    # Two equal ground truth objects merged into one prediction: IoU = 100/210 < 0.5 with each, so no match at all (at most one TP in any case)
    m = metrics(mask((2, 2, 10, 21)), mask((2, 2, 10, 10), (2, 13, 10, 10)))
    assert m['tp'] <= 1 and m['tp'] + m['fn'] == 2 and m['tp'] + m['fp'] == 1
    assert_metrics(m, tp=0, fp=1, fn=2)
    # Unequal objects (10x14 and 10x4): the merged prediction (10x19) matches the larger one (IoU 140/190), the smaller one is a false negative
    m = metrics(mask((2, 2, 10, 19)), mask((2, 2, 10, 14), (2, 17, 10, 4)))
    assert_metrics(m, tp=1, fp=0, fn=1, matched_iou=140 / 190)


def test_no_predicted_objects() -> None:
    assert_metrics(metrics(mask(), mask(*THREE)), tp=0, fp=0, fn=3, precision=0, recall=0, f1=0, matched_iou=0)


def test_no_ground_truth_objects() -> None:
    assert_metrics(metrics(mask(*THREE), mask()), tp=0, fp=3, fn=0, precision=0, recall=0, f1=0, matched_iou=0)


def test_both_masks_empty() -> None:
    assert_metrics(metrics(mask(), mask()), tp=0, fp=0, fn=0, precision=0, recall=0, f1=0, matched_iou=0)


def test_iou_below_threshold_is_no_match() -> None:
    # Shifted by 6 columns: intersection 40, union 160 -> IoU 0.25
    assert_metrics(metrics(mask((2, 8, 10, 10)), mask((2, 2, 10, 10))), tp=0, fp=1, fn=1, precision=0, recall=0, f1=0)
    # Exactly at the threshold (intersection 100, union 200 -> IoU 0.5): accepted
    assert_metrics(metrics(mask((2, 2, 10, 20)), mask((2, 2, 10, 10))), tp=1, fp=0, fn=0, matched_iou=0.5)


def test_ground_truth_object_with_9_pixels_is_excluded_from_filtered_evaluation() -> None:
    ground_truth = mask((2, 2, 3, 3))  # 9 pixels
    assert_metrics(metrics(mask(), ground_truth, min_area=0), fn=1, num_ground_truth=1)
    assert_metrics(metrics(mask(), ground_truth, min_area=cs.MIN_GT_INSTANCE_AREA), fn=0, num_ground_truth=0)


def test_ground_truth_object_with_10_pixels_is_included_in_filtered_evaluation() -> None:
    ground_truth = mask((2, 2, 2, 5))  # 10 pixels
    assert_metrics(metrics(mask(), ground_truth, min_area=cs.MIN_GT_INSTANCE_AREA), fn=1, num_ground_truth=1)


def test_prediction_matched_to_ignored_ground_truth_object_is_not_a_false_positive() -> None:
    # A correctly predicted 9-pixel particle is ignored in the filtered evaluation (neither TP nor FP), an unmatched small fragment is still a FP
    ground_truth = mask((2, 2, 3, 3), (20, 20, 10, 10))
    prediction = mask((2, 2, 3, 3), (20, 20, 10, 10), (40, 40, 2, 2))
    assert_metrics(metrics(prediction, ground_truth, min_area=0), tp=2, fp=1, fn=0)
    assert_metrics(metrics(prediction, ground_truth, min_area=cs.MIN_GT_INSTANCE_AREA), tp=1, fp=1, fn=0, num_ground_truth=1)


def test_objects_are_4_connected() -> None:
    labels, areas = cs.label_instances(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 255]], dtype=np.uint8))
    assert labels.max() == 3 and list(areas[1:]) == [1, 1, 1]


def test_matching_maximizes_number_of_matches_before_total_iou() -> None:
    # Greedy matching by IoU would only accept (p1, g1); the optimal one-to-one matching accepts (p1, g2) and (p2, g1)
    matches = cs.match_instances(np.array([1, 1, 2]), np.array([1, 2, 1]), np.array([0.9, 0.6, 0.6]), min_iou=0.5)
    assert sorted((p, g) for p, g, _ in matches) == [(1, 2), (2, 1)]
    # Each object is matched at most once
    matches = cs.match_instances(np.array([1, 2, 3]), np.array([1, 1, 1]), np.array([0.7, 0.8, 0.6]), min_iou=0.5)
    assert matches == [(2, 1, 0.8)]


def test_pairwise_iou_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    for _ in range(5):
        prediction = (rng.random(SHAPE) > 0.6).astype(np.uint8)
        ground_truth = (rng.random(SHAPE) > 0.6).astype(np.uint8)
        pl, pa = cs.label_instances(prediction)
        gl, ga = cs.label_instances(ground_truth)
        pairs = {(int(p), int(g)): v for p, g, v in zip(*cs.pairwise_instance_iou(pl, pa, gl, ga))}
        for p in range(1, pl.max() + 1):
            for g in range(1, gl.max() + 1):
                inter = np.count_nonzero((pl == p) & (gl == g))
                expected = inter / np.count_nonzero((pl == p) | (gl == g))
                assert np.isclose(pairs.get((p, g), 0.0), expected)


if __name__ == '__main__':
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith('test_') and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f'[PASS] {name}')
        except AssertionError as e:
            failed += 1
            print(f'[FAIL] {name}: {e}')
    print(f'{len(tests) - failed}/{len(tests)} tests passed')
    raise SystemExit(1 if failed else 0)
