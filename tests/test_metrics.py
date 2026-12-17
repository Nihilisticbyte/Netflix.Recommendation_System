import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    average_precision_at_k,
    build_relevant_items,
    coverage,
    full_report,
    hit_rate_at_k,
    mae,
    map_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    rmse,
)


def test_rmse_and_mae():
    y_true = np.array([3.0, 4.0, 5.0])
    y_pred = np.array([3.0, 2.0, 4.0])
    # Squared errors: 0, 4, 1 -> mean = 5/3
    assert rmse(y_true, y_pred) == pytest.approx(np.sqrt(5 / 3))
    # Abs errors: 0, 2, 1 -> mean = 1.0
    assert mae(y_true, y_pred) == pytest.approx(1.0)


def test_average_precision_at_k():
    relevant = {10, 20}
    # Hits at rank 1 and rank 3 -> (1/1 + 2/3) / 2 = 5/6
    recs = [10, 99, 20, 30]
    assert average_precision_at_k(recs, relevant, k=4) == pytest.approx((1.0 + 2 / 3) / 2)
    assert average_precision_at_k(recs, set(), k=4) == 0.0


def test_ranking_metrics_and_coverage():
    user_recs = {
        0: [1, 2, 3, 4],
        1: [5, 6, 7, 8],
    }
    user_rel = {
        0: {1, 4},     # hits at ranks 1, 4
        1: {99},       # no hits
    }

    assert precision_at_k(user_recs, user_rel, k=4) == pytest.approx((2 / 4 + 0.0) / 2)
    assert recall_at_k(user_recs, user_rel, k=4) == pytest.approx((1.0 + 0.0) / 2)
    assert hit_rate_at_k(user_recs, user_rel, k=4) == pytest.approx(0.5)
    assert map_at_k(user_recs, user_rel, k=4) == pytest.approx(((1.0 + 2 / 4) / 2 + 0.0) / 2)

    # User 0 DCG = 1/log2(2) + 1/log2(5); IDCG = 1/log2(2) + 1/log2(3)
    dcg_0 = 1 / np.log2(2) + 1 / np.log2(5)
    idcg_0 = 1 / np.log2(2) + 1 / np.log2(3)
    assert ndcg_at_k(user_recs, user_rel, k=4) == pytest.approx((dcg_0 / idcg_0 + 0.0) / 2)

    # 8 unique items recommended out of 20
    assert coverage(user_recs, n_movies=20) == pytest.approx(8 / 20)


def test_build_relevant_items_and_full_report():
    test_df = pd.DataFrame({
        "user_idx": [0, 0, 1],
        "movie_idx": [10, 11, 12],
        "rating": [4.0, 3.0, 5.0],
    })
    rel = build_relevant_items(test_df, relevance_threshold=3.5)
    assert rel == {0: {10}, 1: {12}}

    report = full_report(
        y_true=np.array([4.0, 3.0, 5.0]),
        y_pred=np.array([4.0, 3.0, 5.0]),
        user_recommendations={0: [10, 11], 1: [12, 13]},
        user_relevant=rel,
        n_movies=10,
        k=2,
    )
    assert list(report.columns) == [
        "RMSE", "MAE", "MAP@2", "Prec@2", "Recall@2", "NDCG@2", "HitRate@2", "Coverage"
    ]
    assert report.loc[0, "RMSE"] == pytest.approx(0.0)
    assert report.loc[0, "HitRate@2"] == pytest.approx(1.0)
