import pandas as pd
import pytest

from src.data.preprocessor import (
    compute_sparsity,
    encode_ids,
    filter_active,
    preprocess,
    split_train_test,
)


def _make_sample_ratings() -> pd.DataFrame:
    rows = []
    # 3 active users rating 4 active movies (total 12 ratings)
    dates = pd.date_range("2005-01-01", periods=12, freq="D")
    idx = 0
    for u in [101, 102, 103]:
        for m in [10, 20, 30, 40]:
            rows.append({
                "movie_id": m,
                "user_id": u,
                "rating": 4.0,
                "date": dates[idx],
            })
            idx += 1
    # 1 sparse user + 1 sparse movie
    rows.append({
        "movie_id": 999,
        "user_id": 999,
        "rating": 5.0,
        "date": dates[0],
    })
    return pd.DataFrame(rows)


def test_filter_active_and_encode_ids():
    df = _make_sample_ratings()
    filtered = filter_active(df, min_user_ratings=3, min_movie_ratings=3)
    assert len(filtered) == 12
    assert 999 not in filtered["user_id"].values
    assert 999 not in filtered["movie_id"].values

    encoded, user_map, movie_map = encode_ids(filtered)
    assert sorted(user_map.values()) == [0, 1, 2]
    assert sorted(movie_map.values()) == [0, 1, 2, 3]
    assert set(encoded["user_idx"].unique()) == {0, 1, 2}
    assert set(encoded["movie_idx"].unique()) == {0, 1, 2, 3}


def test_split_strategies():
    df = _make_sample_ratings().iloc[:12].copy()

    train_r, test_r = split_train_test(df, test_size=0.25, strategy="random")
    assert len(train_r) == 9 and len(test_r) == 3

    train_t, test_t = split_train_test(df, test_size=0.25, strategy="temporal")
    assert train_t["date"].max() <= test_t["date"].min()

    train_l, test_l = split_train_test(df, strategy="leave_one_out")
    assert len(test_l) == df["user_id"].nunique()
    assert len(train_l) + len(test_l) == len(df)

    with pytest.raises(ValueError):
        split_train_test(df, strategy="invalid")


def test_compute_sparsity_and_preprocess():
    df = _make_sample_ratings()
    # 3 users * 4 movies = 12 filled out of 12 -> sparsity 0.0
    result = preprocess(df, min_user_ratings=3, min_movie_ratings=3, test_size=0.25)
    assert result["n_users"] == 3
    assert result["n_movies"] == 4
    assert result["sparsity"] == pytest.approx(0.0)
    assert len(result["train"]) == 9
    assert len(result["test"]) == 3
    assert compute_sparsity(df) > 0.0
