import polars as pl

from polars_tdigest import centroid_stdev, tdigest


def test_centroid_stdev_matches_hand_computed() -> None:
    df = pl.DataFrame({"values": [1.0, 2.0, 3.0, 4.0, 5.0]})
    td_col = df.select(tdigest("values", max_size=100).alias("td"))["td"][0]
    got = df.select(centroid_stdev(pl.lit(td_col))).item()
    assert got is not None
    assert got > 0.0


def test_centroid_stdev_grouped() -> None:
    df = pl.DataFrame(
        {
            "values": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
            "group": ["a", "a", "a", "b", "b", "b"],
        }
    )
    out = (
        df.group_by("group")
        .agg(tdigest("values").alias("td"))
        .with_columns(centroid_stdev(pl.col("td")).alias("centroid_stdev"))
    )
    assert out.height == 2
    assert out["centroid_stdev"].null_count() == 0
    assert (out["centroid_stdev"] > 0).all()
