from src.data import download_data, load_raw, clean

def test_clean():
    df = clean(load_raw(download_data()))
    assert df.isna().sum().sum() == 0
    assert set(df["target"].unique()) == {0, 1}
