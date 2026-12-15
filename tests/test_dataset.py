from meiteilon.data.dataset import TTSDataset, read_exclude
from meiteilon.frontend.tokenizer import Tokenizer

STATS = {"mel_mean": [0.0] * 4, "mel_std": [1.0] * 4, "f0": {}, "speakers": ["F"], "styles": ["BOOK"]}


def test_read_exclude_skips_comments_and_keeps_first_field(tmp_path):
    p = tmp_path / "exclude.txt"
    p.write_text("# header\nMNI_F_A_1\tcer 0.9\n\n  MNI_M_B_2  # truncated\n", encoding="utf-8")
    assert read_exclude(p) == {"MNI_F_A_1", "MNI_M_B_2"}
    assert read_exclude(None) == set()


def test_dataset_leaves_out_excluded_ids(tmp_path):
    rows = [{"id": f"u{i}", "text": "ꯑꯃ", "frames": 10} for i in range(4)]
    ds = TTSDataset(tmp_path, "train", Tokenizer(), STATS, rows=rows, exclude={"u1", "u3"})
    assert [r["id"] for r in ds.rows] == ["u0", "u2"]
    assert ds.lengths() == [10, 10]
