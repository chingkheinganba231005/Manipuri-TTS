import json

import numpy as np

from meiteilon.benchmark import DEFAULT_ITEMS, load_items, summarize, table
from meiteilon.mos import DNSMOS, to16k


def _row(ce, c, we, w, utmos, dur, dur_ref):
    return {"char_errors": ce, "chars": c, "word_errors": we, "words": w, "utmos": utmos,
            "ovrl": 3.0, "sig": 3.5, "bak": 4.0, "dur": dur, "dur_ref": dur_ref}


def test_summary_pools_errors_and_durations():
    s = summarize([_row(1, 10, 1, 4, 3.0, 2.0, 2.0), _row(3, 30, 0, 6, 4.0, 3.0, 2.0)])
    assert s["n"] == 2
    assert abs(s["cer"] - 0.1) < 1e-9 and abs(s["wer"] - 0.1) < 1e-9
    assert s["utmos"] == 3.5 and abs(s["dur_ratio"] - 1.25) < 1e-9
    assert summarize([]) == {"n": 0}


def test_table_lists_every_system():
    res = {"a": {"summary": summarize([_row(1, 10, 1, 4, 3.0, 2.0, 2.0)])}, "b": {"summary": {"n": 0}}}
    t = table(res, {"a": "System A"})
    assert "| System A | 1 | 0.100 |" in t and "| b | 0 |" in t


def test_benchmark_items_are_balanced_and_complete():
    items = load_items(DEFAULT_ITEMS)
    assert len(items) == 40 and len({i["id"] for i in items}) == 40
    assert sum(i["speaker"] == "F" for i in items) == 20
    for i in items:
        assert i["text"] and i["text_beng"] and i["wav"].startswith("wavs/")
    json.dumps(items, ensure_ascii=False)


def test_dnsmos_windows_and_resampling():
    assert len(DNSMOS.windows(np.zeros(16000 * 3, np.float32))) == 3     # short clips repeat to 12 s, as upstream
    assert len(DNSMOS.windows(np.zeros(16000 * 12, np.float32))) == 3    # 9.01 s windows hopped by 1 s
    assert DNSMOS.windows(np.zeros(0, np.float32)) == []
    assert len(to16k(np.zeros(24000, np.float32), 24000)) == 16000
