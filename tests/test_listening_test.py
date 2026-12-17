"""The listening test: balanced design, the built page against its key, and scoring."""

import csv
import importlib.util
import io
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("listening_test", ROOT / "scripts" / "listening_test.py")
lt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lt)
ITEMS = json.loads((ROOT / "benchmark" / "rasa40.json").read_text(encoding="utf-8"))
SITE = ROOT / "listening_test" / "site"


def test_design_is_balanced():
    groups = lt.design(ITEMS)
    assert len(groups) == 10 and all(len(g) == 20 for g in groups)
    lt.check_design(groups, ITEMS)  # 4 clips per system (2 per speaker), every pair covered once


def test_design_rejects_unbalanced_speakers():
    with pytest.raises(ValueError):
        lt.design(ITEMS[:-1])


@pytest.mark.skipif(not (SITE / "config.json").exists(), reason="the listening test has not been built")
def test_built_page_matches_key():
    cfg = json.loads((SITE / "config.json").read_text(encoding="utf-8"))
    key = json.loads((ROOT / "listening_test" / "key.json").read_text(encoding="utf-8"))
    assert not (SITE / "key.json").exists(), "the key must stay outside the published folder"
    texts = {it["id"]: it["text"] for it in ITEMS}
    assert len(cfg["groups"]) == len(key["groups"]) == 10
    for g, rows in enumerate(cfg["groups"]):
        assert [(key["clips"][r["clip"]]["id"], key["clips"][r["clip"]]["system"]) for r in rows] == \
            [tuple(x) for x in key["groups"][g]]
        for r in rows + cfg["practice"][g] + [cfg["attention"][g]]:
            c = key["clips"][r["clip"]]
            assert cfg["texts"][r["s"]] == texts[c["id"]]
            assert (SITE / "audio" / f"{r['clip']}.mp3").stat().st_size > 1000
            assert not any(s in r["clip"] for s in key["systems"])
        assert key["clips"][cfg["attention"][g]["clip"]]["role"] == "attention"
        assert {key["clips"][r["clip"]]["role"] for r in cfg["practice"][g]} == {"practice"}
        used = {key["clips"][r["clip"]]["id"] for r in rows}
        extra = {key["clips"][r["clip"]]["id"] for r in cfg["practice"][g] + [cfg["attention"][g]]}
        assert not used & extra, "practice and attention sentences must not be rated in the same group"
    on_disk = {p.stem for p in (SITE / "audio").glob("*.mp3")}
    assert on_disk == set(key["clips"])


# ---- scoring ----

def _key():
    groups = lt.design(ITEMS)
    clips = {f"c-{s}-{u}": {"system": s, "id": u, "role": "test"} for g in groups for u, s in g}
    clips["att"] = {"system": "recordings", "id": ITEMS[0]["id"], "role": "attention"}
    return {"systems": list(lt.SYSTEMS), "names": dict(lt.NAMES), "groups": [[list(x) for x in g] for g in groups],
            "clips": clips}


MOS = {"recordings": 5, "meiteilon": 4, "omnivoice": 4, "parler": 3, "fastpitch": 2}


def _submission(key, session, group, l1="manipuri", attention=(1, 2), n=None, shift=0):
    trials = [{"clip": f"c-{s}-{u}", "nat": MOS[s], "pron": max(1, MOS[s] - shift), "plays": 1, "ms": 9000}
              for u, s in key["groups"][group]][:n]
    return {"session": session, "group": group, "consent": True, "screening": {"l1": l1, "reads_mm": "yes",
            "device": "headphones"}, "trials": trials,
            "attention": {"clip": "att", "nat": attention[0], "pron": attention[1]}}


def test_score_keeps_only_valid_listeners_and_compares_systems(tmp_path):
    key = _key()
    subs = [_submission(key, f"s{i}", i % 10, shift=i % 2) for i in range(12)]
    subs += [_submission(key, "l2", 0, l1="fluent"), _submission(key, "none", 1, l1="no"),
             _submission(key, "careless", 2, attention=(5, 4)), _submission(key, "quit", 3, n=5)]
    # the same session twice (sent twice by the page): the copy with more ratings is kept
    dup = _submission(key, "s0", 0, n=3)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["received", "session", "json"])
    for s in subs + [dup]:
        w.writerow(["2027-01-01", s["session"], json.dumps(s)])
    (tmp_path / "answers.csv").write_text(buf.getvalue(), encoding="utf-8")
    (tmp_path / "late.json").write_text(json.dumps(_submission(key, "file", 4)), encoding="utf-8")

    read = lt.read_responses([tmp_path / "answers.csv", tmp_path / "late.json"])
    assert len(read) == 17
    kept, dropped = lt.screen(read, key)
    assert len(kept) == 13
    assert dropped == {"not a first-language speaker": 2, "failed the attention check": 1, "did not finish": 1}
    assert len(lt.screen(read, key, include_l2=True)[0]) == 14

    res = lt.score(kept, key)
    assert res["listeners"] == 13
    for s, m in MOS.items():
        assert res["systems"][s]["n"] == 13 * 4
        assert res["systems"][s]["nat"] == pytest.approx(m)
        assert res["systems"][s]["nat_ci95"] == pytest.approx(0)
    assert res["systems"]["fastpitch"]["pron"] < 2  # some listeners rated its pronunciation 1
    vs = res["vs_meiteilon"]
    assert vs["fastpitch"]["nat"]["mean_diff"] == pytest.approx(2)
    assert vs["fastpitch"]["nat"]["p_holm"] < 0.01
    assert vs["recordings"]["nat"]["mean_diff"] == pytest.approx(-1)
    assert vs["omnivoice"]["nat"]["mean_diff"] == pytest.approx(0) and vs["omnivoice"]["nat"]["p"] != vs["omnivoice"]["nat"]["p"]
    md, tex = lt.tables(res)
    assert "MeiteiLon TTS | 52 | 4.00 ± 0.00" in md
    assert tex.count("\\\\") == 5


def test_holm_is_monotone():
    adj = lt.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_read_responses_from_excel(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    key = _key()
    wb = openpyxl.Workbook()
    wb.active.title = "Sheet1"
    ws = wb.create_sheet("answers")
    ws.append(["received", "session", "json"])
    for i in range(3):
        s = _submission(key, f"x{i}", i)
        ws.append(["2027-01-01", s["session"], json.dumps(s)])
    wb.save(tmp_path / "answers.xlsx")
    subs = lt.read_responses([tmp_path / "answers.xlsx"])
    assert sorted(s["session"] for s in subs) == ["x0", "x1", "x2"]
