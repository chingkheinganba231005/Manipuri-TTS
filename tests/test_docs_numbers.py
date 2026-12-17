"""The benchmark tables in README.md, docs/DETAILS.md, docs/ARCHITECTURE.md and benchmark/README.md must match
benchmark/results.json."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# label in a table's first column (most specific first) -> system in results.json
SYSTEMS = [
    ("polished", "meiteilon_polished_acoustic"),
    ("full model", "meiteilon_full"),
    ("16k, temperature 0.667", "meiteilon_demo_16k_t0667"),
    ("through our vocoder", "vocoder_resynthesis"),
    ("through BigVGAN", "vocoder_resynthesis"),
    ("recordings", "recordings"),
    ("FastPitch", "fastpitch"),
    ("Parler", "parler"),
    ("OmniVoice", "omnivoice"),
    ("step 10k", "meiteilon_demo_10k"),
    ("step 16k", "meiteilon_demo_16k"),
    ("step 20k", "meiteilon_demo_20k"),
    ("step 25k", "meiteilon_demo_25k"),
    ("step 30k", "meiteilon_demo_30k"),
]
COLUMNS = ["CER", "WER", "UTMOS", "DNSMOS", "pitch corr", "pitch RMSE (cents)"]


def _expected(s: dict) -> list[str]:
    return [f"{s['cer']:.3f}", f"{s['wer']:.3f}", f"{s['utmos']:.2f}", f"{s['dnsmos_ovrl']:.2f}",
            f"{s['f0_corr']:.3f}" if "f0_corr" in s else "",
            f"{s['f0_rmse_cents']:.0f}" if "f0_rmse_cents" in s else ""]


def _tables(path: Path):
    """Rows of every markdown table whose header is | system | CER ... | pitch RMSE (cents) |."""
    header = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            header = None
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            names = [re.sub(r"[↑↓]", "", c).strip() for c in cells]
            header = names if names[:1] == ["system"] and names[1:] == COLUMNS else []
        elif header and not set(line) <= set("|- "):
            yield [c.strip("*").strip() for c in cells]


def test_benchmark_tables_match_results():
    results = json.loads((ROOT / "benchmark" / "results.json").read_text(encoding="utf-8"))
    checked = 0
    for doc in (ROOT / "README.md", ROOT / "docs" / "DETAILS.md", ROOT / "docs" / "ARCHITECTURE.md",
                ROOT / "benchmark" / "README.md"):
        for cells in _tables(doc):
            if not re.fullmatch(r"[\d.]+", cells[1]):     # a row still marked as running
                continue
            system = next((v for k, v in SYSTEMS if k in cells[0]), None)
            assert system in results, f"{doc.name}: no results for row {cells[0]!r}"
            assert cells[1:] == _expected(results[system]["summary"]), f"{doc.name}: row {cells[0]!r}"
            checked += 1
    assert checked >= 16


# label in the paper's benchmark table (most specific first) -> system in results.json
PAPER_SYSTEMS = [
    ("before head refit", "meiteilon_full"),
    ("MeiteiLon TTS", "meiteilon_polished_acoustic"),
    ("through BigVGAN", "vocoder_resynthesis"),
    ("Recordings", "recordings"),
    ("FastPitch", "fastpitch"),
    ("Parler", "parler"),
    ("OmniVoice", "omnivoice"),
]


def test_paper_benchmark_table_matches_results():
    results = json.loads((ROOT / "benchmark" / "results.json").read_text(encoding="utf-8"))
    tex = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    table = tex[tex.index(r"\label{tab:bench}"):]
    table = table[:table.index(r"\end{tabular}")]
    checked = 0
    for line in table.splitlines():
        if line.count("&") != 7:
            continue
        cells = [re.sub(r"\\textbf\{([^}]*)\}", r"\1", c).strip() for c in line.rstrip("\\ ").split("&")]
        system = next((v for k, v in PAPER_SYSTEMS if k in cells[0]), None)
        if system is None:
            continue
        numbers = ["" if c == "--" else c for c in cells[2:]]
        assert numbers == _expected(results[system]["summary"]), f"paper: row {cells[0]!r}"
        checked += 1
    assert checked == 7
