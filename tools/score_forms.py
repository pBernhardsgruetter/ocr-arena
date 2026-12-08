"""Score engine outputs on corpus/forms_hw_de_* (run tools/ocr_forms.py first).

Page level: CER / WER / omission via arena.score on text with HTML/Markdown markup stripped
(LightOnOCR emits HTML tables, which would otherwise count as errors).
Field level, split by handwriting source (real = fhswf photos, font = font handwriting):
the best-matching span of the output is aligned to each truth field; leading bullets/dashes,
trailing punctuation, case and whitespace are ignored. Reports field CER, fields with at most
one wrong character, and exact fields.

Usage: python tools/score_forms.py ENGINE [ENGINE ...]   (names of results/outputs/<engine>/)"""
import html
import json
import re
import sys
from pathlib import Path

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from arena.score import score_doc  # noqa: E402
from arena.util import read_json  # noqa: E402


def strip_markup(t):
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)
    t = re.sub(r"<(br|/tr|/p|/div|/h\d)\s*/?>", "\n", t, flags=re.I)
    t = re.sub(r"</t[dh]>", " ", t, flags=re.I)
    t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    return re.sub(r"[ \t]+", " ", re.sub(r"[*#|_]+", " ", t))


def norm(s):
    s = re.sub(r"^[\s\-•>·*–→]+", "", s)
    return re.sub(r"\s+", " ", s).strip().rstrip(".,;:").lower()


def score_engine(eng):
    page = {"cer": [], "wer": [], "omission": []}
    fields = {"real": [0, 0, 0, 0, 0], "font": [0, 0, 0, 0, 0]}  # edits, chars, <=1, exact, n
    for tp in sorted((REPO / "corpus").glob("forms_hw_de_*.truth.json")):
        T = read_json(tp)
        R = json.load(open(REPO / "results/outputs" / eng / tp.name.replace(".truth.json", ".json"), encoding="utf-8"))
        R = dict(R, pages=[strip_markup(p) for p in R["pages"]])
        s = score_doc(T, R)
        page["cer"].append(s["cer"]); page["wer"].append(s["wer"]); page["omission"].append(s["omission_rate"] or 0)
        for i, pg in enumerate(T["pages"]):
            hyp = R["pages"][i]
            for r in pg["regions"]:
                if r["kind"] != "handwritten":
                    continue
                al = fuzz.partial_ratio_alignment(r["text"], hyp)
                a, b = norm(r["text"]), norm(hyp[al.dest_start:al.dest_end])
                d = Levenshtein.distance(a, b)
                f = fields[r.get("source", "font")]
                f[0] += d; f[1] += len(a); f[2] += d <= 1; f[3] += d == 0; f[4] += 1
    mean = lambda L: sum(L) / len(L)
    return {k: mean(v) for k, v in page.items()}, fields


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"{'engine':20} {'CER':>6} {'WER':>6} {'omiss':>6} | {'real: field CER':>15} {'<=1 char':>9} {'exact':>8} | {'font: field CER':>15} {'<=1 char':>9} {'exact':>8}")
    for eng in sys.argv[1:]:
        p, f = score_engine(eng)
        cols = " | ".join(f"{x[0] / x[1]:15.3f} {x[2]:>4}/{x[4]:<4} {x[3]:>3}/{x[4]:<4}" for x in (f["real"], f["font"]))
        print(f"{eng:20} {p['cer']:6.3f} {p['wer']:6.3f} {p['omission']:6.3f} | {cols}")
