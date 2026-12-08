"""Build the synthetic Swiss form set with real handwriting (corpus/forms_hw_de_XX.*).

Downloads three shards (~1.1 GB) of fhswf/german_handwriting (AFL-3.0) into .cache/hw on first run.
Usage: python tools/build_synth_forms.py [--docs 12] [--seed 7]"""
import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from arena.docgen.forms import build_forms  # noqa: E402

SHARD = "https://huggingface.co/datasets/fhswf/german_handwriting/resolve/main/data/train-{:05d}-of-00008.parquet"
N_SHARDS = 3

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "corpus"))
    a = ap.parse_args()
    shards = []
    for k in range(N_SHARDS):
        pq = ROOT / f".cache/hw/train-{k:05d}.parquet"
        if not pq.exists():
            pq.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading handwriting shard {k} ...")
            urllib.request.urlretrieve(SHARD.format(k), pq)
        shards.append(pq)
    made = build_forms(Path(a.out), shards, n_docs=a.docs, seed=a.seed)
    real = sum(1 for m in made for p in m["pages"] for x in p["regions"] if x.get("source") == "real")
    font = sum(1 for m in made for p in m["pages"] for x in p["regions"] if x.get("source") == "font")
    print(f"{len(made)} docs, {sum(m['n_pages'] for m in made)} pages, handwriting regions: {real} real, {font} font")
