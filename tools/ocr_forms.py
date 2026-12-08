"""OCR all corpus/forms_hw_de_* pages with an OpenAI-compatible VLM server (vLLM); save arena-format outputs.
Usage: python tools/ocr_forms.py PORT MODEL OUTNAME RENDER PROMPT   (RENDER: '150dpi' or '1540px'; PROMPT '' = image only)"""
import base64, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import httpx, pymupdf
sys.stdout.reconfigure(encoding="utf-8")
port, model, outname, render, prompt = sys.argv[1:6]
REPO = Path(__file__).resolve().parents[1]
client = httpx.Client(timeout=900, limits=httpx.Limits(max_connections=32))
def img(p):
    if render.endswith("dpi"): return p.get_pixmap(dpi=int(render[:-3])).tobytes("png")
    z = int(render[:-2]) / max(p.rect.width, p.rect.height); return p.get_pixmap(matrix=pymupdf.Matrix(z, z)).tobytes("png")
def ocr(png):
    content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}]
    if prompt: content.append({"type": "text", "text": prompt})
    body = {"model": model, "max_tokens": 3000 if prompt else 4096, "messages": [{"role": "user", "content": content}]}
    body.update({"temperature": 0} if prompt else {"temperature": 0.2, "top_p": 0.9})
    r = client.post(f"http://localhost:{port}/v1/chat/completions", json=body); r.raise_for_status()
    j = r.json(); return j["choices"][0]["message"]["content"], j["usage"]
out = REPO / "results/outputs" / outname; out.mkdir(parents=True, exist_ok=True)
docs = sorted((REPO / "corpus").glob("forms_hw_de_*.pdf"))
jobs = [(d, i, img(p)) for d in docs for i, p in enumerate(pymupdf.open(d))]
t0 = time.time()
with ThreadPoolExecutor(16) as ex: res = list(ex.map(lambda j: ocr(j[2]), jobs))
w = time.time() - t0
for d in docs:
    rs = [r for j, r in zip(jobs, res) if j[0] == d]
    json.dump({"status": "ok", "pages": [t for t, _ in rs], "usage": {"in_tokens": sum(u["prompt_tokens"] for _, u in rs),
        "out_tokens": sum(u["completion_tokens"] for _, u in rs), "cost_usd": 0.0}, "meta": {"render": render, "prompt": prompt},
        "seconds": w * len(rs) / len(jobs), "wall_s": w * len(rs) / len(jobs), "n_pages": len(rs)},
        open(out / f"{d.stem}.json", "w", encoding="utf-8"), ensure_ascii=False)
print(f"{outname}: {len(jobs)} pages in {w:.0f}s")
