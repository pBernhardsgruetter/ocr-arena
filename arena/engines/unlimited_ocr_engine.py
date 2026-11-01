"""Baidu Unlimited-OCR 2 (https://github.com/baidu/Unlimited-OCR, MIT, weights baidu/Unlimited-OCR-2).

Two backends, picked with `backend` in arena.toml:
  sglang        POST to a running SGLang server (the README's recommended serving path)
  transformers  load the model in-process via HF `trust_remote_code` (`model.infer_multi`); needs a CUDA GPU

The model emits layout blocks (`<PAGE><BLOCK>text[bbox]<FORK>...`), not Markdown. Raw output is split on
`<PAGE>` and each page is run through the repo's own `utils/process_unlimitedOCR2.py::convert`
(`repo_dir` in the config). Cross-page table merging is therefore not applied, since the arena scores per page."""
import base64
import importlib.util
import json
import os
import sys

import httpx

from .base import Engine, EngineResult, render_pages

PAGE = "<PAGE>"
MULTI_PROMPT = "Multi page parsing."


def _load_convert(repo_dir):
    path = os.path.join(os.path.expanduser(repo_dir), "utils", "process_unlimitedOCR2.py")
    spec = importlib.util.spec_from_file_location("process_unlimitedOCR2", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.convert


def split_pages(raw: str, n_pages: int, convert) -> list[str]:
    chunks = raw.split(PAGE)[1:] if PAGE in raw else [raw]
    pages = [convert(PAGE + c) for c in chunks]
    pages = pages[:n_pages] + [""] * (n_pages - len(pages))
    return pages


class UnlimitedOCR(Engine):
    kind = "local"

    def __init__(self, name="unlimited_ocr", cfg=None):
        cfg = cfg or {}
        super().__init__(cfg)
        self.name = name
        self.label = cfg.get("label", "Unlimited-OCR 2 (Baidu)")
        self.notes = cfg.get("notes", "Baidu VLM OCR (DeepSeek-OCR based, SR-SWA), whole document in one request. "
                                      "MIT, needs a CUDA GPU (SGLang or Transformers).")
        self._model = None

    def _repo_dir(self):
        return self.cfg.get("repo_dir", os.path.join(os.path.dirname(__file__), "..", "..", "..", "Unlimited-OCR"))

    def available(self):
        if not os.path.isfile(os.path.join(os.path.expanduser(self._repo_dir()), "utils", "process_unlimitedOCR2.py")):
            return False, "Unlimited-OCR repo not found (set repo_dir in arena.toml)"
        backend = self.cfg.get("backend")
        if backend == "sglang":
            if not self.cfg.get("base_url"):
                return False, "backend=sglang but no base_url configured"
            return True, "ok"
        if backend == "transformers":
            try:
                import torch
            except ImportError:
                return False, "torch not installed (see Unlimited-OCR README for pinned versions)"
            if not torch.cuda.is_available() and not self.cfg.get("allow_cpu"):
                return False, "no CUDA GPU (torch.cuda.is_available() is False); set allow_cpu=true to try anyway"
            return True, "ok"
        return False, "not configured: set backend = 'sglang' or 'transformers' in arena.toml"

    # ---- sglang ----
    def _run_sglang(self, pdf_path, n_pages):
        dpi = self.cfg.get("dpi", 300)
        imgs = render_pages(pdf_path, dpi)
        content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(i).decode()}}
                   for i in imgs]
        content.append({"type": "text", "text": (PAGE + "<image>") * len(imgs) + MULTI_PROMPT})
        body = {"model": self.cfg.get("model", "Unlimited-OCR-2"), "temperature": 0, "stream": False,
                "max_tokens": self.cfg.get("max_tokens_per_page", 8000) * len(imgs),
                "skip_special_tokens": False,
                "images_config": {"crop_mode": len(imgs) == 1},
                "messages": [{"role": "user", "content": content}]}
        r = httpx.post(self.cfg["base_url"].rstrip("/") + "/chat/completions", json=body,
                       timeout=self.cfg.get("request_timeout_s", 3600))
        r.raise_for_status()
        j = r.json()
        return j["choices"][0]["message"]["content"] or "", j.get("usage", {})

    # ---- transformers ----
    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModel, AutoTokenizer
            mid = self.cfg.get("model", "baidu/Unlimited-OCR-2")
            tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
            m = AutoModel.from_pretrained(mid, trust_remote_code=True, use_safetensors=True, torch_dtype=torch.bfloat16).eval()
            if torch.cuda.is_available():
                m = m.cuda()
            self._model = (tok, m)
        return self._model

    def _run_transformers(self, pdf_path, n_pages, tmp):
        tok, m = self._load()
        files = []
        for i, png in enumerate(render_pages(pdf_path, self.cfg.get("dpi", 200)), 1):
            f = os.path.join(tmp, f"page_{i}.png")
            with open(f, "wb") as fh:
                fh.write(png)
            files.append(f)
        out = os.path.join(tmp, "out")
        if len(files) == 1:
            text = m.infer(tok, image_file=files[0], output_path=out, save_results=False)
        else:
            text, _ = m.infer_multi(tok, image_files=files, output_path=out, save_results=False)
        return text or "", {}

    def run(self, pdf_path, n_pages):
        import tempfile
        convert = _load_convert(self._repo_dir())
        if self.cfg.get("backend") == "sglang":
            raw, usage = self._run_sglang(pdf_path, n_pages)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                raw, usage = self._run_transformers(pdf_path, n_pages, tmp)
        return EngineResult(pages=split_pages(raw, n_pages, convert),
                            usage={"in_tokens": usage.get("prompt_tokens", 0), "out_tokens": usage.get("completion_tokens", 0),
                                   "cost_usd": 0.0},
                            meta={"raw": raw[:200000]})
