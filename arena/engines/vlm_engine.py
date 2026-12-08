"""OpenAI-compatible vision endpoints: generic VLM (GPT-style / Claude via proxy / vLLM) and the
KDL-Frontier-Parser. Skipped unless an endpoint is configured in arena.toml."""
import base64
import os
from concurrent.futures import ThreadPoolExecutor

import httpx

from .base import Engine, EngineResult, render_pages

PROMPT = ("Transcribe all text on this page exactly as written, in reading order, as Markdown "
          "(tables as Markdown tables). Do not summarise, translate, correct or add anything. "
          "Reproduce numbers character by character. If a region is illegible write [illegible]. "
          "If the page contains no text, return nothing.")


class OpenAICompatVLM(Engine):
    kind = "api"

    def __init__(self, name, cfg):
        super().__init__(cfg)
        self.name = name
        self.label = cfg.get("label", name)
        self.notes = cfg.get("notes", "Vision LLM transcription: the hallucination-prone class this arena guards against.")

    def _headers(self):
        key = os.environ.get(self.cfg.get("api_key_env", ""), "")
        return {"Authorization": f"Bearer {key}"} if key else {}

    def available(self):
        if not self.cfg.get("base_url") or not self.cfg.get("model"):
            return False, "no base_url/model configured in arena.toml"
        env = self.cfg.get("api_key_env")
        if env and not os.environ.get(env):
            return False, f"env var {env} not set"
        return True, "ok"

    def _payload(self, b64):
        return {**self.cfg.get("extra_body", {}), "model": self.cfg["model"], "temperature": 0, "max_tokens": self.cfg.get("max_tokens", 4096),
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": self.cfg.get("prompt", PROMPT)}]}]}

    def _page(self, png: bytes):
        b64 = base64.b64encode(png).decode()
        for attempt in range(3):  # local servers occasionally drop a connection under load
            try:
                r = httpx.post(self.cfg["base_url"].rstrip("/") + "/chat/completions", json=self._payload(b64),
                               headers=self._headers(), timeout=self.cfg.get("request_timeout_s", 300))
                r.raise_for_status()
                break
            except (httpx.TransportError, httpx.HTTPStatusError):
                if attempt == 2:
                    raise
        j = r.json()
        return j["choices"][0]["message"]["content"] or "", j.get("usage", {})

    def run(self, pdf_path, n_pages):
        imgs = render_pages(pdf_path, self.cfg.get("dpi", 150))
        with ThreadPoolExecutor(self.cfg.get("concurrency", 4)) as ex:
            res = list(ex.map(self._page, imgs))
        tin = sum(u.get("prompt_tokens", 0) for _, u in res)
        tout = sum(u.get("completion_tokens", 0) for _, u in res)
        cost = tin * self.cfg.get("price_in_per_m", 0) / 1e6 + tout * self.cfg.get("price_out_per_m", 0) / 1e6
        return EngineResult(pages=[t for t, _ in res], usage={"in_tokens": tin, "out_tokens": tout, "cost_usd": cost})


class KDLFrontier(OpenAICompatVLM):
    """KDLAI/KDL-Frontier-Parser-nano served by vLLM. EXPERIMENTAL: the model card describes a
    layout-detect -> crop -> per-region prompt pipeline; this adapter sends whole pages with the
    'Text Recognition:' prompt, which is a simplification. Greedy decoding, thinking off."""

    def __init__(self, name, cfg):
        cfg = {"label": "KDL-Frontier-Parser-nano (full-page, experimental)", "prompt": "Text Recognition:",
               "notes": "Leaderboard #1 on ParseBench. AGPL-3.0, 1.2B params, needs a GPU (vLLM).", **cfg}
        super().__init__(name, cfg)

    def _payload(self, b64):
        p = super()._payload(b64)
        p["chat_template_kwargs"] = {"enable_thinking": False}
        p["skip_special_tokens"] = False
        return p


class GraniteDoclingV2(OpenAICompatVLM):
    """ibm-granite/granite-docling-v2-2b (2.2B, Apache-2.0) served by vLLM. The model emits DocLang
    (not Markdown), so the page output is converted with docling-core's DocLang deserializer; if that
    fails for a page the tags are stripped instead. Full-page `<doclang>` prompt, greedy decoding.
    The served model id is verified against the endpoint so the 258M v1 model cannot be benchmarked by mistake."""

    REQUIRED_ID = "granite-docling-v2-2b"

    def __init__(self, name, cfg):
        cfg = {"label": "Granite-Docling-v2-2B (full-page, vLLM)", "prompt": "<doclang>", "max_tokens": 8192,
               "notes": "IBM Granite Docling V2 2B (ibm-granite/granite-docling-v2-2b), Apache-2.0. "
                        "DocLang output converted to Markdown via docling-core.", **cfg}
        super().__init__(name, cfg)

    def available(self):
        ok, why = super().available()
        if not ok:
            return ok, why
        if self.REQUIRED_ID not in self.cfg["model"].lower():
            return False, f"model must be ibm-granite/{self.REQUIRED_ID}, got {self.cfg['model']!r}"
        try:
            r = httpx.get(self.cfg["base_url"].rstrip("/") + "/models", headers=self._headers(), timeout=10)
            r.raise_for_status()
            ids = [m.get("id", "") for m in r.json().get("data", [])]
        except Exception as e:
            return False, f"cannot reach endpoint to verify the served model: {e}"
        if self.cfg["model"] not in ids:
            return False, f"endpoint does not serve {self.cfg['model']!r} (serves {ids})"
        try:
            import docling_core  # noqa: F401
        except ImportError:
            return False, "docling-core not installed (pip install docling-core)"
        return True, "ok"

    def _payload(self, b64):
        p = super()._payload(b64)
        p["skip_special_tokens"] = False  # DocLang tags / location tokens are special tokens
        return p

    @staticmethod
    def to_markdown(doclang: str) -> str:
        import re
        doclang = doclang.removesuffix("<|end_of_text|>").strip()
        try:
            from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
            return DocLangDocDeserializer().deserialize_str(doclang).export_to_markdown()
        except Exception:
            return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", doclang)).strip()

    def _page(self, png):
        text, usage = super()._page(png)
        return self.to_markdown(text), usage
