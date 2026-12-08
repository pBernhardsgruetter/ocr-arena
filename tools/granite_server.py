"""Minimal OpenAI-compatible /v1/chat/completions + /v1/models server for ibm-granite/granite-docling-v2-2b
using Transformers (for machines where vLLM can't hold the model, e.g. a 4 GB GPU). Weights are the unmodified
bf16 checkpoint; layers that do not fit the GPU budget are placed on the CPU. Greedy decoding, one request at a time."""
import argparse, base64, io, threading, time

import torch
import uvicorn
from fastapi import FastAPI
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "ibm-granite/granite-docling-v2-2b"
ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8081)
ap.add_argument("--gpu-gib", type=float, default=3.0, help="GPU memory budget for weights (0 = CPU only)")
ap.add_argument("--dtype", default="bfloat16")
a = ap.parse_args()

dtype = getattr(torch, a.dtype)
processor = AutoProcessor.from_pretrained(MODEL_ID)
kw = {"dtype": dtype}
if a.gpu_gib > 0 and torch.cuda.is_available():
    kw.update(device_map="auto", max_memory={0: f"{a.gpu_gib}GiB", "cpu": "26GiB"})
model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **kw).eval()
print("loaded", MODEL_ID, "dtype", dtype, "device_map", getattr(model, "hf_device_map", "cpu"), flush=True)
lock = threading.Lock()
app = FastAPI()


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]}


@app.post("/v1/chat/completions")
def chat(req: dict):
    assert req.get("model") == MODEL_ID, f"this server only serves {MODEL_ID}"
    image, prompt = None, ""
    for part in req["messages"][-1]["content"]:
        if part["type"] == "image_url":
            image = Image.open(io.BytesIO(base64.b64decode(part["image_url"]["url"].split(",", 1)[1]))).convert("RGB")
        elif part["type"] == "text":
            prompt = part["text"]
    msgs = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    with lock:
        t0 = time.time()
        inputs = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                               return_tensors="pt").to(model.device, dtype=dtype)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=req.get("max_tokens", 8192), do_sample=False)
        gen = out[0, inputs["input_ids"].shape[1]:]
        text = processor.decode(gen, skip_special_tokens=False).removesuffix(processor.tokenizer.eos_token)
        print(f"page: in={inputs['input_ids'].shape[1]} out={len(gen)} tok {time.time()-t0:.0f}s", flush=True)
    return {"id": "x", "object": "chat.completion", "model": MODEL_ID,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": int(inputs["input_ids"].shape[1]), "completion_tokens": int(len(gen)), "total_tokens": 0}}


uvicorn.run(app, host="127.0.0.1", port=a.port)
