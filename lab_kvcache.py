
import os, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = os.getenv("MODEL_ID", "distilgpt2")  # liviano para demo
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL_ID)
if tok.eos_token_id is None:
    tok.pad_token = tok.eos_token = tok.pad_token or tok.eos_token or tok.unk_token or "."

model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
model.to(DEVICE).eval()

PROMPT = "Resume en español las ventajas y desventajas de los LLM en salud."
inputs = tok(PROMPT, return_tensors="pt").to(DEVICE)

def bench(use_cache: bool, max_new_tokens=200, runs=3):
    times, toks = [], []
    for _ in range(runs):
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.eos_token_id,
                use_cache=use_cache,
            )
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        new = out.shape[1] - inputs["input_ids"].shape[1]
        times.append(dt); toks.append(new)
    avg_time = sum(times) / len(times)
    avg_new = sum(toks) / len(toks)
    tps = avg_new / avg_time if avg_time > 0 else float("nan")
    return avg_new, avg_time, tps

def main():
    print(f"Modelo: {MODEL_ID} | Dispositivo: {DEVICE}")
    for flag in (True, False):
        avg_toks, avg_time, tps = bench(flag)
        print(f"use_cache={flag}: {avg_toks:.1f} tokens en {avg_time:.2f}s → {tps:.2f} tok/s")

if __name__ == "__main__":
    main()
