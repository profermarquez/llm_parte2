import os, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = os.getenv("MODEL_ID", "distilgpt2")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Tokenizer ---
tok = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")

# asegurar PAD
added_pad = False
if tok.pad_token is None:
    if tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    else:
        tok.add_special_tokens({"pad_token": "[PAD]"})
        added_pad = True

model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
if added_pad:
    model.resize_token_embeddings(len(tok))
model.config.pad_token_id = tok.pad_token_id
model.to(DEVICE).eval()

prompts = [
    "Explica el concepto de aprendizaje por refuerzo en 3 frases.",
    "Da 5 prácticas para mejorar la calidad de datos.",
    "Resume qué es RoPE y por qué se usa.",
    "Define ALiBi y su ventaja principal."
]

def gen_one(p):
    x = tok(p, return_tensors="pt").to(DEVICE)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **x,
            max_new_tokens=120,
            do_sample=True,
            top_p=0.95,
            temperature=0.7,
            pad_token_id=tok.pad_token_id,   # <-- usar pad_token_id
            use_cache=True
        )
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0
    n_new = out.shape[1] - x["input_ids"].shape[1]
    return elapsed, n_new

def gen_batch(batch_prompts):
    # padding=True ahora es seguro porque definimos pad_token
    x = tok(batch_prompts, return_tensors="pt", padding=True).to(DEVICE)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **x,
            max_new_tokens=120,
            do_sample=True,
            top_p=0.95,
            temperature=0.7,
            pad_token_id=tok.pad_token_id,   # <-- usar pad_token_id
            use_cache=True
        )
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0

    # Contar tokens nuevos por muestra (evitando pads)
    new_counts = []
    for i in range(len(batch_prompts)):
        in_len = (x["attention_mask"][i] == 1).sum().item()
        out_len = (out[i] != tok.pad_token_id).sum().item()
        new_counts.append(max(0, out_len - in_len))

    return elapsed, sum(new_counts), new_counts

def main():
    single_times, single_toks = [], []
    for p in prompts:
        e, n = gen_one(p)
        single_times.append(e); single_toks.append(n)
    total_single_time = sum(single_times)
    total_single_tok = sum(single_toks)
    print(f"Single → total {total_single_tok} tokens en {total_single_time:.2f}s (tps={total_single_tok/total_single_time:.2f})")

    e, total_new, per = gen_batch(prompts)
    print(f"Batch({len(prompts)}) → total {total_new} tokens en {e:.2f}s (tps={total_new/e:.2f})")
    print(f"Latencia promedio single vs batch (por muestra): {total_single_time/len(single_times):.2f}s vs {e:.2f}s")

if __name__ == "__main__":
    main()
