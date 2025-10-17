
# Práctica: Arquitectura y eficiencia de inferencia (100% local)

## Requisitos
```bash
python -m venv .venv
# Linux/Mac
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install torch transformers accelerate
# Opcional (si hay GPU NVIDIA con CUDA):
pip install bitsandbytes psutil
```

## Archivos
- `lab_kvcache.py`: KV-cache ON vs OFF.
- `lab_batching.py`: throughput total vs latencia por muestra.
- `lab_quant.py`: FP16 vs Int8 vs 4-bit (requiere GPU).
- `ollama_lab.sh` + `llama3-q6.modelfile`: prueba Q4_K_M vs Q6_K en Ollama/llama.cpp.

## Ejecución rápida
```bash
python lab_kvcache.py
python lab_batching.py

# Para Ollama:
bash ollama_lab.sh
```
