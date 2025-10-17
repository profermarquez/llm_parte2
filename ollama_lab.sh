
#!/usr/bin/env bash
set -euo pipefail

# Requiere Ollama instalado y 'llama3:instruct' disponible
echo "[1/3] Pull (si no está): llama3:instruct"
ollama pull llama3:instruct || true

echo "[2/3] Crear variante Q6_K vía Modelfile"
ollama create llama3:q6k -f llama3-q6.modelfile || true

echo "[3/3] Medir latencia end-to-end"
/usr/bin/time -f "Tiempo real: %E" ollama run llama3:instruct -p "Escribe un resumen de 5 frases sobre RoPE y ALiBi en español."
/usr/bin/time -f "Tiempo real: %E" ollama run llama3:q6k     -p "Escribe un resumen de 5 frases sobre RoPE y ALiBi en español."

echo "Tamaños locales:"
ollama list
