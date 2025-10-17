# proyectar es pasar un vector a otro espacio mediante una capa lineal aprendida
# projection_demo.py
import torch
import torch.nn as nn

# ---- Semilla y dims pequeñas para que sea legible ----
torch.manual_seed(0)
B, T, d = 1, 4, 6      # batch, tiempo, dimensión de embedding
h, d_h = 3, 2          # cabezas y dimensión por cabeza (h * d_h = d? no es obligatorio)

# ---- Datos de ejemplo (X) ----
# 4 tokens con 6 features cada uno (valores redondeados para leer mejor)
X = torch.tensor([[
    [ 0.10, -0.20,  0.30,  0.40, -0.50,  0.60],   # t1
    [ 0.05,  0.10, -0.15,  0.20,  0.25, -0.30],   # t2
    [ 0.00,  0.10,  0.20, -0.10,  0.00,  0.05],   # t3
    [-0.20,  0.10,  0.00,  0.30, -0.10,  0.40],   # t4
]], dtype=torch.float)

print("X shape:", X.shape, "-> (B, T, d)")# devuelve las dimensiones (tamaño) del tensor X como una tupla.
print("X[0, :, :]:\n", X[0])

# ---- Capas lineales sin bias (proyecciones aprendidas) ----
Wq = nn.Linear(d, h*d_h, bias=False)
Wk = nn.Linear(d, h*d_h, bias=False)
Wv = nn.Linear(d, h*d_h, bias=False)

# Para que sea determinista/legible, seteamos pesos manuales pequeños
with torch.no_grad():
    # pesos con patrón simple: filas con rampas
    Wq.weight.copy_(torch.tensor([
        [0.10, 0.05, 0.00, -0.05, -0.10, 0.15],   # -> 1er par (head 1)
        [0.02, 0.03, 0.04,  0.05,  0.06, 0.07],
        [0.01, 0.00, 0.02,  0.00, -0.01, 0.03],   # -> 2do par (head 2)
        [0.00, 0.01, 0.00,  0.02,  0.00, 0.01],
        [0.05,-0.02, 0.03, -0.01,  0.02, 0.00],   # -> 3er par (head 3)
        [0.01, 0.01, 0.01,  0.01,  0.01, 0.01],
    ]))
    Wk.weight.copy_(Wq.weight * 1.2)  # K distinto pero relacionado
    Wv.weight.copy_(Wq.weight * 0.8)  # V distinto pero relacionado

print("\nWq.weight shape:", Wq.weight.shape, "(h*d_h, d)")
print("Wq.weight (primeras filas):\n", Wq.weight[:3])

# ---- Proyecciones planas (sin reacomodar por cabezas) ----
Q_flat = Wq(X)  # (B, T, h*d_h)
K_flat = Wk(X)
V_flat = Wv(X)

print("\nQ_flat shape:", Q_flat.shape, "-> (B, T, h*d_h)")
print("Q_flat[0, 0, :]:", Q_flat[0, 0])  # token t1
print("Q_flat[0, 1, :]:", Q_flat[0, 1])  # token t2

# ---- Reacomodo por cabezas: (B, T, h, d_h) ----
Q = Q_flat.view(B, T, h, d_h)
K = K_flat.view(B, T, h, d_h)
V = V_flat.view(B, T, h, d_h)

print("\nQ shape:", Q.shape, "-> (B, T, h, d_h)")
print("Q[0, 0, 0, :]  # token t1, cabeza 1:", Q[0, 0, 0, :])
print("Q[0, 0, 1, :]  # token t1, cabeza 2:", Q[0, 0, 1, :])
print("Q[0, 0, 2, :]  # token t1, cabeza 3:", Q[0, 0, 2, :])

# ---- Verificación didáctica: Q_flat = X @ Wq^T (fila a fila)
t = 0  # token t1
Q_manual_t1 = X[0, t] @ Wq.weight.T
print("\nChequeo manual (t1):")
print("X[0, t1] @ Wq^T:", Q_manual_t1)
print("Q_flat[0, t1]:   ", Q_flat[0, t])

# ---- Mini-ejemplo de una cabeza: similitud Q·K^T (sin softmax, solo para ver)
head = 0
# matriz (T x d_h) para una cabeza
Qh = Q[0, :, head, :]   # (T, d_h)
Kh = K[0, :, head, :]   # (T, d_h)
scores = Qh @ Kh.T      # (T, T)
print(f"\nScores (head {head}) shape:", scores.shape, "-> (T, T)")
print("Scores (head 0) entre tokens:\n", scores)

# ---- Mostrar valores V por cabeza (para intuir la mezcla)
Vh = V[0, :, head, :]
print(f"\nValores V (head {head}) (primeras filas):\n", Vh)