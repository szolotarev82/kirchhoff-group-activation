import os
import time
import math
import gzip
import urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

torch.set_num_threads(max(1, os.cpu_count() or 4))
torch.manual_seed(42)

# ==============================================================================
# 1. ACTIVATION FUNCTIONS (BASELINES, COMPETITORS, AND OUR OPERATOR)
# ==============================================================================

class MaxoutActivation(nn.Module):
    """Classic Maxout (Goodfellow et al., 2013): hard max within group of size N."""
    def __init__(self, group_size=8):
        super().__init__()
        self.N = group_size

    def forward(self, x):
        B, D = x.shape
        x_g = x.view(B, D // self.N, self.N)
        m, _ = x_g.max(dim=-1, keepdim=True)
        return m.expand_as(x_g).reshape(B, D)

class SoftmaxLWTAActivation(nn.Module):
    """Bounded Softmax-LWTA Gated Activation: competitive gating via Softmax."""
    def __init__(self, group_size=8, temperature=1.0):
        super().__init__()
        self.N = group_size
        self.tau = temperature

    def forward(self, x):
        B, D = x.shape
        x_g = x.view(B, D // self.N, self.N)
        p = F.softmax(x_g / self.tau, dim=-1)
        bounded_sign = x_g / torch.sqrt(1.0 + x_g * x_g)
        return (self.N * bounded_sign * p).reshape(B, D)

class GroupKirchhoffActivation(nn.Module):
    """
    Bounded Scale-Invariant Group Kirchhoff-Beckmann Activation (k=1.5 -> G = c^{-2}).
    Combines bounded algebraic sign z / sqrt(1 + z^2) with unit-mean Kirchhoff
    conductance gating N * P*(z), preserving signal variance across deep layers
    while guaranteeing strict scale invariance and bounded peaks <= N.
    """
    def __init__(self, group_size=8, delta=0.05):
        super().__init__()
        self.N = group_size
        self.delta = delta

    def forward(self, x):
        B, D = x.shape
        x_g = x.view(B, D // self.N, self.N)
        rms = torch.sqrt((x_g * x_g).mean(dim=-1, keepdim=True) + 1e-8)
        z = x_g / rms
        c = F.softplus(-z) + self.delta
        g = 1.0 / (c * c)
        p = g / g.sum(dim=-1, keepdim=True)
        bounded_sign = z / torch.sqrt(1.0 + z * z)
        return (self.N * bounded_sign * p).reshape(B, D)

def get_activation(name, group_size=8):
    if name == "ReLU":
        return nn.ReLU()
    elif name == "GELU":
        return nn.GELU()
    elif name == "Maxout":
        return MaxoutActivation(group_size=group_size)
    elif name == "Softmax-LWTA":
        return SoftmaxLWTAActivation(group_size=group_size, temperature=1.0)
    elif name == "Group-Kirchhoff (Ours)":
        return GroupKirchhoffActivation(group_size=group_size)
    else:
        raise ValueError(f"Unknown activation: {name}")

# ==============================================================================
# 2. 16-LAYER DEEP RESIDUAL-FREE MLP (PURE ACTIVATION STRESS TEST)
# ==============================================================================

class DeepMLP(nn.Module):
    def __init__(self, act_name, depth=16, width=256, group_size=8):
        super().__init__()
        self.depth = depth
        self.width = width
        self.in_proj = nn.Linear(28 * 28, width)
        self.layers = nn.ModuleList([nn.Linear(width, width) for _ in range(depth)])
        self.acts = nn.ModuleList([get_activation(act_name, group_size) for _ in range(depth)])
        self.head = nn.Linear(width, 10)
        self._init_weights(act_name)

    def _init_weights(self, act_name):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if act_name in ["ReLU", "GELU"]:
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                elif act_name == "Maxout":
                    nn.init.xavier_normal_(m.weight, gain=0.5)
                else:
                    nn.init.xavier_normal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)

    def forward(self, x, inject_outlier=False, scale_shift=1.0):
        h = self.in_proj(x.view(x.size(0), -1))
        for i in range(self.depth):
            h = self.layers[i](h) * scale_shift
            if inject_outlier and i == self.depth // 2:
                mask = (torch.rand_like(h) < 0.02).float()
                h = h + mask * (10.0 * h.std())
            h = self.acts[i](h)
        return self.head(h)
# ==============================================================================
# 3. METRICS EVALUATION (ACCURACY, DEAD NEURONS, GRADIENTS, INT8 QUANTIZATION)
# ==============================================================================

@torch.no_grad()
def evaluate_accuracy(model, loader, inject_outlier=False, scale_shift=1.0):
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        logits = model(x, inject_outlier=inject_outlier, scale_shift=scale_shift)
        preds = logits.argmax(dim=-1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total

def measure_dead_neurons_and_grads(model, loader):
    """Computes % of dead neurons (zero gradient across dataset) and layer grad ratio."""
    model.train()
    model.zero_grad()
    grad_accum = [torch.zeros(model.width) for _ in range(model.depth)]
    first_layer_grad_norm = 0.0
    last_layer_grad_norm = 0.0
    batches = 0

    for x, y in loader:
        model.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()

        for i in range(model.depth):
            g_w = model.layers[i].weight.grad.abs().sum(dim=1)
            grad_accum[i] += g_w
        first_layer_grad_norm += model.layers[0].weight.grad.norm().item()
        last_layer_grad_norm += model.layers[-1].weight.grad.norm().item()
        batches += 1
        if batches >= 15:
            break

    total_neurons = model.depth * model.width
    dead_neurons = sum((g < 1e-12).sum().item() for g in grad_accum)
    dead_pct = 100.0 * dead_neurons / total_neurons
    grad_ratio = first_layer_grad_norm / max(last_layer_grad_norm, 1e-12)
    return dead_pct, grad_ratio

@torch.no_grad()
def evaluate_int8_quantized(model, loader):
    """Simulates symmetric 8-bit (INT8) post-training weight and activation quantization."""
    model.eval()
    max_act_peak = 0.0
    correct, total = 0, 0

    def quantize_tensor_int8(t):
        max_val = t.abs().max()
        if max_val < 1e-8:
            return t
        scale = max_val / 127.0
        return torch.round(t / scale).clamp(-127, 127) * scale

    q_weights = [quantize_tensor_int8(l.weight.data) for l in model.layers]
    q_in_w = quantize_tensor_int8(model.in_proj.weight.data)
    q_head_w = quantize_tensor_int8(model.head.weight.data)

    for x, y in loader:
        h = F.linear(quantize_tensor_int8(x.view(x.size(0), -1)), q_in_w, model.in_proj.bias)
        for i in range(model.depth):
            h = F.linear(quantize_tensor_int8(h), q_weights[i], model.layers[i].bias)
            h = model.acts[i](h)
            peak = h.abs().max().item()
            if peak > max_act_peak:
                max_act_peak = peak
        logits = F.linear(quantize_tensor_int8(h), q_head_w, model.head.bias)
        correct += (logits.argmax(dim=-1) == y).sum().item()
        total += y.size(0)

    return 100.0 * correct / total, max_act_peak
# ==============================================================================
# 4. DIRECT FASHION-MNIST LOADER AND EXPERIMENT RUNNER
# ==============================================================================

def load_fashion_mnist_direct(data_dir="./data"):
    os.makedirs(data_dir, exist_ok=True)
    base_url = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
    files = {
        "train_x": "train-images-idx3-ubyte.gz",
        "train_y": "train-labels-idx1-ubyte.gz",
        "test_x": "t10k-images-idx3-ubyte.gz",
        "test_y": "t10k-labels-idx1-ubyte.gz",
    }
    paths = {}
    for key, fname in files.items():
        fpath = os.path.join(data_dir, fname)
        if not os.path.exists(fpath):
            print(f"Downloading {fname}...")
            urllib.request.urlretrieve(base_url + fname, fpath)
        paths[key] = fpath

    def read_images(p):
        with gzip.open(p, "rb") as f:
            data = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 1, 28, 28)
        t = torch.from_numpy(data.copy()).float() / 255.0
        return (t - 0.2860) / 0.3530

    def read_labels(p):
        with gzip.open(p, "rb") as f:
            data = np.frombuffer(f.read(), np.uint8, offset=8)
        return torch.from_numpy(data.copy()).long()

    train_ds = TensorDataset(read_images(paths["train_x"]), read_labels(paths["train_y"]))
    test_ds = TensorDataset(read_images(paths["test_x"]), read_labels(paths["test_y"]))
    return train_ds, test_ds

def train_and_benchmark(act_name, train_loader, test_loader, lr=1e-3, epochs=8):
    model = DeepMLP(act_name=act_name, depth=16, width=256, group_size=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
    train_time = time.time() - t0

    clean_acc = evaluate_accuracy(model, test_loader)
    dead_pct, grad_ratio = measure_dead_neurons_and_grads(model, test_loader)
    return model, clean_acc, dead_pct, grad_ratio, train_time

def main():
    print(f"Running on CPU with {torch.get_num_threads()} threads...")
    train_ds, test_ds = load_fashion_mnist_direct("./data")

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)

    methods = ["ReLU", "GELU", "Maxout", "Softmax-LWTA", "Group-Kirchhoff (Ours)"]

    print("\n" + "=" * 88)
    print("TABLE 1: 16-Layer Deep MLP Stress Test on Fashion-MNIST (Standard LR=1e-3 vs High LR=5e-3)")
    print("=" * 88)
    print(f"{'Activation Method':<24} | {'LR=1e-3 Acc':>11} | {'Dead(1e-3)':>10} | {'LR=5e-3 Acc':>11} | {'Dead(5e-3)':>10} | {'Grad Ratio':>10}")
    print("-" * 88)

    trained_models_std = {}

    for m in methods:
        model_std, acc_std, dead_std, gr_std, _ = train_and_benchmark(m, train_loader, test_loader, lr=1e-3, epochs=8)
        _, acc_hi, dead_hi, _, _ = train_and_benchmark(m, train_loader, test_loader, lr=5e-3, epochs=8)
        trained_models_std[m] = (model_std, acc_std)
        print(f"{m:<24} | {acc_std:>10.2f}% | {dead_std:>9.1f}% | {acc_hi:>10.2f}% | {dead_hi:>9.1f}% | {gr_std:>10.3f}")

    print("\n" + "=" * 88)
    print("TABLE 2: Robustness to Activation Outliers (+-10 sigma), 10x Scale Shift, and INT8 Quantization")
    print("=" * 88)
    print(f"{'Activation Method':<24} | {'Clean Acc':>10} | {'Outlier Acc':>11} | {'10x Scale':>10} | {'INT8 Acc':>10} | {'Max Peak':>10}")
    print("-" * 88)

    for m in methods:
        model, clean_acc = trained_models_std[m]
        outlier_acc = evaluate_accuracy(model, test_loader, inject_outlier=True)
        scale_acc = evaluate_accuracy(model, test_loader, scale_shift=10.0)
        int8_acc, max_peak = evaluate_int8_quantized(model, test_loader)
        print(f"{m:<24} | {clean_acc:>9.2f}% | {outlier_acc:>10.2f}% | {scale_acc:>9.2f}% | {int8_acc:>9.2f}% | {max_peak:>10.2f}")

if __name__ == "__main__":
    main()
