import os
import time
import math
import urllib.request
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(max(1, os.cpu_count() or 4))
torch.manual_seed(42)

# ==============================================================================
# 1. DATA LOADER (PROJECT GUTENBERG SHAKESPEARE BENCHMARK SLICE)
# ==============================================================================

def load_shakespeare(data_dir="./data"):
    os.makedirs(data_dir, exist_ok=True)
    fpath = os.path.join(data_dir, "shakespeare_gutenberg.txt")
    if not os.path.exists(fpath):
        url = "https://www.gutenberg.org/cache/epub/100/pg100.txt"
        print("Downloading Shakespeare corpus from official Project Gutenberg...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(fpath, "wb") as out:
            out.write(resp.read())

    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()[:1115394]

    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

    n = int(0.9 * len(data))
    return data[:n], data[n:], vocab_size

# ==============================================================================
# 2. ATTENTION AND GROUP KIRCHHOFF-BECKMANN ACTIVATION (k=1.5 -> G = c^{-2})
# ==============================================================================

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, block_size, use_kirchhoff_attn=False, delta=1e-4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_kirchhoff_attn = use_kirchhoff_attn
        self.delta = delta

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
        )

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.d_model, dim=2)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        causal_mask = self.mask[:, :, :T, :T] == 0

        if not self.use_kirchhoff_attn:
            logits = logits.masked_fill(causal_mask, float("-inf"))
            probs = F.softmax(logits, dim=-1)
        else:
            c = F.softplus(-logits) + self.delta
            g = 1.0 / (c * c)
            g = g.masked_fill(causal_mask, 0.0)
            probs = g / (g.sum(dim=-1, keepdim=True) + 1e-12)

        out = (probs @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)

class GroupKirchhoffActivation(nn.Module):
    """Canonical Group Kirchhoff-Beckmann Activation (k=1.5 -> G = c^{-2})."""
    def __init__(self, group_size=8, delta=0.05):
        super().__init__()
        self.N = group_size
        self.delta = delta

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])
        B_T, D = x_flat.shape
        x_g = x_flat.view(B_T, D // self.N, self.N)

        rms = torch.sqrt((x_g * x_g).mean(dim=-1, keepdim=True) + 1e-8)
        z = x_g / rms
        c = F.softplus(-z) + self.delta
        g = 1.0 / (c * c)
        p = g / g.sum(dim=-1, keepdim=True)

        bounded_sign = z / torch.sqrt(1.0 + z * z)
        return (self.N * bounded_sign * p).reshape(orig_shape)
# ==============================================================================
# 3. FFN BLOCKS AND TINY-GPT TRANSFORMER ARCHITECTURE
# ==============================================================================

class TransformerFFN(nn.Module):
    def __init__(self, d_model, ffn_type="GELU", group_size=8):
        super().__init__()
        self.ffn_type = ffn_type
        d_ff = 4 * d_model

        if ffn_type == "GELU":
            self.w1 = nn.Linear(d_model, d_ff, bias=False)
            self.w2 = nn.Linear(d_ff, d_model, bias=False)
            self.act = nn.GELU()
        elif ffn_type == "SwiGLU":
            d_swiglu = ((int(8 * d_model / 3)) // 8) * 8
            self.w_gate = nn.Linear(d_model, d_swiglu, bias=False)
            self.w_up = nn.Linear(d_model, d_swiglu, bias=False)
            self.w_down = nn.Linear(d_swiglu, d_model, bias=False)
        elif ffn_type == "Group-Kirchhoff":
            self.w1 = nn.Linear(d_model, d_ff, bias=False)
            self.w2 = nn.Linear(d_ff, d_model, bias=False)
            self.act = GroupKirchhoffActivation(group_size=group_size)
        else:
            raise ValueError(f"Unknown FFN type: {ffn_type}")

    def forward(self, x):
        if self.ffn_type == "SwiGLU":
            return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
        return self.w2(self.act(self.w1(x)))

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, block_size, use_kirchhoff_attn, ffn_type, group_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(
            d_model, n_heads, block_size, use_kirchhoff_attn=use_kirchhoff_attn
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = TransformerFFN(d_model, ffn_type=ffn_type, group_size=group_size)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=4, block_size=128,
                 use_kirchhoff_attn=False, ffn_type="GELU", group_size=8):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, block_size, use_kirchhoff_attn, ffn_type, group_size)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

# ==============================================================================
# 4. ROBUSTNESS EVALUATION: OUTLIERS (+-8 SIGMA), INT8 AND INT4 QUANTIZATION
# ==============================================================================

def get_batch(data, block_size, batch_size):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x, y

def quantize_tensor_nbits(t, num_bits=8):
    qmax = (1 << (num_bits - 1)) - 1  # 127 for INT8, 7 for INT4
    max_val = t.abs().max()
    if max_val < 1e-8:
        return t
    scale = max_val / float(qmax)
    return torch.round(t / scale).clamp(-qmax, qmax) * scale

@torch.no_grad()
def evaluate_ppl(model, val_data, block_size=128, batch_size=32, eval_iters=25,
                 inject_outlier=False, quant_bits=None):
    model.eval()
    handles = []

    # Optional hook for impulsive hidden-state outliers (+-8 sigma)
    if inject_outlier:
        def outlier_hook(module, inp, out):
            mask = (torch.rand_like(out) < 0.03).float()
            return out + mask * (8.0 * out.std())
        for block in model.blocks:
            handles.append(block.ffn.register_forward_hook(outlier_hook))

    # Optional hook for post-training weight & activation quantization (INT8 / INT4)
    orig_weights = {}
    if quant_bits is not None:
        for name, param in model.named_parameters():
            if param.ndim >= 2:
                orig_weights[name] = param.data.clone()
                param.data.copy_(quantize_tensor_nbits(param.data, quant_bits))

        def act_quant_hook(module, inp, out):
            return quantize_tensor_nbits(out, quant_bits)
        for block in model.blocks:
            handles.append(block.attn.register_forward_hook(act_quant_hook))
            handles.append(block.ffn.register_forward_hook(act_quant_hook))

    losses = []
    for _ in range(eval_iters):
        xb, yb = get_batch(val_data, block_size, batch_size)
        _, loss = model(xb, yb)
        losses.append(loss.item())

    for h in handles:
        h.remove()
    if orig_weights:
        for name, param in model.named_parameters():
            if name in orig_weights:
                param.data.copy_(orig_weights[name])

    mean_loss = sum(losses) / len(losses)
    return math.exp(min(mean_loss, 20.0))

# ==============================================================================
# 5. MAIN BENCHMARK RUNNER (TABLE 5)
# ==============================================================================

def main():
    print(f"Running Transformer Stress & Quantization Benchmark on CPU ({torch.get_num_threads()} threads)...")
    train_data, val_data, vocab_size = load_shakespeare("./data")

    configs = [
        ("Standard (Softmax + GELU)", False, "GELU"),
        ("LLaMA-style (Softmax + SwiGLU)", False, "SwiGLU"),
        ("Group-Kirchhoff FFN (Ours)", False, "Group-Kirchhoff"),
        ("All-Kirchhoff (Attn + FFN)", True, "Group-Kirchhoff"),
    ]

    results = []
    steps = 400
    batch_size = 32
    block_size = 128

    for label, k_attn, f_type in configs:
        print(f"\nTraining [{label}] for {steps} steps...")
        torch.manual_seed(42)
        model = TinyGPT(
            vocab_size=vocab_size, d_model=128, n_heads=4, n_layers=4,
            block_size=block_size, use_kirchhoff_attn=k_attn, ffn_type=f_type, group_size=8
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

        model.train()
        for step in range(steps):
            xb, yb = get_batch(train_data, block_size, batch_size)
            optimizer.zero_grad()
            _, loss = model(xb, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if (step + 1) % 100 == 0:
                print(f"  step {step + 1}/{steps} | train_loss={loss.item():.4f}", flush=True)

        clean_ppl = evaluate_ppl(model, val_data)
        outlier_ppl = evaluate_ppl(model, val_data, inject_outlier=True)
        int8_ppl = evaluate_ppl(model, val_data, quant_bits=8)
        int4_ppl = evaluate_ppl(model, val_data, quant_bits=4)
        results.append((label, clean_ppl, outlier_ppl, int8_ppl, int4_ppl))

    print("\n" + "=" * 92)
    print("TABLE 5: Transformer Robustness to Hidden Outliers (+-8 sigma) and Low-Bit Quantization")
    print("=" * 92)
    print(f"{'Architecture Variant':<32} | {'Clean PPL':>10} | {'Outlier PPL':>12} | {'INT8 PPL':>10} | {'INT4 PPL':>10}")
    print("-" * 92)
    for label, c_ppl, o_ppl, q8_ppl, q4_ppl in results:
        print(f"{label:<32} | {c_ppl:>10.2f} | {o_ppl:>12.2f} | {q8_ppl:>10.2f} | {q4_ppl:>10.2f}")

if __name__ == "__main__":
    main()
