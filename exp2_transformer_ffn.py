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
# 1. DATA LOADER (TINY SHAKESPEARE CHARACTER-LEVEL BENCHMARK)
# ==============================================================================

def load_tiny_shakespeare(data_dir="./data"):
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
    train_data = data[:n]
    val_data = data[n:]
    return train_data, val_data, vocab_size

# ==============================================================================
# 2. ATTENTION LAYERS (STANDARD SOFTMAX VS. KIRCHHOFF-BECKMANN CONDUCTANCE)
# ==============================================================================

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, block_size, use_kirchhoff_attn=False, delta=1e-4):
        super().__init__()
        assert d_model % n_heads == 0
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
        qkv = self.qkv(x)
        q, k, v = qkv.split(self.d_model, dim=2)

        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # Scaled dot-product logits
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        causal_mask = self.mask[:, :, :T, :T] == 0

        if not self.use_kirchhoff_attn:
            logits = logits.masked_fill(causal_mask, float("-inf"))
            probs = F.softmax(logits, dim=-1)
        else:
            # Temperature-free Kirchhoff-Beckmann Conductance (k=1.5 -> G = c^{-2})
            c = F.softplus(-logits) + self.delta
            g = 1.0 / (c * c)
            g = g.masked_fill(causal_mask, 0.0)
            probs = g / (g.sum(dim=-1, keepdim=True) + 1e-12)

        out = (probs @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)
# ==============================================================================
# 3. FEED-FORWARD NETWORK (FFN) BLOCKS (GELU, SWIGLU, AND GROUP-KIRCHHOFF)
# ==============================================================================

class GroupKirchhoffActivation(nn.Module):
    """
    Bounded Scale-Invariant Group Kirchhoff-Beckmann Activation (k=1.5 -> G = c^{-2}).
    Applies intra-group RMS standardization followed by power-law conductance gating.
    """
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
            # Standard LLaMA/Qwen 8/3 * d_model hidden width for parameter parity
            d_swiglu = int(8 * d_model / 3)
            d_swiglu = (d_swiglu // 8) * 8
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


# ==============================================================================
# 4. COMPACT AUTOREGRESSIVE TRANSFORMER (TINY-GPT)
# ==============================================================================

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
        self.block_size = block_size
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
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
# ==============================================================================
# 5. TRAINING, EVALUATION, AND ABLATION RUNNER (TABLES 3 & 4)
# ==============================================================================

def get_batch(data, block_size, batch_size):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x, y


@torch.no_grad()
def evaluate_transformer(model, val_data, block_size=128, batch_size=64, eval_iters=25):
    model.eval()
    losses = []
    max_ffn_peak = 0.0

    # Hook to record peak activation magnitude inside FFN layers
    peaks = []
    def hook_fn(module, inp, out):
        peaks.append(out.abs().max().item())

    handles = []
    for block in model.blocks:
        handles.append(block.ffn.register_forward_hook(hook_fn))

    for _ in range(eval_iters):
        x, y = get_batch(val_data, block_size, batch_size)
        _, loss = model(x, y)
        losses.append(loss.item())

    for h in handles:
        h.remove()

    if peaks:
        max_ffn_peak = max(peaks)

    mean_loss = sum(losses) / len(losses)
    ppl = math.exp(mean_loss)
    bpc = mean_loss / math.log(2.0)
    return mean_loss, ppl, bpc, max_ffn_peak


def run_experiment(name, train_data, val_data, vocab_size,
                   use_kirchhoff_attn=False, ffn_type="GELU", group_size=8,
                   steps=600, batch_size=64, block_size=128, lr=3e-3):
    torch.manual_seed(42)
    model = TinyGPT(
        vocab_size=vocab_size,
        d_model=128,
        n_heads=4,
        n_layers=4,
        block_size=block_size,
        use_kirchhoff_attn=use_kirchhoff_attn,
        ffn_type=ffn_type,
        group_size=group_size
    )
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    t0 = time.time()
    model.train()
    for step in range(steps):
        xb, yb = get_batch(train_data, block_size, batch_size)
        optimizer.zero_grad()
        _, loss = model(xb, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    elapsed = time.time() - t0
    tokens_per_sec = (steps * batch_size * block_size) / elapsed
    val_loss, ppl, bpc, max_peak = evaluate_transformer(model, val_data, block_size=block_size)
    return n_params, val_loss, ppl, bpc, max_peak, tokens_per_sec


def main():
    print(f"Running TinyGPT FFN benchmarks on CPU ({torch.get_num_threads()} threads)...")
    train_data, val_data, vocab_size = load_tiny_shakespeare("./data")

    configs = [
        ("Standard (Softmax + GELU)", False, "GELU", 8),
        ("LLaMA-style (Softmax + SwiGLU)", False, "SwiGLU", 8),
        ("Group-Kirchhoff FFN (Ours)", False, "Group-Kirchhoff", 8),
        ("All-Kirchhoff (Attn + FFN)", True, "Group-Kirchhoff", 8),
    ]

    print("\n" + "=" * 96)
    print("TABLE 3: Autoregressive Transformer FFN Benchmark on TinyShakespeare (4 Layers, 600 Steps)")
    print("=" * 96)
    print(f"{'Architecture Variant':<32} | {'Params':>6} | {'Val Loss':>8} | {'PPL':>7} | {'BPC':>6} | {'FFN Peak':>8} | {'Tok/s':>8}")
    print("-" * 96)

    for label, k_attn, f_type, g_size in configs:
        n_p, v_loss, ppl, bpc, peak, tps = run_experiment(
            label, train_data, val_data, vocab_size,
            use_kirchhoff_attn=k_attn, ffn_type=f_type, group_size=g_size, steps=600
        )
        print(f"{label:<32} | {n_p:>5.2f}M | {v_loss:>8.4f} | {ppl:>7.2f} | {bpc:>6.3f} | {peak:>8.2f} | {tps:>8.0f}")

    print("\n" + "=" * 88)
    print("TABLE 4: Group Size N Ablation for Group-Kirchhoff FFN (All-Kirchhoff Transformer)")
    print("=" * 88)
    print(f"{'Group Size N':<20} | {'Val Loss':>10} | {'PPL':>10} | {'BPC':>10} | {'FFN Peak':>10} | {'Tok/s':>10}")
    print("-" * 88)

    for g_size in (2, 4, 8, 16, 32):
        _, v_loss, ppl, bpc, peak, tps = run_experiment(
            f"N={g_size}", train_data, val_data, vocab_size,
            use_kirchhoff_attn=True, ffn_type="Group-Kirchhoff", group_size=g_size, steps=600
        )
        print(f"N = {g_size:<16} | {v_loss:>10.4f} | {ppl:>10.2f} | {bpc:>10.3f} | {peak:>10.2f} | {tps:>10.0f}")


if __name__ == "__main__":
    main()
