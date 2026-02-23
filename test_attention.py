"""Unit tests for CausalSelfAttention."""
import torch
from dataclasses import dataclass
from model import CausalSelfAttention


@dataclass
class Config:
    n_embd: int
    n_head: int
    block_size: int
    dropout: float = 0.0
    bias: bool = True


def test_output_shape():
    """Output shape should be (B, T, n_embd)."""
    torch.manual_seed(42)
    B, T, n_embd, n_head, block_size = 2, 10, 8, 2, 16
    config = Config(n_embd=n_embd, n_head=n_head, block_size=block_size, dropout=0.0, bias=True)
    attn = CausalSelfAttention(config)
    attn.eval()
    x = torch.randn(B, T, n_embd)
    with torch.no_grad():
        y = attn(x)
    assert y.shape == (B, T, n_embd), f"Expected {(B, T, n_embd)}, got {y.shape}"


def test_no_nan():
    """Output should not contain NaN or Inf."""
    torch.manual_seed(42)
    config = Config(n_embd=8, n_head=2, block_size=10, dropout=0.0, bias=True)
    attn = CausalSelfAttention(config)
    attn.eval()
    x = torch.randn(1, 5, 8)
    with torch.no_grad():
        y = attn(x)
    assert not torch.isnan(y).any() and not torch.isinf(y).any(), "Output contains NaN or Inf"


def test_causal_masking():
    """Output at position t should not depend on positions > t."""
    torch.manual_seed(42)
    config = Config(n_embd=8, n_head=2, block_size=10, dropout=0.0, bias=True)
    attn = CausalSelfAttention(config)
    attn.eval()
    x = torch.randn(1, 5, 8)
    with torch.no_grad():
        y_full = attn(x)
    x_mod = x.clone()
    x_mod[:, 3:, :] = 0.0
    with torch.no_grad():
        y_masked = attn(x_mod)
    assert torch.allclose(y_full[:, :3, :], y_masked[:, :3, :], atol=1e-5), \
        "Causal masking violated: prefix output changed when future tokens were zeroed"


if __name__ == "__main__":
    for name, fn in [
        ("Output shape", test_output_shape),
        ("No NaN/Inf", test_no_nan),
        ("Causal masking", test_causal_masking),
    ]:
        try:
            fn()
            print(f"  PASSED: {name}")
        except Exception as e:
            print(f"  FAILED: {name} — {e}")
            raise
    print("\nAll attention tests passed.")
