import torch
import torch.nn.functional as F

def sdpa(q, k, v, q_lens=None, k_lens=None, dropout_p=0.,
         softmax_scale=None, q_scale=None, causal=False,
         window_size=(-1, -1), deterministic=False, dtype=torch.bfloat16,
         version=None):
    assert window_size == (-1, -1)
    if q_scale is not None:
        q = q * q_scale
    q = q.transpose(1, 2).to(dtype)
    k = k.transpose(1, 2).to(dtype)
    v = v.transpose(1, 2).to(dtype)
    mask = None
    if k_lens is not None:
        lengths = torch.as_tensor(k_lens, device=q.device).reshape(-1)
        keys = torch.arange(k.shape[-2], device=q.device)
        mask = (keys[None, None, None, :] < lengths[:, None, None, None])
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=dropout_p,
        is_causal=causal, scale=softmax_scale)
    return out.transpose(1, 2).contiguous()
