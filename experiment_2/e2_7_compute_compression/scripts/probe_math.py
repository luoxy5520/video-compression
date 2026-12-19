"""Token layout, fixed-scale quantization, and paired probe masks."""
import numpy as np

SHAPE = (16, 5, 60, 104)
TOKENS = 7800
SLICE = 1560


def token_view(latent):
    return latent.reshape(16, 5, 30, 2, 52, 2).transpose(1, 2, 4, 3, 5, 0).reshape(TOKENS, 64)


def latent_view(tokens):
    return tokens.reshape(5, 30, 52, 2, 2, 16).transpose(5, 0, 1, 3, 2, 4).reshape(SHAPE)


def masks(scores):
    by_slice = np.argsort(scores.reshape(5, SLICE), axis=1, kind="stable")
    groups = [np.sort((chunk + np.arange(5)[:, None]*SLICE).ravel())
              for chunk in np.split(by_slice, 5, axis=1)]
    result = {f"G{i}": group for i, group in enumerate(groups, 1)}
    for seed in (27101, 27102, 27103):
        rng = np.random.default_rng(seed)
        result[f"random_{seed}"] = np.concatenate([
            np.sort(rng.choice(SLICE, 312, replace=False)) + t * SLICE for t in range(5)
        ])
    return result


def quantize(latent, locations, bits):
    limit = (1 << (bits - 1)) - 1
    scale = np.maximum(np.abs(latent).max(axis=(1, 2, 3)) / limit, 1e-12)
    tokens = token_view(latent).copy()
    selected = tokens[locations]
    scales = np.tile(scale, 4)
    symbols = np.clip(np.rint(selected / scales), -limit, limit)
    tokens[locations] = symbols * scales
    return latent_view(tokens)
