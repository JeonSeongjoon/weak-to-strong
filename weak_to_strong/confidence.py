"""
Confidence measures for (weak) soft labels in the MULTI-CLASS (K>2) setting,
used by loss functions and difficulty classification.

Binary (K=2) call sites keep their original definitions and do not use these
(loss.py: max_k p_k, classification / identification_difficulty: 2|p - 0.5|).

All measures are in [0, 1] (higher = more confident).

- "margin"  : p_(1) - p_(2)              (top-1 minus top-2 probability)
- "maxprob" : (max_k p_k - 1/K) / (1 - 1/K)   (rescaled max probability)
- "entropy" : 1 - H(p) / log K           (normalized negative entropy)

(For reference: at K=2, "margin" == 2|p - 0.5|.)
"""
import math

import numpy as np
import torch

CONF_METHODS = ("margin", "maxprob", "entropy")
DEFAULT_CONF_METHOD = "margin"


def compute_confidence(probs, method: str = DEFAULT_CONF_METHOD):
    """
    probs: (N, K) soft labels / probabilities, torch.Tensor or np.ndarray.
           A 1-D array (N,) is interpreted as binary p(class=1).
    Returns: (N,) confidence in [0, 1], same type (torch / numpy) as input.
    """
    is_torch = isinstance(probs, torch.Tensor)
    p = probs.float() if is_torch else torch.as_tensor(np.asarray(probs, dtype=np.float32))

    if p.ndim == 1:
        p = torch.stack([1 - p, p], dim=-1)
    K = p.shape[-1]
    assert K >= 2, f"need at least 2 classes, got shape {tuple(p.shape)}"

    if method == "margin":
        top2 = p.topk(2, dim=-1).values
        conf = top2[..., 0] - top2[..., 1]
    elif method == "maxprob":
        conf = (p.max(dim=-1).values - 1.0 / K) / (1.0 - 1.0 / K)
    elif method == "entropy":
        ent = -(p * torch.log(p.clamp_min(1e-12))).sum(dim=-1)
        conf = 1.0 - ent / math.log(K)
    else:
        raise ValueError(f"unknown confidence method {method}, must be one of {CONF_METHODS}")

    conf = conf.clamp(0.0, 1.0)
    return conf if is_torch else conf.cpu().numpy()


def binseg_threshold(scores) -> float:
    """Change-point (Binseg, l2, 1 breakpoint) threshold on sorted scores. Falls back to median."""
    import ruptures as rpt

    s = np.sort(np.asarray(scores, dtype=np.float64))
    try:
        bkp = rpt.Binseg(model="l2").fit(s.reshape(-1, 1)).predict(n_bkps=1)[0]
        return float(s[min(bkp, len(s) - 1)])
    except Exception:
        return float(np.median(s))
