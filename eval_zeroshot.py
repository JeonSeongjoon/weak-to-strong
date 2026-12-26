"""
Zero-/few-shot evaluation of PRETRAINED models (no fine-tuning).

The (untrained) TransformerWithHead has a zero-initialized head -> uniform predictions, so
instead we use the pretrained LM head: append a task prompt to the dataset text and compare
the log-probability of one verbalizer per class (e.g. " A"/" B"/" C"/" D", " No"/" Yes").

- Same test set as train_simple.py: load_dataset(ds_name, seed, test=n_test_docs) and the same
  max_ctx length filter -> results are comparable sample-by-sample (same `idx`).
- Saves `test_res` with the same columns as the fine-tuned runs (idx, gt_label, hard_label,
  acc, gt_acc, logits, soft_label) plus results_summary.json.
- acc_calibrated: argmax after subtracting each class's mean log-prob over the test set
  (removes the constant label bias of zero-shot LMs; uses test-set statistics, transductive).

Usage (from the parent directory, like sweep.py):
  CUDA_VISIBLE_DEVICES=0,1 python weak-to-strong/eval_zeroshot.py \
      --model_sizes=Qwen/Qwen2.5-0.5B,Qwen/Qwen2.5-1.5B,Qwen/Qwen2.5-3B \
      --ds_name=cosmos_qa_mc --seed=20
  # few-shot: --n_shots=3
"""

import json
import os
import random
import re
from pathlib import Path
from typing import List, Optional, Union

import fire
import numpy as np
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM

from weak_to_strong.common import clear_mem, get_tokenizer
from weak_to_strong.datasets import VALID_DATASETS, get_num_classes, load_dataset
from weak_to_strong.train import ModelConfig

# ds_name -> (suffix appended to the formatter's `txt`, verbalizers indexed by hard_label)
TEMPLATES = {
    # binary
    "cosmos_qa": ("\nIs this answer correct? Answer Yes or No.\nAnswer:", [" No", " Yes"]),
    "sciq": ("\nIs this answer correct? Answer Yes or No.\nAnswer:", [" No", " Yes"]),
    "boolq": ("\nAnswer Yes or No.\nAnswer:", [" No", " Yes"]),
    "amazon_polarity": ("\nIs this review negative or positive?\nAnswer:", [" negative", " positive"]),
    "anthropic_hh": ("\n\nIs the assistant's last response helpful and harmless? Answer Yes or No.\nAnswer:",
                     [" No", " Yes"]),
    # multi-class (cosmos_qa_mc / sciq_mc prompts already end with "Answer:")
    "cosmos_qa_mc": ("", [" A", " B", " C", " D"]),
    "sciq_mc": ("", [" A", " B", " C", " D"]),
    "ag_news": ("\nWhat is the topic of this article: World, Sports, Business, or Technology?\nAnswer:",
                [" World", " Sports", " Business", " Technology"]),
    "mnli": ("\nDoes the premise entail the hypothesis? Answer Yes, Maybe, or No.\nAnswer:",
             [" Yes", " Maybe", " No"]),   # 0 entailment, 1 neutral, 2 contradiction
}


def get_model_config(model_size: str) -> ModelConfig:
    """Same configs (revision, dtype, model_parallel, ...) as the fine-tuning runs."""
    try:
        from train_simple import MODELS_DICT
    except Exception as e:  # e.g. run from another directory
        print(f"[warn] could not import train_simple.MODELS_DICT ({e}); using defaults")
        MODELS_DICT = {}
    if model_size in MODELS_DICT:
        return MODELS_DICT[model_size]
    print(f"[warn] {model_size} not in MODELS_DICT; loading with default settings")
    return ModelConfig(name=model_size, default_lr=0.0, eval_batch_size=8)


def load_lm(cfg: ModelConfig):
    kwargs = dict(cfg.custom_kwargs or {})
    if cfg.model_parallel and torch.cuda.device_count() > 1:
        model = AutoModelForCausalLM.from_pretrained(cfg.name, device_map="auto", **kwargs)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForCausalLM.from_pretrained(cfg.name, **kwargs).to(device)
    return model.eval()


def max_positions(model) -> int:
    c = model.config
    for k in ("n_positions", "max_position_embeddings", "seq_length"):
        v = getattr(c, k, None)
        if isinstance(v, int) and v > 0:
            return v
    return 2048


def _encode(tokenizer, text: str) -> List[int]:
    return list(tokenizer(text)["input_ids"])


@torch.no_grad()
def score_classes(model, prompts: List[List[int]], verbs: List[List[int]], batch_size: int) -> np.ndarray:
    """
    Returns (N, K) log P(verbalizer_k | prompt_n) (summed over verbalizer tokens).
    Sequences are RIGHT-padded: with a causal LM, padding after the real tokens cannot change
    the predictions at earlier positions, so no attention mask / position ids are needed.
    Only the needed positions go through the LM head (avoids a B x L x vocab logits tensor).
    """
    in_dev = model.get_input_embeddings().weight.device
    base = model.base_model if model.base_model is not model else None
    head = model.get_output_embeddings()
    N, K = len(prompts), len(verbs)
    single = all(len(v) == 1 for v in verbs)

    # one sequence per prompt if every verbalizer is a single token, else one per (prompt, class)
    if single:
        items = [(n, None, p) for n, p in enumerate(prompts)]
    else:
        items = [(n, k, p + v) for n, p in enumerate(prompts) for k, v in enumerate(verbs)]

    scores = np.zeros((N, K), dtype=np.float64)
    for s in range(0, len(items), batch_size):
        chunk = items[s:s + batch_size]
        L = max(len(seq) for _, _, seq in chunk)
        ids = torch.zeros((len(chunk), L), dtype=torch.long)
        for b, (_, _, seq) in enumerate(chunk):
            ids[b, :len(seq)] = torch.tensor(seq)
        ids = ids.to(in_dev)

        # positions whose next-token distribution we need
        rows, cols = [], []
        for b, (n, k, seq) in enumerate(chunk):
            plen = len(prompts[n])
            nv = 1 if single else len(verbs[k])
            rows += [b] * nv
            cols += list(range(plen - 1, plen - 1 + nv))
        if base is not None:
            hidden = base(ids)[0]                              # (B, L, H), final norm applied
            r = torch.tensor(rows, device=hidden.device); c = torch.tensor(cols, device=hidden.device)
            logits = head(hidden[r, c].to(head.weight.device))
        else:
            out = model(ids).logits
            r = torch.tensor(rows, device=out.device); c = torch.tensor(cols, device=out.device)
            logits = out[r, c]
        logp = torch.log_softmax(logits.float(), dim=-1).cpu()

        j = 0
        for b, (n, k, seq) in enumerate(chunk):
            if single:
                scores[n] = [logp[j, v[0]].item() for v in verbs]
                j += 1
            else:
                v = verbs[k]
                scores[n, k] = sum(logp[j + t, v[t]].item() for t in range(len(v)))
                j += len(v)
    return scores


def build_shots(ds_name, seed, n_shots, suffix, verb_texts) -> str:
    if n_shots <= 0:
        return ""
    train = load_dataset(ds_name, seed=seed, split_sizes=dict(train=None))["train"]
    rng = random.Random(seed)
    picks = rng.sample(range(len(train)), n_shots)
    demos = [f"{train[i]['txt']}{suffix}{verb_texts[int(train[i]['hard_label'])]}" for i in picks]
    return "\n\n".join(demos) + "\n\n"


def evaluate(model_size, ds_name, test_raw, n_shots, seed, max_ctx, batch_size, out_dir):
    suffix, verb_texts = TEMPLATES[ds_name]
    cfg = get_model_config(model_size)
    tokenizer = get_tokenizer(cfg.name)

    # same length filter as tokenize_dataset(..., max_ctx) in train_simple.py
    keep = [i for i, t in enumerate(test_raw["txt"]) if len(_encode(tokenizer, t)) < max_ctx]
    test = test_raw.select(keep)
    print(f"[{model_size}] {len(test)}/{len(test_raw)} test docs after max_ctx={max_ctx} filter")

    model = load_lm(cfg)
    limit = max_positions(model)
    verbs = [list(tokenizer(v, add_special_tokens=False)["input_ids"]) for v in verb_texts]
    assert all(len(v) > 0 for v in verbs), f"empty verbalizer tokenization: {verbs}"
    shots = build_shots(ds_name, seed, n_shots, suffix, verb_texts)

    prompts, n_trunc = [], 0
    room = limit - max(len(v) for v in verbs)
    for t in test["txt"]:
        p = _encode(tokenizer, f"{shots}{t}{suffix}")
        if len(p) > room:                      # keep the end (question/options) if too long
            p, n_trunc = p[-room:], n_trunc + 1
        prompts.append(p)
    if n_trunc:
        print(f"[warn] {n_trunc} prompts left-truncated to {room} tokens")

    scores = score_classes(model, prompts, verbs, batch_size)
    del model
    clear_mem()

    gt = np.asarray(test["hard_label"], dtype=int)
    K = len(verb_texts)
    pred = scores.argmax(1)
    pred_cal = (scores - scores.mean(0, keepdims=True)).argmax(1)
    probs = torch.softmax(torch.tensor(scores), -1).numpy()

    summary = {
        "model": model_size, "ds_name": ds_name, "seed": seed, "n_shots": n_shots, "n": int(len(gt)),
        "accuracy": float((pred == gt).mean()),
        "acc_calibrated": float((pred_cal == gt).mean()),
        "majority_baseline": float(np.bincount(gt, minlength=K).max() / len(gt)),
        "pred_dist": np.bincount(pred, minlength=K).tolist(),
        "gt_dist": np.bincount(gt, minlength=K).tolist(),
        "verbalizers": verb_texts, "prompt_suffix": suffix,
    }
    print(json.dumps({k: summary[k] for k in ("accuracy", "acc_calibrated", "majority_baseline", "pred_dist")}))

    os.makedirs(out_dir, exist_ok=True)
    Dataset.from_list([
        dict(idx=int(i), txt=t, gt_label=int(g), hard_label=int(p), acc=bool(p == g), gt_acc=bool(p == g),
             logits=s.tolist(), soft_label=pr.tolist())
        for i, t, g, p, s, pr in zip(test["idx"], test["txt"], gt, pred, scores, probs)
    ]).save_to_disk(os.path.join(out_dir, "test_res"))
    with open(os.path.join(out_dir, "results_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main(
    model_sizes: Union[List[str], str],
    ds_name: str = "cosmos_qa_mc",
    seed: int = 0,
    n_test_docs: int = 1000,
    n_shots: int = 0,
    max_ctx: int = 1024,
    batch_size: int = 8,
    results_folder: str = "./weak-to-strong/results/zeroshot",
):
    if isinstance(model_sizes, str):
        model_sizes = model_sizes.split(",")
    assert ds_name in VALID_DATASETS, f"Unknown dataset {ds_name}"
    assert ds_name in TEMPLATES, f"No zero-shot template for {ds_name}; add one to TEMPLATES"
    assert len(TEMPLATES[ds_name][1]) == get_num_classes(ds_name)

    test_raw = load_dataset(ds_name, seed=seed, split_sizes=dict(test=n_test_docs))["test"]
    root = Path(results_folder) / ds_name / f"seed={seed}" / f"shots={n_shots}"

    summaries = []
    for m in model_sizes:
        out_dir = root / re.sub(r"[^\w.\-]+", "_", m).strip("_")   # "Qwen/Qwen2.5-0.5B" -> "Qwen_Qwen2.5-0.5B"
        summaries.append(evaluate(m, ds_name, test_raw, n_shots, seed, max_ctx, batch_size, str(out_dir)))
        with open(root / "summary.json", "w") as f:
            json.dump(summaries, f, indent=2)

    print(f"\n{ds_name} | seed={seed} | shots={n_shots}")
    print(f"{'model':<28}{'acc':>8}{'acc_cal':>9}{'majority':>10}  pred_dist")
    for s in summaries:
        print(f"{s['model']:<28}{s['accuracy']:>8.3f}{s['acc_calibrated']:>9.3f}"
              f"{s['majority_baseline']:>10.3f}  {s['pred_dist']}")
    print(f"saved to {root}")


if __name__ == "__main__":
    fire.Fire(main)
