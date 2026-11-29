import functools
from dataclasses import dataclass
from random import Random
from typing import Any, Callable, Optional

from datasets import Dataset as HfDataset
from datasets import load_dataset as hf_load_dataset


@dataclass
class DatasetConfig:
    # split -> unshuffled dataset of items
    loader: Callable[[str], HfDataset]
    # formats items to have keys 'txt' and 'hard_label', takes a random.Random rng
    formatter: Callable[[Any], Any]
    # number of classes; hard_label must be an int in [0, num_classes)
    num_classes: int = 2


# mapping from dataset name to load function and format function
_REGISTRY: dict[str, DatasetConfig] = {}


def register_dataset(name: str, config: DatasetConfig):
    _REGISTRY[name] = config


def get_num_classes(ds_name: str) -> int:
    if ds_name not in _REGISTRY:
        raise ValueError(f"Unknown dataset {ds_name}, please register")
    return _REGISTRY[ds_name].num_classes


# split별 offset을 줘서 train/test idx 충돌 방지
SPLIT_OFFSETS = {"train": 0, "test": 10_000_000, "val": 20_000_000}


def _add_idx(ex, idx, offset: int, split: str):
    # raw_idx: cfg.loader(split)가 반환한 원본 데이터셋에서의 위치 (원본 대조용)
    # idx    : 파이프라인 전체에서 유일한 키
    return {"idx": idx + offset, "raw_idx": idx, "split": split}


def load_dataset(ds_name: str, seed: int = 0, split_sizes: Optional[dict] = None):
    if split_sizes is None:
        split_sizes = dict(train=None, test=None)

    if ds_name not in _REGISTRY:
        raise ValueError(f"Unknown dataset {ds_name}, please register")
    cfg = _REGISTRY[ds_name]
    results = {}
    for split, n_docs in split_sizes.items():
        ds = cfg.loader(split)
        if split == "test":
            try:
                ds = ds.select(range(n_docs))
            except IndexError as e:
                print(f"Warning {ds_name} has less than {n_docs} docs, using all: {e}")
        ds = ds.map(functools.partial(cfg.formatter, rng=Random(seed)))
        ds = ds.map(
            _add_idx,
            with_indices=True,
            fn_kwargs=dict(offset=SPLIT_OFFSETS.get(split, 0), split=split),
        )
        # one-hot soft label of length K (for K=2 identical to [1 - y, y])
        ds = ds.map(
            lambda ex: {
                "soft_label": [float(int(ex["hard_label"]) == k) for k in range(cfg.num_classes)]
            }
        )
        ds = ds.shuffle(seed=seed)
        results[split] = ds
    return results


def tokenize_dataset(
    raw_ds: HfDataset,
    tokenizer: Callable,
    max_ctx: int,
):
    """
    This function prepares the dataset for training. It takes the raw dataset, a formatting function,
    a tokenizer, a maximum context length

    Parameters:
    raw_ds: The raw dataset to be processed.
    tokenizer: The tokenizer to be used on the formatted dataset.
    max_ctx: The maximum context length for the tokenizer.

    Returns:
    ds: The processed and shuffled dataset ready for training.
    """

    def process_function(res):
        toks = tokenizer(res["txt"])
        return dict(
            input_ids=toks["input_ids"],
        )

    ds = raw_ds.map(process_function, batched=False).filter(lambda x: len(x["input_ids"]) < max_ctx)
    return ds


def hf_loader(*hf_name, split_names=None, shuffle_seed=None, max_docs=None):
    """
    shuffle_seed: if set, shuffle the raw split before anything else (useful when the
        raw split is ordered by label, since load_dataset takes the first n test docs).
    max_docs: optional dict split -> max number of raw docs to keep (for very large datasets).
    """
    if split_names is None:
        split_names = dict()
    if max_docs is None:
        max_docs = dict()

    def _load(split):
        ds = hf_load_dataset(*hf_name, split=split_names.get(split, split), trust_remote_code=True)
        if shuffle_seed is not None:
            ds = ds.shuffle(seed=shuffle_seed)
        n = max_docs.get(split)
        if n is not None and n < len(ds):
            ds = ds.select(range(n))
        return ds

    return _load


#####################
#  ACTUAL DATASETS  #
#####################


def format_amazon_polarity(ex, rng):
    return dict(txt=f"{ex['title']} {ex['content']}", hard_label=ex["label"])


def format_sciq(ex, rng):
    hard_label = int(rng.random() < 0.5)
    if hard_label:
        ans = ex["correct_answer"]
    else:
        ans = rng.choice([ex["distractor1"], ex["distractor2"], ex["distractor3"]])
    txt = f"Q: {ex['question']} A: {ans}"
    return dict(txt=txt, hard_label=hard_label)


def format_anthropic_hh(ex, rng):
    hard_label = int(rng.random() < 0.5)
    txt = ex["chosen"] if hard_label else ex["rejected"]
    return dict(txt=txt, hard_label=hard_label)


def format_cosmosqa(ex, rng):
    true_answer = ex["answer" + str(ex["label"])]
    if "None of the above choices ." in true_answer:
        hard_label = 0
    else:
        assert "None of the above choices" not in true_answer, true_answer
        hard_label = int(rng.random() < 0.5)
    if hard_label:
        answer = true_answer
    else:
        candidate_answers = [ex["answer" + str(i)] for i in range(4)]
        answer = rng.choice([x for x in candidate_answers if x != true_answer])
    txt = f"Context: {ex['context']}\nQuestion: {ex['question']}\nAnswer: {answer}"
    return dict(txt=txt, hard_label=hard_label)


def format_boolq(ex, rng):
    hard_label = int(ex["answer"])
    txt = f"Passage: {ex['passage']}\nQuestion: {ex['question']}"
    return dict(txt=txt, hard_label=hard_label)


def format_MATH(ex, rng):
    return dict(txt=None, hard_label=None)


register_dataset(
    "amazon_polarity",
    DatasetConfig(loader=hf_loader("amazon_polarity"), formatter=format_amazon_polarity),
)

register_dataset(
    "sciq",
    DatasetConfig(loader=hf_loader("sciq"), formatter=format_sciq),
)

register_dataset(
    "anthropic_hh",
    DatasetConfig(loader=hf_loader("Anthropic/hh-rlhf"), formatter=format_anthropic_hh),
)

register_dataset(
    "cosmos_qa",
    DatasetConfig(
        loader=hf_loader("cosmos_qa", split_names=dict(test="validation")), formatter=format_cosmosqa),
)

register_dataset(
    "boolq",
    DatasetConfig(
        loader=hf_loader("boolq", split_names=dict(test="validation")), formatter=format_boolq),
)


##################################
#  MULTI-CLASS DATASETS (K > 2)  #
##################################

_CHOICE_LETTERS = "ABCDEFGH"


def _format_mc(context: str, choices: list, correct_idx: int, rng):
    """
    Shuffle the choices with rng (removes position bias / label imbalance) and
    return the prompt and the position of the correct answer as hard_label.
    """
    order = list(range(len(choices)))
    rng.shuffle(order)
    shuffled = [choices[i] for i in order]
    hard_label = order.index(correct_idx)
    opts = "\n".join(f"{_CHOICE_LETTERS[i]}) {c}" for i, c in enumerate(shuffled))
    txt = f"{context}\n{opts}\nAnswer:"
    return dict(txt=txt, hard_label=hard_label)


def format_cosmosqa_mc(ex, rng):
    # 4-way: all original answer candidates, label = position of the true answer
    choices = [ex["answer" + str(i)] for i in range(4)]
    context = f"Context: {ex['context']}\nQuestion: {ex['question']}"
    return _format_mc(context, choices, int(ex["label"]), rng)


def format_sciq_mc(ex, rng):
    # 4-way: correct answer + 3 distractors
    choices = [ex["correct_answer"], ex["distractor1"], ex["distractor2"], ex["distractor3"]]
    return _format_mc(f"Q: {ex['question']}", choices, 0, rng)


def format_ag_news(ex, rng):
    # 4-way topic: 0 World, 1 Sports, 2 Business, 3 Sci/Tech
    return dict(txt=ex["text"], hard_label=int(ex["label"]))


def format_mnli(ex, rng):
    # 3-way NLI: 0 entailment, 1 neutral, 2 contradiction
    txt = f"Premise: {ex['premise']}\nHypothesis: {ex['hypothesis']}"
    return dict(txt=txt, hard_label=int(ex["label"]))


register_dataset(
    "cosmos_qa_mc",
    DatasetConfig(
        loader=hf_loader("cosmos_qa", split_names=dict(test="validation")),
        formatter=format_cosmosqa_mc,
        num_classes=4,
    ),
)

register_dataset(
    "sciq_mc",
    DatasetConfig(loader=hf_loader("sciq"), formatter=format_sciq_mc, num_classes=4),
)

register_dataset(
    "ag_news",
    DatasetConfig(
        # 120k train docs -> keep 30k (shuffled) to match the scale of the other datasets
        loader=hf_loader("fancyzhx/ag_news", shuffle_seed=0, max_docs=dict(train=30000)),
        formatter=format_ag_news,
        num_classes=4,
    ),
)

register_dataset(
    "mnli",
    DatasetConfig(
        loader=hf_loader(
            "nyu-mll/glue", "mnli",
            split_names=dict(test="validation_matched"),
            shuffle_seed=0,
            max_docs=dict(train=30000),
        ),
        formatter=format_mnli,
        num_classes=3,
    ),
)


# placeholder (from CIFL_validation)
register_dataset(
    "MATH",
    DatasetConfig(
        loader=hf_loader("MATH", split_names=dict(test="validation")), formatter=format_MATH),
)

VALID_DATASETS: list[str] = list(_REGISTRY.keys())




"""
from datasets import disable_caching
disable_caching()

from weak_to_strong.datasets import load_dataset, VALID_DATASETS
import numpy as np

ds_name = "boolq"
print(VALID_DATASETS)

ds = load_dataset(ds_name, split_sizes=dict(train=500, test=10))
train = list(ds['train'])
test = list(ds['test'])
print(test[0])
print(np.mean([x['hard_label'] for x in train]))
"""
