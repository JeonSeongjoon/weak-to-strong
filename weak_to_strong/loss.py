import torch
import numpy as np

from weak_to_strong.confidence import (
    DEFAULT_CONF_METHOD,
    binseg_threshold,
    compute_confidence,
)


class LossFnBase:
    def __call__(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        This function calculates the loss between logits and labels.
        """
        raise NotImplementedError


#####################################################################
#  Binary (K=2) vs multi-class (K>2)                                #
#  - Binary   : original definitions, unchanged                     #
#  - Multi    : conf_method / restrict_topk options apply           #
#####################################################################

def label_confidence(labels: torch.Tensor, conf_method: str = DEFAULT_CONF_METHOD) -> torch.Tensor:
    """Confidence of weak soft labels (N, K)."""
    if labels.size(-1) == 2:
        # [Binary] original definition: max_k p_k  (in [0.5, 1])
        return labels.max(dim=-1).values
    # [Multi-class] margin / maxprob / entropy  (in [0, 1])
    return compute_confidence(labels, conf_method)


def strong_pseudo_label(
    logits: torch.Tensor,
    labels: torch.Tensor,
    restrict_topk: int = None,
) -> torch.Tensor:
    """One-hot pseudo label from the strong model's own prediction (detached)."""
    K = logits.size(-1)
    scores = logits.detach()

    if K == 2:
        # [Binary] original: plain strong argmax
        return torch.nn.functional.one_hot(scores.argmax(dim=-1), num_classes=K).float()

    # [Multi-class] optionally restrict the strong argmax to the weak label's top-k classes.
    # A low-confidence weak label usually means confusion among a few candidates,
    # so the strong model picks among them instead of any of the K classes.
    if restrict_topk is not None and restrict_topk < K:
        topk_idx = labels.topk(restrict_topk, dim=-1).indices
        mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, topk_idx, True)
        scores = scores.masked_fill(~mask, float("-inf"))
    return torch.nn.functional.one_hot(scores.argmax(dim=-1), num_classes=K).float()


# Baseline
class xent_loss(LossFnBase):
    def __init__(self):
        self.name = "xent"

    def __call__(self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        step_frac: float,
        diff: torch.Tensor = None
    ) -> torch.Tensor:
        """
        This function calculates the cross entropy loss between logits and labels.

        Parameters:
        logits: The predicted values.
        labels: The actual values.
        step_frac: The fraction of total training steps completed.

        Returns:
        The mean of the cross entropy loss.
        """
        logits = logits.float()
        labels = labels.float()

        loss = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
        return loss.mean()



class product_loss_fn(LossFnBase):
    """
    This class defines a custom loss function for product of predictions and labels.

    Attributes:
    alpha: A float indicating how much to weigh the weak model.
    beta: A float indicating how much to weigh the strong model.
    warmup_frac: A float indicating the fraction of total training steps for warmup.
    """

    def __init__(
        self,
        alpha: float = 1.0,  # how much to weigh the weak model
        beta: float = 1.0,  # how much to weigh the strong model
        warmup_frac: float = 0.1,  # in terms of fraction of total training steps
    ):
        self.name = "product"
        self.alpha = alpha
        self.beta = beta
        self.warmup_frac = warmup_frac

    def __call__(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        step_frac: float,
        diff: torch.Tensor = None
    ) -> torch.Tensor:
        preds = torch.softmax(logits, dim=-1)
        target = torch.pow(preds, self.beta) * torch.pow(labels, self.alpha)
        target /= target.sum(dim=-1, keepdim=True)
        target = target.detach()
        loss = torch.nn.functional.cross_entropy(logits, target, reduction="none")
        return loss.mean()


class logconf_loss_fn(LossFnBase):
    """
    This class defines a custom loss function for log confidence.

    Attributes:
    aux_coef: A float indicating the auxiliary coefficient.
    warmup_frac: A float indicating the fraction of total training steps for warmup.

    Multi-class (K>2): the binary quantile thresholding (which makes the hardened
    strong predictions match the weak label class prior) is generalized as a
    prior-matching argmax:  argmax_k [ log p_k + log prior_weak_k - log mean_batch(p_k) ].
    For K=2 the original binary implementation is used unchanged.
    """

    def __init__(
        self,
        aux_coef: float = 0.5,
        warmup_frac: float = 0.1,  # in terms of fraction of total training steps
    ):
        self.name = "logconf"
        self.aux_coef = aux_coef
        self.warmup_frac = warmup_frac

    def __call__(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        step_frac: float,
        diff: torch.Tensor = None
    ) -> torch.Tensor:
        logits = logits.float()
        labels = labels.float()
        coef = 1.0 if step_frac > self.warmup_frac else step_frac
        coef = coef * self.aux_coef
        preds = torch.softmax(logits, dim=-1)
        mean_weak = torch.mean(labels, dim=0)
        K = logits.size(-1)

        if K == 2:
            threshold = torch.quantile(preds[:, 0], mean_weak[1])
            strong_preds = torch.cat(
                [(preds[:, 0] >= threshold)[:, None], (preds[:, 0] < threshold)[:, None]],
                dim=1,
            ).float()
        else:
            eps = 1e-8
            mean_strong = preds.mean(dim=0)
            adjusted = (
                torch.log(preds + eps)
                + torch.log(mean_weak + eps)
                - torch.log(mean_strong + eps)
            )
            strong_preds = torch.nn.functional.one_hot(
                adjusted.argmax(dim=-1), num_classes=K
            ).float()

        target = labels * (1 - coef) + strong_preds.detach() * coef

        loss = torch.nn.functional.cross_entropy(logits, target, reduction="none")
        return loss.mean()


class conf_induc_loss(LossFnBase):
    """
    Binary (K=2): original behavior (conf = max prob, plain strong argmax).
    Multi-class (K>2) only:
      conf_method: "margin" | "maxprob" | "entropy" (see weak_to_strong/confidence.py)
      restrict_topk: relabel hard samples with the strong argmax restricted to
          the weak label's top-k classes.
    """
    def __init__(
        self,
        warmup_frac: float = 0.1,
        update_every: int = 50,
        ema_alpha: float = 0.9,
        conf_method: str = DEFAULT_CONF_METHOD,
        restrict_topk: int = None,
    ):
        self.name = "conf_induc"
        self.warmup_frac = warmup_frac
        self.update_every = update_every
        self.ema_alpha = ema_alpha
        self.conf_method = conf_method
        self.restrict_topk = restrict_topk
        self.threshold = None     # EMA-smoothed threshold (실제 사용)
        self._step_count = 0
        self._conf_buffer = []
        self.easy = None
        self.conf = None

    def __call__(self,
            logits: torch.Tensor,
            labels: torch.Tensor,
            step_frac,
            diff: torch.Tensor = None
        ):

        logits = logits.float()
        labels = labels.float()
        conf = label_confidence(labels, self.conf_method)

        if step_frac < self.warmup_frac:
            self.easy = [None] * len(labels)
            self.conf = conf
            return torch.nn.functional.cross_entropy(logits, labels, reduction='none').mean()

        # 매 step confidence buffer에 누적
        self._conf_buffer.append(conf.detach().cpu().numpy())
        self._step_count += 1

        # update 주기마다: 누적 데이터로 binseg → EMA로 smoothing
        if self._step_count % self.update_every == 0:
            threshold_now = binseg_threshold(np.concatenate(self._conf_buffer))

            # EMA 갱신
            if self.threshold is None:
                self.threshold = threshold_now      # 첫 갱신은 그대로
            else:
                self.threshold = (
                    self.ema_alpha * self.threshold + (1 - self.ema_alpha) * threshold_now
                )

            self._conf_buffer = []   # buffer 비우기

        # 첫 update 전이면 weak label만 사용
        if self.threshold is None:
            return torch.nn.functional.cross_entropy(logits, labels, reduction='none').mean()

        coef = (conf < self.threshold).float().unsqueeze(-1)
        strong_preds = strong_pseudo_label(logits, labels, self.restrict_topk)

        target =  (1.0 - coef) * labels + coef * strong_preds
        loss = torch.nn.functional.cross_entropy(logits, target, reduction='none')

        self.easy = coef
        self.conf = conf

        return loss.mean()


class conf_induc_filt_loss(LossFnBase):
    def __init__(self, conf_method: str = DEFAULT_CONF_METHOD):
        self.name = "conf_induc_filt"
        self.conf_method = conf_method
        self.threshold = None
        self._step_count = 0
        self._conf_buffer = []
        self.easy = None
        self.conf = None

    def __call__(self,
            logits: torch.Tensor,
            labels: torch.Tensor,
            step_frac: int,
            diff: torch.Tensor = None
        ):
        if self.threshold is None:
            raise RuntimeError("conf_induc_filt: call init_threshold(train_ds) before training")

        logits = logits.float()
        labels = labels.float()
        conf = label_confidence(labels, self.conf_method)

        is_hard = (conf < self.threshold).float()    # easy=0, hard=1
        self.easy = is_hard.unsqueeze(-1)
        self.conf = conf

        mask = is_hard == 0                          # easy 샘플만 선택
        if mask.sum() == 0:
            return logits.sum() * 0.0

        loss = torch.nn.functional.cross_entropy(logits[mask], labels[mask], reduction='none')
        return loss.mean()

    def init_threshold(self, ds):
        soft = torch.tensor(np.asarray(ds["soft_label"], dtype=np.float32))   # (N, K)
        conf = label_confidence(soft, self.conf_method).numpy()   # binary: max prob (original)
        self.threshold = binseg_threshold(conf)



class conf_induc_anc_loss(LossFnBase):

    def __init__(
        self,
        warmup_frac: float = 0.1,
        restrict_topk: int = None,
    ):
        self.name = "conf_induc_anc"
        self.warmup_frac = warmup_frac
        self.restrict_topk = restrict_topk

    def __call__(self,
            logits: torch.Tensor,
            labels: torch.Tensor,
            step_frac,
            diff: torch.Tensor = None,
        ):
        if diff is None:
            raise ValueError("diff should be not None")

        logits = logits.float()
        labels = labels.float()

        if step_frac < self.warmup_frac:
            return torch.nn.functional.cross_entropy(logits, labels, reduction='none').mean()

        coef = diff.float().unsqueeze(-1)

        # coef error protection
        if torch.any((coef < 0) | (coef > 1)):
            raise ValueError(f"diff must be in [0, 1], got range [{coef.min().item()}, {coef.max().item()}]")

        strong_preds = strong_pseudo_label(logits, labels, self.restrict_topk)
        target =  (1.0 - coef) * labels + coef * strong_preds
        loss = torch.nn.functional.cross_entropy(logits, target, reduction='none')

        return loss.mean()


class conf_induc_anc_filt_loss(LossFnBase):

    def __init__(self, warmup_frac: float = 0.1):
        self.name = "conf_induc_anc_filt"
        self.warmup_frac = warmup_frac

    def __call__(self,
            logits: torch.Tensor,
            labels: torch.Tensor,
            step_frac,
            diff: torch.Tensor = None,
        ):
        if diff is None:
            raise ValueError("diff should be not None")

        logits = logits.float()
        labels = labels.float()

        if step_frac < self.warmup_frac:
            return torch.nn.functional.cross_entropy(logits, labels, reduction='none').mean()

        coef = diff.float()

        # coef error protection
        if torch.any((coef < 0) | (coef > 1)):
            raise ValueError(f"diff must be in [0, 1], got range [{coef.min().item()}, {coef.max().item()}]")

        w = 1.0 - coef

        if w.sum() == 0:
            return logits.sum() * 0.0

        loss = torch.nn.functional.cross_entropy(logits, labels, reduction='none')

        return (w * loss).sum() / w.sum()
