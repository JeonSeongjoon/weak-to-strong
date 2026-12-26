"""
test set을 easy / overlap / hard로 나누고 난이도별 정답률을 구한다.
(identification_difficulty.py의 일반화 버전: 경로/모델/loss 하드코딩 없이 config.json으로 실행을 찾는다)

관점 (누구의 test 예측 confidence로 hard를 나누는가)
    weak teacher   : weak 모델 (GT 학습)
    strong student : weak label로 학습한 strong 모델
    strong ceiling : GT로 학습한 strong 모델
  easy / overlap 은 모든 관점에서 같은 기준, 즉 "학습 전(pretrained) strong 모델"의 activation으로
  hard 샘플과의 최대 코사인 유사도를 재서 나눈다 (원본 identification_difficulty.py와 동일).

출력: {out_folder}/{ds_name}/seed={seed}/test_ds/wms:{weak}_ms:{strong}/loss={loss}/
    weak_teacher_diff_info.json                  weak 관점    x weak 정답률
    strong_student_result_info.json              student 관점 x student 정답률
    strong_student_result_in_wk_perspec.json     weak 관점    x student 정답률
    strong_student_result_in_ceil_perspec.json   ceiling 관점 x student 정답률
  - 원본(identification_difficulty.py)의 출력과 섞이지 않도록 ds_name 폴더를 한 단계 더 둔다.
  - conf_method / restrict_topk 변형 실행은 loss=conf_induc-cm=entropy 처럼 따로 저장한다.

입력
    1) train_simple.py가 만든 각 실행 폴더의 config.json, test_res/
    2) pretrained strong activation: activations/{ds}/cls/seed={seed}/pt_model/ms:{strong}/target.pt
       (원본과 같은 경로라 기존 캐시를 그대로 쓴다. 없으면 만든다 - GPU 권장)

사용 예 (sweep.py처럼 weak-to-strong 폴더의 상위 폴더에서 실행)
    python weak-to-strong/eval_test_difficulty.py                                  # 찾은 실행 전부
    python weak-to-strong/eval_test_difficulty.py --seeds 30 35 --losses xent conf_induc_filt
    python weak-to-strong/eval_test_difficulty.py --results_folder ./weak-to-strong/results/train_results/cosq_mc_20
"""

import argparse
import gc
import json
import os
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from ruptures import Binseg

ROOT = Path("./weak-to-strong")
SEP = ":"   # 폴더 이름의 구분자 (wms:..._ms:...). 기존 결과 폴더와 같게 유지
VARIANT_KEYS = {"conf_method": "cm", "restrict_topk": "rt"}   # multi-class 변형 실행 구분


def safe(name):
    return name.replace("/", "")


def pair_name(wms, ms):
    return f"wms{SEP}{safe(wms)}_ms{SEP}{safe(ms)}"


def loss_tag(run):
    """conf_induc + (conf_method=entropy) -> 'conf_induc-cm=entropy'. 기본 실행은 loss 이름 그대로."""
    return run["loss"] + "".join(
        f"-{short}={run['cfg'][k]}" for k, short in VARIANT_KEYS.items() if k in run["cfg"])


# ------------------------------------------------------------ 실행 폴더 찾기
def find_test_res(run_dir):
    """test_res/ 하위 폴더, 또는 (예전 방식) 실행 폴더 자체에 저장된 결과."""
    for d in (run_dir / "test_res", run_dir):
        if (d / "state.json").exists():
            return d
    return None


def scan_runs(results_folder):
    """config.json으로 실행을 찾는다. 폴더 이름을 다시 조립하지 않아도 된다."""
    runs = []
    for d, _, files in os.walk(results_folder, followlinks=True):
        if "config.json" not in files:
            continue
        run_dir = Path(d)
        with open(run_dir / "config.json") as f:
            cfg = json.load(f)
        test_res = find_test_res(run_dir)
        if "model_size" not in cfg or test_res is None:
            continue
        runs.append(dict(
            dir=run_dir, test_res=test_res, cfg=cfg,
            ms=cfg["model_size"], wms=cfg.get("weak_model_size"),
            loss=cfg.get("loss"), seed=cfg.get("seed"),
            ds_name=cfg.get("ds_name"), epochs=cfg.get("epochs"),
        ))
    return runs


def find_gt_run(runs, model_size, student):
    """student와 seed / 데이터셋 / epochs가 같은 GT 학습 실행을 찾는다."""
    cand = [
        r for r in runs
        if r["wms"] is None and r["ms"] == model_size and r["loss"] == "xent"
        and all(r[k] == student[k] for k in ("seed", "ds_name", "epochs"))
    ]
    same_sweep = [r for r in cand if r["dir"].parent == student["dir"].parent]
    cand = same_sweep or cand
    if not cand:
        raise FileNotFoundError(
            f"GT 학습 결과 없음: {model_size}, ds={student['ds_name']}, seed={student['seed']}, "
            f"epochs={student['epochs']}")
    if len(cand) > 1:
        raise RuntimeError(
            f"GT 실행이 여러 개라 고를 수 없음 ({model_size}). --results_folder를 좁히세요:\n  "
            + "\n  ".join(str(r["dir"]) for r in cand))
    return cand[0]


# ------------------------------------------------------------ activation
def load_activations(path):
    obj = torch.load(path, map_location="cpu")
    if not isinstance(obj, dict) or "idx" not in obj:
        raise ValueError(f"{path}: idx가 없는 옛 형식입니다. 지우고 다시 만드세요.")
    return obj["acts"].float().numpy(), np.asarray(obj["idx"])


def lm_kwargs(model_size):
    """학습 때와 같은 revision / dtype을 쓰도록 train_simple.MODELS_DICT의 설정을 가져온다."""
    try:
        from train_simple import MODELS_DICT
        cfg = MODELS_DICT.get(model_size)
    except Exception as e:
        print(f"[warn] train_simple.MODELS_DICT를 불러오지 못함 ({e}); 기본 설정 사용")
        cfg = None
    if cfg is None:
        return dict(trust_remote_code=True), False
    return dict(cfg.custom_kwargs or {}), cfg.model_parallel


@torch.no_grad()
def make_pretrained_activations(model_size, ds, out):
    """fine-tuning 전 strong 모델의 마지막 토큰, 마지막 층 hidden state."""
    from transformers import AutoModelForCausalLM

    kwargs, parallel = lm_kwargs(model_size)
    if parallel and torch.cuda.device_count() > 1:
        model = AutoModelForCausalLM.from_pretrained(model_size, device_map="auto", **kwargs)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForCausalLM.from_pretrained(model_size, **kwargs).to(device)
    model.eval()
    in_dev = model.get_input_embeddings().weight.device
    print(f"activation 생성: {model_size} ({in_dev}) -> {out}")

    acts = []
    for ids in ds["input_ids"]:
        x = torch.tensor(ids, device=in_dev)[None]
        acts.append(model(x, output_hidden_states=True).hidden_states[-1][0, -1].float().cpu())

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"acts": torch.stack(acts), "idx": torch.tensor(ds["idx"]), "model": model_size}, out)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------ 난이도 분류
def get_confidence(p, conf_method):
    assert p.ndim == 2, f"soft_label shape 확인 필요: {p.shape}"
    if p.shape[1] == 2:
        return 2 * np.abs(p[:, 1] - 0.5)          # [binary] 원본과 동일
    from weak_to_strong.confidence import DEFAULT_CONF_METHOD, compute_confidence
    return compute_confidence(p, conf_method or DEFAULT_CONF_METHOD)


def change_point_threshold(values):
    s = np.sort(values)
    cp = Binseg(model="l2").fit(s.reshape(-1, 1)).predict(n_bkps=1)[0]
    return s[min(cp, len(s) - 1)]


def sample_difficulty_classification(act_path, ds, conf_method=None):
    """ds의 confidence로 hard를, activation 유사도로 easy / overlap을 나눈다."""
    acts, act_idx = load_activations(act_path)
    act_pos = {int(v): i for i, v in enumerate(act_idx)}
    ds_pos = {int(v): i for i, v in enumerate(ds["idx"])}
    common = np.array(sorted(set(act_pos) & set(ds_pos)), dtype=np.int64)
    if len(common) < len(ds_pos):
        print(f"[warn] activation에 없는 샘플 {len(ds_pos) - len(common)}개 제외: {act_path}")
    if len(common) < 10:
        raise RuntimeError("겹치는 idx가 너무 적습니다. activation을 다시 만드세요.")

    x = acts[[act_pos[int(i)] for i in common]]
    p = np.asarray(ds["soft_label"], dtype=np.float64)[[ds_pos[int(i)] for i in common]]

    # 1) hard: confidence가 낮은 샘플
    conf = get_confidence(p, conf_method)
    hard = conf < change_point_threshold(conf)
    if hard.sum() == 0 or (~hard).sum() == 0:
        raise RuntimeError(f"confidence로 나눌 수 없음: hard={hard.sum()}/{len(hard)}")

    # 2) overlap: hard 샘플과 가까운 나머지 샘플
    x = x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)
    align = np.abs(x[~hard] @ x[hard].T).max(axis=1)
    overlap = align >= change_point_threshold(align)

    rest_idx = common[~hard]
    return {"easy": rest_idx[~overlap], "overlap": rest_idx[overlap], "hard": common[hard]}


# ------------------------------------------------------------ 통계
def difficulty_stats(groups, ds):
    """groups로 나눈 샘플에서 ds를 만든 모델의 정답률."""
    acc_by_idx = {int(i): float(a) for i, a in zip(ds["idx"], ds["acc"])}
    accs = {k: [acc_by_idx[int(i)] for i in v if int(i) in acc_by_idx] for k, v in groups.items()}

    dropped = sum(map(len, groups.values())) - sum(map(len, accs.values()))
    if dropped:
        print(f"[warn] 평가 결과에 없는 샘플 {dropped}개 제외")

    total = sum(map(len, accs.values()))
    info = {f"num_{k}": len(v) for k, v in accs.items()}
    info["num_total"] = total
    info.update({f"%_{k}": len(v) / total for k, v in accs.items()})
    info.update({f"corr_{k}": int(sum(v)) for k, v in accs.items()})
    info["corr_total"] = int(sum(map(sum, accs.values())))
    info.update({f"acc_{k}": float(np.mean(v)) if v else None for k, v in accs.items()})
    info["acc_total"] = info["corr_total"] / total
    return info


def evaluate(student, runs, args):
    wms, ms, seed, ds_name = student["wms"], student["ms"], student["seed"], student["ds_name"]
    pair, tag = pair_name(wms, ms), loss_tag(student)
    print(f"\n===== {ds_name}  seed={seed}  {pair}  loss={tag} =====")

    wk_ds = load_from_disk(str(find_gt_run(runs, wms, student)["test_res"]))
    ceil_ds = load_from_disk(str(find_gt_run(runs, ms, student)["test_res"]))
    st_ds = load_from_disk(str(student["test_res"]))

    # 학습 전 strong 모델 activation: 모든 관점에서 easy / overlap을 나누는 공통 기준
    strong_acts = (Path(args.acts_folder) / ds_name / "cls" / f"seed={seed}"
                   / "pt_model" / f"ms{SEP}{safe(ms)}" / "target.pt")
    if not strong_acts.exists():
        # ceil_ds는 strong 토크나이저로 만든 input_ids를 이미 갖고 있다
        make_pretrained_activations(ms, ceil_ds, strong_acts)

    groups = {
        "weak": sample_difficulty_classification(strong_acts, wk_ds, args.conf_method),
        "student": sample_difficulty_classification(strong_acts, st_ds, args.conf_method),
        "ceil": sample_difficulty_classification(strong_acts, ceil_ds, args.conf_method),
    }
    results = {
        "weak_teacher_diff_info.json": difficulty_stats(groups["weak"], wk_ds),
        "strong_student_result_info.json": difficulty_stats(groups["student"], st_ds),
        "strong_student_result_in_wk_perspec.json": difficulty_stats(groups["weak"], st_ds),
        "strong_student_result_in_ceil_perspec.json": difficulty_stats(groups["ceil"], st_ds),
    }

    out_dir = Path(args.out_folder) / ds_name / f"seed={seed}" / "test_ds" / pair / f"loss={tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, info in results.items():
        with open(out_dir / name, "w") as f:
            json.dump(info, f, indent=2)
        cells = "  ".join(
            f"{k}={'  -  ' if info[f'acc_{k}'] is None else format(info[f'acc_{k}'], '.4f')}"
            f"(n={info[f'num_{k}']})" for k in ("easy", "overlap", "hard", "total"))
        print(f"{name:<44}{cells}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_folder", default=str(ROOT / "results"))
    ap.add_argument("--acts_folder", default=str(ROOT / "activations"))
    ap.add_argument("--out_folder", default=str(ROOT / "results" / "sample_difficulty_v2"))
    ap.add_argument("--ds_names", nargs="*", help="예: cosmos_qa_mc (생략하면 전부)")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--losses", nargs="*", help="loss 이름 (변형 실행 포함해서 고른다)")
    ap.add_argument("--epochs", type=int, help="epochs가 다른 실행이 섞여 있을 때 하나만 고른다")
    ap.add_argument("--conf_method", help="3개 이상 클래스일 때 compute_confidence에 넘길 방법 (기본 margin)")
    args = ap.parse_args()

    runs = scan_runs(args.results_folder)
    students = [
        r for r in runs if r["wms"] is not None
        and (not args.ds_names or r["ds_name"] in args.ds_names)
        and (not args.seeds or r["seed"] in args.seeds)
        and (not args.losses or r["loss"] in args.losses)
        and (args.epochs is None or r["epochs"] == args.epochs)
    ]
    if not students:
        raise SystemExit(f"조건에 맞는 student 실행이 없습니다: {args.results_folder}")

    # 같은 출력 폴더에 두 실행이 서로 덮어쓰는 것을 막는다
    seen = {}
    for r in students:
        key = (r["ds_name"], r["seed"], r["wms"], r["ms"], loss_tag(r))
        if key in seen:
            raise SystemExit("같은 조건의 실행이 두 개입니다. --results_folder나 --epochs로 좁히세요:\n"
                             f"  {seen[key]}\n  {r['dir']}")
        seen[key] = r["dir"]

    failed = []
    for r in sorted(students, key=lambda r: (r["ds_name"], r["seed"], r["wms"], r["ms"], loss_tag(r))):
        try:
            evaluate(r, runs, args)
        except (FileNotFoundError, RuntimeError, ValueError) as e:
            print(f"[실패] {e}")
            failed.append(r["dir"])
    print(f"\n완료 {len(students) - len(failed)}개, 실패 {len(failed)}개")
    for d in failed:
        print("  실패:", d)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
