"""
eval_test_difficulty.py의 결과를 비교한다. (모두 "대상 loss - 기준" 값)
(cls_result.py의 일반화 버전: 데이터셋별로 나눠서 비교하고, 변형 실행도 따로 비교한다)

    vs_xent     대상 loss - xent            (같은 관점 파일끼리)
    vs_weak     대상 loss - weak teacher
    vs_ceiling  대상 loss - strong ceiling
                ceiling = wms:{ms}_ms:{ms} 폴더의 weak_teacher_diff_info.json

입력: {base}/{ds_name}/seed=*/test_ds/wms:*_ms:*/loss=*/*.json
출력: {out}/{ds_name}/per_seed.json (시드별), aggregate.json (시드 전체 평균과 분산)

사용 예 (weak-to-strong 폴더의 상위 폴더에서 실행)
    python weak-to-strong/compare_diff_acc.py
    python weak-to-strong/compare_diff_acc.py --ds_names cosmos_qa_mc --losses conf_induc_filt
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("./weak-to-strong")
SEP = ":"   # eval_test_difficulty.SEP와 같아야 한다

TARGET_LOSSES = ["conf_induc", "conf_induc_filt"]
BASELINE_LOSS = "xent"
METRICS = ["acc_easy", "acc_overlap", "acc_hard", "acc_total"]
COMPARISONS = ["vs_xent", "vs_weak", "vs_ceiling"]
WEAK_FILE = "weak_teacher_diff_info.json"
PERSPECTIVES = {
    "student_own": "strong_student_result_info.json",
    "wk_perspec": "strong_student_result_in_wk_perspec.json",
    "ceil_perspec": "strong_student_result_in_ceil_perspec.json",
}


def pair_re():
    return re.compile(rf"^wms{re.escape(SEP)}(?P<wms>.+)_ms{re.escape(SEP)}(?P<ms>.+)$")


def nested():
    return defaultdict(nested)


def read_metrics(path):
    if not path.exists():
        return None
    with open(path) as f:
        d = json.load(f)
    return {k: d.get(k) for k in METRICS}


def collect(ds_dir):
    student = {}  # (seed, wms, ms, loss_tag) -> {perspective: {metric: value}}
    weak = {}     # (seed, wms, ms)           -> {metric: value}
    rx = pair_re()
    for loss_dir in sorted(ds_dir.glob("seed=*/test_ds/*/loss=*")):
        m = rx.match(loss_dir.parent.name)
        if not m:
            continue
        seed = int(loss_dir.parents[2].name.split("=")[1])
        wms, ms = m["wms"], m["ms"]
        loss = loss_dir.name.split("=", 1)[1]          # 예: conf_induc, conf_induc-cm=entropy

        w = read_metrics(loss_dir / WEAK_FILE)
        if w is not None:
            weak.setdefault((seed, wms, ms), w)  # weak 결과는 loss와 무관
        persp = {p: read_metrics(loss_dir / f) for p, f in PERSPECTIVES.items()}
        student[(seed, wms, ms, loss)] = {p: v for p, v in persp.items() if v is not None}
    return student, weak


def compare(student, weak, target_losses):
    records, tree = [], nested()
    for (seed, wms, ms, loss), persp in sorted(student.items()):
        if loss.split("-")[0] not in target_losses:   # 변형 실행(-cm=..., -rt=...)도 대상
            continue
        pair = f"{wms}->{ms}"
        xent = student.get((seed, wms, ms, BASELINE_LOSS), {})
        wk = weak.get((seed, wms, ms), {})
        ceil = weak.get((seed, ms, ms), {})
        for name, ref in (("xent", xent), ("weak", wk), (f"ceiling({ms}->{ms})", ceil)):
            if not ref:
                print(f"[warn] {name} 결과 없음, 해당 비교는 건너뜀: seed={seed} {pair} {loss}")

        for pname, vals in persp.items():
            for metric in METRICS:
                refs = (xent.get(pname, {}).get(metric), wk.get(metric), ceil.get(metric))
                for cmp_name, ref in zip(COMPARISONS, refs):
                    tgt = vals[metric]
                    if tgt is None or ref is None:
                        continue
                    records.append(((pair, loss, pname, metric, cmp_name), seed, tgt - ref))
                    tree[f"seed={seed}"][pair][loss][pname][metric][cmp_name] = {
                        "target_value": tgt, "ref_value": ref, "diff": tgt - ref}
    return records, tree


def aggregate(records):
    buckets = defaultdict(list)
    for key, seed, diff in records:
        buckets[key].append((seed, diff))
    tree = nested()
    for (pair, loss, pname, metric, cmp_name), items in buckets.items():
        vals = np.array([d for _, d in items])
        many = len(vals) > 1  # 시드가 하나면 분산은 정의되지 않으므로 null
        tree[pair][loss][pname][metric][cmp_name] = {
            "n_seeds": len(vals),
            "seeds": sorted(s for s, _ in items),
            "mean_diff": float(vals.mean()),
            "var_diff": float(vals.var(ddof=1)) if many else None,
            "std_diff": float(vals.std(ddof=1)) if many else None,
            "min_diff": float(vals.min()),
            "max_diff": float(vals.max()),
        }
    return tree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "results" / "sample_difficulty_v2"))
    ap.add_argument("--out", default=str(ROOT / "results" / "comparison_v2"))
    ap.add_argument("--ds_names", nargs="*", help="생략하면 base 아래 데이터셋 전부")
    ap.add_argument("--losses", nargs="*", default=TARGET_LOSSES, help="비교 대상 loss")
    args = ap.parse_args()

    base = Path(args.base)
    ds_dirs = [d for d in sorted(base.iterdir()) if d.is_dir() and any(d.glob("seed=*"))] if base.is_dir() else []
    if args.ds_names:
        ds_dirs = [d for d in ds_dirs if d.name in args.ds_names]
    if not ds_dirs:
        raise SystemExit(f"결과가 없습니다. 경로 확인: {base.resolve()}")

    for ds_dir in ds_dirs:
        student, weak = collect(ds_dir)
        records, per_seed = compare(student, weak, args.losses)
        if not records:
            print(f"[skip] {ds_dir.name}: 비교할 조합이 없습니다 (losses={args.losses})")
            continue
        agg = aggregate(records)

        out = Path(args.out) / ds_dir.name
        out.mkdir(parents=True, exist_ok=True)
        for name, tree in (("per_seed.json", per_seed), ("aggregate.json", agg)):
            with open(out / name, "w") as f:
                json.dump(tree, f, indent=2, ensure_ascii=False)

        print(f"\n=== [{ds_dir.name}] 평균 차이 (대상 loss - 기준, 시드 전체) ===")
        for pair in sorted(agg):
            for loss in sorted(agg[pair]):
                for pname, metrics in agg[pair][loss].items():
                    print(f"\n{pair} | {loss} | {pname}")
                    for metric, comps in metrics.items():
                        print(f"  {metric:<12}" + "  ".join(
                            f"{c}={v['mean_diff']:+.4f}(n={v['n_seeds']})" for c, v in comps.items()))
        print(f"\n저장: {out.resolve()}")


if __name__ == "__main__":
    main()
