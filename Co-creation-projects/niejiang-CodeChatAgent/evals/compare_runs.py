"""成对比较两次运行的回答呈现：同一题、同一次序号的新旧回答交给判分模型，问哪份更好读。

用于提示词等改动前后的对比。只比较呈现，正确性看 run_eval.py 的得分。
判分模型给出结论时与人工一致约八成，约一半的回答对会判为平局（见 presentation.py），
所以看总体胜负，不要依据单题结论。

用法：
    .venv/bin/python evals/compare_runs.py evals/runs/基线.json evals/runs/新运行.json [--judge-env .env.judge]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from presentation import compare_pair
from run_eval import PROJECT_ROOT, make_judge


def main() -> None:
    parser = argparse.ArgumentParser(description="成对比较两次运行的回答呈现")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--judge-env", type=Path, default=PROJECT_ROOT / ".env.judge")
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--only", default=None, help="只比较这些题，逗号分隔")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    complete, model = make_judge(args.judge_env, args.judge_model)
    old = {(r["id"], r["attempt"]): r for r in json.loads(args.baseline.read_text(encoding="utf-8"))["records"]}
    new = json.loads(args.candidate.read_text(encoding="utf-8"))["records"]
    only = set(args.only.split(",")) if args.only else None
    pairs = [(old[(r["id"], r["attempt"])], r) for r in new
             if (r["id"], r["attempt"]) in old and (only is None or r["id"] in only)
             and r.get("answer") and old[(r["id"], r["attempt"])].get("answer")]
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda p: compare_pair(p[1]["question"], p[0]["answer"], p[1]["answer"], complete),
                                pairs))

    by_case: dict[str, Counter[str]] = {}
    for (base, cand), result in zip(pairs, results):
        outcome = {"first": "基线好", "second": "新的好", "tie": "平局"}[result["winner"]]
        by_case.setdefault(cand["id"], Counter())[outcome] += 1
    print(f"判分模型 {model}\n\n{'题目':<8}{'新的好':>6}{'基线好':>6}{'平局':>6}")
    total: Counter[str] = Counter()
    for case_id, counts in by_case.items():
        total.update(counts)
        print(f"{case_id:<8}{counts['新的好']:>6}{counts['基线好']:>6}{counts['平局']:>6}")
    decided = total["新的好"] + total["基线好"]
    print(f"\n合计：新的好 {total['新的好']}，基线好 {total['基线好']}，平局 {total['平局']}"
          + (f"；有结论的回答对中新的胜率 {total['新的好'] / decided:.0%}" if decided else ""))

    out = args.candidate.with_name(f"{args.candidate.stem}-vs-{args.baseline.stem}-presentation.json")
    out.write_text(json.dumps({"judge_model": model, "baseline": args.baseline.name, "pairs": [
        {"id": c["id"], "attempt": c["attempt"], **r} for (_, c), r in zip(pairs, results)]},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"明细已保存：{out}")


if __name__ == "__main__":
    main()
