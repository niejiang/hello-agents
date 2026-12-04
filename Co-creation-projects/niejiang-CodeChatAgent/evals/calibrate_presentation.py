"""用人工排序校准呈现的成对比较：判分模型对“哪份更好读”的判断与人工一致的比例。

标注文件（不提交，放在 evals/runs/labels/）格式：
    [{"id": "S4", "question": "...", "answers": {"x": "...", "y": "...", "z": "..."},
      "ranking": ["x", "y", "z"],          # 从最好读到最难读
      "overall": {"x": 5, "y": 4, "z": 3}}] # 可选：人工总体分，分数不同的回答对算“明确偏好”

报告：所有回答对、以及人工有明确偏好的回答对上，判分模型一致 / 相反 / 平局的次数；
各来源胜出次数（发现判分模型偏向与自己同源的回答）；判分模型选第一份的比例（发现位置偏向）。

用法：
    .venv/bin/python evals/calibrate_presentation.py evals/runs/labels/xxx.json --judge-env .env.judge
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

from presentation import compare_pair
from run_eval import make_judge


def main() -> None:
    parser = argparse.ArgumentParser(description="校准呈现的成对比较")
    parser.add_argument("labels", type=Path)
    parser.add_argument("--judge-env", type=Path, required=True)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    complete, model = make_judge(args.judge_env, args.judge_model)
    cases = json.loads(args.labels.read_text(encoding="utf-8"))

    pairs = []
    for case in cases:
        rank = {source: i for i, source in enumerate(case["ranking"])}
        overall = case.get("overall") or {}
        for x, y in combinations(case["ranking"], 2):
            better, worse = (x, y) if rank[x] < rank[y] else (y, x)
            clear = not overall or overall.get(better, 0) > overall.get(worse, 0)
            pairs.append((case, better, worse, clear))
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda p: compare_pair(p[0]["question"], p[0]["answers"][p[1]],
                                                       p[0]["answers"][p[2]], complete), pairs))

    print(f"判分模型 {model}\n")
    tally = {True: Counter(), False: Counter()}
    wins: Counter[str] = Counter()
    first_votes = 0
    for (case, better, worse, clear), result in zip(pairs, results):
        verdict = {"first": "一致", "second": "相反", "tie": "平局"}[result["winner"]]
        tally[clear][verdict] += 1
        if result["winner"] != "tie":
            wins[better if result["winner"] == "first" else worse] += 1
        # 第一次 better 在 A 位，第二次 worse 在 A 位：统计判分模型选 A 位的次数。
        first_votes += (result["votes"][0] == "first") + (result["votes"][1] == "second")
        print(f"{case['id']:<5}{better + ' > ' + worse:<22}{'明确' if clear else '较弱':<6}{verdict}")
    for clear, label in ((True, "人工明确偏好的回答对"), (False, "人工偏好较弱的回答对")):
        t = tally[clear]
        if sum(t.values()):
            decided = t["一致"] + t["相反"]
            rate = f"，给出结论时一致率 {t['一致'] / decided:.0%}" if decided else ""
            print(f"\n{label}：一致 {t['一致']}，相反 {t['相反']}，平局 {t['平局']}{rate}")
    print(f"各来源胜出次数：{dict(wins)}")
    print(f"选 A 位的比例：{first_votes}/{2 * len(pairs)}（接近一半说明没有明显的位置偏向）")

    out = args.labels.with_name(f"{args.labels.stem}-pairs-{model}.json")
    out.write_text(json.dumps({"model": model, "pairs": [
        {"id": c["id"], "better": b, "worse": w, "clear": clear, **r}
        for (c, b, w, clear), r in zip(pairs, results)]}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n明细已保存：{out}")


if __name__ == "__main__":
    main()
