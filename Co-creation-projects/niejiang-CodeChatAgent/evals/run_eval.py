"""运行评测集：在固定版本的项目快照上逐题提问，记录过程、判分，并与基线对比。

用法（在项目根目录执行）：
    .venv/bin/python evals/run_eval.py evals/suites/codechat.yaml
    .venv/bin/python evals/run_eval.py evals/suites/local/private.yaml --only Q7,Q9 --repeat 2
    .venv/bin/python evals/run_eval.py SUITE --baseline evals/runs/xxx.json   # 与某次运行对比
    .venv/bin/python evals/run_eval.py SUITE --rescore evals/runs/xxx.json    # 只重新判分，不再调用被测模型
    .venv/bin/python evals/run_eval.py SUITE --heads                          # 查看各仓库当前提交，用于更新固定版本
    .venv/bin/python evals/run_eval.py SUITE --repeat 3 --workers 4           # 4 道题同时跑
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import yaml

EVALS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVALS_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
sys.path.insert(0, str(EVALS_DIR))

from graders import FileIndex, Transcript, code_calls, grade_case  # noqa: E402
from presentation import check_presentation  # noqa: E402
from snapshot import ProjectSpec, current_heads, ensure_snapshot  # noqa: E402

MODEL_VARIABLES = ("LLM_MODEL_ID", "LLM_API_KEY", "LLM_BASE_URL", "LLM_EXTRA_BODY",
                   "LLM_MAX_INPUT_TOKENS", "LLM_CONTEXT_BUDGET")


def load_suite(path: Path) -> dict[str, Any]:
    suite = yaml.safe_load(path.read_text(encoding="utf-8"))
    suite["_spec"] = ProjectSpec.from_dict(suite["project"], path.parent)
    return suite


def agent_version() -> str:
    """被测 agent 的代码版本：提交号，有未提交修改时加 +dirty。"""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(PROJECT_ROOT), *args], capture_output=True, text=True).stdout.strip()
    commit = git("rev-parse", "--short", "HEAD") or "unknown"
    dirty = git("status", "--porcelain", "--", "backend")
    return commit + ("+dirty" if dirty else "")


def load_model_env(env_file: Path) -> None:
    """被测模型的配置只来自配置文件：先清掉终端里可能残留的同名变量。"""
    for name in MODEL_VARIABLES:
        os.environ.pop(name, None)
    from app.config import load_env
    load_env(str(env_file))


def make_judge(env_file: Path | None, model: str | None) -> tuple[Callable[[str], str] | None, str | None]:
    if env_file is None:
        return None, None
    from dotenv import dotenv_values
    from openai import OpenAI
    values = dotenv_values(env_file)
    client = OpenAI(api_key=values["LLM_API_KEY"], base_url=values["LLM_BASE_URL"], timeout=120)
    model = model or values["LLM_MODEL_ID"]
    extra_body = json.loads(values.get("LLM_EXTRA_BODY") or "{}")

    def complete(prompt: str) -> str:
        response = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}], temperature=0, extra_body=extra_body)
        return response.choices[0].message.content or ""
    return complete, model


def estimate_cost(usage: dict[str, Any], price: dict[str, Any] | None) -> float | None:
    if not price or not usage:
        return None
    cached = usage.get("cached_tokens", 0)
    created = usage.get("cache_creation_tokens", 0)
    fresh = usage.get("prompt_tokens", 0) - cached - created
    # 显式缓存：命中与写入另有价格；未配置时按隐式缓存命中价、原价估算。
    explicit = bool(created) or usage.get("explicit_cache", False)
    hit_price = price.get("explicit_cached", price["cached"]) if explicit else price["cached"]
    return (fresh * price["input"] + cached * hit_price + created * price.get("cache_creation", price["input"])
            + usage.get("completion_tokens", 0) * price["output"]) / 1e6


def run_case(session: Any, question: str) -> dict[str, Any]:
    """提问一次，收集回答、工具调用、用量和耗时。"""
    record: dict[str, Any] = {"question": question, "tools": [], "notes": [], "thinking": ""}
    start = time.time()
    try:
        for event in session.ask_stream(question):
            kind = event["type"]
            if kind == "thinking_delta":
                record["thinking"] += event["text"]
            elif kind == "tool_start":
                record["tools"].append({"name": event["name"], "arguments": event.get("arguments")})
            elif kind == "tool_end" and record["tools"]:
                record["tools"][-1].update(ok=event.get("ok"), summary=str(event.get("summary", ""))[:120])
            elif kind in ("context_trimmed", "retrying"):
                record["notes"].append(f"{kind}: {event.get('reason') or event.get('count')}")
            elif kind == "done":
                record.update(answer=event["answer"], usage=event["usage"], limited=event.get("limited"),
                              context=event.get("context"))
            elif kind in ("error", "stopped"):
                record["error"] = event.get("message", kind)
    except Exception as exc:  # 评测不因单题失败中断
        record["error"] = repr(exc)
    record["seconds"] = round(time.time() - start, 1)
    record.setdefault("answer", "")
    return record


Unit = list[tuple[int, int, dict[str, Any]]]


def plan_units(cases: list[dict[str, Any]], repeat: int) -> list[Unit]:
    """把“第几次 × 题目”分成可并发的单位，每个单位是 (第几次, 题目序号, 题目) 的列表。

    同一次运行中 session 相同的题（多轮追问）放在同一单位，按原顺序在同一个会话里提问；其他题各自一个单位。"""
    units: list[Unit] = []
    for attempt in range(1, repeat + 1):
        groups: dict[str, Unit] = {}
        for position, case in enumerate(cases):
            key = case.get("session")
            if not key:
                units.append([(attempt, position, case)])
                continue
            if key not in groups:
                groups[key] = []
                units.append(groups[key])
            groups[key].append((attempt, position, case))
    return units


def run_units(units: list[Unit], new_session: Callable[[], Any],
              ask: Callable[[Any, dict[str, Any]], dict[str, Any]], workers: int = 1,
              on_record: Callable[[dict[str, Any], list[dict[str, Any]]], None] | None = None) -> list[dict[str, Any]]:
    """用 workers 个线程运行各单位；返回的记录按（第几次, 题目顺序）排列，与串行运行时一致。

    每个单位使用独立的会话。on_record 在每题完成后调用（持锁，参数为本题记录和目前已完成的全部记录）。"""
    done: list[tuple[int, int, dict[str, Any]]] = []
    lock = threading.Lock()

    def ordered() -> list[dict[str, Any]]:
        return [record for _, _, record in sorted(done, key=lambda item: item[:2])]

    def work(unit: Unit) -> None:
        session = new_session()
        for attempt, position, case in unit:
            record = ask(session, case)
            record.update(id=case["id"], title=case["title"], attempt=attempt)
            with lock:
                done.append((attempt, position, record))
                if on_record:
                    on_record(record, ordered())

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        # list() 取出结果：某个单位抛出异常时在这里重新抛出，不会被悄悄吞掉。
        list(pool.map(work, units))
    return ordered()


def grade_record(case: dict[str, Any], record: dict[str, Any], index: FileIndex,
                 judge: Callable[[str], str] | None, price: dict[str, Any] | None) -> None:
    transcript = Transcript(record["question"], record.get("answer", ""), record.get("tools", []))
    score, checks = grade_case(case, transcript, index, judge)
    if record.get("error") and not record.get("answer"):
        score = 0.0
    record["score"] = score
    record["checks"] = [c.to_dict() for c in checks]
    record["cost"] = estimate_cost(record.get("usage") or {}, price)
    record["presentation"] = check_presentation(record["question"], record.get("answer", ""), case.get("cite"))


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_case: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_case.setdefault(r["id"], []).append(r)
    cases = {}
    for case_id, runs in by_case.items():
        scores = [r["score"] for r in runs]
        cases[case_id] = {
            "title": runs[0]["title"],
            "score": round(statistics.mean(scores), 2),
            "min": min(scores), "max": max(scores),
            # tools 只数查代码的调用；plans 是计划更新次数（update_plan）。
            "tools": round(statistics.mean(len(code_calls(r["tools"])) for r in runs), 1),
            "plans": round(statistics.mean(len(r["tools"]) - len(code_calls(r["tools"])) for r in runs), 1),
            # 费用由请求轮数决定：模型一次请求可并行发出多个工具调用。
            "requests": round(statistics.mean((r.get("usage") or {}).get("requests", 0) for r in runs), 1),
            "prompt_tokens": round(statistics.mean((r.get("usage") or {}).get("prompt_tokens", 0) for r in runs)),
            "cache_hit": _hit_rate(runs),
            "cost": round(sum(r["cost"] or 0 for r in runs) / len(runs), 3) if runs[0].get("cost") is not None else None,
            "seconds": round(statistics.mean(r["seconds"] for r in runs), 1),
        }
    total = {
        "score": round(statistics.mean(c["score"] for c in cases.values()), 2) if cases else 0,
        "cost": round(sum(r["cost"] or 0 for r in records), 2),
        "seconds": round(sum(r["seconds"] for r in records), 1),
        "tools": sum(len(code_calls(r["tools"])) for r in records),
        "plans": sum(len(r["tools"]) - len(code_calls(r["tools"])) for r in records),
        # 建了计划的回答所占比例，用来确认模型是否真的在用计划工具。
        "planned_answers": round(sum(len(r["tools"]) > len(code_calls(r["tools"])) for r in records) / len(records), 2) if records else 0,
        "requests": sum((r.get("usage") or {}).get("requests", 0) for r in records),
        "duplicate_calls": sum((r.get("context") or {}).get("duplicate_calls", 0) for r in records),
        "reasoning_tokens": sum((r.get("usage") or {}).get("reasoning_tokens", 0) for r in records),
        "presentation": summarize_presentation(records),
    }
    return {"cases": cases, "total": total}


def summarize_presentation(records: list[dict[str, Any]]) -> dict[str, Any]:
    """呈现的代码检查汇总（只统计有 presentation 字段的回答）。"""
    checks = [r["presentation"] for r in records if r.get("answer") and r.get("presentation")]
    if not checks:
        return {}
    return {
        "render_issues": sum(bool(c["render_issues"]) for c in checks),
        "missing_citation": sum(c["missing_citation"] for c in checks),
        "process_opening": sum(c["process_opening"] for c in checks),
        "diagrams": sum(c["diagrams"] > 0 for c in checks),
        "chars": round(statistics.mean(c["chars"] for c in checks)),
        "code_share": round(statistics.mean(c["code_share"] for c in checks), 2),
        "answers": len(checks),
    }


def _hit_rate(runs: list[dict[str, Any]]) -> float | None:
    prompt = sum((r.get("usage") or {}).get("prompt_tokens", 0) for r in runs)
    cached = sum((r.get("usage") or {}).get("cached_tokens", 0) for r in runs)
    return round(cached / prompt, 3) if prompt else None


def print_report(summary: dict[str, Any], baseline: dict[str, Any] | None, currency: str) -> None:
    base = (baseline or {}).get("summary", {}).get("cases", {})
    header = f"{'题目':<18}{'得分':>7}{'区间':>12}{'基线':>7}{'变化':>7}{'工具':>6}{'请求':>6}{'输入Token':>11}{'缓存':>6}{'费用':>8}{'秒':>7}"
    print("\n" + header)
    print("-" * 101)
    for case_id, c in summary["cases"].items():
        b = base.get(case_id)
        delta = f"{c['score'] - b['score']:+.1f}" if b else ""
        span = f"{c['min']:.1f}~{c['max']:.1f}" if c["min"] != c["max"] else ""
        hit = f"{c['cache_hit']:.0%}" if c["cache_hit"] is not None else "-"
        cost = f"{c['cost']:.2f}" if c["cost"] is not None else "-"
        label = f"{case_id} {c['title']}"
        print(f"{label:<18}{c['score']:>7.1f}{span:>12}{(b['score'] if b else ''):>7}{delta:>7}"
              f"{c['tools']:>6}{c.get('requests', 0):>6}{c['prompt_tokens']:>11}{hit:>6}{cost:>8}{c['seconds']:>7}")
    t = summary["total"]
    line = (f"\n平均得分 {t['score']}  工具调用共 {t['tools']} 次  请求 {t.get('requests', 0)} 次  重复调用 {t.get('duplicate_calls', 0)} 次  计划更新 {t.get('plans', 0)} 次（建计划的回答 {t.get('planned_answers', 0):.0%}）  思考 {t.get('reasoning_tokens', 0)} Token  "
            f"费用约 {t['cost']} {currency}  耗时 {t['seconds']} 秒")
    if baseline:
        bt = baseline["summary"]["total"]
        line += f"\n基线     {bt['score']}  工具调用共 {bt['tools']} 次  费用约 {bt['cost']} {currency}  耗时 {bt['seconds']} 秒"
    print(line)
    for label, data in (("呈现", t.get("presentation")),
                        ("基线呈现", summarize_presentation(baseline["records"]) if baseline else None)):
        if data:
            print(f"{label}：{data['answers']} 份回答，显示问题 {data['render_issues']}，该引用未引用 {data['missing_citation']}，"
                  f"过程叙述开头 {data['process_opening']}，用流程图 {data['diagrams']}，平均 {data['chars']} 字，"
                  f"代码块占比 {data['code_share']:.0%}")


def print_failures(records: list[dict[str, Any]]) -> None:
    print("\n扣分明细：")
    for r in records:
        lost = [c for c in r["checks"] if c["score"] < 1 and c["weight"]]
        if lost or r.get("error"):
            print(f"- {r['id']}（第 {r['attempt']} 次）{r['score']}" + (f"  错误：{r['error']}" if r.get("error") else ""))
            for c in lost:
                print(f"    {c['type']} {c['score']:.2f}×{c['weight']:g}：{c['detail']}")


def inject_agents_md(root: Path, source: Path | None) -> None:
    """快照只含仓库已跟踪的文件；评测项目说明的效果时，把说明文件放进快照根目录。

    放入时在快照目录外留下标记，之后不指定 --agents-md 运行时据此移除，避免影响对照组。
    """
    target, marker = root / "AGENTS.md", root.parent / ".agents-md-injected"
    if source is not None:
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        marker.write_text(str(source), encoding="utf-8")
    elif marker.exists():
        target.unlink(missing_ok=True)
        marker.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="CodeChatAgent 评测")
    parser.add_argument("suite", type=Path)
    parser.add_argument("--env", type=Path, default=PROJECT_ROOT / ".env", help="被测模型的配置文件")
    parser.add_argument("--judge-env", default=None,
                        help="判分模型的配置文件，默认用 .env.judge（不存在时与 --env 相同）；填 none 不用模型判分")
    parser.add_argument("--judge-model", default=None, help="覆盖判分模型名称")
    parser.add_argument("--only", default=None, help="只运行这些题，逗号分隔，如 Q7,Q9")
    parser.add_argument("--repeat", type=int, default=1, help="每题运行次数，用于观察波动")
    parser.add_argument("--baseline", type=Path, default=None, help="用于对比的历史运行结果")
    parser.add_argument("--rescore", type=Path, default=None, help="对历史运行结果重新判分，不再提问")
    parser.add_argument("--extra-body", default=None,
                        help='本次运行覆盖被测模型的 LLM_EXTRA_BODY，用于对比实验，如 \'{"enable_thinking": true}\'')
    parser.add_argument("--workers", type=int, default=1,
                        help="同时运行的题数（判分也按此并发）；默认 1 即串行。同一会话的多轮追问始终按顺序在一个线程里跑")
    parser.add_argument("--agents-md", type=Path, default=None,
                        help="把该文件作为项目说明 AGENTS.md 放进快照根目录后再评测；不指定时移除此前放入的说明")
    parser.add_argument("--heads", action="store_true", help="只显示各仓库当前提交")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    suite = load_suite(args.suite)
    spec: ProjectSpec = suite["_spec"]
    if args.heads:
        print(json.dumps(current_heads(spec.source, [r.path for r in spec.repos]), ensure_ascii=False, indent=1))
        return

    root = ensure_snapshot(spec)
    inject_agents_md(root, args.agents_md)
    index = FileIndex(root)
    cases = [c for c in suite["cases"] if not args.only or c["id"] in args.only.split(",")]
    # 判分标准应固定，不随被测 agent 的配置（如是否开启思考）变化，因此默认使用单独的判分配置。
    default_judge = PROJECT_ROOT / ".env.judge"
    judge_env = (None if args.judge_env == "none" else Path(args.judge_env) if args.judge_env
                 else default_judge if default_judge.exists() else args.env)
    judge, judge_model = make_judge(judge_env, args.judge_model)
    prices = yaml.safe_load((EVALS_DIR / "prices.yaml").read_text(encoding="utf-8"))

    if args.rescore:
        previous = json.loads(args.rescore.read_text(encoding="utf-8"))
        meta, records = previous["meta"], previous["records"]
        by_id = {c["id"]: c for c in suite["cases"]}
        records = [r for r in records if r["id"] in by_id and (not args.only or r["id"] in args.only.split(","))]
    else:
        load_model_env(args.env)
        if args.extra_body is not None:
            json.loads(args.extra_body)  # 提前校验格式
            os.environ["LLM_EXTRA_BODY"] = args.extra_body
        from app.projects.authorized import AuthorizedProjects
        from app.services.chat_service import CodeChatSession
        model = os.environ["LLM_MODEL_ID"]
        meta = {"suite": suite["name"], "model": model, "extra_body": os.environ.get("LLM_EXTRA_BODY", ""),
                "agent": agent_version(), "snapshot": spec.digest(),
                "agents_md": args.agents_md.name if args.agents_md else "",
                "started": datetime.now().isoformat(timespec="seconds"), "repeat": args.repeat}
        # 并发时单题耗时会变长，与串行运行的耗时不能直接比较，因此记下并发数。
        meta["workers"] = args.workers
        # 每题跑完即写入进度文件：中途中断时已花费的结果不丢失，可用 --rescore 对它判分。
        partial = EVALS_DIR / "runs" / f"{suite['name']}-{datetime.now():%Y%m%d-%H%M%S}.partial.json"
        partial.parent.mkdir(exist_ok=True)

        def new_session() -> Any:
            # 授权清单只放在内存中，不影响本机网页端的已授权项目。
            session = CodeChatSession(authorized=AuthorizedProjects(None))
            # 评测时没有人确认访问：模型打开题目之外的路径（如把快照路径“纠正”成真实项目）时立即按未确认处理，
            # 不再等满 120 秒；模型需要自己改回题目中的路径，多出的调用照常计入。
            session.permissions.timeout = 0
            return session

        def saved(record: dict[str, Any], so_far: list[dict[str, Any]]) -> None:
            partial.write_text(json.dumps({"meta": meta, "records": so_far}, ensure_ascii=False, indent=1),
                               encoding="utf-8")
            print(f"{record['id']} 第 {record['attempt']} 次：{record['seconds']} 秒，工具 {len(record['tools'])} 次"
                  + (f"，错误 {record['error']}" if record.get("error") else ""), flush=True)

        records = run_units(plan_units(cases, args.repeat), new_session,
                            lambda session, case: run_case(session, case["question"].format(project=root)),
                            args.workers, saved)

    meta.update(judge_model=judge_model, judge_env=judge_env.name if judge_env else None, graded=datetime.now().isoformat(timespec="seconds"))
    price = prices.get(meta["model"])
    by_id = {c["id"]: c for c in suite["cases"]}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        list(pool.map(lambda record: grade_record(by_id[record["id"]], record, index, judge, price), records))

    summary = summarize(records)
    runs_dir = EVALS_DIR / "runs"
    runs_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = runs_dir / f"{suite['name']}-{stamp}{'-rescored' if args.rescore else ''}.json"
    out.write_text(json.dumps({"meta": meta, "summary": summary, "records": records}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    if not args.rescore:
        partial.unlink(missing_ok=True)

    baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
    if baseline:
        # 早期的结果没有呈现检查，现场补算（纯代码检查，不调用模型）。
        for r in baseline["records"]:
            if "presentation" not in r and r["id"] in by_id:
                r["presentation"] = check_presentation(r["question"], r.get("answer", ""), by_id[r["id"]].get("cite"))
    print(f"\n模型 {meta['model']}  参数 {meta.get('extra_body', '')}  agent {meta['agent']}  快照 {meta['snapshot']}  判分 {judge_model or '仅代码判分'}")
    if judge_model and judge_model == meta["model"]:
        print("注意：判分模型与被测模型相同，判分可能偏向它自己的表述方式；对比不同模型时以代码检查项为主。")
    if baseline and baseline["meta"].get("model") != meta["model"]:
        print(f"注意：基线模型为 {baseline['meta'].get('model')}，与本次（{meta['model']}）不同，分数差异包含模型差异；"
              f"费用币种也可能不同。")
    print_report(summary, baseline, (price or {}).get("currency", ""))
    print_failures(records)
    print(f"\n结果已保存：{out}")


if __name__ == "__main__":
    main()
