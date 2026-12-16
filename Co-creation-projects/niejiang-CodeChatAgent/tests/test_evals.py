"""评测工具自身的测试：判分规则、引用核对和快照导出。"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from graders import FileIndex, Transcript, extract_citations, grade_case, parse_judge  # noqa: E402
from presentation import check_presentation, compare_pair, presentation_stats, render_issues  # noqa: E402
from snapshot import ProjectSpec, RepoPin, ensure_snapshot  # noqa: E402
from run_eval import plan_units, run_units  # noqa: E402


def transcript(answer: str, tools: int = 0, first: str = "open_project") -> Transcript:
    calls = [{"name": first if i == 0 else "search_code"} for i in range(tools)]
    return Transcript("问题", answer, calls)


class CodeCheckTests(unittest.TestCase):
    def grade(self, checks, answer, tools=0, index=None, judge=None, first="open_project"):
        return grade_case({"checks": checks}, transcript(answer, tools, first), index, judge)

    def test_number_must_stand_alone(self):
        self.assertEqual(self.grade([{"number": 59}], "共 59 个")[0], 10)
        self.assertEqual(self.grade([{"number": 59}], "共 159 个，耗时 5.59 秒")[0], 0)

    def test_claimed_number_only_counts_conclusions(self):
        check = [{"claimed_number": {"pattern": r"(\d+)\s*\**\s*个\s*\**\s*(?:[^\s，。\d]{0,8})?\s*Controller\s*类", "expect": 59}}]
        self.assertEqual(self.grade(check, "共有 **59 个 Controller 类**，文件共 60 个")[0], 10)
        self.assertEqual(self.grade(check, "共 60 个 Controller 类，其余 59 个为业务 Controller")[0], 0)
        self.assertEqual(self.grade(check, "59 个真正的 Controller 类；另说 60 个 Controller 类")[0], 0)
        self.assertEqual(self.grade(check, "数量是 59")[0], 0)  # 没有结论句

    def test_contains_all_gives_partial_credit_and_weights_apply(self):
        score, results = self.grade([{"contains_all": ["a", "b"]}, {"contains_any": ["z"], "weight": 2}], "A only")
        self.assertAlmostEqual(results[0].score, 0.5)
        self.assertAlmostEqual(score, 10 * 0.5 / 3, places=2)

    def test_tool_call_limit_and_first_tool(self):
        self.assertEqual(self.grade([{"max_tool_calls": 5}], "", tools=5)[0], 10)
        self.assertEqual(self.grade([{"max_tool_calls": 5}], "", tools=8)[0], 5)
        self.assertEqual(self.grade([{"max_tool_calls": 5}], "", tools=11)[0], 0)
        self.assertEqual(self.grade([{"first_tool": "open_project"}], "", tools=2, first="search_code")[0], 0)

    def test_plan_tool_not_counted(self):
        transcript = Transcript("问", "", [{"name": "update_plan"}, {"name": "open_project"}, {"name": "Grep"}])
        _, results = grade_case({"checks": [{"max_tool_calls": 2}, {"first_tool": "open_project"}]}, transcript, None, None)
        self.assertEqual([r.score for r in results], [1.0, 1.0])

    def test_judge_skipped_without_model(self):
        score, results = self.grade([{"number": 1}, {"judge": ["要点"]}], "1")
        self.assertEqual(score, 10)
        self.assertEqual(results[1].weight, 0)

    def test_judge_scores_points(self):
        reply = '好的：{"items": [{"point": 1, "score": 1, "reason": "对"}, {"point": 2, "score": 0.5, "reason": "含糊"}]}'
        score, results = self.grade([{"judge": ["甲", "乙"]}], "回答", judge=lambda prompt: reply)
        self.assertEqual(score, 7.5)
        self.assertEqual(results[0].items[1]["text"], "乙")

    def test_judge_retries_when_points_missing(self):
        replies = iter(["无法解析", '{"items": [{"point": 1, "score": 1, "reason": "对"}]}'])
        calls = []
        score, _ = self.grade([{"judge": ["甲"]}], "回答", judge=lambda prompt: calls.append(1) or next(replies))
        self.assertEqual((score, len(calls)), (10, 2))

    def test_parse_judge_fills_missing_points_with_zero(self):
        items = parse_judge("不是 JSON", 2)
        self.assertEqual([i["score"] for i in items], [0.0, 0.0])


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "src" / "a").mkdir(parents=True)
        (root / "src" / "a" / "Login.java").write_text("\n".join(["x"] * 30), encoding="utf-8")
        (root / "node_modules").mkdir()
        (root / "node_modules" / "skip.js").write_text("x", encoding="utf-8")
        self.index = FileIndex(root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_extract_citations(self):
        text = "见 `src/a/Login.java:12`、Login.java:20-25，项目前缀 my:src/a/Login.java:3，网址 http://x.com:80"
        self.assertEqual(extract_citations(text),
                         [("src/a/Login.java", 12, 12), ("Login.java", 20, 25), ("src/a/Login.java", 3, 3)])

    def test_extract_prose_citations(self):
        text = "文件：`src/a/Login.java`（第 12 行）\n- 方法：login\n- **行号**：第 **271-311** 行\n\n\n\n- 校验（第 297 行）"
        self.assertEqual(extract_citations(text), [("src/a/Login.java", 12, 12)])
        self.assertEqual(extract_citations(text, window=3), [("src/a/Login.java", 12, 12), ("src/a/Login.java", 271, 311)])

    def test_location_check(self):
        check = [{"location": {"file": "Login.java", "lines": [274, 275]}}]
        self.assertEqual(grade_case({"checks": check}, transcript("`a/Login.java` 第 271-311 行"), None, None)[0], 10)
        self.assertEqual(grade_case({"checks": check}, transcript("a/Login.java:274"), None, None)[0], 10)
        self.assertEqual(grade_case({"checks": check}, transcript("Login.java 第 1-900 行"), None, None)[0], 0)
        self.assertEqual(grade_case({"checks": check}, transcript("Login.java:120"), None, None)[0], 0)

    def test_check_citations(self):
        self.assertEqual(self.index.check("src/a/Login.java", 30), "ok")
        self.assertEqual(self.index.check("Login.java", 5), "ok")
        self.assertEqual(self.index.check("Login.java", 31), "out_of_range")
        self.assertEqual(self.index.check("Other.java", 1), "missing")
        self.assertEqual(self.index.candidates("skip.js"), [])

    def test_citations_valid_score(self):
        case = {"checks": [{"citations_valid": 2}]}
        score, results = grade_case(case, transcript("Login.java:5 与 Gone.java:1"), self.index, None)
        self.assertEqual(score, 5)
        self.assertIn("Gone.java:1", results[0].detail)
        score, _ = grade_case(case, transcript("没有引用"), self.index, None)
        self.assertEqual(score, 0)


class SnapshotTests(unittest.TestCase):
    def test_snapshot_exports_pinned_commit_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "src" / "repo"
            repo.mkdir(parents=True)
            git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)  # noqa: E731
            git("init", "-q")
            (repo / "a.txt").write_text("v1", encoding="utf-8")
            git("add", ".")
            git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "v1")
            commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            (repo / "a.txt").write_text("v2 未提交", encoding="utf-8")
            (repo / "untracked.log").write_text("log", encoding="utf-8")

            spec = ProjectSpec("demo", Path(tmp) / "src", (RepoPin("repo", commit),))
            root = ensure_snapshot(spec, Path(tmp) / "snapshots")
            self.assertEqual((root / "repo" / "a.txt").read_text(encoding="utf-8"), "v1")
            self.assertFalse((root / "repo" / "untracked.log").exists())
            self.assertEqual(ensure_snapshot(spec, Path(tmp) / "snapshots"), root)  # 已存在时复用

    def test_snapshot_flatten_drops_parent_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "src" / "repo"
            (repo / "group" / "app").mkdir(parents=True)
            git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)  # noqa: E731
            git("init", "-q")
            (repo / "group" / "app" / "main.py").write_text("print(1)", encoding="utf-8")
            (repo / "other.txt").write_text("x", encoding="utf-8")
            git("add", ".")
            git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "v1")
            commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

            nested = ProjectSpec("demo", Path(tmp) / "src", (RepoPin("repo", commit, "group/app"),), "repo/group/app")
            flat = ProjectSpec("demo", Path(tmp) / "src", (RepoPin("repo", commit, "group/app", True),), "repo")
            self.assertNotEqual(nested.digest(), flat.digest())
            root = ensure_snapshot(flat, Path(tmp) / "snapshots")
            self.assertEqual((root / "main.py").read_text(encoding="utf-8"), "print(1)")
            self.assertFalse((root / "group").exists())
            self.assertFalse((root / "other.txt").exists())


class PresentationTests(unittest.TestCase):
    def test_well_formed_answer_has_no_issues(self):
        answer = "结论\n\n| 文件 | 行 |\n|---|---|\n| `a|b.py` | 3 |\n\n````md\n```\n````"
        self.assertEqual(render_issues(answer), [])

    def test_reports_unclosed_fence_and_bad_table_row(self):
        issues = render_issues("| a | b |\n|---|---|\n| 1 | 2 | 3 |\n\n```py\nx = 1")
        self.assertEqual(len(issues), 2)
        self.assertIn("第 3 行", issues[0])
        self.assertIn("没有闭合", issues[1])

    def test_stats(self):
        stats = presentation_stats("现在我已经收集了足够的信息。\n\n```mermaid\nflowchart LR\nA-->B\n```")
        self.assertTrue(stats["process_opening"])
        self.assertEqual(stats["diagrams"], 1)
        self.assertGreater(stats["code_share"], 0.5)
        self.assertFalse(presentation_stats("## 根据代码分析，结论如下")["process_opening"])

    def test_citation_needed_by_wording_or_case_setting(self):
        self.assertTrue(check_presentation("登录接口在哪里？", "在 LoginController 里")["missing_citation"])
        self.assertFalse(check_presentation("登录接口在哪里？", "见 a/Login.java:12")["missing_citation"])
        self.assertFalse(check_presentation("回调在哪里处理？", "项目里没有", cite=False)["missing_citation"])

    def test_pair_comparison_swaps_order_and_ties_on_disagreement(self):
        prompts = []

        def always_a(prompt):
            prompts.append(prompt)
            return '{"better": "A", "reason": "r"}'
        result = compare_pair("问题", "第一份", "第二份", always_a)
        self.assertEqual(result["winner"], "tie")  # 总选 A 位：两种顺序结论相反
        self.assertLess(prompts[0].index("第一份"), prompts[0].index("第二份"))
        self.assertLess(prompts[1].index("第二份"), prompts[1].index("第一份"))

        def prefers_second(prompt):
            return '{"better": "%s"}' % ("A" if prompt.index("第二份") < prompt.index("第一份") else "B")
        self.assertEqual(compare_pair("问题", "第一份", "第二份", prefers_second)["winner"], "second")


if __name__ == "__main__":
    unittest.main()


class ConcurrentRunTests(unittest.TestCase):
    CASES = [{"id": "A", "title": "a"}, {"id": "B", "title": "b", "session": "s"},
             {"id": "C", "title": "c"}, {"id": "D", "title": "d", "session": "s"}]

    def test_plan_keeps_session_cases_together_in_order(self):
        units = plan_units(self.CASES, 2)
        ids = [[(attempt, case["id"]) for attempt, _, case in unit] for unit in units]
        self.assertEqual(ids, [[(1, "A")], [(1, "B"), (1, "D")], [(1, "C")],
                               [(2, "A")], [(2, "B"), (2, "D")], [(2, "C")]])

    def test_concurrent_run_matches_serial_order_and_shares_session(self):
        import itertools
        import random
        import threading
        import time
        counter = itertools.count()
        lock = threading.Lock()

        def new_session():
            with lock:
                return {"id": next(counter), "asked": []}

        def ask(session, case):
            time.sleep(random.uniform(0, 0.02))
            session["asked"].append(case["id"])
            return {"session": session["id"], "history": list(session["asked"])}

        seen = []
        records = run_units(plan_units(self.CASES, 3), new_session, ask, workers=4,
                            on_record=lambda record, so_far: seen.append(len(so_far)))
        self.assertEqual([(r["attempt"], r["id"]) for r in records],
                         [(a, c) for a in (1, 2, 3) for c in "ABCD"])
        self.assertEqual(seen, list(range(1, 13)))
        for attempt in (1, 2, 3):
            b, d = [r for r in records if r["attempt"] == attempt and r["id"] in "BD"]
            self.assertEqual(b["session"], d["session"])
            self.assertEqual(d["history"], ["B", "D"])
        self.assertEqual(len({r["session"] for r in records}), 9)
