"""评测工具自身的测试：判分规则、引用核对和快照导出。"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from graders import FileIndex, Transcript, extract_citations, grade_case, parse_judge  # noqa: E402
from snapshot import ProjectSpec, RepoPin, ensure_snapshot  # noqa: E402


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

    def test_judge_skipped_without_model(self):
        score, results = self.grade([{"number": 1}, {"judge": ["要点"]}], "1")
        self.assertEqual(score, 10)
        self.assertEqual(results[1].weight, 0)

    def test_judge_scores_points(self):
        reply = '好的：{"items": [{"point": 1, "score": 1, "reason": "对"}, {"point": 2, "score": 0.5, "reason": "含糊"}]}'
        score, results = self.grade([{"judge": ["甲", "乙"]}], "回答", judge=lambda prompt: reply)
        self.assertEqual(score, 7.5)
        self.assertEqual(results[0].items[1]["text"], "乙")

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


if __name__ == "__main__":
    unittest.main()
