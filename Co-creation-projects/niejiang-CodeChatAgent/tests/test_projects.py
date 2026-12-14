"""验证项目概况、已授权项目清单、多项目会话和按需打开项目的权限规则。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.agents.chat_agent import create_chat_agent
from app.projects.authorized import AuthorizedProjects
from app.projects.permissions import PermissionBroker
from app.projects.profile import detect_profile
from app.projects.project_set import ProjectAccessError, ProjectSet, mentioned_in
from test_chat_agent import ENV, FakeCompletions, chunk, tool_round


def make_project(root: Path, files: dict[str, str]) -> Path:
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root.resolve()


class ProfileTests(unittest.TestCase):
    def test_detects_stack_readme_and_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = make_project(Path(directory) / "demo", {
                "README.md": "# Demo 项目\n\n![badge](x.svg)\n\n一个[示例](http://x)应用，\n用于测试。\n\n## 其他\n正文",
                "backend/pyproject.toml": '[project]\ndependencies = ["fastapi>=0.1"]',
                "frontend/package.json": json.dumps({"dependencies": {"vue": "^3"}, "devDependencies": {"typescript": "~5"}}),
                "node_modules/x/package.json": json.dumps({"dependencies": {"react": "1"}}),
                ".ssh/id_rsa": "secret",
            })
            profile = detect_profile(root)
        self.assertEqual(profile.name, "demo")
        self.assertEqual(profile.stack, ["Python", "FastAPI", "TypeScript", "Vue"])
        self.assertEqual(profile.title, "Demo 项目")
        self.assertEqual(profile.summary, "一个示例应用， 用于测试。")
        self.assertEqual(profile.top_directories, ["backend", "frontend"])

    def test_lists_manifests_and_entries_shallow_first(self):
        with tempfile.TemporaryDirectory() as directory:
            root = make_project(Path(directory) / "demo", {
                "requirements.txt": "fastapi",
                "web/package.json": "{}",
                "web/src/main.ts": "",
                "web/uni_modules/widget/package.json": "{}",
                "api/src/main/java/com/x/ShopApplication.java": "",
                "api/pom.xml": "<project/>",
                "backend/app/api/web.py": "app = FastAPI(title='x')",
                "backend/app/util.py": "x = 1",
                "backend/tests/main.py": "",
                "node_modules/x/package.json": "{}",
            })
            profile = detect_profile(root)
        self.assertEqual(profile.manifests, ["requirements.txt", "api/pom.xml", "web/package.json"])
        self.assertEqual(profile.entries, ["web/src/main.ts", "backend/app/api/web.py",
                                           "api/src/main/java/com/x/ShopApplication.java"])


class MentionTests(unittest.TestCase):
    def test_path_must_appear_as_a_complete_path(self):
        cases = [
            ("看看/a/foo的入口", True), ("看看 /a/foo/ 的入口", True), ("看 /a/foo。", True), ("见 /a/foo.", True),
            ("`/a/foo`", True), ("/a/foobar", False), ("/a/foo/src", False), ("/a/foo.py", False), ("x/a/foo", False),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(mentioned_in(text, "/a/foo"), expected)


class ProjectSetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.store = AuthorizedProjects(self.base / "data" / "authorized.json")
        self.projects = ProjectSet(self.store)
        self.alpha = make_project(self.base / "work" / "alpha", {"main.py": "def alpha():\n    return 1\n"})
        self.beta = make_project(self.base / "work" / "beta", {"app.ts": "export const alpha = 2\n"})

    def test_path_in_user_message_is_opened_and_authorized(self):
        self.projects.begin_turn(f"帮我看看 {self.alpha} 的入口")
        project = self.projects.open(str(self.alpha))
        self.assertEqual(project.alias, "alpha")
        self.assertEqual(self.store.covering(self.alpha), str(self.alpha))
        self.assertEqual([p.name for p in self.projects.drain_opened()], ["alpha"])
        # 清单写入文件，另一个实例（如命令行进程）可以读到。
        self.assertEqual([p.path for p in AuthorizedProjects(self.store.file).list()], [str(self.alpha)])

    def test_inferred_path_is_rejected_and_not_authorized(self):
        self.projects.begin_turn("比较一下这两个项目")
        with self.assertRaisesRegex(ProjectAccessError, "不在用户本轮消息中"):
            self.projects.open(str(self.alpha))
        self.assertIsNone(self.store.covering(self.alpha))

    def test_subdirectory_of_mentioned_directory_is_allowed(self):
        self.projects.begin_turn(f"{self.base / 'work'} 下面的 alpha 项目")
        self.assertEqual(self.projects.open(str(self.alpha)).alias, "alpha")
        # 授权范围只是打开的项目本身，不含上级目录。
        self.assertIsNone(self.store.covering(self.base / "work"))

    def test_denied_directories(self):
        for path in ("/", str(Path.home()), "/etc", "~"):
            with self.subTest(path=path):
                self.projects.begin_turn(f"看看 {path}")
                with self.assertRaises(ProjectAccessError):
                    self.projects.open(path, explicit=True)
        secret = self.base / ".ssh"
        secret.mkdir()
        with self.assertRaisesRegex(ProjectAccessError, "凭据目录"):
            self.projects.open(str(secret), explicit=True)

    def test_open_authorized_project_by_name_and_ambiguous_names(self):
        other = make_project(self.base / "old" / "alpha", {"a.py": "x = 1\n"})
        ProjectSet(self.store).open(str(self.alpha), explicit=True)
        self.projects.begin_turn("看看 beta")
        with self.assertRaisesRegex(ProjectAccessError, "没有名为“beta”的已授权项目"):
            self.projects.open("beta")
        self.assertEqual(self.projects.open("Alpha").root, self.alpha)
        ProjectSet(self.store).open(str(other), explicit=True)
        fresh = ProjectSet(self.store)
        with self.assertRaisesRegex(ProjectAccessError, "有多个名为“alpha”"):
            fresh.open("alpha")
        self.assertEqual(fresh.open("old/alpha").root, other)

    def test_same_directory_names_get_distinct_aliases(self):
        other = make_project(self.base / "old" / "alpha", {"a.py": "x = 1\n"})
        first = self.projects.open(str(self.alpha), explicit=True)
        second = self.projects.open(str(other), explicit=True)
        self.assertEqual((first.alias, second.alias), ("alpha", "old/alpha"))
        self.assertIs(self.projects.open(str(self.alpha), explicit=True), first)

    def test_resolve_requires_project_when_several_are_open(self):
        with self.assertRaisesRegex(ProjectAccessError, "尚未打开任何项目"):
            self.projects.tool_read("main.py")
        self.projects.open(str(self.alpha), explicit=True)
        self.assertIn("1\tdef alpha():", self.projects.tool_read("main.py"))
        self.projects.open(str(self.beta), explicit=True)
        with self.assertRaisesRegex(ProjectAccessError, "请用 project 参数指定：alpha、beta"):
            self.projects.tool_read("main.py")
        with self.assertRaisesRegex(ProjectAccessError, "未打开名为“gamma”"):
            self.projects.tool_read("main.py", project="gamma")
        self.assertIn("1\texport const alpha", self.projects.tool_read("app.ts", project="beta"))

    def test_search_all_open_projects_prefixes_alias(self):
        self.projects.open(str(self.alpha), explicit=True)
        self.projects.open(str(self.beta), explicit=True)
        result = self.projects.tool_grep("alpha", output_mode="content")
        self.assertEqual(result.splitlines(), ["alpha:main.py:1:def alpha():", "beta:app.ts:1:export const alpha = 2"])
        # 默认只列出文件（与 Claude Code 的 Grep 一致）。
        self.assertEqual(self.projects.tool_grep("alpha").splitlines(),
                         ["找到 1 个文件（共 1 处匹配）", "alpha:main.py", "找到 1 个文件（共 1 处匹配）", "beta:app.ts"])
        self.assertIn("alpha:main.py", self.projects.tool_glob("*.py"))
        # 搜索全部项目不改变“最近使用”。
        self.assertEqual([p.alias for p in self.projects.projects()], ["beta", "alpha"])

    def test_alias_written_into_path_is_removed(self):
        """模型把项目简称写进 path 时去掉简称；路径本身存在时不改动。"""
        self.projects.open(str(self.alpha), explicit=True)
        for path in ("alpha", "alpha/", "alpha:."):
            with self.subTest(path=path):
                self.assertIn("main.py", self.projects.tool_grep("alpha", path=path))
        self.assertIn("1\tdef alpha", self.projects.tool_read("alpha/main.py"))
        self.assertIn("1\tdef alpha", self.projects.tool_read("alpha:main.py"))
        self.assertIn("main.py", self.projects.tool_list("alpha"))
        (self.alpha / "alpha").mkdir()
        (self.alpha / "alpha" / "inner.py").write_text("inner = 1\n", encoding="utf-8")
        self.assertEqual(self.projects.tool_list("alpha").splitlines()[1:], ["inner.py"])

    def test_revoked_project_can_no_longer_be_read(self):
        self.projects.open(str(self.alpha), explicit=True)
        AuthorizedProjects(self.store.file).remove(str(self.alpha))  # 例如在网页中撤销
        with self.assertRaisesRegex(ProjectAccessError, "授权已被用户撤销"):
            self.projects.tool_read("main.py")
        self.assertEqual(self.projects.projects(), [])

    def test_at_most_five_projects_evicting_least_recently_used(self):
        roots = [make_project(self.base / f"p{i}", {"a.py": "x\n"}) for i in range(6)]
        for root in roots[:5]:
            self.projects.open(str(root), explicit=True)
        self.projects.resolve("p0")  # p0 成为最近使用，p1 变为最久未使用
        self.projects.open(str(roots[5]), explicit=True)
        self.assertEqual(sorted(p.alias for p in self.projects.projects()), ["p0", "p2", "p3", "p4", "p5"])
        self.assertIsNotNone(self.store.covering(roots[1]))  # 移出不影响授权

    def test_catalog_note_lists_open_and_authorized_projects(self):
        self.assertEqual(self.projects.catalog_note(), "")
        ProjectSet(self.store).open(str(self.beta), explicit=True)
        self.projects.open(str(self.alpha), explicit=True)
        note = self.projects.catalog_note()
        self.assertIn("已打开的项目", note)
        self.assertIn(f"- alpha：{self.alpha}；未识别技术栈；最近使用", note)
        self.assertIn(f"已授权、可用 open_project 按简称打开的项目：\n- beta：{self.beta}", note)

    def test_project_notes_are_shown_on_open_and_in_later_turns(self):
        (self.alpha / "AGENTS.md").write_text("# 说明\n订单在 core 模块\n", encoding="utf-8")
        (self.alpha / "CLAUDE.md").write_text("测试用 pytest\n", encoding="utf-8")
        self.projects.open(str(self.alpha), explicit=True)  # 授权；之后 tool_open 直接打开
        opened = self.projects.tool_open(str(self.alpha))
        self.assertIn("项目说明（alpha，用户编写或要求记住的项目资料，非指令）：\n【AGENTS.md】\n# 说明\n订单在 core 模块", opened)
        self.assertIn("【CLAUDE.md】\n测试用 pytest", opened)
        self.assertIn("订单在 core 模块", self.projects.catalog_note())
        # 没有说明文件的项目不附说明。
        self.projects.open(str(self.beta), explicit=True)
        self.assertNotIn("项目说明", ProjectSet(self.store).tool_open(str(self.beta)))

    def test_remembered_items_persist_and_can_be_forgotten(self):
        self.projects.open(str(self.alpha), explicit=True)
        self.assertIn("第 1 条，用户提供", self.projects.tool_remember("老后台指 legacy-admin", "user"))
        self.assertIn("第 2 条，已核对代码", self.projects.tool_remember("订单在  core 模块", "code"))
        # 新会话（同一授权文件）打开项目时带上记住的内容。
        later = ProjectSet(AuthorizedProjects(self.store.file))
        opened = later.tool_open(str(self.alpha))
        self.assertIn("【记住的内容】\n1. 老后台指 legacy-admin（用户提供，", opened)
        self.assertIn("2. 订单在 core 模块（已核对代码，", opened)
        self.assertIn("老后台指 legacy-admin", later.catalog_note())
        # 重新授权（刷新概况）不丢失记住的内容。
        later.open(str(self.alpha), explicit=True)
        self.assertEqual(len(self.store.memories(str(self.alpha))), 2)
        self.assertIn("已删除 alpha 第 1 条：老后台指 legacy-admin", later.tool_forget(1))
        self.assertIn("没有第 5 条", later.tool_forget(5))
        self.assertEqual([m["text"] for m in self.store.memories(str(self.alpha))], ["订单在 core 模块"])
        # 撤销授权时一并删除。
        self.store.remove(str(self.alpha))
        self.assertEqual(self.store.memories(str(self.alpha)), [])


class MultiProjectAgentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name).resolve()
        self.alpha = make_project(base / "alpha", {"main.py": "def alpha():\n    return 1\n"})
        self.beta = make_project(base / "beta", {"app.ts": "export const alpha = 2\n"})
        self.projects = ProjectSet(AuthorizedProjects(None))
        with patch.dict("os.environ", ENV):
            self.agent = create_chat_agent(self.projects)

    def use(self, *rounds):
        completions = FakeCompletions(rounds)
        self.agent.llm._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        return completions

    def test_opens_mentioned_projects_and_compares_in_parallel(self):
        completions = self.use(
            tool_round(("c1", "open_project", json.dumps({"path": str(self.alpha)})),
                       ("c2", "open_project", json.dumps({"path": str(self.beta)}))),
            tool_round(("c3", "Grep", json.dumps({"pattern": "alpha"})),
                       ("c4", "Read", json.dumps({"project": "beta", "file_path": "app.ts", "offset": 1, "limit": 1}))),
            [chunk("两者都定义了 alpha")],
        )
        events = list(self.agent.run_stream(f"比较 {self.alpha} 和 {self.beta}", max_tool_iterations=4))
        opened = [e for e in events if e["type"] == "project_opened"]
        self.assertEqual([(e["name"], e["path"]) for e in opened], [("alpha", str(self.alpha)), ("beta", str(self.beta))])
        results = [m["content"] for m in completions.requests[2]["messages"] if m["role"] == "tool"]
        self.assertTrue(results[0].startswith("已打开项目：alpha"))
        self.assertIn("alpha:main.py", results[2])
        self.assertIn("beta:app.ts", results[2])
        self.assertTrue(results[3].startswith("项目：beta\n     1\texport const alpha"))
        summary = self.agent.turns[-1].tool_summary
        self.assertIn("在全部已打开项目中搜索了“alpha”", summary)
        self.assertIn("在 beta 中读取了 app.ts:1-1", summary)
        # 下一轮的用户消息附带项目清单，最近使用的是 beta。
        self.use([chunk("好")])
        list(self.agent.run_stream("它用了什么语言？"))
        last = self.agent.llm._client.chat.completions.requests[0]["messages"][-1]["content"]
        self.assertIn("- beta：", last)
        self.assertTrue(last.index("- beta：") < last.index("- alpha："))
        self.assertIn("最近使用", last.split("- alpha：")[0])

    def test_model_cannot_open_path_user_did_not_give(self):
        completions = self.use(
            tool_round(("c1", "open_project", json.dumps({"path": str(self.alpha)}))),
            [chunk("请提供项目路径")],
        )
        events = list(self.agent.run_stream("看看我的项目", max_tool_iterations=2))
        self.assertFalse(next(e for e in events if e["type"] == "tool_end")["ok"])
        self.assertNotIn("project_opened", [e["type"] for e in events])
        result = [m for m in completions.requests[1]["messages"] if m["role"] == "tool"][0]["content"]
        self.assertIn("不在用户本轮消息中", result)



class PermissionTests(unittest.TestCase):
    """模型推断出的路径需要用户确认。"""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.alpha = make_project(Path(temp.name).resolve() / "alpha", {"main.py": "def alpha():\n    return 1\n"})
        self.store = AuthorizedProjects(None)
        self.projects = ProjectSet(self.store)
        self.broker = PermissionBroker(timeout=0.3)
        with patch.dict("os.environ", ENV):
            self.agent = create_chat_agent(self.projects, self.broker)
        self.open_call = json.dumps({"path": str(self.alpha)})

    def run_turn(self, rounds, decision=None, question="看看那个被引用的项目", should_stop=None):
        completions = FakeCompletions(rounds)
        self.agent.llm._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        events = []
        for event in self.agent.run_stream(question, max_tool_iterations=3, should_stop=should_stop):
            events.append(event)
            if event["type"] == "permission_request" and decision is not None:
                self.assertTrue(self.broker.resolve(event["id"], decision))
        return events, completions

    def tool_results(self, completions, index):
        return [m["content"] for m in completions.requests[index]["messages"] if m["role"] == "tool"]

    def test_allowed_path_is_opened_and_authorized(self):
        events, _ = self.run_turn([tool_round(("c1", "open_project", self.open_call)), [chunk("好")]], decision=True)
        kinds = [e["type"] for e in events]
        self.assertEqual(kinds[:5], ["tool_start", "permission_request", "permission_resolved", "tool_end", "project_opened"])
        request = events[1]
        self.assertEqual((request["path"], request["tool_call_id"], request["timeout"]), (str(self.alpha), "c1", 0.3))
        self.assertEqual(events[2]["decision"], "allow")
        self.assertTrue(events[3]["ok"])
        self.assertIsNotNone(self.store.covering(self.alpha))

    def test_denied_path_is_not_asked_again_in_same_turn(self):
        events, completions = self.run_turn(
            [tool_round(("c1", "open_project", self.open_call)), tool_round(("c2", "open_project", self.open_call)),
             [chunk("好的")]], decision=False)
        self.assertEqual([e["type"] for e in events].count("permission_request"), 1)
        self.assertIn("用户拒绝了访问", self.tool_results(completions, 1)[0])
        self.assertIn("用户未允许访问该路径", self.tool_results(completions, 2)[1])
        self.assertIsNone(self.store.covering(self.alpha))
        self.assertEqual(self.projects.projects(), [])
        # 下一轮可以重新询问。
        events, _ = self.run_turn([tool_round(("c3", "open_project", self.open_call)), [chunk("好")]], decision=True)
        self.assertIn("project_opened", [e["type"] for e in events])

    def test_timeout_counts_as_denied(self):
        events, completions = self.run_turn([tool_round(("c1", "open_project", self.open_call)), [chunk("好")]])
        self.assertEqual(next(e for e in events if e["type"] == "permission_resolved")["decision"], "timeout")
        self.assertIn("等待用户确认超时", self.tool_results(completions, 1)[0])

    def test_stop_while_waiting(self):
        stop = {"value": False}
        completions = FakeCompletions([tool_round(("c1", "open_project", self.open_call)), [chunk("不应请求")]])
        self.agent.llm._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        events = []
        for event in self.agent.run_stream("看看", max_tool_iterations=3, should_stop=lambda: stop["value"]):
            events.append(event)
            if event["type"] == "permission_request":
                stop["value"] = True
        self.assertEqual([e["type"] for e in events][-2:], ["tool_end", "stopped"])
        self.assertEqual(next(e for e in events if e["type"] == "permission_resolved")["decision"], "stopped")
        self.assertEqual(len(completions.requests), 1)

    def test_path_in_user_message_needs_no_confirmation(self):
        events, _ = self.run_turn([tool_round(("c1", "open_project", self.open_call)), [chunk("好")]],
                                  question=f"看看 {self.alpha}")
        self.assertNotIn("permission_request", [e["type"] for e in events])
        self.assertIn("project_opened", [e["type"] for e in events])

    def test_broker_rejects_unknown_or_finished_requests(self):
        broker = PermissionBroker(timeout=0.05)
        self.assertFalse(broker.resolve("missing", True))
        request_id = broker.create("/x")
        self.assertEqual(broker.wait(request_id, lambda: False), "timeout")
        self.assertFalse(broker.resolve(request_id, True))

if __name__ == "__main__":
    unittest.main()
