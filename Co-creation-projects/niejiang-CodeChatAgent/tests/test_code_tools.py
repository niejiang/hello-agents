"""验证代码工具的基本结果和项目目录边界。"""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.tools.code_tools import CodeWorkspace, update_plan


class CodeWorkspaceTests(unittest.TestCase):
    """使用临时目录验证工具，不依赖真实项目。"""

    def test_read_search_and_boundaries(self):
        """检查浏览与读取结果，以及敏感文件和越界路径的限制。"""
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as outside:
            root = Path(directory)
            (root / "main.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
            (root / ".env").write_text("PRIVATE=test", encoding="utf-8")
            (root / "node_modules").mkdir()
            (root / "node_modules" / "hidden.py").write_text("hello", encoding="utf-8")
            (root / "link").symlink_to(Path(outside), target_is_directory=True)
            workspace = CodeWorkspace(root)
            self.assertIn("main.py", workspace.list_files())
            self.assertNotIn(".env", workspace.list_files())
            self.assertIn("main.py:1:", workspace.grep("hello", output_mode="content"))
            self.assertNotIn("hidden.py", workspace.grep("hello"))
            self.assertEqual(workspace.read("main.py", 2, 1), "     2\t    return 'world'")
            for path in ("../outside", ".env", "link/file", "node_modules/hidden.py"):
                with self.subTest(path=path), self.assertRaises((ValueError, OSError)):
                    workspace.read(path)

    def test_sensitive_names_and_case_insensitive_exclusion(self):
        """凭据目录、扩展的密钥文件名，以及大小写变体都应被拦截。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".aws").mkdir()
            (root / ".aws" / "credentials").write_text("secret_token", encoding="utf-8")
            (root / "id_ecdsa").write_text("secret_token", encoding="utf-8")
            (root / ".git-credentials").write_text("secret_token", encoding="utf-8")
            (root / ".git").mkdir()
            (root / ".git" / "config").write_text("secret_token", encoding="utf-8")
            (root / "app.py").write_text("print('ok')\n", encoding="utf-8")
            workspace = CodeWorkspace(root)
            listing = workspace.list_files()
            for name in (".aws", "id_ecdsa", ".git-credentials", ".git"):
                self.assertNotIn(name, listing)
            self.assertIn("未找到匹配内容", workspace.grep("secret_token"))
            # 在不区分大小写的文件系统上，.GIT 与 .git 指向同一目录。
            for path in (".aws/credentials", "id_ecdsa", ".git-credentials", ".GIT/config", ".Git/config"):
                with self.subTest(path=path), self.assertRaises((ValueError, OSError)):
                    workspace.read(path)



class SearchTests(unittest.TestCase):
    """Grep / Glob / Read 的行为（参数与默认值与 Claude Code 一致）。"""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        files = {
            "src/main/java/OrderService.java": "class OrderService {\n  void createOrder() {}\n  void created() {}\n}\n",
            "src/main/java/OrderController.java": "class OrderController {\n  // calls createOrder\n}\n",
            "src/test/java/OrderServiceTest.java": "class OrderServiceTest {\n  void testCreateOrder() {}\n}\n",
            "web/app.ts": "export function createOrder() {}\n",
            "web/app.min.js": "function createOrder(){}\n",
            "package-lock.json": "{\"createOrder\": 1}\n",
        }
        for name, content in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        # GBK 编码、含中文注释的旧代码。
        (self.root / "src/main/java/Legacy.java").write_bytes("// 订单服务\nclass Legacy { void createOrder() {} }\n".encode("gbk"))
        self.ws = CodeWorkspace(self.root)

    def test_gbk_files_are_searched_and_read(self):
        result = self.ws.grep("createOrder", glob="Legacy.java", output_mode="content")
        self.assertIn("src/main/java/Legacy.java:2:class Legacy", result)
        self.assertIn("按 GB18030 编码读取", result)
        content = self.ws.read("src/main/java/Legacy.java")
        self.assertIn("     1\t// 订单服务", content)
        self.assertIn("文件编码 GB18030", content)

    def test_default_lists_files_and_scope_filters(self):
        everywhere = self.ws.grep("createOrder")
        # 默认区分大小写，testCreateOrder 不算匹配。
        self.assertTrue(everywhere.startswith("找到 4 个文件（共 4 处匹配）"), everywhere)
        self.assertNotIn(":", everywhere.splitlines()[1])
        self.assertNotIn("app.min.js", everywhere)
        self.assertNotIn("package-lock.json", everywhere)
        java = self.ws.grep("createOrder", glob="*.java", path="src/main", output_mode="content")
        self.assertNotIn("web/app.ts", java)
        self.assertNotIn("OrderServiceTest", java)
        self.assertIn("src/main/java/OrderService.java:2:", java)
        # 默认区分大小写；-i（ignore_case）不区分。
        self.assertEqual(self.ws.grep("createorder", glob="*.ts"), "在 .（*.ts） 中未找到匹配内容。")
        self.assertIn("web/app.ts", self.ws.grep("createorder", glob="*.ts", ignore_case=True))
        self.assertIn("web/app.ts", self.ws.grep("createOrder", glob="*.{ts,java}"))
        typed = self.ws.grep("createOrder", type="ts")
        self.assertIn("web/app.ts", typed)
        self.assertNotIn(".java", typed)
        with self.assertRaisesRegex(ValueError, "不支持的 type"):
            self.ws.grep("x", type="cobol")

    def test_regex_context_and_multiline(self):
        exact = self.ws.grep(r"\bcreateOrder\(", glob="OrderService*.java", output_mode="content")
        self.assertIn("OrderService.java:2:", exact)
        self.assertNotIn("testCreateOrder", exact)
        with self.assertRaisesRegex(ValueError, "正则表达式无效.*转义"):
            self.ws.grep("(")
        context = self.ws.grep("void createOrder", context=1, glob="OrderService.java", output_mode="content")
        self.assertEqual(context.splitlines(), [
            "src/main/java/OrderService.java-1-class OrderService {",
            "src/main/java/OrderService.java:2:  void createOrder() {}",
            "src/main/java/OrderService.java-3-  void created() {}",
        ])
        after = self.ws.grep("void createOrder", after=1, glob="OrderService.java", output_mode="content")
        self.assertEqual(len(after.splitlines()), 2)
        plain = self.ws.grep("void createOrder", glob="OrderService.java", output_mode="content", line_numbers=False)
        self.assertEqual(plain, "src/main/java/OrderService.java:  void createOrder() {}")
        self.assertIn("未找到匹配内容", self.ws.grep(r"createOrder\(\) \{\}\n  void created", glob="OrderService.java"))
        across = self.ws.grep(r"createOrder\(\) \{\}\n  void created", glob="OrderService.java",
                              output_mode="content", multiline=True)
        self.assertEqual([line.split(":")[1] for line in across.splitlines()], ["2", "3"])

    def test_count_head_limit_and_offset(self):
        count = self.ws.grep("createOrder", output_mode="count")
        self.assertTrue(count.startswith("找到 4 个文件（共 4 处匹配）"), count)
        self.assertIn("web/app.ts:1", count)
        first = self.ws.grep("Order", glob="Order*.java", output_mode="content", head_limit=2)
        summary = first.splitlines()[-1]
        self.assertEqual(len(first.splitlines()), 3)
        self.assertIn("以上显示第 1～2 行", summary)
        self.assertIn("offset=2", summary)
        second = self.ws.grep("Order", glob="Order*.java", output_mode="content", head_limit=2, offset=2)
        self.assertNotEqual(first.splitlines()[:2], second.splitlines()[:2])
        files = self.ws.grep("createOrder", head_limit=2)
        self.assertIn("以上显示第 1～2 个文件", files)

    def test_glob(self):
        self.assertEqual(self.ws.glob("*Controller.java"), "找到 1 个文件\nsrc/main/java/OrderController.java")
        self.assertEqual(sorted(self.ws.glob("OrderService").splitlines()[1:]),
                         ["src/main/java/OrderService.java", "src/test/java/OrderServiceTest.java"])
        self.assertEqual(self.ws.glob("src/**/*Test.java"), "找到 1 个文件\nsrc/test/java/OrderServiceTest.java")
        self.assertEqual(self.ws.glob("*.py"), "未找到匹配的文件。")

    def test_glob_sorted_by_modification_time(self):
        import os
        old, new = self.root / "src/main/java/OrderService.java", self.root / "src/main/java/OrderController.java"
        os.utime(old, (1_000_000, 1_000_000))
        os.utime(new, (2_000_000, 2_000_000))
        listed = self.ws.glob("Order*.java", path="src/main").splitlines()[1:]
        self.assertEqual(listed, ["src/main/java/OrderController.java", "src/main/java/OrderService.java"])

    def test_read_defaults_offset_limit_and_size(self):
        (self.root / "long.py").write_text("".join(f"line{i}\n" for i in range(1, 2501)), encoding="utf-8")
        # 默认从第 1 行读 2000 行，并提示后续范围。
        result = self.ws.read("long.py")
        self.assertTrue(result.startswith("     1\tline1\n"))
        self.assertIn("  2000\tline2000", result)
        self.assertNotIn("line2001", result)
        self.assertIn("以下还有 500 行，可用 offset=2001 继续读取", result)
        tail = self.ws.read("long.py", 2401)
        self.assertIn("  2500\tline2500", tail)
        self.assertNotIn("以下还有", tail)
        self.assertEqual(self.ws.read("long.py", 10, 2), "    10\tline10\n    11\tline11\n…（以下还有 2489 行，可用 offset=12 继续读取）")
        with self.assertRaisesRegex(ValueError, "offset 超出范围"):
            self.ws.read("long.py", 3000)
        (self.root / "wide.py").write_text("x" * 1900 + "\n" + ("y" * 100 + "\n") * 500, encoding="utf-8")
        # 内容超过单次上限时只返回前面的行，并提示从哪里继续读取。
        wide = self.ws.read("wide.py")
        self.assertIn("     1\t" + "x" * 1900, wide)
        last = int(wide.splitlines()[-2].split("\t")[0])
        self.assertLess(last, 501)
        self.assertIn(f"可用 offset={last + 1} 继续读取", wide)
        self.assertLessEqual(len(wide), 38200)

    def test_absolute_and_missing_paths(self):
        # 项目内的绝对路径转为相对路径；项目外的绝对路径和不存在的路径给出可以照做的提示，不暴露本机路径。
        absolute = str(self.root / "web" / "app.ts")
        self.assertIn("1\texport function createOrder", self.ws.read(absolute))
        self.assertIn("web/app.ts", self.ws.grep("createOrder", path=str(self.root / "web")))
        with self.assertRaisesRegex(ValueError, "路径不在当前项目内.*project 参数"):
            self.ws.read("/etc/hosts")
        with self.assertRaisesRegex(ValueError, "路径不存在：nope/x.py。path 是项目内的相对路径"):
            self.ws.read("nope/x.py")

    @unittest.skipUnless(shutil.which("git"), "需要 git")
    def test_gitignore_is_respected(self):
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        (self.root / ".gitignore").write_text("generated/\n", encoding="utf-8")
        (self.root / "generated").mkdir()
        (self.root / "generated" / "Out.java").write_text("void createOrder() {}\n", encoding="utf-8")
        self.assertNotIn("generated/Out.java", self.ws.grep("createOrder"))
        self.assertNotIn("generated/Out.java", self.ws.glob("*.java"))
        self.assertIn("src/main/java/OrderService.java", self.ws.glob("*.java"))
        # 打开的目录本身被外层仓库忽略时，仍能搜索其中的文件。
        ignored = CodeWorkspace(self.root / "generated")
        self.assertIn("Out.java:1:", ignored.grep("createOrder", output_mode="content"))

if __name__ == "__main__":
    unittest.main()


class PlanToolTests(unittest.TestCase):
    def test_reports_progress_and_completion(self):
        text = update_plan([{"step": "看依赖", "status": "completed"}, {"step": "看入口", "status": "in_progress"}])
        self.assertIn("完成 1/2", text)
        self.assertIn("[→] 看入口", text)
        done = update_plan([{"step": "看依赖", "status": "completed"}])
        self.assertIn("全部完成", done)

    def test_rejects_invalid_plans(self):
        for plan in ([], [{"step": "", "status": "pending"}], [{"step": "a", "status": "done"}],
                     [{"step": "a", "status": "in_progress"}, {"step": "b", "status": "in_progress"}]):
            with self.assertRaises(ValueError):
                update_plan(plan)

