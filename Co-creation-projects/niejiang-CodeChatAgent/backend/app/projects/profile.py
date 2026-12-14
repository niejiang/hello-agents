"""打开项目时生成概况：技术栈、README 简介、顶层目录、依赖声明和入口文件，只读取少量文件，不调用模型。

依赖声明和入口文件直接告诉模型“该先读哪几个文件”。问“项目里有没有某功能”时，
模型可以直接读这些必然痕迹，不必一层层列目录、猜路径。
"""

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.tools.code_tools import is_blocked_name, is_skipped_name

MAX_SUBDIRECTORIES = 30
MAX_TOP_DIRECTORIES = 12
MAX_MARKER_BYTES = 256 * 1024
MAX_SUMMARY_CHARS = 200
MAX_LISTED_FILES = 20
MAX_SCANNED_FILES = 20000
MAX_SCAN_DEPTH = 10

# 各技术栈声明依赖的文件。
MANIFEST_NAMES = frozenset({
    "package.json", "pyproject.toml", "requirements.txt", "setup.py", "pom.xml",
    "build.gradle", "build.gradle.kts", "go.mod", "Cargo.toml",
})
# 按文件名约定识别的入口文件。
ENTRY_NAMES = frozenset({
    "main.py", "app.py", "manage.py", "wsgi.py", "asgi.py", "main.go",
    "main.ts", "main.js", "main.tsx", "main.jsx",
})
ENTRY_SUFFIXES = ("Application.java", "Application.kt")  # Spring Boot 启动类的命名约定
# Python 文件中出现这些写法，说明它创建了 Web 应用（入口不一定叫 main.py）。
PYTHON_APP_MARKERS = ("FastAPI(", "Flask(")
TEST_DIRECTORIES = frozenset({"test", "tests", "__tests__", "testing"})
# 用户为编码助手写的项目说明（Codex 用 AGENTS.md，Claude Code 用 CLAUDE.md），沿用现成文件，不另定格式。
NOTES_FILES = ("AGENTS.md", "CLAUDE.md")
MAX_NOTES_CHARS = 8000

# 依赖名 → 展示名。依赖列表中出现即视为使用了该框架。
NODE_FRAMEWORKS = {
    "vue": "Vue", "react": "React", "next": "Next.js", "nuxt": "Nuxt", "svelte": "Svelte",
    "@angular/core": "Angular", "express": "Express", "@nestjs/core": "NestJS", "electron": "Electron",
}
# 依赖文件中出现关键字（小写）即视为使用了该框架。
PYTHON_FRAMEWORKS = {"fastapi": "FastAPI", "django": "Django", "flask": "Flask", "hello-agents": "Hello-Agents"}
JVM_FRAMEWORKS = {"spring-boot": "Spring Boot"}


@dataclass
class ProjectProfile:
    """项目概况，供模型按语义判断用户指的是哪个项目。"""

    name: str
    path: str
    stack: list[str] = field(default_factory=list)
    title: str = ""
    summary: str = ""
    top_directories: list[str] = field(default_factory=list)
    manifests: list[str] = field(default_factory=list)  # 依赖声明文件，项目内相对路径
    entries: list[str] = field(default_factory=list)  # 入口文件，项目内相对路径

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProjectProfile":
        return cls(
            name=str(data.get("name", "")), path=str(data.get("path", "")),
            stack=[str(item) for item in data.get("stack") or []],
            title=str(data.get("title", "")), summary=str(data.get("summary", "")),
            top_directories=[str(item) for item in data.get("top_directories") or []],
            manifests=[str(item) for item in data.get("manifests") or []],
            entries=[str(item) for item in data.get("entries") or []],
        )

    def stack_text(self) -> str:
        return "·".join(self.stack) or "未识别技术栈"


def read_text(path: Path) -> str:
    """读取标记文件；不存在、过大、是符号链接或无法解码时返回空字符串。"""
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_MARKER_BYTES:
            return ""
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def candidate_directories(root: Path) -> list[Path]:
    """根目录和一层子目录（如 frontend/、backend/），都是可能存放标记文件的位置。"""
    directories = [root]
    try:
        with os.scandir(root) as items:
            names = sorted(item.name for item in items
                           if item.is_dir(follow_symlinks=False) and not is_skipped_name(item.name)
                           and not item.name.startswith("."))
    except OSError:
        return directories
    return directories + [root / name for name in names[:MAX_SUBDIRECTORIES]]


def detect_stack(root: Path) -> list[str]:
    stack: list[str] = []

    def add(*items: str) -> None:
        for item in items:
            if item not in stack:
                stack.append(item)

    for directory in candidate_directories(root):
        package = read_text(directory / "package.json")
        if package:
            try:
                data = json.loads(package)
            except json.JSONDecodeError:
                data = {}
            deps = {**(data.get("dependencies") or {}), **(data.get("devDependencies") or {})} if isinstance(data, dict) else {}
            add("TypeScript" if "typescript" in deps or (directory / "tsconfig.json").is_file() else "JavaScript")
            add(*(label for dep, label in NODE_FRAMEWORKS.items() if dep in deps))
        python = " ".join(read_text(directory / name) for name in ("pyproject.toml", "requirements.txt", "setup.py"))
        if python.strip():
            add("Python")
            lowered = python.lower()
            add(*(label for key, label in PYTHON_FRAMEWORKS.items() if key in lowered))
        maven = read_text(directory / "pom.xml")
        gradle = read_text(directory / "build.gradle") or read_text(directory / "build.gradle.kts")
        if maven or gradle:
            add("Kotlin" if (directory / "build.gradle.kts").is_file() else "Java", "Maven" if maven else "Gradle")
            lowered = (maven + gradle).lower()
            add(*(label for key, label in JVM_FRAMEWORKS.items() if key in lowered))
        if (directory / "go.mod").is_file():
            add("Go")
        if (directory / "Cargo.toml").is_file():
            add("Rust")
    return stack


def read_readme(root: Path) -> tuple[str, str]:
    """返回 README 的标题和首段简介（去掉图片、链接地址和多余空白）。"""
    for name in ("README.md", "readme.md", "README.MD", "README", "README.txt", "README.rst"):
        text = read_text(root / name)
        if text:
            break
    else:
        return "", ""
    title, paragraph = "", []
    for raw in text.splitlines():
        line = raw.strip()
        if not title and line.startswith("# "):
            title = line[2:].strip()
            continue
        if not line:
            if paragraph:
                break
            continue
        if line.startswith(("#", "!", "[!", "<", "```", "|", "---", "===")):
            if paragraph:
                break
            continue
        paragraph.append(line)
    summary = " ".join(paragraph)
    summary = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", summary)
    summary = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", summary)
    summary = re.sub(r"\s+", " ", summary).strip()
    if len(summary) > MAX_SUMMARY_CHARS:
        summary = summary[:MAX_SUMMARY_CHARS] + "…"
    return title[:100], summary


def top_directories(root: Path) -> list[str]:
    try:
        with os.scandir(root) as items:
            names = sorted(item.name for item in items
                           if item.is_dir(follow_symlinks=False) and not is_skipped_name(item.name)
                           and not is_blocked_name(item.name) and not item.name.startswith("."))
    except OSError:
        return []
    return names[:MAX_TOP_DIRECTORIES]


def is_entry(path: Path) -> bool:
    if path.name in ENTRY_NAMES or path.name.endswith(ENTRY_SUFFIXES):
        return True
    return path.suffix == ".py" and any(marker in read_text(path) for marker in PYTHON_APP_MARKERS)


def key_files(root: Path) -> tuple[list[str], list[str]]:
    """找出依赖声明文件和入口文件（项目内相对路径）。

    跳过依赖、构建产物、隐藏目录和测试目录；扫描的文件数和深度都有上限，大项目也能很快完成。
    结果按目录层级从浅到深排列后截取，避免深处的第三方组件挤掉各模块自己的依赖声明。
    """
    manifests: list[str] = []
    entries: list[str] = []
    scanned = 0
    for current, directories, files in os.walk(root):
        depth = len(Path(current).relative_to(root).parts)
        directories[:] = sorted(
            name for name in directories
            if depth < MAX_SCAN_DEPTH and not name.startswith(".") and not is_skipped_name(name)
            and name.lower() not in TEST_DIRECTORIES
            and not name.endswith("_modules")  # node_modules、uni_modules 等第三方组件目录
        )
        for name in sorted(files):
            scanned += 1
            if scanned > MAX_SCANNED_FILES:
                break
            if is_blocked_name(name):
                continue
            path = Path(current) / name
            relative = path.relative_to(root).as_posix()
            if name in MANIFEST_NAMES:
                manifests.append(relative)
            elif is_entry(path):
                entries.append(relative)
        if scanned > MAX_SCANNED_FILES:
            break

    def shallow_first(paths: list[str]) -> list[str]:
        return sorted(paths, key=lambda item: (item.count("/"), item))[:MAX_LISTED_FILES]

    return shallow_first(manifests), shallow_first(entries)


def read_project_notes(root: Path) -> str:
    """读取项目根目录下的 AGENTS.md、CLAUDE.md，合计超过上限时截断。"""
    parts = [f"【{name}】\n{text.strip()}" for name in NOTES_FILES if (text := read_text(root / name)).strip()]
    notes = "\n\n".join(parts)
    if len(notes) > MAX_NOTES_CHARS:
        notes = notes[:MAX_NOTES_CHARS] + f"\n…（项目说明过长，已截断；完整内容可用 Read 读取 {'、'.join(NOTES_FILES)}）"
    return notes


def detect_profile(root: Path, name: str | None = None) -> ProjectProfile:
    title, summary = read_readme(root)
    manifests, entries = key_files(root)
    return ProjectProfile(
        name=name or root.name, path=str(root), stack=detect_stack(root),
        title=title, summary=summary, top_directories=top_directories(root),
        manifests=manifests, entries=entries,
    )
