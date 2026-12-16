"""提供限定在项目目录内的只读代码浏览、搜索和读取工具，以及按需打开项目的工具。"""

import bisect
import os
import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hello_agents.tools import Tool, ToolParameter, ToolRegistry

if TYPE_CHECKING:
    from app.projects.project_set import ProjectSet

# 跳过依赖和构建产物，限制搜索范围及返回给模型的内容量。
# 名称均为小写，比较时统一转小写，避免在不区分大小写的文件系统上被绕过。
EXCLUDED_DIRECTORIES = frozenset(
    {".git", ".idea", ".venv", "__pycache__", "build", "dist", "node_modules", "target", "venv"}
)
# 常见凭据目录，整个目录都不浏览、不搜索、不读取。
SENSITIVE_DIRECTORIES = frozenset({".ssh", ".aws", ".gnupg", ".kube", ".docker", ".azure", ".gcloud"})
SENSITIVE_FILENAMES = frozenset(
    {
        ".npmrc", ".pypirc", ".netrc", "_netrc", ".git-credentials", ".pgpass", ".htpasswd",
        "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "credentials", "credentials.json",
    }
)
SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".jks", ".keystore")
MAX_FILE_SIZE = 1024 * 1024
# 单次搜索最多扫描的文件数和耗时；超出时返回已有结果并说明不完整。
MAX_SCANNED_FILES = 20000
SEARCH_TIME_BUDGET_SECONDS = 10.0
# 工具的参数和默认值与 Claude Code 的 Grep、Glob、Read 保持一致（第 3 层）。
# Grep 未指定 head_limit 时最多返回的条数（content 模式为行数，其他模式为文件数）。
GREP_HEAD_LIMIT = 100
GREP_OUTPUT_MODES = ("files_with_matches", "content", "count")
# -A、-B、-C 的上限，避免一次返回过多上下文。
MAX_CONTEXT_LINES = 10
MAX_MATCH_LINE_CHARS = 500
MAX_DIRECTORY_ENTRIES = 200
# Glob 最多返回的文件数，超出时说明总数（与 Claude Code 一致为 100）。
GLOB_LIMIT = 100
# Read 默认读取的行数（与 Claude Code 一致为 2000 行）；超长的行截断。
DEFAULT_READ_LINES = 2000
MAX_READ_LINE_CHARS = 2000
# Read 单次返回的最大字符数；超出时报错并提示用 offset、limit 分段读取（与 Claude Code 超出上限时的做法一致）。
MAX_READ_CHARS = 38000
# 单次工具结果返回给模型的最大字符数，避免一次结果占满上下文。
MAX_TOOL_RESULT_CHARS = 40000
GIT_TIMEOUT_SECONDS = 10
# 依次尝试的文本编码：UTF-8（含 BOM），失败时按 GB18030（兼容 GBK、GB2312）解码，适配国内常见的旧项目。
TEXT_ENCODINGS = ("utf-8-sig", "gb18030")
# 搜索时跳过的生成文件：依赖锁文件和压缩产物，内容庞大且很少是要找的代码。
GENERATED_FILENAMES = frozenset({
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "uv.lock", "pipfile.lock",
    "cargo.lock", "composer.lock", "gemfile.lock", "go.sum",
})
GENERATED_SUFFIXES = (".min.js", ".min.css", ".map")
# Grep 的 type 参数：常见语言或文件类型对应的文件模式（与 ripgrep 的 --type 类似）。
FILE_TYPES = {
    "java": "*.java", "py": "*.{py,pyi}", "js": "*.{js,jsx,mjs,cjs}", "ts": "*.{ts,tsx,mts,cts}",
    "vue": "*.vue", "go": "*.go", "rust": "*.rs", "kotlin": "*.{kt,kts}", "c": "*.{c,h}",
    "cpp": "*.{cpp,cc,cxx,hpp,hh,hxx,h}", "cs": "*.cs", "php": "*.php", "ruby": "*.rb", "swift": "*.swift",
    "scala": "*.scala", "sh": "*.{sh,bash,zsh}", "sql": "*.sql", "xml": "*.xml", "html": "*.{html,htm}",
    "css": "*.{css,scss,sass,less}", "json": "*.json", "yaml": "*.{yml,yaml}", "toml": "*.toml",
    "md": "*.{md,markdown}", "properties": "*.properties", "gradle": "*.{gradle,gradle.kts}", "jsp": "*.jsp",
}


def is_blocked_name(name: str) -> bool:
    """识别默认不读取的配置、凭据及密钥文件名。"""
    name = name.lower()
    is_env_file = name == ".env" or (
        name.startswith(".env.") and name != ".env.example"
    )
    return (
        is_env_file
        or name in SENSITIVE_FILENAMES
        or name in SENSITIVE_DIRECTORIES
        or name.endswith(SENSITIVE_SUFFIXES)
    )


def is_skipped_name(name: str) -> bool:
    """识别不应浏览或读取的目录及文件名，不区分大小写。"""
    return name.lower() in EXCLUDED_DIRECTORIES or is_blocked_name(name)


def is_generated_name(name: str) -> bool:
    name = name.lower()
    return name in GENERATED_FILENAMES or name.endswith(GENERATED_SUFFIXES)


def decode_text(data: bytes) -> tuple[str, str] | None:
    """按 TEXT_ENCODINGS 依次解码，返回（文本, 编码）；二进制或无法解码时返回 None。"""
    if b"\0" in data:
        return None
    for encoding in TEXT_ENCODINGS:
        try:
            return data.decode(encoding), ("utf-8" if encoding == "utf-8-sig" else encoding)
        except UnicodeDecodeError:
            continue
    return None


def _split_patterns(value: str) -> list[str]:
    """按逗号拆分多个模式，花括号内的逗号不拆，如 "*.{java,xml},pom.xml"。"""
    parts, depth, current = [], 0, ""
    for char in value:
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)
        if char == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += char
    parts.append(current)
    return [part.strip() for part in parts if part.strip()]


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """把 glob 转为正则：** 匹配任意层目录，* 和 ? 不跨目录，{a,b} 表示多选一；不区分大小写。"""
    out, index = "", 0
    while index < len(pattern):
        if pattern.startswith("**/", index):
            out += "(?:.*/)?"
            index += 3
            continue
        if pattern.startswith("**", index):
            out += ".*"
            index += 2
            continue
        char = pattern[index]
        if char == "*":
            out += "[^/]*"
        elif char == "?":
            out += "[^/]"
        elif char == "{" and "}" in pattern[index:]:
            end = pattern.index("}", index)
            out += "(?:" + "|".join(re.escape(option) for option in pattern[index + 1:end].split(",")) + ")"
            index = end + 1
            continue
        else:
            out += re.escape(char)
        index += 1
    return re.compile(out + r"\Z", re.IGNORECASE)


class PathMatcher:
    """文件路径匹配：不含 / 的模式匹配文件名，含 / 的模式匹配相对路径；不含通配符的模式按文件名子串匹配。"""

    def __init__(self, value: str) -> None:
        self.patterns = []
        for pattern in _split_patterns(value):
            if not any(char in pattern for char in "*?{"):
                needle = pattern.lower()
                self.patterns.append(("substring", needle))
            else:
                self.patterns.append(("path" if "/" in pattern else "name", _glob_to_regex(pattern.lstrip("./"))))
        if not self.patterns:
            raise ValueError("文件模式不能为空")

    def matches(self, *relative_paths: str) -> bool:
        for kind, pattern in self.patterns:
            for relative in relative_paths:
                name = relative.rsplit("/", 1)[-1]
                if kind == "substring" and pattern in name.lower():
                    return True
                if kind == "name" and pattern.match(name):
                    return True
                if kind == "path" and pattern.match(relative):
                    return True
        return False


class CodeWorkspace:
    """对一个指定目录提供有限制的只读操作。"""

    def __init__(self, root: Path) -> None:
        """确定项目根目录；后续工具只读取该目录内的内容。"""
        self.root = root.expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("项目路径必须是目录。")

    def path(self, value: str) -> Path:
        """检查路径，拒绝越界、排除目录和符号链接。项目目录内的绝对路径转为相对路径（Claude Code 的工具使用绝对路径）。"""
        relative_path = Path(value)
        if relative_path.is_absolute():
            try:
                relative_path = relative_path.resolve().relative_to(self.root)
            except (ValueError, OSError):
                raise ValueError(f"路径不在当前项目内：{value}。path 是项目内的相对路径；要指定项目请用 project 参数") from None
        if ".." in relative_path.parts:
            raise ValueError("只允许使用项目内的路径，不能包含 ..")

        # 逐级检查符号链接，避免借由链接访问项目以外的文件。
        current = self.root
        for part in relative_path.parts:
            current = current / part
            if (
                current.is_symlink()
                or is_skipped_name(part)
            ):
                raise ValueError("路径被排除或为符号链接。")

        try:
            resolved = current.resolve(strict=True)
        except FileNotFoundError:
            raise ValueError(f"路径不存在：{value}。path 是项目内的相对路径（如 src/main）；要指定项目请用 project 参数") from None
        if not resolved.is_relative_to(self.root):
            raise ValueError("路径超出项目目录。")
        return resolved

    def relative(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    # ---- 文件枚举 ----

    def iter_files(self, base: Path) -> list[Path]:
        """列出 base 下可读取的文件（排序）：Git 仓库中遵守 .gitignore，否则遍历目录；两者都排除敏感和依赖目录。"""
        files = self._git_files(base)
        if files is None:
            files = self._walk_files(base)
        return files

    def _allowed(self, path: Path) -> bool:
        relative = path.relative_to(self.root)
        current = self.root
        for part in relative.parts:
            current = current / part
            if is_skipped_name(part) or current.is_symlink():
                return False
        return True

    def _git_files(self, base: Path) -> list[Path] | None:
        """用 git ls-files 列出已跟踪和未被忽略的文件；不是 Git 仓库、git 不可用或没有结果时返回 None。

        只读调用：关闭 fsmonitor（防止仓库配置执行外部命令）和可选锁，不写入索引。
        """
        try:
            result = subprocess.run(
                ["git", "-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false",
                 "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                cwd=base, capture_output=True, timeout=GIT_TIMEOUT_SECONDS, stdin=subprocess.DEVNULL,
                env={**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"},
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        if not result.stdout:
            # 目录本身被外层仓库忽略（如位于 .venv 中）或为空：.gitignore 不适用，改为直接遍历。
            return None
        files = []
        for raw in sorted(set(result.stdout.decode("utf-8", errors="surrogateescape").split("\0"))):
            if not raw:
                continue
            path = base / raw
            # 已删除但仍被跟踪的文件、子模块目录等不是普通文件，跳过。
            if path.is_file() and not path.is_symlink() and self._allowed(path):
                files.append(path)
        return files

    def _walk_files(self, base: Path) -> list[Path]:
        files = []
        for directory, directories, names in os.walk(base, followlinks=False):
            directory_path = Path(directory)
            # 原地过滤子目录，避免 os.walk 继续深入这些位置。
            directories[:] = sorted(
                name for name in directories
                if not is_skipped_name(name) and not (directory_path / name).is_symlink()
            )
            for name in sorted(names):
                path = directory_path / name
                if not is_blocked_name(name) and not path.is_symlink():
                    files.append(path)
        return files

    def read_text(self, path: Path) -> tuple[list[str], str] | None:
        """读取文本文件的各行和编码；过大、二进制或无法解码时返回 None。"""
        try:
            if path.stat().st_size > MAX_FILE_SIZE:
                return None
            decoded = decode_text(path.read_bytes())
        except OSError:
            return None
        if decoded is None:
            return None
        text, encoding = decoded
        return text.splitlines(), encoding

    # ---- 工具操作 ----

    def list_files(self, path: str = ".") -> str:
        """列出一个目录的直接子项。"""
        folder = self.path(path or ".")
        if not folder.is_dir():
            raise ValueError("指定路径不是目录。")

        entries: list[str] = []
        with os.scandir(folder) as items:
            for item in items:
                if (
                    item.is_symlink()
                    or is_skipped_name(item.name)
                ):
                    continue
                suffix = "/" if item.is_dir(follow_symlinks=False) else ""
                entries.append(f"{item.name}{suffix}")
                if len(entries) >= MAX_DIRECTORY_ENTRIES:
                    entries.append("（结果达到 200 项上限）")
                    break
        return "\n".join(sorted(entries)) or "目录为空。"

    def read(self, file_path: str, offset: int = 1, limit: int = DEFAULT_READ_LINES) -> str:
        """按 cat -n 格式读取文本文件（与 Claude Code 的 Read 一致）：从第 offset 行起读 limit 行，行号从 1 开始。

        超长的行截断；内容超过单次上限时报错并提示分段读取。支持 UTF-8 和 GB18030（GBK）编码。
        """
        if offset < 1 or limit < 1:
            raise ValueError("offset 和 limit 必须是正整数。")
        file_path_ = self.path(file_path)
        if not file_path_.is_file() or file_path_.stat().st_size > MAX_FILE_SIZE:
            raise ValueError("文件不存在、不是普通文件或超过 1 MiB。")
        decoded = decode_text(file_path_.read_bytes())
        if decoded is None:
            raise ValueError("不支持读取二进制文件或无法识别的编码。")
        text, encoding = decoded
        lines = text.splitlines()
        if not lines:
            return "（文件为空）"
        if offset > len(lines):
            raise ValueError(f"文件只有 {len(lines)} 行，offset 超出范围。")
        end = min(len(lines), offset + limit - 1)
        selected = []
        size = 0
        for number in range(offset, end + 1):
            line = lines[number - 1]
            suffix = "…（行已截断）" if len(line) > MAX_READ_LINE_CHARS else ""
            text = f"{number:>6}\t{line[:MAX_READ_LINE_CHARS]}{suffix}"
            # 内容超过单次上限时只返回前面的行，末尾提示从哪里继续，不报错（避免浪费一次调用）。
            if selected and size + len(text) + 1 > MAX_READ_CHARS:
                end = number - 1
                break
            selected.append(text)
            size += len(text) + 1
        body = "\n".join(selected)
        notes = []
        if end < len(lines):
            notes.append(f"…（以下还有 {len(lines) - end} 行，可用 offset={end + 1} 继续读取）")
        if encoding != "utf-8":
            notes.append(f"（文件编码 {encoding.upper()}）")
        return "\n".join([body, *notes])

    def glob(self, pattern: str, path: str = ".", label: str = "") -> str:
        """按文件名或路径模式查找文件（与 Claude Code 的 Glob 一致），结果按修改时间从新到旧排序。"""
        if not pattern.strip() or len(pattern) > 200:
            raise ValueError("文件模式不能为空或超过 200 字符")
        base = self.path(path or ".")
        if not base.is_dir():
            raise ValueError("指定路径不是目录。")
        matcher = PathMatcher(pattern)
        found = [file for file in self.iter_files(base)
                 if matcher.matches(self.relative(file), file.relative_to(base).as_posix())]
        if not found:
            return "未找到匹配的文件。"
        found = sorted(found, key=lambda file: (-file.stat().st_mtime, self.relative(file)))
        lines = [f"找到 {len(found)} 个文件"] + [f"{label}{self.relative(file)}" for file in found[:GLOB_LIMIT]]
        if len(found) > GLOB_LIMIT:
            lines.append(f"[结果已截断：以上显示前 {GLOB_LIMIT} 个。可用 path 或更具体的模式缩小范围。]")
        return "\n".join(lines)

    def grep(self, pattern: str, path: str = ".", glob: str | None = None, type: str | None = None,
             output_mode: str = "files_with_matches", before: int | None = None, after: int | None = None,
             context: int | None = None, line_numbers: bool = True, ignore_case: bool = False,
             head_limit: int | None = None, offset: int = 0, multiline: bool = False, label: str = "") -> str:
        """搜索文件内容（与 Claude Code 的 Grep 一致）：pattern 按正则匹配，默认区分大小写、只列出命中的文件。

        output_mode：files_with_matches 列出文件（按修改时间从新到旧），count 列出各文件的匹配数，
        content 返回“路径:行号:内容”，上下文行写成“路径-行号-内容”，不相邻的片段之间用 -- 分隔（与 ripgrep 一致）。
        label 加在每个路径前（搜索多个项目时为“项目简称:”）。
        """
        if not pattern or len(pattern) > 500:
            raise ValueError("pattern 不能为空或超过 500 字符。")
        if output_mode not in GREP_OUTPUT_MODES:
            raise ValueError(f"output_mode 只能是 {'、'.join(GREP_OUTPUT_MODES)}")
        if head_limit is not None and head_limit < 1:
            raise ValueError("head_limit 必须是正整数")
        if offset < 0:
            raise ValueError("offset 不能为负数")
        flags = (re.IGNORECASE if ignore_case else 0) | ((re.MULTILINE | re.DOTALL) if multiline else 0)
        try:
            matcher = re.compile(pattern, flags)
        except re.error as exc:
            raise ValueError(f"正则表达式无效（{exc}）；pattern 按正则解析，字面的特殊字符需要转义，"
                             r"如 interface\{\}、foo\(") from None
        filters = []
        if glob:
            filters.append(PathMatcher(glob))
        if type:
            if type.lower() not in FILE_TYPES:
                raise ValueError(f"不支持的 type：{type}。可用：{'、'.join(sorted(FILE_TYPES))}")
            filters.append(PathMatcher(FILE_TYPES[type.lower()]))
        before = min(MAX_CONTEXT_LINES, before if before is not None else context or 0)
        after = min(MAX_CONTEXT_LINES, after if after is not None else context or 0)
        base = self.path(path or ".")
        candidates = [base] if base.is_file() else self.iter_files(base)

        matched: list[tuple[str, list[str], list[int], float]] = []
        scanned = 0
        other_encodings = 0
        incomplete = ""
        started = time.monotonic()
        for file in candidates:
            if file != base:
                relative_to_base = file.relative_to(base).as_posix()
                if any(not item.matches(self.relative(file), relative_to_base) for item in filters):
                    continue
                if is_generated_name(file.name):
                    continue
            scanned += 1
            if scanned > MAX_SCANNED_FILES or time.monotonic() - started > SEARCH_TIME_BUDGET_SECONDS:
                incomplete = (f"已达到扫描上限（{MAX_SCANNED_FILES} 个文件或 {SEARCH_TIME_BUDGET_SECONDS:.0f} 秒），"
                              "结果不完整，请用 path、glob 或 type 缩小范围")
                break
            content = self.read_text(file)
            if content is None:
                continue
            lines, encoding = content
            if multiline:
                hits = self._multiline_hits(matcher, lines)
            else:
                hits = [index for index, line in enumerate(lines) if matcher.search(line)]
            if not hits:
                continue
            if encoding != "utf-8":
                other_encodings += 1
            matched.append((self.relative(file), lines, hits, file.stat().st_mtime))

        notes = []
        if other_encodings:
            notes.append(f"其中 {other_encodings} 个文件按 GB18030 编码读取")
        if incomplete:
            notes.append(incomplete)
        if not matched:
            scope = "、".join(filter(None, (glob, type and f"type={type}")))
            return f"在 {path or '.'}{f'（{scope}）' if scope else ''} 中未找到匹配内容。" + "".join(f"\n[{note}]" for note in notes)

        total = sum(len(hits) for _, _, hits, _ in matched)
        limit = head_limit or GREP_HEAD_LIMIT
        if output_mode == "content":
            entries: list[str] = []
            for name, lines, hits, _ in matched:
                entries.extend(self._render_hits(f"{label}{name}", lines, hits, before, after, line_numbers))
                if len(entries) >= offset + limit + 1:
                    break
            header = []
            unit = "行"
        else:
            ranked = sorted(matched, key=lambda item: (-item[3], item[0]))
            if output_mode == "count":
                entries = [f"{label}{name}:{len(hits)}" for name, _, hits, _ in ranked]
            else:
                entries = [f"{label}{name}" for name, _, _, _ in ranked]
            header = [f"找到 {len(matched)} 个文件（共 {total} 处匹配）"]
            unit = "个文件"
        shown = entries[offset:offset + limit]
        lines_out = header + shown
        if not shown:
            lines_out.append(f"[offset={offset} 超出结果范围]")
        if offset + limit < len(entries):
            lines_out.append(
                f"[结果已截断：共 {total} 处匹配、{len(matched)} 个文件，以上显示第 {offset + 1}～{offset + len(shown)} {unit}。"
                f"可用 offset={offset + len(shown)} 继续查看，或用 path、glob、type 缩小范围。]")
        return "\n".join(lines_out + [f"[{note}]" for note in notes])

    @staticmethod
    def _multiline_hits(matcher: re.Pattern[str], lines: list[str]) -> list[int]:
        """跨行匹配：返回每处匹配覆盖的所有行（0 起）。"""
        text = "\n".join(lines)
        starts = [0]
        for line in lines[:-1]:
            starts.append(starts[-1] + len(line) + 1)
        hit: set[int] = set()
        for match in matcher.finditer(text):
            first = bisect.bisect_right(starts, match.start()) - 1
            last = bisect.bisect_right(starts, max(match.start(), match.end() - 1)) - 1
            hit.update(range(first, last + 1))
        return sorted(hit)

    @staticmethod
    def _render_hits(name: str, lines: list[str], hits: list[int], before: int, after: int,
                     line_numbers: bool) -> list[str]:
        """命中行写成“路径:行号:内容”，上下文行写成“路径-行号-内容”，不相邻的片段之间用 -- 分隔（与 ripgrep 一致）。"""
        def render(number: int, separator: str) -> str:
            text = lines[number][:MAX_MATCH_LINE_CHARS]
            return f"{name}{separator}{number + 1}{separator}{text}" if line_numbers else f"{name}{separator}{text}"

        if not before and not after:
            return [render(index, ":") for index in hits]
        rendered: list[str] = []
        hit_set = set(hits)
        last = -1
        for index in hits:
            start, end = max(0, index - before), min(len(lines) - 1, index + after)
            if last >= 0 and start > last + 1:
                rendered.append("--")
            for number in range(max(start, last + 1), end + 1):
                rendered.append(render(number, ":" if number in hit_set else "-"))
            last = max(last, end)
        return rendered


class CodeTool(Tool):
    """将工作区操作适配为 Hello-Agents 工具，并提供严格的 JSON Schema。"""

    def __init__(
        self,
        name: str,
        description: str,
        parameters: list[ToolParameter],
        operation: Callable[..., str],
        constraints: dict[str, dict[str, Any]] | None = None,
        aliases: dict[str, str] | None = None,
    ) -> None:
        """保存参数定义、额外的 Schema 约束和对应的工作区操作。

        aliases 把参数名映射为函数参数名，如 Grep 的 -i → ignore_case（参数名与 Claude Code 一致，含连字符）。
        """
        super().__init__(name, description)
        self.parameters = parameters
        self.operation = operation
        self.constraints = constraints or {}
        self.aliases = aliases or {}

    def get_parameters(self) -> list[ToolParameter]:
        """供 Hello-Agents 获取工具的参数定义。"""
        return self.parameters

    def parameters_schema(self) -> dict[str, Any]:
        """生成原生工具调用使用的参数 Schema，禁止未声明的参数。"""
        properties: dict[str, Any] = {}
        for parameter in self.parameters:
            schema: dict[str, Any] = {"type": parameter.type, "description": parameter.description}
            if parameter.default is not None:
                schema["default"] = parameter.default
            schema.update(self.constraints.get(parameter.name, {}))
            properties[parameter.name] = schema
        return {
            "type": "object",
            "properties": properties,
            "required": [parameter.name for parameter in self.parameters if parameter.required],
            "additionalProperties": False,
        }

    def run(self, parameters: dict[str, Any]) -> str:
        """执行工具并将参数或文件错误转换成模型可读的结果。"""
        try:
            result = self.operation(**{self.aliases.get(key, key): value for key, value in parameters.items()})
        except (ValueError, TypeError, OSError, UnicodeError) as exc:
            return f"工具执行失败：{exc}。请检查参数后重试。"
        if len(result) > MAX_TOOL_RESULT_CHARS:
            result = (
                result[:MAX_TOOL_RESULT_CHARS]
                + f"\n…（结果已截断：超过 {MAX_TOOL_RESULT_CHARS} 字符，请缩小行范围或搜索词）"
            )
        return result


PLAN_TOOL = "update_plan"
PLAN_STATUSES = ("pending", "in_progress", "completed")
PLAN_STATUS_MARKS = {"pending": "[ ]", "in_progress": "[→]", "completed": "[x]"}
MAX_PLAN_STEPS = 10


def update_plan(plan: list[Any], explanation: str | None = None) -> str:
    """记录本轮的查找计划（与 Claude Code 的 TodoWrite、Codex 的 update_plan 相同：每次提交完整清单）。

    工具本身不保存状态，也不执行任何操作：计划写在调用参数里，留在上下文末尾，模型每一步都能看到还剩什么。
    """
    if not isinstance(plan, list) or not plan:
        raise ValueError("plan 至少要有一项")
    if len(plan) > MAX_PLAN_STEPS:
        raise ValueError(f"plan 最多 {MAX_PLAN_STEPS} 项，请合并相近的步骤")
    steps = []
    for item in plan:
        if not isinstance(item, dict) or not str(item.get("step", "")).strip() or item.get("status") not in PLAN_STATUSES:
            raise ValueError("plan 的每一项需要 step（非空）和 status（pending、in_progress 或 completed）")
        steps.append((str(item["step"]).strip(), item["status"]))
    if sum(status == "in_progress" for _, status in steps) > 1:
        raise ValueError("同一时间只能有一项是 in_progress")
    done = sum(status == "completed" for _, status in steps)
    lines = [f"计划已更新（完成 {done}/{len(steps)}）："]
    lines += [f"{PLAN_STATUS_MARKS[status]} {step}" for step, status in steps]
    if done == len(steps):
        lines.append("计划已全部完成：根据已查到的内容作答，不要再扩大查找范围。")
    else:
        lines.append("继续执行进行中的一项；完成后更新计划。")
    return "\n".join(lines)


PROJECT_PARAMETER_DESCRIPTION = "已打开项目的简称；只打开了一个项目时可省略，打开多个项目时必须指定"


def project_parameter() -> ToolParameter:
    return ToolParameter(name="project", type="string", description=PROJECT_PARAMETER_DESCRIPTION, required=False)


def create_code_registry(projects: "ProjectSet") -> ToolRegistry:
    """创建绑定会话项目集合的工具注册表；工具集固定，未打开项目时文件工具返回提示。"""
    registry = ToolRegistry()
    registry.register_tool(
        CodeTool(
            name="open_project",
            description=(
                "打开一个本地项目，返回其简称、技术栈、README 简介和顶层目录。"
                "参数为用户消息中给出的绝对路径（可用 ~/ 开头），或已授权项目的简称。"
                "用户提到某个项目而它尚未打开时先调用本工具；无法确定是哪个项目时先询问用户。"
            ),
            parameters=[ToolParameter(name="path", type="string", description="项目绝对路径，或已授权项目的简称")],
            operation=projects.tool_open,
            constraints={"path": {"minLength": 1, "maxLength": 1024}},
        )
    )
    registry.register_tool(
        CodeTool(
            name="list_files",
            description="列出已打开项目中某个目录的直接子项，目录以 / 结尾。用于了解项目结构。",
            parameters=[
                project_parameter(),
                ToolParameter(
                    name="path", type="string", description="项目内的相对目录路径，根目录用 .",
                    required=False, default=".",
                ),
            ],
            operation=projects.tool_list,
            constraints={"project": {"maxLength": 200}, "path": {"maxLength": 1024}},
        )
    )
    registry.register_tool(
        CodeTool(
            name="Grep",
            description=(
                "搜索项目文件内容的工具（与 ripgrep 用法一致，遵守 .gitignore，支持 UTF-8 和 GBK/GB18030）。"
                "pattern 支持完整的正则语法（如 log.*Error、function\\s+\\w+），默认区分大小写；"
                "字面的特殊字符需要转义（如查找 interface{} 用 interface\\{\\}）。"
                "用 glob（如 *.js、**/*.tsx）或 type（如 java、py）筛选文件。"
                "output_mode：files_with_matches（默认）只列出命中的文件，content 返回匹配行，count 返回各文件的匹配数。"
                "默认只在单行内匹配，跨行匹配时设 multiline 为 true。"
                "打开多个项目时省略 project 会搜索全部已打开项目，结果以“项目简称:”开头。"
            ),
            parameters=[
                project_parameter(),
                ToolParameter(name="pattern", type="string", description="要搜索的正则表达式"),
                ToolParameter(name="path", type="string", description="要搜索的文件或目录（项目内相对路径），默认项目根目录",
                              required=False),
                ToolParameter(name="glob", type="string", description="按文件模式筛选，如 *.js、*.{ts,tsx}", required=False),
                ToolParameter(name="type", type="string",
                              description="按文件类型筛选，如 java、py、js、ts、go、xml；比 glob 更简便", required=False),
                ToolParameter(name="output_mode", type="string",
                              description="content 返回匹配行（支持 -A/-B/-C、-n、head_limit）；"
                                          "files_with_matches 列出文件（支持 head_limit）；count 返回匹配数。默认 files_with_matches",
                              required=False),
                ToolParameter(name="-B", type="integer", description="每处匹配之前显示的行数，仅 content 模式", required=False),
                ToolParameter(name="-A", type="integer", description="每处匹配之后显示的行数，仅 content 模式", required=False),
                ToolParameter(name="-C", type="integer", description="每处匹配前后显示的行数，仅 content 模式", required=False),
                ToolParameter(name="-n", type="boolean", description="显示行号，仅 content 模式，默认 true", required=False),
                ToolParameter(name="-i", type="boolean", description="不区分大小写", required=False),
                ToolParameter(name="head_limit", type="integer",
                              description=f"只返回前 N 条（content 模式为行，其他模式为文件），默认 {GREP_HEAD_LIMIT}",
                              required=False),
                ToolParameter(name="offset", type="integer", description="跳过前 N 条后再返回，与 head_limit 配合分页，默认 0",
                              required=False),
                ToolParameter(name="multiline", type="boolean",
                              description="跨行匹配，. 可以匹配换行，默认 false", required=False),
            ],
            operation=projects.tool_grep,
            constraints={
                "project": {"maxLength": 200}, "pattern": {"minLength": 1, "maxLength": 500},
                "path": {"maxLength": 1024}, "glob": {"minLength": 1, "maxLength": 200}, "type": {"maxLength": 20},
                "output_mode": {"enum": list(GREP_OUTPUT_MODES)},
                "-B": {"minimum": 0}, "-A": {"minimum": 0}, "-C": {"minimum": 0},
                "head_limit": {"minimum": 1}, "offset": {"minimum": 0},
            },
            aliases={"-B": "before", "-A": "after", "-C": "context", "-n": "line_numbers", "-i": "ignore_case"},
        )
    )
    registry.register_tool(
        CodeTool(
            name="Glob",
            description=(
                "按文件名模式快速查找文件（遵守 .gitignore），支持 **/*.js、src/**/*.ts 这类模式，"
                "结果按修改时间从新到旧排序。需要按名称查找文件时使用。"
            ),
            parameters=[
                project_parameter(),
                ToolParameter(name="pattern", type="string", description="用于匹配文件的 glob 模式"),
                ToolParameter(name="path", type="string", description="要查找的目录（项目内相对路径），默认项目根目录",
                              required=False),
            ],
            operation=projects.tool_glob,
            constraints={"project": {"maxLength": 200}, "pattern": {"minLength": 1, "maxLength": 200},
                         "path": {"maxLength": 1024}},
        )
    )
    registry.register_tool(
        CodeTool(
            name="Read",
            description=(
                "读取已打开项目中的文本文件（UTF-8 或 GBK/GB18030）。file_path 是项目内的相对路径。"
                f"默认从文件开头读取最多 {DEFAULT_READ_LINES} 行；可以指定 offset（起始行）和 limit（行数），"
                "长文件建议只读需要的部分。超过 "
                f"{MAX_READ_LINE_CHARS} 字符的行会被截断。结果为 cat -n 格式，行号从 1 开始。"
            ),
            parameters=[
                project_parameter(),
                ToolParameter(name="file_path", type="string", description="要读取的文件（项目内相对路径）"),
                ToolParameter(name="offset", type="integer", description="从第几行开始读，文件太长时使用", required=False),
                ToolParameter(name="limit", type="integer", description="读取的行数，文件太长时使用", required=False),
            ],
            operation=projects.tool_read,
            constraints={"project": {"maxLength": 200}, "file_path": {"minLength": 1, "maxLength": 1024},
                         "offset": {"minimum": 1}, "limit": {"minimum": 1}},
        )
    )
    registry.register_tool(
        CodeTool(
            name=PLAN_TOOL,
            description=(
                "记录本轮的查找计划，界面会显示给用户。问题包含多个子问题、或要沿调用链跨多处追踪时使用；"
                "每完成一步就提交更新后的完整清单，同一时间只有一项 in_progress；"
                "发现新线索可以补步骤。全部完成后作答。单点定位、判断有没有某个功能时不要用。"
            ),
            parameters=[
                ToolParameter(name="plan", type="array",
                              description="完整的计划清单，每项是 {step: 一句话说明要查什么, status: pending | in_progress | completed}"),
                ToolParameter(name="explanation", type="string", description="可选：计划有调整时说明原因", required=False),
            ],
            operation=update_plan,
            constraints={
                "plan": {"minItems": 1, "maxItems": MAX_PLAN_STEPS, "items": {
                    "type": "object",
                    "properties": {"step": {"type": "string", "minLength": 1, "maxLength": 200},
                                   "status": {"type": "string", "enum": list(PLAN_STATUSES)}},
                    "required": ["step", "status"], "additionalProperties": False}},
                "explanation": {"maxLength": 300},
            },
        )
    )
    registry.register_tool(
        CodeTool(
            name="remember",
            description=(
                "把一条项目知识记到已打开项目的项目说明中，以后每次打开该项目都会带上。"
                "只在用户明确要求记住时调用，不要主动记。一条只写一件事，用一句话写清。"
            ),
            parameters=[
                project_parameter(),
                ToolParameter(name="text", type="string", description="要记住的内容，一句话"),
                ToolParameter(name="source", type="string",
                              description="code：已查代码核实；user：代码里无法核实的业务知识，按用户原话记"),
            ],
            operation=projects.tool_remember,
            constraints={"project": {"maxLength": 200}, "text": {"minLength": 1, "maxLength": 300},
                         "source": {"enum": ["code", "user"]}},
        )
    )
    registry.register_tool(
        CodeTool(
            name="forget",
            description="删除项目说明中“记住的内容”的某一条。只在用户明确要求忘掉或删除时调用。",
            parameters=[
                project_parameter(),
                ToolParameter(name="number", type="integer", description="要删除的条目序号"),
            ],
            operation=projects.tool_forget,
            constraints={"project": {"maxLength": 200}, "number": {"minimum": 1}},
        )
    )
    return registry
