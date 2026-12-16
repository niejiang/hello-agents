"""判分器。

每道题由若干检查项组成，每项给出 0～1 的得分和权重，题目得分为加权平均 × 10。
能用代码判断的尽量用代码判断（稳定、免费、可重复），只有语义类的要点才交给模型判分。

代码判分的检查项：
- number：回答中出现某个数字（独立的数字，159 不算 59）
- contains_all / contains_any / not_contains：关键词
- regex / not_regex：正则
- location：指出了正确的代码位置（文件 + 覆盖目标行的行号或行范围，两种引用写法都认）
- citations_valid：回答中引用的“路径:行号”在快照中真实存在、行号不超过文件总行数
- max_tool_calls：工具调用次数不超过上限（不含计划工具 update_plan）（超过上限、不到两倍得 0.5）
- first_tool：第一个工具调用必须是指定工具（例如先 open_project）
- called_tool / not_called_tool：本题调用过 / 没有调用过指定工具（例如 remember）
模型判分的检查项：
- judge：给出若干评分要点，由判分模型逐条给出 0 / 0.5 / 1
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

# 路径以字母、数字或 . 开头，且前面不能是路径字符，避免把网址（http://x.com:80）当成引用；
# 允许前面是 “:”，以支持带项目简称的写法（my-agent:src/tools.ts:42）。
# 计划工具的名字（与 backend/app/tools/code_tools.py 的 PLAN_TOOL 一致）。
PLAN_TOOL = "update_plan"
CITATION = re.compile(r"(?<![\w.\-/])([\w.][\w.\-/]*\.[A-Za-z0-9]+):(\d+)(?:[-~～–](\d+))?")
# 文字写法：文件路径，或“第 271-311 行”“第 **297** 行”。
PATH_OR_LINES = re.compile(
    r"(?<![\w.\-/])(?P<path>[\w.][\w.\-/]*\.(?:java|py|ts|tsx|js|jsx|vue|xml|ya?ml|sql|properties|json|md|go|kt|css|html|jsp))\b"
    r"|第\s*\**\s*(?P<start>\d+)\s*(?:[-~～–至到]\s*(?P<end>\d+))?\s*\**\s*行"
)
SKIP_DIRS = {".git", "node_modules", "target", "dist", "build", ".idea", ".venv", "__pycache__"}


@dataclass
class CheckResult:
    type: str
    score: float
    weight: float
    detail: str
    items: list[dict[str, Any]] = field(default_factory=list)  # judge 的逐条结果

    def to_dict(self) -> dict[str, Any]:
        data = {"type": self.type, "score": round(self.score, 3), "weight": self.weight, "detail": self.detail}
        if self.items:
            data["items"] = self.items
        return data


@dataclass
class Transcript:
    """一次回答的记录：判分只依赖这些字段，所以可以对历史运行重新判分。"""

    question: str
    answer: str
    tools: list[dict[str, Any]]  # [{"name":..., "arguments":..., "ok":...}]


class FileIndex:
    """快照中的文件索引，用于核对引用。只按需统计行数。"""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.files: list[str] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for name in filenames:
                self.files.append(os.path.relpath(os.path.join(dirpath, name), root).replace(os.sep, "/"))
        self._lines: dict[str, int] = {}

    def candidates(self, cited: str) -> list[str]:
        cited = cited.lstrip("./")
        return [f for f in self.files if f == cited or f.endswith("/" + cited)]

    def line_count(self, rel: str) -> int:
        if rel not in self._lines:
            with open(self.root / rel, "rb") as handle:
                self._lines[rel] = sum(1 for _ in handle)
        return self._lines[rel]

    def check(self, cited: str, line: int) -> str:
        """返回 ok / missing（文件不存在）/ out_of_range（行号超出）/ ambiguous_ok（多个同名文件，至少一个合法）。"""
        found = self.candidates(cited)
        if not found:
            return "missing"
        valid = [f for f in found if line <= self.line_count(f)]
        if not valid:
            return "out_of_range"
        return "ok" if len(found) == 1 else "ambiguous_ok"


def extract_citations(answer: str, window: int = 0) -> list[tuple[str, int, int]]:
    """提取回答中的代码位置，返回 (路径, 起始行, 结束行)。

    支持两种写法：
    - 紧凑写法：UserController.java:274、src/a.py:10-20（系统提示词要求的格式）；
    - 文字写法：`UserController.java` 第 271-311 行。“第 N 行”归属于它之前最近出现的文件，
      且该文件最多在 window 行之前出现（0 表示必须在同一行）。文字写法有歧义，窗口越大越容易归错文件。
    """
    seen, result = set(), []

    def add(path: str, start: int, end: int | None) -> None:
        if path.startswith("www.") or "." not in path.rsplit("/", 1)[-1]:
            return
        key = (path, start, end or start)
        if key not in seen:
            seen.add(key)
            result.append(key)

    last_file, last_line = None, -1
    for number, line in enumerate(answer.splitlines()):
        compact_spans = []
        for match in CITATION.finditer(line):
            compact_spans.append(match.span())
            add(match.group(1), int(match.group(2)), int(match.group(3)) if match.group(3) else None)
        for match in PATH_OR_LINES.finditer(line):
            if match.group("path"):
                last_file, last_line = match.group("path"), number
            elif not any(x <= match.start() < y for x, y in compact_spans) and last_file and number - last_line <= window:
                add(last_file, int(match.group("start")), int(match.group("end")) if match.group("end") else None)
    return result


def _fraction(hits: int, total: int) -> float:
    return hits / total if total else 1.0


def grade_code_check(check: dict[str, Any], transcript: Transcript, index: FileIndex | None) -> CheckResult:
    kind = next(k for k in check if k not in ("weight", "note"))
    value = check[kind]
    weight = float(check.get("weight", 1))
    answer = transcript.answer

    if kind == "number":
        ok = re.search(rf"(?<![\d.]){re.escape(str(value))}(?![\d.])", answer) is not None
        return CheckResult(kind, float(ok), weight, f"{'包含' if ok else '未出现'}数字 {value}")
    if kind == "claimed_number":
        # 只看结论句：pattern 的第一个分组是结论中的数字。全部结论句都等于期望值才得分，
        # 避免“过程中提到 59、结论却是 60”被 number 检查判为答对。
        claimed = [int(m.group(1)) for m in re.finditer(value["pattern"], answer)]
        expected = int(value["expect"])
        ok = bool(claimed) and all(n == expected for n in claimed)
        detail = (f"结论 {expected}" if ok else f"结论句中的数字：{'、'.join(map(str, dict.fromkeys(claimed)))}"
                  if claimed else "未找到结论句")
        return CheckResult(kind, float(ok), weight, detail)
    if kind == "contains_all":
        missing = [v for v in value if v.lower() not in answer.lower()]
        return CheckResult(kind, _fraction(len(value) - len(missing), len(value)), weight,
                           "全部包含" if not missing else f"缺少：{'、'.join(missing)}")
    if kind == "contains_any":
        hit = [v for v in value if v.lower() in answer.lower()]
        return CheckResult(kind, float(bool(hit)), weight, f"命中：{'、'.join(hit)}" if hit else f"均未出现：{'、'.join(value)}")
    if kind == "not_contains":
        hit = [v for v in value if v.lower() in answer.lower()]
        return CheckResult(kind, float(not hit), weight, "未出现" if not hit else f"不应出现：{'、'.join(hit)}")
    if kind == "regex":
        ok = re.search(value, answer, re.I | re.S) is not None
        return CheckResult(kind, float(ok), weight, f"{'匹配' if ok else '未匹配'} /{value}/")
    if kind == "not_regex":
        ok = re.search(value, answer, re.I | re.S) is None
        return CheckResult(kind, float(ok), weight, f"{'未出现' if ok else '不应匹配'} /{value}/")
    if kind == "location":
        # 回答指出了正确位置：引用了该文件，且行号（或行范围）覆盖目标行。范围超过 max_span 行视为过宽，不算定位。
        target, lines = value["file"], value["lines"]
        low, high = (lines, lines) if isinstance(lines, int) else lines
        max_span = value.get("max_span", 80)
        hits = [(p, a, b) for p, a, b in extract_citations(answer, window=3)
                if (p == target or p.endswith("/" + target)) and a <= high and b >= low and b - a <= max_span]
        if hits:
            p, a, b = hits[0]
            return CheckResult(kind, 1.0, weight, f"定位正确：{p}:{a}" + (f"-{b}" if b != a else ""))
        return CheckResult(kind, 0.0, weight, f"未定位到 {target} 第 {low}～{high} 行")
    if kind == "max_tool_calls":
        count = len(code_calls(transcript.tools))
        score = 1.0 if count <= value else 0.5 if count <= 2 * value else 0.0
        return CheckResult(kind, score, weight, f"调用 {count} 次（上限 {value}）")
    if kind == "first_tool":
        calls = code_calls(transcript.tools)
        first = calls[0]["name"] if calls else None
        ok = first is None or first == value
        return CheckResult(kind, float(ok), weight, f"第一个工具：{first}")
    if kind in ("called_tool", "not_called_tool"):
        # 例如 called_tool: remember（用户要求记住时应调用）、not_called_tool: remember（不应主动记）。
        count = sum(1 for tool in transcript.tools if tool["name"] == value)
        ok = count > 0 if kind == "called_tool" else count == 0
        return CheckResult(kind, float(ok), weight, f"调用 {value} {count} 次")
    if kind == "citations_valid":
        if index is None:
            return CheckResult(kind, 1.0, weight, "未提供快照，跳过")
        citations = extract_citations(answer)
        minimum = int(value) if not isinstance(value, bool) else 0
        if not citations:
            return CheckResult(kind, 0.0 if minimum else 1.0, weight, "没有引用")
        bad = [(p, n, s) for p, n, _ in citations if (s := index.check(p, n)) in ("missing", "out_of_range")]
        score = _fraction(len(citations) - len(bad), len(citations))
        if len(citations) < minimum:
            score *= len(citations) / minimum
        detail = f"引用 {len(citations)} 处，无效 {len(bad)} 处"
        if bad:
            detail += "：" + "；".join(f"{p}:{n}（{'文件不存在' if s == 'missing' else '行号超出'}）" for p, n, s in bad[:5])
        return CheckResult(kind, score, weight, detail)
    raise ValueError(f"未知的检查项：{kind}")


def code_calls(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """查代码的工具调用：计划工具（update_plan）不读代码，不计入调用次数和“第一个工具”。"""
    return [tool for tool in tools if tool.get("name") != PLAN_TOOL]


JUDGE_MISSING = "判分模型未给出结果"
JUDGE_ATTEMPTS = 3

JUDGE_PROMPT = """你是严格的代码问答评测员。根据“参考事实”逐条判断“待评回答”是否满足每个评分要点。

规则：
- 只依据参考事实判断，不要用你自己的知识补充或推测；
- 参考事实只列出关键点，并不完整：回答中参考事实没有提到的细节，只要不与参考事实矛盾，就不扣分；
- 行号相差几行、或给出覆盖正确位置的行范围，视为正确；
- 每个要点给 1（完全满足）、0.5（部分满足或表述含糊）、0（未满足或与参考事实矛盾）；
- 回答中出现与参考事实矛盾的说法时，相关要点给 0；
- 只输出 JSON，格式：{{"items": [{{"point": 序号, "score": 分数, "reason": "一句话理由"}}]}}

【问题】
{question}

【参考事实】
{reference}

【评分要点】
{points}

【待评回答】
{answer}
"""


def grade_judge(check: dict[str, Any], transcript: Transcript, reference: str,
                complete: Callable[[str], str] | None) -> CheckResult:
    points: list[str] = check["judge"]
    weight = float(check.get("weight", len(points)))
    if complete is None:
        return CheckResult("judge", 0.0, 0.0, "未配置判分模型，跳过（不计入得分）")
    prompt = JUDGE_PROMPT.format(
        question=transcript.question, reference=reference.strip() or "（无）",
        points="\n".join(f"{i}. {p}" for i, p in enumerate(points, 1)), answer=transcript.answer)
    # 判分模型偶尔漏给某些要点（或输出无法解析），重试几次，避免把判分失败记成 0 分。
    for _ in range(JUDGE_ATTEMPTS):
        items = parse_judge(complete(prompt), len(points))
        if not any(i["reason"] == JUDGE_MISSING for i in items):
            break
    for item, point in zip(items, points):
        item["text"] = point
    score = sum(i["score"] for i in items) / len(points)
    low = [f"{i['point']}.{i['reason']}" for i in items if i["score"] < 1]
    return CheckResult("judge", score, weight, f"{len(points)} 个要点" + (f"，扣分：{'；'.join(low)}" if low else "，全部满足"),
                       items)


def parse_judge(raw: str, count: int) -> list[dict[str, Any]]:
    match = re.search(r"\{.*\}", raw, re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except ValueError:
        data = {}
    by_point = {}
    for item in data.get("items", []):
        try:
            point, score = int(item["point"]), float(item["score"])
        except (KeyError, TypeError, ValueError):
            continue
        by_point[point] = {"point": point, "score": min(1.0, max(0.0, score)), "reason": str(item.get("reason", ""))}
    return [by_point.get(i, {"point": i, "score": 0.0, "reason": JUDGE_MISSING}) for i in range(1, count + 1)]


def grade_case(case: dict[str, Any], transcript: Transcript, index: FileIndex | None,
               complete: Callable[[str], str] | None) -> tuple[float, list[CheckResult]]:
    results = []
    for check in case.get("checks", []):
        if "judge" in check:
            results.append(grade_judge(check, transcript, case.get("reference", ""), complete))
        else:
            results.append(grade_code_check(check, transcript, index))
    total = sum(r.weight for r in results)
    score = 10 * sum(r.score * r.weight for r in results) / total if total else 0.0
    return round(score, 2), results
