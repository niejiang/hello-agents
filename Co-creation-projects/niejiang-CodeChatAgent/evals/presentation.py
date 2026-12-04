"""回答呈现的评测：回答是否好读，与正确性分开记录。

两部分：
- 代码检查（每次运行都做，不花钱）：显示效果（代码块闭合、表格列数）、该给引用时是否有“路径:行号”，
  以及字数、代码块占比、过程叙述开头、流程图数量等统计。
- 成对比较（比较两次运行时做）：同一题新旧两份回答交给判分模型，问哪份更好读；两种顺序各问一次，
  结论不一致记为平局。

为什么不用判分模型给单份回答打分：2026-12-04 用人工排序校准，单份打分几乎都给满分，与人工排序一致的只有
约三成；成对比较在人工有明确偏好的回答对上，判分模型给出结论时与人工一致约九成（qwen3.7-plus，开启思考）。
DeepSeek（关闭思考）成对比较时几乎总选第一份，有严重的位置偏向，不宜做呈现判分。
人工标注表明过程叙述开头对阅读感受影响不大，所以只统计，不扣分。
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from graders import extract_citations

FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
# 开头的过程叙述，如“现在我已经收集了足够的信息”“让我总结一下”。
PROCESS_OPENING = re.compile(r"^(现在|好的?[，,]?\s*)?(我已经|我已|让我|我来|下面我来|接下来我)")


def _cells(row: str) -> int:
    row = row.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|"):
        row = row[:-1]
    # 单元格内转义的 \| 和行内代码中的 | 不算分隔符。
    row = re.sub(r"`[^`]*`", "x", row.replace("\\|", "x"))
    return row.count("|") + 1


def render_issues(answer: str) -> list[str]:
    """返回会导致显示错乱的问题；空列表表示没有发现问题。"""
    issues: list[str] = []
    lines = answer.splitlines()
    fence: str | None = None
    fence_line = 0
    table_columns: int | None = None
    for number, line in enumerate(lines, 1):
        match = FENCE.match(line)
        if match:
            marker = match.group(1)
            if fence is None:
                fence, fence_line = marker, number
            elif marker[0] == fence[0] and len(marker) >= len(fence) and not match.group(2).strip():
                fence = None
            table_columns = None
            continue
        if fence is not None:
            continue
        if table_columns is None:
            if line.lstrip().startswith("|") and number < len(lines) and TABLE_SEPARATOR.match(lines[number]):
                table_columns = _cells(line)
            continue
        if TABLE_SEPARATOR.match(line):
            continue
        if not line.strip().startswith("|"):
            table_columns = None
            continue
        if _cells(line) != table_columns:
            issues.append(f"第 {number} 行表格列数为 {_cells(line)}，表头为 {table_columns}")
    if fence is not None:
        issues.append(f"第 {fence_line} 行开始的代码块没有闭合")
    return issues


def presentation_stats(answer: str) -> dict[str, Any]:
    """只做统计的呈现特征。"""
    text = answer.strip()
    code = sum(len(block) for block in re.findall(r"^\s*```.*?^\s*```", text, re.S | re.M))
    first = next((line.strip().lstrip("#").strip() for line in text.splitlines() if line.strip()), "")
    return {
        "chars": len(text),
        "code_share": round(code / len(text), 2) if text else 0.0,
        "process_opening": bool(PROCESS_OPENING.match(first)),
        "diagrams": len(re.findall(r"^\s*```mermaid", text, re.M)),
    }


# 读者场景：在网页上阅读的中文讲解。每条原则都对应人工标注中反复出现的理由。
PRINCIPLES = [
    "开头概要：开头一两句（或一行文字流程、一张简图）直接回答问题，言简意赅，不夹杂次要的业务细节",
    "文字为主、代码为辅：说明以文字为主，代码只用来佐证关键点，代码块前说明它证明什么；描述和代码引用不搅成一团",
    "深度贴合提问意图：概览类问题分门别类、点到为止；流程类问题讲清整体和关键处理点；定位、统计类问题简洁直接",
    "顺序清楚：先结论，再依据，最后才是补充或扩展；同类内容放在一起",
    "不罗列无关内容：不复述与结论无关的搜索命中、排查过程或次要细节",
    "能看懂：读者需要知道的内部名词（工具名、模块名、类名）有简短说明，不让读者猜",
]
# 这类问题要求给出代码位置或依据，回答应当有“路径:行号”。
NEEDS_CITATION = re.compile(r"在哪|哪个文件|哪一行|位置|依据|引用|链路|流程|如何调用|怎么确定")

PAIR_PROMPT = """你是代码问答的呈现评审。读者在网页上阅读中文回答，想尽快弄懂问题的答案。
下面是同一个问题的两份回答。只比较呈现（哪份更好读），不评内容对错，不要因为更长或更短本身而偏向某一份。
参考原则：
{points}

只输出 JSON，格式：{{"better": "A" 或 "B" 或 "tie", "reason": "一句话理由"}}

【问题】
{question}

【回答 A】
{a}

【回答 B】
{b}
"""


def _points() -> str:
    return "\n".join(f"{i}. {p}" for i, p in enumerate(PRINCIPLES, 1))


def check_presentation(question: str, answer: str, cite: bool | None = None) -> dict[str, Any]:
    """代码检查：显示问题、该给引用时是否给了，以及呈现统计。

    cite 为题目中的设置：None 时按问题措辞判断；项目里本来就没有相关代码的题（否定结论）应设为 False。
    """
    needs_citation = bool(NEEDS_CITATION.search(question)) if cite is None else cite
    citations = len(extract_citations(answer, window=3))
    return {"render_issues": render_issues(answer), "needs_citation": needs_citation,
            "missing_citation": needs_citation and citations == 0, "citations": citations,
            **presentation_stats(answer)}


def _pick(raw: str) -> tuple[str, str]:
    match = re.search(r"\{.*\}", raw, re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except ValueError:
        data = {}
    better = str(data.get("better", "")).strip().upper()
    return (better if better in ("A", "B") else "tie"), str(data.get("reason", ""))


def compare_pair(question: str, first: str, second: str, complete: Callable[[str], str]) -> dict[str, Any]:
    """成对比较两份回答的呈现。两种顺序各问一次，消除判分模型偏爱某个位置的倾向；两次结论不一致时记为平局。

    返回 winner 为 "first"、"second" 或 "tie"。
    """
    one, reason_one = _pick(complete(PAIR_PROMPT.format(points=_points(), question=question, a=first, b=second)))
    two, reason_two = _pick(complete(PAIR_PROMPT.format(points=_points(), question=question, a=second, b=first)))
    as_first = {"A": "first", "B": "second", "tie": "tie"}
    swapped = {"A": "second", "B": "first", "tie": "tie"}
    votes = (as_first[one], swapped[two])
    winner = votes[0] if votes[0] == votes[1] else "tie"
    return {"winner": winner, "votes": list(votes), "reasons": [reason_one, reason_two]}
