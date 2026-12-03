"""对话标题：用便宜、快速的小模型把第一个问题概括成短标题（参照 Claude Code 用 Haiku、Codex 概括首条消息的做法）。

未配置 LLM_TITLE_MODEL_ID 时不生成，沿用截断的问题作标题；生成失败也不影响问答。
"""

import json
import logging
import os
import re
from typing import Any

from openai import OpenAI

logger = logging.getLogger(__name__)

MAX_TITLE_CHARS = 20
TITLE_TIMEOUT_SECONDS = 20
TITLE_MAX_TOKENS = 60
# 只取问题开头，标题不需要长输入。
MAX_QUESTION_CHARS = 500
# 小模型只靠规则时常把项目名写进标题，给两个示例更稳定（few-shot）。
TITLE_PROMPT = (
    "为提问拟一个简短的中文标题，概括要做的事。要求：不超过 15 个字；不要包含项目名、目录或文件路径；"
    "不加引号和句末标点；只输出标题本身。\n\n"
    "示例：\n"
    "提问：项目 shop_backend_v2 里 order-service 的下单接口在哪里定义？\n标题：下单接口定位\n"
    "提问：/home/dev/acme_web 中有多少个 React 组件？请说明统计方法\n标题：统计 React 组件数量\n\n"
    "提问：{question}\n标题："
)
# 模型偶尔会加的前缀、引号和句末标点。
STRIP_PREFIX = re.compile(r"^\s*(?:标题|题目)\s*[:：]\s*")
STRIP_CHARS = " \t\n\"'“”‘’「」《》【】。．.！!？?；;，,"


def clean_title(raw: str | None) -> str | None:
    """取第一行，去掉前缀、引号和句末标点；过长时截断；为空返回 None。"""
    if not raw:
        return None
    lines = [line for line in raw.strip().splitlines() if line.strip()]
    if not lines:
        return None
    title = STRIP_PREFIX.sub("", lines[0]).strip(STRIP_CHARS)
    if not title:
        return None
    return title if len(title) <= MAX_TITLE_CHARS else title[:MAX_TITLE_CHARS] + "…"


class TitleGenerator:
    """调用标题模型；与主模型共用服务地址和密钥。"""

    def __init__(self, model: str, api_key: str, base_url: str, extra_body: dict[str, Any] | None = None) -> None:
        self.model = model
        self.extra_body = extra_body or {}
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=TITLE_TIMEOUT_SECONDS, max_retries=0)

    def generate(self, question: str) -> str | None:
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": TITLE_PROMPT.format(question=question.strip()[:MAX_QUESTION_CHARS])}],
                max_tokens=TITLE_MAX_TOKENS,
                extra_body=self.extra_body,
            )
            return clean_title(response.choices[0].message.content)
        except Exception as exc:  # noqa: BLE001 - 标题是附加功能，失败时保留截断标题
            logger.warning("生成对话标题失败：%r", exc)
            return None


def create_title_generator() -> TitleGenerator | None:
    """按配置创建标题生成器；未配置 LLM_TITLE_MODEL_ID 时返回 None。"""
    model = os.getenv("LLM_TITLE_MODEL_ID", "").strip()
    api_key, base_url = os.getenv("LLM_API_KEY", "").strip(), os.getenv("LLM_BASE_URL", "").strip()
    if not (model and api_key and base_url):
        return None
    raw = os.getenv("LLM_TITLE_EXTRA_BODY", "").strip()
    try:
        extra_body = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        raise ValueError("配置 LLM_TITLE_EXTRA_BODY 不是合法的 JSON 对象") from None
    if not isinstance(extra_body, dict):
        raise ValueError("配置 LLM_TITLE_EXTRA_BODY 应为 JSON 对象")
    return TitleGenerator(model, api_key, base_url, extra_body)
