"""验证对话标题的清理和配置。"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.services.titles import clean_title, create_title_generator


class TitleTests(unittest.TestCase):
    def test_clean_title(self):
        self.assertEqual(clean_title("标题：“登录链路分析”。\n多余的行"), "登录链路分析")
        self.assertEqual(clean_title("  Controller 数量统计！ "), "Controller 数量统计")
        self.assertEqual(clean_title("长" * 30), "长" * 20 + "…")
        self.assertIsNone(clean_title("  \n "))
        self.assertIsNone(clean_title(None))

    def test_generator_requires_title_model(self):
        base = {"LLM_API_KEY": "k", "LLM_BASE_URL": "http://127.0.0.1:9/v1"}
        with patch.dict("os.environ", {**base, "LLM_TITLE_MODEL_ID": ""}):
            self.assertIsNone(create_title_generator())
        with patch.dict("os.environ", {**base, "LLM_TITLE_MODEL_ID": "flash", "LLM_TITLE_EXTRA_BODY": '{"enable_thinking": false}'}):
            generator = create_title_generator()
        self.assertEqual((generator.model, generator.extra_body), ("flash", {"enable_thinking": False}))


if __name__ == "__main__":
    unittest.main()
