import unittest

from voxora_core.agreement import stable_prefix


class AgreementTests(unittest.TestCase):
    def test_only_shared_readable_prefixes(self):
        for a, b, expected in [
            ("", "明天", ""),
            ("今天", "今年", ""),
            ("the red dog", "the road", "the"),
            ("i think so", "i think so", "i think so"),
            ("어느 가방을", "어느 가방이", "어느"),
            ("十一月です", "十一月から", "十一月"),
            ("你好", "你好世界", "你好"),
            ("We can go", "We can't go", "We"),
            ("You can", "You can’t", "You"),
            ("abc", "abcdef", ""),
            ("金额 19", "金额 19.95", "金额"),
            ("总价 19.3", "总价 19.8", "总价"),
            ("总价 19.8", "总价 19.8元", "总价"),
            ("总价 15,300元", "总价 15,400元", "总价"),
            ("第二天", "第二周", "第二"),
        ]:
            with self.subTest(a=a, b=b):
                self.assertEqual(stable_prefix(a, b), expected)
                self.assertEqual(stable_prefix(b, a), expected)

    def test_adaptive_previews_prefer_agreement_then_bound_unconfirmed_text(self):
        from voxora_core.agreement import adaptive_prefix

        for old, new, source, retry, expected in [
            ("这是今天", "这是今天的第一题", False, False, "这是今天"),
            ("Perhaps", "We are here", False, False, ""),
            ("Perhaps", "We are here", True, False, "We are"),
            ("Perhaps", "We are here", False, True, "We are"),
            ("This is", "We can't do it", True, False, "We can't"),
            ("Absolutely", "Don’t eat this", False, True, "Don’t eat"),
            ("Hello", "明天上午见", True, False, "明天上午"),
            ("好", "29.90 元", True, True, ""),
            ("今天", "十一月开始", True, True, ""),
            ("昨天", "今", False, True, ""),
        ]:
            with self.subTest(new=new):
                self.assertEqual(
                    adaptive_prefix(old, new, source_agrees=source, retry=retry),
                    expected,
                )
