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
