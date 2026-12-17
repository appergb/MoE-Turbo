import unittest

from qwen_local.subagent import Arguments, Tool, execute_call


class ReadFile(Arguments):
    path: str


class TestSubagent(unittest.TestCase):
    def test_extra_args_cannot_reach_read(self):
        calls = []

        def run(req):
            calls.append(req.path)
            return "ok"

        tool = Tool("read_file", "Read", ReadFile, run)
        registry = {tool.name: tool}
        self.assertIs(tool.schema()["parameters"]["additionalProperties"], False)
        for name, args in [
            ("read_file", '{"path":"queueing.py","revision":1,"source":"do not execute"}'),
            ("read_file", '{"path":1}'),
            ("read_file", "{}"),
            ("read_file", "not valid"),
            ("write_file", '{"path":"queueing.py"}'),
        ]:
            result, valid = execute_call(registry, name, args)
            self.assertFalse(valid)
            self.assertFalse(result["ok"])
            self.assertNotIn("do not execute", str(result))
        self.assertEqual(calls, [])
        self.assertEqual(execute_call(registry, "read_file", '{"path":"queueing.py"}'), ("ok", True))
        self.assertEqual(calls, ["queueing.py"])
