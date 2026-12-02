import unittest
from types import SimpleNamespace
from uni_robot_agent.provider.backends.passthrough import PassthroughAdapter
from uni_robot_agent.agents.codex.agent import _run_main_turns
from uni_robot_agent.agents.codex.events import CodexAgentEventAdapter

class Turn:
    def __init__(self, finish=False): self.finish = finish
    def stream(self):
        if self.finish:
            yield {"method": "item/completed", "payload": {"item": {"type": "mcpToolCall", "tool": "finish", "arguments": {"summary": "done"}}}}
        yield {"method": "turn/completed", "payload": {}}

class Thread:
    def __init__(self, turns): self.turns = iter(turns); self.inputs = []
    def turn(self, text, **kwargs): self.inputs.append(text); return next(self.turns)

class ContinuationTests(unittest.TestCase):
    def run_thread(self, turns, retries):
        thread = Thread(turns)
        state = dict(turns=0, steps=0, tool_calls=0, finish_request=None)
        _run_main_turns(thread, "task", {}, state, [], 0, None, CodexAgentEventAdapter(), retries)
        return thread, state

    def test_empty_turn_continues_same_thread_until_finish(self):
        thread, state = self.run_thread([Turn(), Turn(True)], 3)
        self.assertEqual(len(thread.inputs), 2)
        self.assertEqual(state["auto_continuations"], 1)
        self.assertIsNotNone(state["finish_request"])

    def test_retry_limit(self):
        thread, state = self.run_thread([Turn()] * 4, 3)
        self.assertEqual(len(thread.inputs), 4)
        self.assertEqual(state["auto_continuations"], 3)
        self.assertEqual(state["stop_reason"], "agent_stopped_early")

    def test_default_disabled(self):
        thread, state = self.run_thread([Turn()], 0)
        self.assertEqual(len(thread.inputs), 1)
        self.assertIsNone(state.get("stop_reason"))

    def test_no_continuation_after_finish(self):
        thread, state = self.run_thread([Turn(True)], 3)
        self.assertEqual(state["auto_continuations"], 0)

    def test_passthrough_budget_does_not_mutate_request(self):
        request = {"model": "test", "max_output_tokens": 20000}
        encoded = PassthroughAdapter("responses", max_output_tokens=8192).encode_request(request)
        self.assertEqual(encoded.body["max_output_tokens"], 8192)
        self.assertEqual(request["max_output_tokens"], 20000)
        self.assertEqual(PassthroughAdapter("responses").encode_request(request).body, request)

    def test_preserves_smaller_output_limit(self):
        encoded = PassthroughAdapter("responses", max_output_tokens=8192).encode_request({"max_output_tokens": 100})
        self.assertEqual(encoded.body["max_output_tokens"], 100)
