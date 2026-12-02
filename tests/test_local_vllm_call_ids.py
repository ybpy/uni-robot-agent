import json
import unittest

from uni_robot_agent.agents.codex.model_binding import _tool_calls_from_codex_response


def call(identity, name="move"):
    return dict(type="function_call", id="item-0", call_id=identity,
                name=name, arguments='{"x": 1}')


def stream(*events):
    return "".join("data: " + json.dumps(e) + "\n\n" for e in events).encode()


class CallIdentityTests(unittest.TestCase):
    def test_stream_identity_wins_over_completed(self):
        body = stream(
            dict(type="response.output_item.done", output_index=0, item=call("sdk")),
            dict(type="response.completed", response=dict(output=[call("summary")])),
        )
        self.assertEqual(_tool_calls_from_codex_response(body),
                         (dict(name="move", call_id="sdk", arguments={"x": 1}),))

    def test_completed_only_and_json_fallback(self):
        value = dict(output=[call("normal")])
        for body in [json.dumps(value).encode(),
                     stream(dict(type="response.completed", response=value))]:
            self.assertEqual(_tool_calls_from_codex_response(body)[0]["call_id"], "normal")

    def test_partial_stream_preserves_other_calls(self):
        body = stream(
            dict(type="response.output_item.done", output_index=1, item=call("sdk", "hold")),
            dict(type="response.completed", response=dict(output=[call("first"), call("summary", "hold")])),
        )
        self.assertEqual([c["call_id"] for c in _tool_calls_from_codex_response(body)], ["first", "sdk"])

    def test_matching_provider_ids_remain_single_call(self):
        body = stream(
            dict(type="response.output_item.done", output_index=0, item=call("normal")),
            dict(type="response.completed", response=dict(output=[call("normal")])),
        )
        self.assertEqual(len(_tool_calls_from_codex_response(body)), 1)
