import unittest
from uni_robot_agent.context.history import estimate_tokens, ContextRequest
from uni_robot_agent.context.policies.sliding_window import SlidingWindowPolicy, ContextBudgetExceeded

def image():
    return {"type": "input_image", "image_url": "data:image/png;base64," + "A" * 500000}

class ImageBudgetTests(unittest.TestCase):
    def test_tool_schema_type_property_is_not_an_image(self):
        value = {"properties": {"type": {"type": "string"}, "image": {"type": "object"}}}
        self.assertGreater(estimate_tokens(value), 0)

    def test_three_pngs_use_allowance_not_base64(self):
        body = {"input": [{"type": "message", "role": "user", "content": [image()] * 3}]}
        estimate = estimate_tokens(body, image_token_allowance=1536)
        self.assertGreaterEqual(estimate, 4608)
        self.assertLess(estimate, 4700)

    def test_tool_images_evicted_without_breaking_pairs(self):
        items = [{"type": "message", "role": "user", "content": "Task"}]
        for i in range(4):
            items.extend([{"type": "function_call", "call_id": str(i), "name": "capture_scene", "arguments": "{}"},
                          {"type": "function_call_output", "call_id": str(i), "output": [image()] * 3}])
        policy = SlidingWindowPolicy(max_estimated_input_tokens=10000, target_estimated_input_tokens=6800,
                                     min_recent_tool_images=3, image_eviction_batch_size=3)
        request = ContextRequest.from_dict({"input": items})
        decision = policy.select(request)
        self.assertTrue(decision.truncated)
        self.assertLess(decision.estimated_tokens_after, 6800)
        self.assertEqual(len(decision.request.items), len(items))
        self.assertEqual(request.body["input"][2]["output"][0]["type"], "input_image")

    def test_text_history_trims_complete_blocks(self):
        items = [{"type": "message", "role": "user", "content": "Task"}]
        for i in range(10):
            items.extend([{"type": "function_call", "call_id": str(i), "name": "move", "arguments": "{}"},
                          {"type": "function_call_output", "call_id": str(i), "output": "x" * 5000}])
        decision = SlidingWindowPolicy(max_estimated_input_tokens=7000, target_estimated_input_tokens=4000,
                                       keep_recent_blocks=1, keep_observation_blocks=0).select(ContextRequest.from_dict({"input": items}))
        self.assertLessEqual(decision.estimated_tokens_after, 4000)
        self.assertTrue(decision.dropped_item_ids)
        kept = decision.request.items[1:]
        self.assertEqual([x["call_id"] for x in kept[::2]], [x["call_id"] for x in kept[1::2]])

    def test_preserved_history_cannot_bypass_limit(self):
        with self.assertRaises(ContextBudgetExceeded):
            SlidingWindowPolicy(max_estimated_input_tokens=100, target_estimated_input_tokens=80).select(
                ContextRequest({"input": [{"type": "message", "role": "user", "content": "x" * 1000}]}, preserve_history=True))
