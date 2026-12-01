import json

from benchmarks.evaluate_ast import execute_ast_tool_call, parse_tool_call_json


def test_e2e_tool_call_executes_valid_ratio():
    raw = json.dumps({"expression": "debt / equity", "variables": {"debt": 48.72, "equity": 31.45}})
    val, payload, error = execute_ast_tool_call(raw)
    assert error is None
    assert payload is not None
    assert round(val, 2) == 1.55


def test_e2e_tool_call_with_surrounding_text():
    raw = 'Here is the tool call:\n{"expression": "(assets - inv) / liab", "variables": {"assets": 22.5, "inv": 7.5, "liab": 12.0}}'
    val, payload, error = execute_ast_tool_call(raw)
    assert error is None
    assert payload is not None
    assert val == 1.25


def test_e2e_tool_call_blocks_code_injection():
    raw = json.dumps({"expression": "__import__('os').system('ls')", "variables": {}})
    val, payload, error = execute_ast_tool_call(raw)
    assert val is None
    assert payload is not None
    assert error is not None and error.startswith("ast_exec_error")


def test_e2e_tool_call_handles_invalid_json():
    assert parse_tool_call_json("Not valid json") is None
    val, payload, error = execute_ast_tool_call("Not valid json")
    assert val is None
    assert payload is None
    assert error == "invalid_tool_json"
