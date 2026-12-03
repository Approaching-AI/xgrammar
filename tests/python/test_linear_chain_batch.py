import json

import pytest
import torch

import xgrammar as xgr
from xgrammar.matcher import _BATCH_TRAVERSE_LINEAR, _CONFIGURE_KIMI_K3_ARGUMENTS


def test_bytes_restore_matches_string():
    tokenizer = xgr.TokenizerInfo(["a", "b", "c", "</s>"], vocab_size=4, stop_token_ids=[3])
    ctx = xgr.GrammarCompiler(tokenizer).compile_grammar('root ::= "ab"')
    value = ctx.serialize_json()
    assert xgr.CompiledGrammar.supports_json_bytes
    restored = xgr.CompiledGrammar.deserialize_json(value.encode(), tokenizer)
    matcher = xgr.GrammarMatcher(restored)
    assert not matcher.accept_token(1)
    assert matcher.accept_token(0)
    assert matcher.accept_token(1)
    with pytest.raises(RuntimeError):
        xgr.CompiledGrammar.deserialize_json(b"{broken", tokenizer)
    for invalid in (b"\xff", b"\xc0\x80", b"\xed\xa0\x80", b"\xf4\x90\x80\x80"):
        with pytest.raises(ValueError, match="UTF-8"):
            xgr.CompiledGrammar.deserialize_json(b'{"value":"' + invalid + b'"}', tokenizer)


@pytest.mark.parametrize("strided_output", [False, True])
def test_native_chain_partial_matcher_template_and_fallback(strided_output):
    tokenizer = xgr.TokenizerInfo(["a", "b", "c", "</s>"], vocab_size=4, stop_token_ids=[3])
    ctx = xgr.GrammarCompiler(tokenizer).compile_grammar('root ::= "ab"')
    matcher = xgr.GrammarMatcher(ctx, max_rollback_tokens=4)
    draft = torch.tensor([[2, 0, 1, 3], [3, 0, 2, 0], [0, 1, 2, 1], [0, 0, 1, 3]])
    backing = torch.full((16, 3), -1, dtype=torch.int32)
    out = backing[:, 1:2] if strided_output else xgr.allocate_token_bitmask(16, 4)
    pristine = out.clone()
    static = torch.tensor([0b0011], dtype=torch.int32)
    times = list(
        xgr.BatchGrammarMatcher.batch_traverse_linear_chain(
            [matcher, None, None, None], [None, static, static, None],
            [[], [3], [1], []], draft, out, 4, True,
        )
    )
    assert times[0] >= 0 and times[1] >= 0 and times[2:] == [-1, -1]
    assert torch.equal(out[4:6], static.expand(2, 1))
    assert torch.equal(out[6:], pristine[6:])
    expected = pristine[:4].clone()
    for i, token in enumerate((0, 1, 3)):
        matcher.fill_next_token_bitmask(expected, i)
        assert matcher.accept_token(token)
    matcher.rollback(3)
    assert torch.equal(out[:4], expected)
    assert matcher.accept_token(0)
    assert _BATCH_TRAVERSE_LINEAR.release_gil
    assert torch.all(backing[:, 0] == -1) and torch.all(backing[:, 2] == -1)


@pytest.mark.parametrize("allow_extra", [False, True])
def test_kimi_arguments_native_state_fork_and_batch_rollback(allow_extra):
    call, name_end, header_end, arg, key_end, value_end, call_end, tools_end = range(8)
    name, a, ab, b, ab_duplicate, unknown, stop = range(8, 15)
    tokenizer = xgr.TokenizerInfo(
        list("CNHAKVRT") + ["tool", "a", "ab", "b", "ab", "x", "</s>"],
        stop_token_ids=[stop],
    )
    ctx = xgr.GrammarCompiler(tokenizer).compile_grammar("root ::= [a-zA-Z]*")
    matcher = xgr.GrammarMatcher(ctx)
    metadata = dict(
        body_only=True,
        fields={"tool": {"fields": {"a": True, "ab": True}, "allow_extra": allow_extra}},
        call_open=[call], call_key_end=name_end, header_end=header_end,
        argument_open=[arg], argument_key_ends=[key_end], argument_close=[value_end],
        call_close=[call_end], tools_close=[tools_end],
    )
    oversized = {**metadata, "fields": {"tool": {"fields": {str(i): True for i in range(65)}, "allow_extra": False}}}
    assert not matcher.configure_kimi_k3_arguments(json.dumps(oversized).encode())
    assert not matcher.configure_kimi_k3_arguments(b"\xff")
    assert matcher.configure_kimi_k3_arguments(json.dumps(metadata).encode())
    assert _CONFIGURE_KIMI_K3_ARGUMENTS.release_gil

    def accept(target, *tokens):
        for token in tokens:
            assert target.accept_token(token), token

    def allowed(target):
        row = xgr.allocate_token_bitmask(1, 15)
        target.fill_next_token_bitmask(row)
        return {i for i in range(15) if int(row[0, 0]) & (1 << i)}

    accept(matcher, call, name, name_end, header_end, arg, a, key_end, value_end)
    assert call_end not in allowed(matcher)
    assert not matcher.accept_token(call_end)
    accept(matcher, arg)
    before = allowed(matcher)
    assert {ab, ab_duplicate} <= before
    assert (unknown in before) == allow_extra
    other = matcher.fork()
    accept(other, a)
    assert key_end not in allowed(other)
    assert not other.accept_token(key_end)
    assert b in allowed(other)

    proposal = torch.tensor([[arg, ab_duplicate, key_end, value_end]])
    # Native must fill the view, including its nonzero starting offset and
    # padded row stride, leaving the adjacent words untouched.
    storage = torch.full((4, 3), -1, dtype=torch.int32)
    mask = storage[:, 1:2]
    times = xgr.BatchGrammarMatcher.batch_traverse_linear_chain(
        [matcher], [None], [[]], proposal, mask, 15
    )
    assert times[0] >= 0
    assert all(int(mask[0, 0]) & (1 << i) for i in before)
    assert int(mask[3, 0]) & (1 << call_end)
    assert (storage[:, [0, 2]] == -1).all()
    assert allowed(matcher) == before
    assert key_end not in allowed(other)
    accept(matcher, ab, key_end, value_end, call_end)
    matcher.reset()
    assert not matcher.accept_string("CtoolNH")
    accept(matcher, call, name, name_end, header_end)
    assert call_end not in allowed(matcher)
