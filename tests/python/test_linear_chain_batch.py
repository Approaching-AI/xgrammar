import pytest
import torch

import xgrammar as xgr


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


def test_native_chain_partial_matcher_template_and_fallback():
    tokenizer = xgr.TokenizerInfo(["a", "b", "c", "</s>"], vocab_size=4, stop_token_ids=[3])
    ctx = xgr.GrammarCompiler(tokenizer).compile_grammar('root ::= "ab"')
    matcher = xgr.GrammarMatcher(ctx, max_rollback_tokens=4)
    draft = torch.tensor([[2, 0, 1, 3], [3, 0, 2, 0], [0, 1, 2, 1], [0, 0, 1, 3]])
    out = xgr.allocate_token_bitmask(16, 4)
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
