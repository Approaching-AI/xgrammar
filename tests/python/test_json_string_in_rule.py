import pytest
import torch

import xgrammar as xgr


@pytest.mark.parametrize("roundtrip", [False, True])
def test_json_length_mask_handles_split_and_cross_rule_tokens(roundtrip):
    close = b'","n":1}'
    vocab = [
        b'{"city":"', b"a", b"ab", b"abc", b"abcd", b"abcde", b'"',
        close, b"ab" + close, b"abcd" + close, b"\\n", b"\xe4\xb8", b"\xad",
        b"\xadab" + close, "中".encode(), b"</s>",
    ]
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[len(vocab) - 1])
    compiled = xgr.GrammarCompiler(info, max_threads=1).compile_json_schema(
        {
            "type": "object",
            "properties": {
                "city": {"type": "string", "minLength": 3, "maxLength": 4},
                "n": {"type": "integer", "enum": [1]},
            },
            "required": ["city", "n"],
            "additionalProperties": False,
        }
    )
    if roundtrip:
        artifact = compiled.serialize_json()
        compiled = xgr.CompiledGrammar.deserialize_json(artifact, info)
        assert compiled.serialize_json() == artifact
    matcher = xgr.GrammarMatcher(compiled)
    mask = xgr.allocate_token_bitmask(1, len(vocab))

    def check(state, *, allowed=(), blocked=()):
        state.fill_next_token_bitmask(mask)
        bits = {token: bool(int(mask[0, 0]) & (1 << i)) for i, token in enumerate(vocab)}
        for i, token in enumerate(vocab):
            assert bits[token] == state.fork().accept_token(i), token
        assert all(bits[token] for token in allowed)
        assert all(not bits[token] for token in blocked)

    assert matcher.accept_token(0)
    check(matcher, allowed=[b"a", b"abcd", b"abcd" + close], blocked=[b"abcde", close, b"\\n"])
    initial = mask.clone()
    assert matcher.accept_token(vocab.index(b"a"))
    check(matcher, allowed=[b"ab", b"ab" + close], blocked=[b'"', b"abcd" + close])
    assert matcher.fork().accept_token(vocab.index(b"ab" + close))
    assert matcher.accept_token(vocab.index(b"\xe4\xb8"))
    check(matcher, allowed=[b"\xad", b"\xadab" + close], blocked=[b'a', close])
    assert matcher.accept_token(vocab.index(b"\xadab" + close))
    assert matcher.is_completed()
    matcher.rollback(3)
    matcher.fill_next_token_bitmask(mask)
    assert torch.equal(mask, initial)
