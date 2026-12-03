import pytest

import xgrammar as xgr


@pytest.mark.parametrize("maximum", [None, 20])
@pytest.mark.parametrize("reload", [False, True])
def test_dense_json_string_budget_matches_accept_and_rollback(maximum, reload):
    # Force a dense interior with only a few tokens that can cross the
    # quote boundary. Include fragments of the same UTF-8 code point.
    samples = [
        b'{"x":"', b"a", b"ab", b"abc", b'"',
        b'","n":1}', b'a","n":1}', b'ab","n":1}', b"\xe4\xb8", b"\xad",
        b'\xada","n":1}', b"</s>",
    ]
    vocab = samples + [f"a{i:04d}".encode() for i in range(4096)]
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[samples.index(b"</s>")])
    body = {"type": "string", "minLength": 3}
    if maximum is not None:
        body["maxLength"] = maximum
    compiled = xgr.GrammarCompiler(info, max_threads=1).compile_json_schema(
        {
            "type": "object",
            "properties": {"x": body, "n": {"type": "integer", "enum": [1]}},
            "required": ["x", "n"],
            "additionalProperties": False,
        }
    )
    if reload:
        compiled = xgr.CompiledGrammar.deserialize_json(compiled.serialize_json(), info)
    matcher = xgr.GrammarMatcher(compiled)
    mask = xgr.allocate_token_bitmask(1, len(vocab))

    def check():
        matcher.fill_next_token_bitmask(mask)
        for token_id in list(range(len(samples))) + [31, 32, 1024, len(vocab) - 1]:
            allowed = (int(mask[0, token_id // 32]) >> (token_id % 32)) & 1
            assert bool(allowed) == matcher.fork().accept_token(token_id), vocab[token_id]
        return mask.clone()

    assert matcher.accept_token(0)
    initial = check()
    assert matcher.accept_token(samples.index(b"\xe4\xb8"))
    check()
    assert matcher.accept_token(samples.index(b"\xad"))
    check()
    matcher.rollback(2)
    assert check().equal(initial)
    assert matcher.accept_string("a" * 19)
    check()
    if maximum is not None:
        assert matcher.accept_token(samples.index(b"a"))
        check()
