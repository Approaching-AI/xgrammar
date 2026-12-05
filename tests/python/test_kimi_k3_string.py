"""K3 control-ID isolation: byte-identical ordinary tokens remain string data."""

import pytest
import xgrammar as xgr
from xgrammar.structural_tag import (
    StructuralTag,
    SequenceFormat,
    TokenFormat,
    JSONSchemaFormat,
    ConstStringFormat,
)

SPECIALS = ["[BOS]", "<|open|>", "<|close|>", "<|sep|>", "<osagent_mode>", "[PAD]"]
VOCAB = [bytes([i]) for i in range(256)] + [s.encode() for s in SPECIALS]
INFO = xgr.TokenizerInfo(VOCAB, stop_token_ids=[256])
OPEN, CLOSE, SEP = 257, 258, 259


def tag(schema, *, style="kimi_k3_string"):
    return StructuralTag(
        atomic_token_ranges=[("[BOS]", "[PAD]")],
        format=SequenceFormat(
            elements=[
                TokenFormat(token="<|open|>"),
                ConstStringFormat(value='argument key="v" type="string"'),
                TokenFormat(token="<|sep|>"),
                JSONSchemaFormat(json_schema=schema, style=style),
                TokenFormat(token="<|close|>"),
                ConstStringFormat(value="argument"),
                TokenFormat(token="<|sep|>"),
            ]
        ),
    )


def compile_tag(schema, *, roundtrip=False, cache=True):
    compiler = xgr.GrammarCompiler(INFO, cache_enabled=cache)
    grammar = compiler.compile_structural_tag(tag(schema)).grammar
    grammar = xgr.Grammar.deserialize_json(grammar.serialize_json())
    compiled = compiler.compile_grammar(grammar)  # must not lose token policy via EBNF cache
    if roundtrip:
        compiled = xgr.CompiledGrammar.deserialize_json(compiled.serialize_json(), INFO)
    return compiled


PREFIX = [OPEN, *b'argument key="v" type="string"', SEP]
SUFFIX = [CLOSE, *b"argument", SEP]


def accepts(compiled, ids):
    matcher = xgr.GrammarMatcher(compiled)
    return all(matcher.accept_token(t) for t in ids) and matcher.is_completed()


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "string"},
        {"type": "string", "maxLength": 300},
        {"type": "string", "minLength": 1},
        {"type": "string", "pattern": "[\\s\\S]*"},
    ],
)
@pytest.mark.parametrize("roundtrip", [False, True])
def test_identity_not_spelling(schema, roundtrip):
    compiled = compile_tag(schema, roundtrip=roundtrip)
    for text in ["a", "<", "<|open|>", "<|close|>argument<|sep|>", "</parameter>", "你好🙂"]:
        assert accepts(compiled, PREFIX + list(text.encode()) + SUFFIX), text
    # Dedicated controls cannot be consumed as raw string content.
    for control in range(256, 262):
        assert not accepts(compiled, PREFIX + [ord("a"), control, ord("b")] + SUFFIX)


@pytest.mark.parametrize(
    "schema,good,bad",
    [
        (
            {"type": "string", "minLength": 2, "maxLength": 3},
            ["你好", "<|", "abc"],
            ["", "a", "abcd"],
        ),
        ({"type": "string", "maxLength": 0}, [""], ["a"]),
        ({"type": "string", "enum": ["<|open|>", "hi"]}, ["hi", "<|open|>"], ["x"]),
        ({"type": "string", "const": "<|close|>"}, ["<|close|>"], ["close"]),
        ({"type": "string", "pattern": "a[<|b]*z"}, ["az", "a<|z"], ["xz"]),
    ],
)
def test_schema_preserved(schema, good, bad):
    compiled = compile_tag(schema)
    for text in good:
        assert accepts(compiled, PREFIX + list(text.encode()) + SUFFIX)
    for text in bad:
        assert not accepts(compiled, PREFIX + list(text.encode()) + SUFFIX)


@pytest.mark.parametrize(
    "schema, good, bad",
    [
        (
            {"pattern": r"\S", "minLength": 1},
            ["消", "消耗", "[", "a\nb", "\ta\n", "　消耗　"],
            ["", " ", "\r\n", "　"],
        ),
        ({"pattern": "ab"}, ["ab", "zabz", "\nab\n"], ["b", "a\nb", ""]),
        ({"pattern": "^ab"}, ["ab", "ab\n"], ["zab", "a"]),
        ({"pattern": "ab$"}, ["ab", "\nab"], ["abz", "a"]),
        ({"pattern": "^(?:ab|cd)$"}, ["ab", "cd"], ["zab", "cdz"]),
        ({"pattern": "^ab|cd$"}, ["abz", "zcd"], ["zab", "cdz", ""]),
        ({"pattern": "(?:^ab|cd$)"}, ["abz", "zcd"], ["zab", "cdz", ""]),
        ({"pattern": "((?:^ab|cd$))$"}, ["ab", "zcd"], ["abz", "zab", "cdz"]),
        ({"pattern": "(?<group>^ab|cd$)|xy"}, ["abz", "zcd", "zxyz"], ["zab", "cdz"]),
        ({"pattern": "^(?:ab|cd$)"}, ["abz", "cd"], ["zab", "cdz", "zcd"]),
        ({"pattern": "^(?:a*)$"}, ["", "a", "aaa"], ["b", "ab", "\n"]),
        (
            {"pattern": "a.b"},
            ["xaXby", "xa🙂by", "\naXb\n"],
            ["ab", "xa\nby", "xa\rby", "xa\u2028by", "xa\u2029by"],
        ),
        ({"pattern": r"a\.b"}, ["xa.by"], ["xaXby"]),
        ({"pattern": "a[.]b"}, ["xa.by"], ["xaXby"]),
        ({"pattern": r"\^a\$"}, ["x^a$y"], ["a", "^a"]),
        ({"pattern": "[$^]+"}, ["a^$b"], ["ab"]),
        ({"pattern": "^$|abc$"}, ["", "abc", "xabc"], ["x", "abcx"]),
        ({"pattern": r"\S", "maxLength": 1}, ["消"], ["消耗", " "]),
    ],
)
def test_schema_string_pattern_search(schema, good, bad):
    compiled = compile_tag({"type": "string", **schema}, roundtrip=True)
    for text in good:
        assert accepts(compiled, PREFIX + list(text.encode()) + SUFFIX), text
    for text in bad:
        assert not accepts(compiled, PREFIX + list(text.encode()) + SUFFIX), text
    assert not accepts(compiled, PREFIX + [SEP] + SUFFIX)


def test_standalone_regex_is_still_a_full_match():
    compiled = xgr.GrammarCompiler(INFO).compile_regex("ab")
    matcher = xgr.GrammarMatcher(compiled)
    assert matcher.accept_string("ab") and matcher.is_completed()
    assert not xgr.GrammarMatcher(compiled).accept_string("zab")
    dot = xgr.GrammarMatcher(xgr.GrammarCompiler(INFO).compile_regex("a.b"))
    assert dot.accept_string("a\nb") and dot.is_completed()


@pytest.mark.parametrize("pattern", ["a*", "(ab)?", "a{0}", "^a*", "a*$", "(?:^a|b*)"])
def test_nullable_pattern_uses_unconstrained_raw_string(pattern):
    compiled = compile_tag({"type": "string", "pattern": pattern}, roundtrip=True)
    unconstrained = compile_tag({"type": "string", "pattern": r"[\s\S]*"}, roundtrip=True)
    for text in ["", "abc", "b\n", "消耗🙂"]:
        assert accepts(compiled, PREFIX + list(text.encode()) + SUFFIX)
    # Check the compiled raw-string rule, not just equivalent acceptance.
    assert str(compiled.grammar) == str(unconstrained.grammar)


@pytest.mark.parametrize("pattern", ["a*|[z-a]", "a*|(?=z)", "a*|^("])
def test_nullable_pattern_does_not_hide_invalid_or_unsupported_alternative(pattern):
    with pytest.raises(RuntimeError):
        compile_tag({"type": "string", "pattern": pattern})


def test_masks_accept_rollback_and_close_branch():
    compiled = compile_tag({"type": "string", "minLength": 2, "maxLength": 3}, roundtrip=True)
    matcher = xgr.GrammarMatcher(compiled, max_rollback_tokens=2048)
    mask = xgr.allocate_token_bitmask(1, len(VOCAB))
    for t in PREFIX + list("你好".encode()) + SUFFIX:
        matcher.fill_next_token_bitmask(mask)
        for token in range(len(VOCAB)):
            allowed = bool((int(mask[0, token // 32]) >> (token % 32)) & 1)
            accepted = matcher.accept_token(token)
            if accepted:
                matcher.rollback(1)
            assert accepted == allowed, token
        assert matcher.accept_token(t)
    assert matcher.is_completed()
    assert matcher.accept_token(256)  # EOS is still allowed at grammar completion.
    matcher.rollback(1)
    assert matcher.is_completed()


def test_bounded_raw_mask_with_multi_byte_tokens_and_fork():
    extra_tokens = [
        b"ab",
        b"abc",
        b"abcd",
        b"<|close|>argument<|sep|>",
        "你好".encode(),
        b"\xe4\xbd",
        b"\xa0a",
        b"\x80",
        b"ab",
    ]
    vocab = VOCAB + extra_tokens
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[256])
    compiled = xgr.GrammarCompiler(info).compile_structural_tag(
        tag({"type": "string", "minLength": 2, "maxLength": 3})
    )
    compiled = xgr.CompiledGrammar.deserialize_json(compiled.serialize_json(), info)
    matcher = xgr.GrammarMatcher(compiled)
    mask = xgr.allocate_token_bitmask(1, len(vocab))

    def verify(m):
        m.fill_next_token_bitmask(mask)
        for token in range(len(vocab)):
            allowed = bool((int(mask[0, token // 32]) >> (token % 32)) & 1)
            accepted = m.accept_token(token)
            if accepted:
                m.rollback(1)
            assert allowed == accepted, token

    for token in PREFIX:
        assert matcher.accept_token(token)
    verify(matcher)
    fork = matcher.fork()
    assert matcher.accept_token(len(VOCAB) + 5)  # In the middle of a Unicode character.
    verify(matcher)
    assert matcher.accept_token(len(VOCAB) + 6)  # Finish it, then emit ASCII.
    verify(matcher)
    assert matcher.accept_token(ord("b"))  # Exactly at the maximum.
    verify(matcher)
    matcher.rollback(3)
    verify(matcher)
    verify(fork)


@pytest.mark.parametrize("restore", [None, "json", "compact"])
def test_large_bounded_raw_mask_counted_interior_and_boundary(restore):
    extra = [
        b"abc",
        b"abcd",
        b"<|close|>",
        b"<|close|>argument<|sep|>",
        "你好".encode(),
        b"\xe4\xbd",
        b"\xa0a",
        b"\x80",
        b"b" * 256,
    ]
    vocab = VOCAB + extra
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[256])
    compiled = xgr.GrammarCompiler(info).compile_structural_tag(
        tag({"type": "string", "minLength": 2, "maxLength": 140})
    )
    assert "_counted" in str(compiled.grammar)
    if restore == "json":
        compiled = xgr.CompiledGrammar.deserialize_json(compiled.serialize_json(), info)
    elif restore == "compact":
        compiled = xgr.CompiledGrammar.deserialize_compact(
            compiled.serialize_compact(16 << 20), info, 32 << 20
        )
    matcher = xgr.GrammarMatcher(compiled, max_rollback_tokens=8)
    mask = xgr.allocate_token_bitmask(1, len(vocab))

    def verify(m):
        m.fill_next_token_bitmask(mask)
        for token in range(len(vocab)):
            allowed = bool((int(mask[0, token // 32]) >> (token % 32)) & 1)
            accepted = m.accept_token(token)
            if accepted:
                m.rollback(1)
            assert allowed == accepted, token

    for token in PREFIX:
        assert matcher.accept_token(token)
    verify(matcher)
    assert not matcher.accept_token(CLOSE)
    assert matcher.accept_token(len(VOCAB) + 4)  # Two Unicode codepoints meet the lower bound.
    verify(matcher)
    assert matcher.accept_token(CLOSE)
    matcher.rollback(1)
    assert matcher.accept_token(len(VOCAB) + 2)  # Same bytes, but ordinary string data.
    for _ in range(120):
        assert matcher.accept_token(ord("a"))
    verify(matcher)
    fork = matcher.fork()
    assert matcher.accept_token(len(VOCAB) + 5)  # Start a split UTF-8 codepoint.
    verify(matcher)
    assert matcher.accept_token(len(VOCAB) + 6)  # Finish that codepoint and add one ASCII char.
    verify(matcher)
    for _ in range(7):
        assert matcher.accept_token(ord("a"))
    verify(matcher)
    assert not matcher.accept_token(ord("a"))
    for token in SUFFIX:
        assert matcher.accept_token(token)
    assert matcher.is_completed()
    verify(fork)


def test_large_bounded_raw_replays_tokens_that_cross_into_a_byte_suffix():
    extra = [b"aEND", b"END", b"EN", b"D", b"aa", b"aaa"]
    vocab = VOCAB + extra
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[256])
    raw_then_literal = StructuralTag(
        atomic_token_ranges=[("[BOS]", "[PAD]")],
        format=SequenceFormat(
            elements=[
                TokenFormat(token="<|open|>"),
                JSONSchemaFormat(
                    json_schema={"type": "string", "minLength": 130, "maxLength": 132},
                    style="kimi_k3_string",
                ),
                ConstStringFormat(value="END"),
                TokenFormat(token="<|sep|>"),
            ]
        ),
    )
    compiled = xgr.GrammarCompiler(info).compile_structural_tag(raw_then_literal)
    matcher = xgr.GrammarMatcher(compiled)
    mask = xgr.allocate_token_bitmask(1, len(vocab))
    assert matcher.accept_token(OPEN)
    for n in range(133):
        if n in (0, 120, 129, 130, 131, 132):
            matcher.fill_next_token_bitmask(mask)
            for token in range(len(vocab)):
                allowed = bool((int(mask[0, token // 32]) >> (token % 32)) & 1)
                accepted = matcher.accept_token(token)
                if accepted:
                    matcher.rollback(1)
                assert allowed == accepted, (n, token)
        if n < 132:
            assert matcher.accept_token(ord("a"))
    assert not matcher.accept_token(len(VOCAB))  # Cannot consume a 133rd raw character.
    matcher.rollback(1)
    assert matcher.accept_token(len(VOCAB))  # One raw character, followed by the entire suffix.
    assert matcher.accept_token(SEP)
    assert matcher.is_completed()


@pytest.mark.parametrize("roundtrip", [False, True])
def test_nested_bounded_string_mask_matches_exact_acceptance(roundtrip):
    extra = [
        b"abc",
        b"abcd",
        b'"}]',
        b'a"}]',
        b'":"',
        b'\\"',
        "你好".encode(),
        b"\xe4\xbd",
        b"\xa0a",
    ]
    vocab = VOCAB + extra
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[256])
    schema = {
        "type": "array",
        "maxItems": 3,
        "items": {
            "type": "object",
            "additionalProperties": False,
            "properties": {"label": {"type": "string", "minLength": 1, "maxLength": 3}},
            "required": ["label"],
        },
    }
    compiled = xgr.GrammarCompiler(info, max_threads=2).compile_structural_tag(
        tag(schema, style="json")
    )
    if roundtrip:
        compiled = xgr.CompiledGrammar.deserialize_json(compiled.serialize_json(), info)

    matcher = xgr.GrammarMatcher(compiled)
    mask = xgr.allocate_token_bitmask(1, len(vocab))

    def verify(m):
        m.fill_next_token_bitmask(mask)
        for token in range(len(vocab)):
            allowed = bool((int(mask[0, token // 32]) >> (token % 32)) & 1)
            accepted = m.accept_token(token)
            if accepted:
                m.rollback(1)
            assert allowed == accepted, token

    for token in PREFIX + list(b'[{"label'):
        assert matcher.accept_token(token)
    verify(matcher)
    assert matcher.accept_token(len(VOCAB) + 4)  # Cross into the string in one token.
    verify(matcher)
    assert not matcher.accept_token(len(VOCAB) + 2)  # Still below minLength.
    assert not matcher.accept_token(len(VOCAB) + 1)  # Would exceed maxLength.
    fork = matcher.fork()
    assert matcher.accept_token(len(VOCAB) + 7)  # Start a split UTF-8 character.
    verify(matcher)
    assert matcher.accept_token(len(VOCAB) + 8)  # Complete it and append ASCII.
    verify(matcher)
    assert matcher.accept_token(ord("b"))  # Exactly at maxLength.
    verify(matcher)
    assert not matcher.accept_token(len(VOCAB) + 3)  # Cannot add a character and exit.
    assert matcher.accept_token(len(VOCAB) + 2)  # Can exit directly.
    matcher.rollback(4)
    verify(matcher)
    verify(fork)
    assert fork.accept_token(len(VOCAB) + 3)  # Minimum satisfied inside the same token.
    for token in SUFFIX:
        assert fork.accept_token(token)
    assert fork.is_completed()


def test_no_control_bypass_through_any_tokens():
    payload = {
        "type": "structural_tag",
        "atomic_token_ranges": [["[BOS]", "[PAD]"]],
        "format": {
            "type": "sequence",
            "elements": [{"type": "any_tokens"}, {"type": "token", "token": "<|close|>"}],
        },
    }
    compiled = xgr.GrammarCompiler(INFO).compile_structural_tag(payload)
    assert accepts(compiled, list(b"<|open|>") + [CLOSE])
    assert not accepts(compiled, [OPEN, CLOSE])


def test_policy_opt_in_only():
    compiler = xgr.GrammarCompiler(INFO)
    grammar = compiler.compile_grammar("root ::= [^]*")
    assert accepts(grammar, [OPEN, CLOSE, SEP])
