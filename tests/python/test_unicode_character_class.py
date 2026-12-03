import pytest

import xgrammar as xgr


def _assert_class(pattern, allowed, rejected):
    vocab = [*allowed, *rejected, b"</s>"]
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[len(vocab) - 1])
    compiler = xgr.GrammarCompiler(info, max_threads=1)
    matcher = xgr.GrammarMatcher(compiler.compile_regex(pattern))
    mask = xgr.allocate_token_bitmask(1, len(vocab))
    matcher.fill_next_token_bitmask(mask)
    for idx, token in enumerate(vocab[:-1]):
        expected = idx < len(allowed)
        assert bool(int(mask[0, 0]) & (1 << idx)) == expected, token
        trial = matcher.fork()
        assert trial.accept_token(idx) == expected, token
        if expected:
            assert trial.is_completed(), token


def test_three_byte_range_upper_tail():
    _assert_class("[一-龥]", ["一", "道", "部", "金", "龥"], ["a", "龦", "🧠"])


def test_negated_non_ascii_character_and_overlapping_ranges():
    _assert_class("[^你]", ["a", "好", "🧠", "\x60"], ["你"])
    _assert_class("[^β-δa-zα-γ]", ["ε", "你", "A"], ["β", "δ", "a", "z"])


@pytest.mark.parametrize("pattern", [r"[\x00-\U0010ffff]", r"[^x]"])
def test_range_rejects_overlong_and_out_of_range_utf8(pattern):
    _assert_class(
        pattern,
        ["a", "\u007f", "\u0080", "\u07ff", "\u0800", "\uffff", "\U00010000", "\U0010ffff"],
        [
            b"\xc0\x80",
            b"\xc1\xbf",
            b"\xe0\x80\x80",
            b"\xf0\x80\x80\x80",
            b"\xf4\x90\x80\x80",
            b"\xf5\x80\x80\x80",
        ],
    )


def test_full_complement_is_empty_but_star_is_nullable():
    info = xgr.TokenizerInfo(["a", "你", "x", "</s>"], stop_token_ids=[3])
    compiler = xgr.GrammarCompiler(info, max_threads=1)
    for suffix in ("", "*"):
        pattern = r"[^\x00-\U0010ffff]" + suffix + "x"
        matcher = xgr.GrammarMatcher(compiler.compile_regex(pattern))
        assert not matcher.fork().accept_token(0)
        assert not matcher.fork().accept_token(1)
        assert matcher.accept_token(2) == bool(suffix)
        assert matcher.is_completed() == bool(suffix)
