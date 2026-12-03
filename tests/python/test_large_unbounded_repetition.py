"""Regression coverage for the legacy expansion of a large unbounded repeat."""

import pytest
import torch

import xgrammar as xgr


def _tokenizer_info():
    vocab = [bytes([i]) for i in range(256)] + ["中".encode(), "🙂".encode(), b"aaaa", b"<eos>"]
    return xgr.TokenizerInfo(vocab, stop_token_ids=[len(vocab) - 1])


def _compile(grammar):
    return xgr.GrammarCompiler(_tokenizer_info(), max_threads=1).compile_grammar(grammar)


@pytest.mark.parametrize("minimum", [128, 129, 200, 513])
@pytest.mark.parametrize(
    "expr,unit",
    [('"a"', "a"), ("[a中🙂]", "中"), ('("ab" | "c")', "ab")],
)
def test_required_prefix_preserves_language(minimum, expr, unit):
    compiled = _compile(f'root ::= "<" {expr}{{{minimum},}} ">"')
    for count in (minimum - 1, minimum, minimum + 1, minimum + 300):
        matcher = xgr.GrammarMatcher(compiled)
        assert matcher.accept_string("<" + unit * count + ">") == (count >= minimum)
        assert matcher.is_completed() == (count >= minimum)


def test_nullable_repetition_still_accepts_an_empty_prefix():
    compiled = _compile('root ::= ("a" | ""){200,} "!"')
    for text in ("!", "a!", "a" * 240 + "!"):
        matcher = xgr.GrammarMatcher(compiled)
        assert matcher.accept_string(text)
        assert matcher.is_completed()


@pytest.mark.parametrize("cache_enabled", [False, True])
def test_unbounded_mask_matches_explicit_suffix_and_rolls_back(cache_enabled):
    info = _tokenizer_info()
    compiler = xgr.GrammarCompiler(info, max_threads=1, cache_enabled=cache_enabled)
    repeated = compiler.compile_grammar('root ::= "<" [a中🙂]{200,} ">"')
    oracle = compiler.compile_grammar('root ::= "<" [a中🙂]{200} [a中🙂]* ">"')
    restored = xgr.CompiledGrammar.deserialize_compact(
        repeated.serialize_compact(1 << 20), info, 1 << 20
    )
    for count in (199, 200, 201, 768):
        matchers = [xgr.GrammarMatcher(g) for g in (repeated, restored, oracle)]
        masks = [xgr.allocate_token_bitmask(1, info.vocab_size) for _ in matchers]
        for matcher in matchers:
            assert matcher.accept_string("<" + "a" * count)
        if count == 768:
            # The legacy leading star keeps roughly 128 required-prefix states live here.
            assert matchers[0]._debug_print_internal_state().count("ParserState(") <= 4

        def check_masks():
            for matcher, mask in zip(matchers, masks):
                matcher.fill_next_token_bitmask(mask)
            assert all(masks[0].equal(mask) for mask in masks[1:])

        check_masks()
        initial = masks[0].clone()
        tokens = [*"中".encode(), 257, 258]
        for token in tokens:
            for matcher in matchers:
                assert matcher.accept_token(token)
            check_masks()
        for matcher in matchers:
            matcher.rollback(len(tokens))
        check_masks()
        assert torch.equal(masks[0], initial)
        for matcher in matchers:
            assert matcher.accept_token(ord(">")) == (count >= 200)


@pytest.mark.parametrize(
    "grammar",
    [
        'root[capture] ::= [ab]{200,} "!"',
        'root[max_chars=900] ::= [ab]{200,} "!"',
        'root[max_tokens=900] ::= [ab]{200,} "!"',
        'root[temperature=0.25] ::= [ab]{200,} "!"',
        'root ::= [ab]{200,} tail\ntail[lazy] ::= "!" | "!!"',
    ],
)
def test_observable_rules_keep_the_legacy_order(grammar):
    compiled = _compile(grammar)
    assert any("::= (([ab]*" in line for line in str(compiled.grammar).splitlines())
    matcher = xgr.GrammarMatcher(compiled)
    assert matcher.accept_string("a" * 500 + "!")
    assert matcher.is_completed()
