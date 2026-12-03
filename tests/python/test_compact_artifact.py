"""Parity and bound checks for the native tokenizer IPC codec."""

import pytest
import torch

import xgrammar as xgr
from xgrammar.compiler import _DESERIALIZE_COMPACT, _SERIALIZE_COMPACT


@pytest.mark.parametrize("source,path", [(r"[ab]+c", "abc"), (r"a(b|c)*", "abb")])
def test_compact_masks_match_compiled_masks(source, path):
    vocab = [b"a", b"b", b"c", b"d", b"<eos>"]
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[4])
    cg = xgr.GrammarCompiler(info).compile_regex(source)
    data = cg.serialize_compact(1 << 20)
    restored = xgr.CompiledGrammar.deserialize_compact(data, info, 1 << 20)
    assert cg.grammar.serialize_json() == restored.grammar.serialize_json()
    assert _SERIALIZE_COMPACT.release_gil and _DESERIALIZE_COMPACT.release_gil
    original_matcher = xgr.GrammarMatcher(cg)
    restored_matcher = xgr.GrammarMatcher(restored)
    a = xgr.allocate_token_bitmask(1, len(vocab))
    b = xgr.allocate_token_bitmask(1, len(vocab))
    for token in [vocab.index(c.encode()) for c in path] + [4]:
        original_matcher.fill_next_token_bitmask(a)
        restored_matcher.fill_next_token_bitmask(b)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        assert original_matcher.accept_token(token)
        assert restored_matcher.accept_token(token)
    assert original_matcher.is_terminated() and restored_matcher.is_terminated()

    assert cg.serialize_compact(len(data) - 1) == b""
    for damaged, limit in [(data[:-1], 1 << 20), (data + b"extra", 1 << 20), (data, 1)]:
        with pytest.raises(xgr.DeserializeFormatError):
            xgr.CompiledGrammar.deserialize_compact(damaged, info, limit)
    different_info = xgr.TokenizerInfo([b"a", b"b", b"<eos>"], stop_token_ids=[2])
    with pytest.raises(xgr.DeserializeFormatError):
        xgr.CompiledGrammar.deserialize_compact(data, different_info, 1 << 20)


def test_compact_preserves_dense_mask():
    # Both partitions exceed the dense-bitset threshold (1000 tokens).
    vocab = [f"{c}{i:04d}".encode() for c in ("a", "b") for i in range(1500)] + [b"<eos>"]
    eos = len(vocab) - 1
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[eos])
    compiled = xgr.GrammarCompiler(info).compile_regex(r"a[0-9]{4}")
    artifact = compiled.serialize_compact(1 << 20)
    restored = xgr.CompiledGrammar.deserialize_compact(artifact, info, 1 << 20)
    mask = xgr.allocate_token_bitmask(1, len(vocab))
    reference = mask.clone()
    before, after = xgr.GrammarMatcher(compiled), xgr.GrammarMatcher(restored)
    before.fill_next_token_bitmask(reference)
    after.fill_next_token_bitmask(mask)
    torch.testing.assert_close(reference, mask, atol=0, rtol=0)
    assert not after.accept_token(1500)
    assert after.accept_token(0) and after.accept_token(eos) and after.is_terminated()


def test_compact_matches_repetition_budget_and_atomic_rules():
    vocab = [b"a", b"aa", b"aaa", b"b", b"<eos>"]
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[4])
    compiled = xgr.GrammarCompiler(info).compile_grammar('root ::= "a"{2,4} Token(3)')
    artifact = compiled.serialize_compact(1 << 20)
    assert artifact.startswith(b"XGCompiled\x03")
    with pytest.raises(xgr.DeserializeFormatError):
        xgr.CompiledGrammar.deserialize_compact(
            artifact.replace(b"XGCompiled\x03", b"XGCompiled\x02", 1), info, 1 << 20
        )
    restored = xgr.CompiledGrammar.deserialize_compact(artifact, info, 1 << 20)
    a, b = (xgr.GrammarMatcher(ctx) for ctx in (compiled, restored))
    for token in (1, 0, 3, 4):
        masks = [xgr.allocate_token_bitmask(1, len(vocab)) for _ in range(2)]
        for matcher, mask in zip((a, b), masks):
            matcher.fill_next_token_bitmask(mask)
            assert matcher.accept_token(token)
        assert masks[0].equal(masks[1])
    assert a.is_terminated() and b.is_terminated()


def test_compact_does_not_materialize_jit():
    info = xgr.TokenizerInfo([b"a", b"b", b"<eos>"], stop_token_ids=[2])
    compiled = xgr.GrammarCompiler(info, enable_dynamic_compilation=True).compile_regex("a+b")
    before = compiled.memory_size_bytes
    assert compiled.serialize_compact(1 << 20) == b""
    assert compiled.memory_size_bytes == before
