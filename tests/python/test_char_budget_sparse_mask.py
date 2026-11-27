import json

import pytest
import torch

import xgrammar as xgr


@pytest.mark.parametrize("round_trip", [False, True])
def test_sparse_budget_mask_exact_replay(round_trip):
    vocab = [
        b"<", b">!", b"a", b"aa", b"aaa", b"a>!", b"aa>!", b"aaa>!",
        "中".encode(), "中>!".encode(), b"\xe4\xb8", b"\xad", b"\xada",
        b"\xada>!", b">", b"!", b"</s>", b"",
        *[f"unused-{i:03}".encode() for i in range(64)],
    ]
    stop_id = vocab.index(b"</s>")
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[stop_id])
    compiler = xgr.GrammarCompiler(info, max_threads=1)
    grammar = 'root ::= "<" bounded ">!"\nbounded[min_chars=1,max_chars=2] ::= [a中]*'
    compiled = compiler.compile_grammar(grammar)
    artifact = compiled.serialize_json()
    data = json.loads(artifact)
    rule_id = next(i for i, rule in enumerate(data["grammar"]["rules"]) if rule[0] == "bounded")
    assert any(
        state[0] == rule_id and mask["store_type"] == 0
        and mask["accepted_indices"] and mask["uncertain_indices"]
        for state, mask in data["adaptive_token_mask_cache"]
    ), "test must exercise a sparse mask with cross-rule candidates"
    if round_trip:
        info = xgr.TokenizerInfo.deserialize_json(info.serialize_json())
        compiled = xgr.CompiledGrammar.deserialize_json(artifact, info)
        assert compiled.serialize_json() == artifact
    matcher = xgr.GrammarMatcher(compiled)
    mask = xgr.allocate_token_bitmask(1, len(vocab))

    def check(state, allowed, blocked):
        state.fill_next_token_bitmask(mask)
        for token in range(len(vocab)):
            bit = bool(int(mask[0, token // 32]) & (1 << (token % 32)))
            assert bit == state.fork().accept_token(token), vocab[token]
        for token in allowed:
            idx = vocab.index(token)
            assert bool(int(mask[0, idx // 32]) & (1 << (idx % 32))), token
        for token in blocked:
            idx = vocab.index(token)
            assert not int(mask[0, idx // 32]) & (1 << (idx % 32)), token
        saved = mask.clone()
        state.fill_next_token_bitmask(mask)
        assert torch.equal(saved, mask)

    assert matcher.accept_token(vocab.index(b"<"))
    check(matcher, [b"a>!", b"aa>!", b"\xe4\xb8"], [b">!", b"aaa>!"])
    original = mask.clone()
    fork = matcher.fork()
    assert matcher.accept_token(vocab.index(b"\xe4\xb8"))
    check(matcher, [b"\xad", b"\xada", b"\xada>!"], [b"a", b">!"])
    assert matcher.accept_token(vocab.index(b"\xada"))
    check(matcher, [b">!"], [b"a", b"a>!"])
    assert matcher.accept_token(vocab.index(b">!"))
    assert matcher.is_completed()
    matcher.rollback(3)
    for state in (matcher, fork):
        state.fill_next_token_bitmask(mask)
        assert torch.equal(original, mask)
