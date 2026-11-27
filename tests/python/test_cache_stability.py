import json

import pytest

import xgrammar as xgr


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "grammar,left,right,prefix,probes",
    [
        (
            'root ::= "x" item "!"\nitem ::= @\n',
            "[0-3]",
            "[1-t]",
            "x",
            [b"0", b"1", b"3", b"t", b"X", b"x", b"!"],
        ),
        (
            'root ::= "(" item ")"\nitem ::= "\\"" [^"\\\\\\r\\n]@ "\\""\n',
            "{0,64}",
            "{1,129}",
            "(",
            [b'"', b'""', b'"a"', b"a", b")"],
        ),
        (
            'root ::= "(" item [0-9a-z] ")" | "(" item "y" ")"\nitem ::= ("x" | "yy") (=@)\n',
            "[0-3]",
            "[1-t]",
            "(",
            [b"x0", b"x1", b"xa", b"xt", b"x", b"y", b"yy", b"yy0", b"yyt"],
        ),
        (
            'root ::= "(" item ")"\nitem ::= part | @ part | "x0y"\npart ::= "a" | "yy" | "a" part\n',
            '"x"',
            '"x0"',
            "(",
            [b"xa", b"x0a", b"x0y", b"xy", b"x", b"x0", b"a", b"aa"],
        ),
        (
            'root ::= "(" item @ ")"\nitem ::= "q" (=@)\n',
            '"x" [c-d]',
            r'"x\x01\x00\x63\x64"',
            "(",
            [b"qx\x01", b"qxc", b"qxd", b"q", b"qx"],
        ),
        (
            'root ::= "(" item z ")"\nitem ::= "q" (=z)\n'
            'v ::= "[" w "]" | @\nw ::= v | "{" z "}"\nz ::= w | "b"\n',
            '"a"',
            '"0"',
            "(",
            [b"qa", b"q0", b"q", b"qb", b"q[", b"q{"],
        ),
        (
            'root ::= "(" item ")"\nitem ::= z | "qx"\n'
            'v ::= "q" w "]" | @\nw ::= v | "{" z "}"\nz ::= w | "b"\n',
            '"a"',
            '"0"',
            "(",
            [b"q0", b"qa", b"qx", b"a", b"0", b"q", b"0]"],
        ),
        (
            'root ::= "(" item ")"\nitem ::= x "b" | "aq" item | "az"\n'
            'x ::= item "c" | y\ny ::= x "d" | @\n',
            '"a"',
            '"0"',
            "(aq",
            [b"0", b"a", b"0b", b"ab", b"z", b"d", b")"],
        ),
    ],
    ids=[
        "char-range",
        "repeat-bounds",
        "lookahead-range",
        "rule-edge-source",
        "lookahead-expr-boundary",
        "lookahead-partial-ref",
        "partial-start-state",
        "partial-self-ref",
    ],
)
def test_cross_grammar_mask_keys(grammar, left, right, prefix, probes, reverse):
    vocab = [*probes, b"</s>"]
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[len(probes)])
    shared = xgr.GrammarCompiler(info, max_threads=1)
    uncached = xgr.GrammarCompiler(info, max_threads=1, cache_enabled=False)
    masks_by_grammar = []

    def mask_bits(matcher):
        mask = xgr.allocate_token_bitmask(1, len(vocab))
        matcher.fill_next_token_bitmask(mask)
        return tuple(bool(int(mask[0, 0]) & (1 << i)) for i in range(len(vocab)))

    for value in reversed((left, right)) if reverse else (left, right):
        ebnf = grammar.replace("@", value)
        cached = xgr.GrammarMatcher(shared.compile_grammar(ebnf))
        fresh = xgr.GrammarMatcher(uncached.compile_grammar(ebnf))
        assert cached.accept_string(prefix)
        assert fresh.accept_string(prefix)
        expected = mask_bits(fresh)
        assert mask_bits(cached) == expected
        fresh_accept = tuple(fresh.fork().accept_token(i) for i in range(len(vocab)))
        assert tuple(cached.fork().accept_token(i) for i in range(len(vocab))) == fresh_accept
        # Explicit lookahead hints can narrow masks without changing accept_token.
        if "(=" not in grammar:
            assert expected == fresh_accept
        masks_by_grammar.append(expected)
    assert masks_by_grammar[0] != masks_by_grammar[1]


def _object(properties, required=None):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else required,
        "additionalProperties": False,
    }


def _accepts(compiled, value):
    matcher = xgr.GrammarMatcher(compiled)
    return matcher.accept_string(json.dumps(value, separators=(",", ":"))) and matcher.is_completed()


@pytest.mark.parametrize(
    "left,right,p,q,bad_q",
    [
        (
            {"const": {"default": "a"}},
            {"const": {"default": "b"}},
            {"default": "a"},
            {"default": "b"},
            {"default": "a"},
        ),
        (
            {"enum": [{"description": "a"}, {"description": "aa"}]},
            {"enum": [{"description": "b"}, {"description": "bb"}]},
            {"description": "aa"},
            {"description": "bb"},
            {"description": "a"},
        ),
        (
            _object({"default": {"type": "integer"}}),
            _object({"default": {"type": "string"}}),
            {"default": 1},
            {"default": "abc"},
            {"default": 2},
        ),
        (
            {"const": {"a": 0, "b": 1}},
            {"const": {'a":0,"b': 1}},
            {"a": 0, "b": 1},
            {'a":0,"b': 1},
            {"a": 0, "b": 1},
        ),
        (
            _object({"a": {"const": 0}, "b": {"const": 1}}, ["a", "b"]),
            _object({"b": {"const": 1}, "a": {"const": 0}}, ["a", "b"]),
            {"a": 0, "b": 1},
            {"b": 1, "a": 0},
            {"a": 0, "b": 1},
        ),
        (
            {"pattern": "^x$"},
            {
                "type": "object",
                "propertyNames": {"pattern": "^x$"},
                "additionalProperties": True,
            },
            7,
            {"x": 1},
            {"y": 1},
        ),
    ],
    ids=["const", "enum", "property-name", "escaped-key", "property-order", "implicit-type"],
)
def test_json_schema_conversion_cache_keys(left, right, p, q, bad_q):
    info = xgr.TokenizerInfo([bytes([i]) for i in range(256)] + [b"</s>"], stop_token_ids=[256])
    # Disable the compiler cache here: the collisions are inside conversion of one schema.
    compiler = xgr.GrammarCompiler(info, cache_enabled=False, max_threads=1)
    compiled = compiler.compile_json_schema(_object({"p": left, "q": right}))
    assert _accepts(compiled, {"p": p, "q": q})
    assert not _accepts(compiled, {"p": p, "q": bad_q})
