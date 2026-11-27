#include <gtest/gtest.h>

#include <variant>
#include <vector>

#include "compiled_grammar_impl.h"
#include "xgrammar/compiler.h"

namespace {

const xgrammar::DynamicBitset* FindBodyStartMask(const xgrammar::CompiledGrammar& compiled) {
  for (const auto& entry : compiled->adaptive_token_mask_cache) {
    const auto& state = entry.first;
    const auto& grammar = compiled->grammar;
    if (grammar->GetRule(state.rule_id).max_chars < 0) continue;
    const auto& fsm = grammar->per_rule_fsms[state.rule_id];
    if (fsm && state.element_id == fsm->GetFsm().GetStart()) {
      if (auto mask = compiled->GetInRuleTokenMask(state)) return mask;
    }
  }
  return nullptr;
}

}  // namespace

TEST(JsonStringBodyMask, PositiveLowerBoundGetsDerivedProof) {
  xgrammar::TokenizerInfo info({"a", "\xe4\xb8", "\xad", "\"", "a\"}", "\\n", "</s>"});
  xgrammar::GrammarCompiler compiler(info, 1, false);
  auto check = [](const xgrammar::CompiledGrammar& context) {
    const auto* mask = FindBodyStartMask(context);
    ASSERT_NE(mask, nullptr);
    EXPECT_TRUE((*mask)[0]);   // ASCII stays inside the body.
    EXPECT_TRUE((*mask)[1]);   // A partial UTF-8 prefix stays in the body too.
    EXPECT_FALSE((*mask)[2]);  // A continuation byte cannot start at this state.
    EXPECT_FALSE((*mask)[3]);
    EXPECT_FALSE((*mask)[4]);  // Closes the string and crosses into the parent.
    EXPECT_FALSE((*mask)[5]);
  };
  for (const auto* schema : {
           R"({"type":"string","minLength":3,"maxLength":8})",
           R"({"type":"string","minLength":3})",
       }) {
    auto compiled = compiler.CompileJSONSchema(schema);
    ASSERT_TRUE(compiled->grammar->atomic_token_ids.empty());
    check(compiled);
    auto restored = xgrammar::CompiledGrammar::DeserializeJSON(compiled.SerializeJSON(), info);
    ASSERT_TRUE(std::holds_alternative<xgrammar::CompiledGrammar>(restored));
    auto decoded = std::get<xgrammar::CompiledGrammar>(restored);
    EXPECT_EQ(decoded.SerializeJSON(), compiled.SerializeJSON());
    check(decoded);
  }
}

TEST(JsonStringBodyMask, SkipsOtherRuleShapes) {
  xgrammar::TokenizerInfo info({"a", "b", "\"", "</s>"});
  xgrammar::GrammarCompiler compiler(info, 1, false);
  for (const auto* schema : {
           R"({"type":"string"})",
           R"({"type":"string","maxLength":8})",
           R"({"type":"string","minLength":3,"maxLength":8,"pattern":"a+"})",
       }) {
    EXPECT_EQ(FindBodyStartMask(compiler.CompileJSONSchema(schema)), nullptr) << schema;
  }
  EXPECT_EQ(
      FindBodyStartMask(compiler.CompileGrammar("root[min_chars=3,max_chars=8] ::= [^a]*")),
      nullptr
  );
}
