/*!
 *  Copyright (c) 2025 by Contributors
 * \file xgrammar/compiled_grammar.cc
 */

#include <xgrammar/compiler.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <map>

#include "compiled_grammar_impl.h"
#include "support/json_serializer.h"
#include "testing.h"
#include "tokenizer_info_impl.h"
#include "xgrammar/exception.h"

namespace xgrammar {

/******************* AdaptiveTokenMask *******************/

AdaptiveTokenMask::AdaptiveTokenMask(
    size_t vocab_size,
    const std::vector<std::pair<int32_t, std::string>>& sorted_decoded_vocab,
    const std::vector<int32_t>& accepted_indices,
    const std::vector<int32_t>& rejected_indices,
    const std::vector<int32_t>& uncertain_indices
) {
  auto size_acc = accepted_indices.size();
  auto size_rej = rejected_indices.size();

  store_type = size_acc >= USE_BITSET_THRESHOLD && size_rej >= USE_BITSET_THRESHOLD
                   ? StoreType::kAcceptedBitset
               : size_acc < size_rej ? StoreType::kAccepted
                                     : StoreType::kRejected;

  if (store_type == StoreType::kAcceptedBitset) {
    accepted_bitset = DynamicBitset(vocab_size);
    for (auto idx : accepted_indices) {
      accepted_bitset.Set(sorted_decoded_vocab[idx].first, true);
    }
  } else if (store_type == StoreType::kAccepted) {
    this->accepted_indices = accepted_indices;
  } else {
    this->rejected_indices = rejected_indices;
  }

  this->uncertain_indices = uncertain_indices;
}

AdaptiveTokenMask::AdaptiveTokenMask(
    size_t vocab_size,
    const std::vector<std::pair<int32_t, std::string>>& sorted_decoded_vocab,
    const std::vector<int32_t>& accepted_indices,
    const std::vector<int32_t>& uncertain_indices
) {
  auto size_acc = accepted_indices.size();

  store_type = size_acc >= USE_BITSET_THRESHOLD ? StoreType::kAcceptedBitset : StoreType::kAccepted;

  if (store_type == StoreType::kAcceptedBitset) {
    accepted_bitset = DynamicBitset(vocab_size);
    for (auto idx : accepted_indices) {
      accepted_bitset.Set(sorted_decoded_vocab[idx].first, true);
    }
  } else {
    XGRAMMAR_DCHECK(store_type == StoreType::kAccepted);
    this->accepted_indices = accepted_indices;
  }
  this->uncertain_indices = uncertain_indices;
}

std::string AdaptiveTokenMask::Print(const TokenizerInfo& tokenizer_info) const {
  constexpr int kMaxPrintTokens = 100;
  std::stringstream ss;
  const auto& sorted_decoded_vocab = tokenizer_info.GetSortedDecodedVocab();
  std::vector<int32_t> accepted_indices;
  std::vector<int32_t> rejected_indices;
  std::unordered_set<int32_t> uncertain_indices_set(
      uncertain_indices.begin(), uncertain_indices.end()
  );

  accepted_indices.reserve(sorted_decoded_vocab.size());
  rejected_indices.reserve(sorted_decoded_vocab.size());

  if (store_type == StoreType::kAcceptedBitset) {
    for (int i = 0; i < static_cast<int>(sorted_decoded_vocab.size()); ++i) {
      if (uncertain_indices_set.count(i)) {
        continue;
      }
      if (accepted_bitset[sorted_decoded_vocab[i].first]) {
        accepted_indices.push_back(i);
      } else {
        rejected_indices.push_back(i);
      }
    }
  } else if (store_type == StoreType::kAccepted) {
    accepted_indices = this->accepted_indices;
    // Reject indices = [0, sorted_decoded_vocab.size()) \ accepted_indices \ uncertain_indices
    int acc_ptr = 0;
    for (int i = 0; i < static_cast<int>(sorted_decoded_vocab.size()); ++i) {
      while (acc_ptr < static_cast<int>(accepted_indices.size()) && accepted_indices[acc_ptr] < i) {
        ++acc_ptr;
      }
      if (acc_ptr < static_cast<int>(accepted_indices.size()) && accepted_indices[acc_ptr] == i) {
        continue;
      }
      if (uncertain_indices_set.count(i)) {
        continue;
      }
      rejected_indices.push_back(i);
    }
  } else {
    XGRAMMAR_DCHECK(store_type == StoreType::kRejected);
    rejected_indices = this->rejected_indices;
    // Accepted indices = [0, sorted_decoded_vocab.size()) \ rejected_indices \ uncertain_indices
    int rej_ptr = 0;
    for (int i = 0; i < static_cast<int>(sorted_decoded_vocab.size()); ++i) {
      while (rej_ptr < static_cast<int>(rejected_indices.size()) && rejected_indices[rej_ptr] < i) {
        ++rej_ptr;
      }
      if (rej_ptr < static_cast<int>(rejected_indices.size()) && rejected_indices[rej_ptr] == i) {
        continue;
      }
      if (uncertain_indices_set.count(i)) {
        continue;
      }
      accepted_indices.push_back(i);
    }
  }

  std::string storage_type_str = store_type == StoreType::kAcceptedBitset ? "AcceptedBitset"
                                 : store_type == StoreType::kAccepted     ? "Accepted"
                                                                          : "Rejected";

  ss << "AdaptiveTokenMask(num_tokens=" << sorted_decoded_vocab.size()
     << ", accepted_num=" << accepted_indices.size() << ", rejected_num=" << rejected_indices.size()
     << ", uncertain_num=" << uncertain_indices.size() << ", storage_type=" << storage_type_str
     << ",\n";

  // Convert indices to token ids for printing
  std::vector<int32_t> accepted_token_ids;
  std::vector<int32_t> rejected_token_ids;
  std::vector<int32_t> uncertain_token_ids;
  accepted_token_ids.reserve(accepted_indices.size());
  rejected_token_ids.reserve(rejected_indices.size());
  uncertain_token_ids.reserve(uncertain_indices.size());

  for (auto idx : accepted_indices) {
    accepted_token_ids.push_back(sorted_decoded_vocab[idx].first);
  }
  std::sort(accepted_token_ids.begin(), accepted_token_ids.end());
  for (auto idx : rejected_indices) {
    rejected_token_ids.push_back(sorted_decoded_vocab[idx].first);
  }
  std::sort(rejected_token_ids.begin(), rejected_token_ids.end());
  for (auto idx : uncertain_indices) {
    uncertain_token_ids.push_back(sorted_decoded_vocab[idx].first);
  }
  std::sort(uncertain_token_ids.begin(), uncertain_token_ids.end());

  ss << "accepted=" << PrintTokenByIds(accepted_token_ids, tokenizer_info, kMaxPrintTokens)
     << ",\nrejected=" << PrintTokenByIds(rejected_token_ids, tokenizer_info, kMaxPrintTokens)
     << ",\nuncertain=" << PrintTokenByIds(uncertain_token_ids, tokenizer_info, kMaxPrintTokens)
     << "\n)";
  return ss.str();
}

/************** CompiledGrammar::Impl **************/

namespace {

using ByteTransitions = std::vector<std::array<int8_t, 256>>;

bool IsInRuleMaskEligible(const Grammar& grammar, int32_t rule_id, bool has_atomic_tokens) {
  const auto& rule = grammar->GetRule(rule_id);
  // Leave maxLength-only grammars on their existing path. Building the
  // additional layouts for them costs substantially more on a cold compile.
  if (rule.max_chars < 0 || rule.min_chars == 0) return false;
  using GrammarExprType = Grammar::Impl::GrammarExprType;
  auto expr = grammar->GetGrammarExpr(rule.body_expr_id);
  while ((expr.type == GrammarExprType::kChoices || expr.type == GrammarExprType::kSequence) &&
         expr.size() == 1) {
    expr = grammar->GetGrammarExpr(expr[0]);
  }
  if (expr.type != GrammarExprType::kCharacterClassStar || expr.size() == 0 || expr[0] != 1) {
    return false;
  }
  if (has_atomic_tokens) return true;  // Preserve the existing K3 path.

  // Without atomic tokens, only cover the simple finite-budget body emitted
  // by JSONSchemaConverter::GenerateString. Recognize the exclusion set, not
  // its order or the generated rule name.
  constexpr std::array<int32_t, 4> kExcluded = {'"', '\\', '\r', '\n'};
  if (expr.size() != 1 + 2 * kExcluded.size()) return false;
  return std::all_of(kExcluded.begin(), kExcluded.end(), [&](int32_t ch) {
    for (int i = 1; i < static_cast<int>(expr.size()); i += 2) {
      if (expr[i] == ch && expr[i + 1] == ch) return true;
    }
    return false;
  });
}

// Prove the next byte on every exit from this rule must be a quote.
// A token with no quote can then never leave this rule and still be accepted.
bool HasQuoteFollower(const Grammar& grammar, int32_t rule_id) {
  using Expr = Grammar::Impl::GrammarExprType;
  if (rule_id == grammar->GetRootRuleId()) return false;
  bool seen = false;
  auto visit = [&](const auto& self, int32_t expr_id, bool followed_by_quote) -> bool {
    auto expr = grammar->GetGrammarExpr(expr_id);
    if (expr.type == Expr::kRuleRef && expr[0] == rule_id) {
      seen = true;
      return followed_by_quote;
    }
    if ((expr.type == Expr::kRepeat && expr[0] == rule_id) ||
        expr.type == Expr::kTagDispatch || expr.type == Expr::kTokenTagDispatch) {
      return false;
    }
    if (expr.type == Expr::kSequence || expr.type == Expr::kChoices) {
      for (int i = 0; i < static_cast<int>(expr.size()); ++i) {
        bool quote = false;
        if (expr.type == Expr::kSequence && i + 1 < static_cast<int>(expr.size())) {
          auto next = grammar->GetGrammarExpr(expr[i + 1]);
          quote = next.type == Expr::kByteString && next.size() > 0 && next[0] == '"';
        }
        if (!self(self, expr[i], quote)) return false;
      }
    }
    return true;
  };
  for (int i = 0; i < grammar->NumRules(); ++i) {
    const auto& rule = grammar->GetRule(i);
    if (!visit(visit, rule.body_expr_id, false) ||
        (rule.lookahead_assertion_id >= 0 && !visit(visit, rule.lookahead_assertion_id, false))) {
      return false;
    }
  }
  return seen;
}

// Number the reachable nodes from the candidate start so that equivalent
// character rules can share one vocabulary scan and one stored bitset.
ByteTransitions GetInRuleTransitions(const Grammar& grammar, const ParserState& state) {
  constexpr int kMaxLocalStates = 16;
  std::array<int, kMaxLocalStates> states;
  ByteTransitions next;
  next.reserve(kMaxLocalStates);
  const auto& fsm = grammar->per_rule_fsms[state.rule_id].value().GetFsm().GetFsm();
  int count = 1;
  states[0] = state.element_id;
  for (int i = 0; i < count; ++i) {
    auto& row = next.emplace_back();
    row.fill(-1);
    auto edges = fsm.GetEdges(states[i]);
    if (edges.size() == 0) return {};
    for (const auto& edge : edges) {
      if (!edge.IsCharRange() || edge.max > 255 || edge.target < 0 ||
          edge.target >= fsm.NumStates()) {
        return {};
      }
      auto it = std::find(states.begin(), states.begin() + count, edge.target);
      if (it == states.begin() + count) {
        if (count == kMaxLocalStates) return {};
        states[count++] = edge.target;
      }
      const int target = it - states.begin();
      for (int ch = edge.min; ch <= edge.max; ++ch) {
        if (row[ch] >= 0 && row[ch] != target) return {};
        row[ch] = target;
      }
    }
  }
  return next;
}

}  // namespace

void CompiledGrammar::Impl::BuildInRuleTokenMasks() {
  // Derived data stays out of serialized artifacts. Identify eligible rules
  // once and skip the mask-cache traversal when the grammar has none.
  const bool has_atomic_tokens = !grammar->atomic_token_ids.empty();
  std::vector<bool> eligible_rules(grammar->NumRules(), false);
  std::vector<bool> quote_follower(grammar->NumRules(), false);
  bool has_eligible_rule = false;
  for (int32_t i = 0; i < grammar->NumRules(); ++i) {
    if (IsInRuleMaskEligible(grammar, i, has_atomic_tokens)) {
      eligible_rules[i] = true;
      quote_follower[i] = !has_atomic_tokens && HasQuoteFollower(grammar, i);
      has_eligible_rule = true;
    }
  }
  if (!has_eligible_rule) return;
  std::map<ByteTransitions, std::size_t> layouts;
  for (const auto& entry : adaptive_token_mask_cache) {
    const auto& state = entry.first;
    if (state.rule_id < 0 || state.rule_id >= grammar->NumRules() ||
        !eligible_rules[state.rule_id]) {
      continue;
    }
    auto transitions = GetInRuleTransitions(grammar, state);
    if (transitions.empty()) continue;
    auto [it, inserted] = layouts.try_emplace(std::move(transitions), in_rule_masks_.size());
    if (inserted) {
      auto& mask = in_rule_masks_.emplace_back(tokenizer_info.GetVocabSize());
      const auto& next = it->first;
      for (const auto& [token_id, token] : tokenizer_info.GetSortedDecodedVocab()) {
        int cursor = 0;
        for (unsigned char ch : token) {
          cursor = next[cursor][ch];
          if (cursor < 0) break;
        }
        if (cursor >= 0) mask.Set(token_id);
      }
    }
    in_rule_mask_indices_.emplace(state, it->second);
    const auto& adaptive = entry.second;
    using Store = AdaptiveTokenMask::StoreType;
    const auto& interior = in_rule_masks_[it->second];
    constexpr std::size_t kMaxJsonBudgetPlans = 16;
    if (json_budget_plans_.size() >= kMaxJsonBudgetPlans || !quote_follower[state.rule_id] ||
        adaptive.store_type == Store::kAccepted ||
        interior.Count() < tokenizer_info.GetVocabSize() / 4) {
      continue;
    }
    auto& plan = json_budget_plans_[state];
    plan.interior = DynamicBitset(tokenizer_info.GetVocabSize());
    const auto& vocab = tokenizer_info.GetSortedDecodedVocab();
    size_t u = 0, r = 0;
    for (int i = 0; i < static_cast<int>(vocab.size()); ++i) {
      while (u < adaptive.uncertain_indices.size() && adaptive.uncertain_indices[u] < i) ++u;
      while (r < adaptive.rejected_indices.size() && adaptive.rejected_indices[r] < i) ++r;
      const bool uncertain = u < adaptive.uncertain_indices.size() &&
                             adaptive.uncertain_indices[u] == i;
      const auto& [id, token] = vocab[i];
      const bool accepted = adaptive.store_type == Store::kAcceptedBitset
                                ? adaptive.accepted_bitset[id]
                                : !uncertain && (r == adaptive.rejected_indices.size() ||
                                                 adaptive.rejected_indices[r] != i);
      if (accepted && interior[id] && token.find('"') == std::string::npos) {
        plan.interior.Set(id);
      } else if (accepted || uncertain) {
        plan.exact_candidates.emplace_back(i, accepted);
        // If there are many ambiguous tokens, replaying the normal adaptive
        // mask is preferable to holding a second large candidate list.
        if (plan.exact_candidates.size() > vocab.size() / 32) {
          json_budget_plans_.erase(state);
          break;
        }
      }
    }
  }
}

const DynamicBitset* CompiledGrammar::Impl::GetInRuleTokenMask(const ParserState& state) const {
  auto it = in_rule_mask_indices_.find(state);
  return it == in_rule_mask_indices_.end() ? nullptr : &in_rule_masks_[it->second];
}

const CompiledGrammar::Impl::JsonBudgetPlan* CompiledGrammar::Impl::GetJsonBudgetPlan(
    const ParserState& state
) const {
  auto it = json_budget_plans_.find(state);
  return it == json_budget_plans_.end() ? nullptr : &it->second;
}

picojson::value SerializeJSONValue(const CompiledGrammar::Impl& impl) {
  auto result = picojson::object{};
  result["grammar"] = AutoSerializeJSONValue(impl.grammar);
  result["tokenizer_metadata"] = impl.tokenizer_info->DumpMetadataValue();
  result["adaptive_token_mask_cache"] = AutoSerializeJSONValue(impl.adaptive_token_mask_cache);
  return picojson::value(result);
}

std::optional<SerializationError> DeserializeJSONValue(
    CompiledGrammar::Impl* impl,
    const picojson::value& json_value,
    const TokenizerInfo& tokenizer_info
) {
  const auto& type_name = "CompiledGrammar";
  if (!json_value.is<picojson::object>()) {
    return ConstructDeserializeError("Expect an object", type_name);
  }
  const auto& object = json_value.get<picojson::object>();
  if (object.find("grammar") == object.end()) {
    return ConstructDeserializeError("Expect a 'grammar' field", type_name);
  }
  AutoDeserializeJSONValue(&(impl->grammar), object["grammar"], type_name);
  if (object.find("tokenizer_metadata") == object.end()) {
    return ConstructDeserializeError("Expect a 'tokenizer_metadata' field", type_name);
  }
  const auto& tokenizer_metadata = object["tokenizer_metadata"];
  if (auto error = tokenizer_info->CheckMetadataMatch(tokenizer_metadata)) {
    return ConstructDeserializeError(
        std::string("Tokenizer metadata mismatch: ") + error->what(), type_name
    );
  }
  impl->tokenizer_info = tokenizer_info;
  if (object.find("adaptive_token_mask_cache") == object.end()) {
    return ConstructDeserializeError("Expect a 'adaptive_token_mask_cache' field", type_name);
  }
  AutoDeserializeJSONValue(&(impl->adaptive_token_mask_cache), object["adaptive_token_mask_cache"]);
  impl->BuildInRuleTokenMasks();
  return std::nullopt;
}

/************** CompiledGrammar **************/

std::size_t MemorySize(const CompiledGrammar::Impl& impl) {
  return MemorySize(impl.grammar) + MemorySize(impl.adaptive_token_mask_cache) +
         MemorySize(impl.in_rule_mask_indices_) + MemorySize(impl.in_rule_masks_) +
         MemorySize(impl.json_budget_plans_);
}

std::size_t CompiledGrammar::MemorySizeBytes() const { return MemorySize(*pimpl_); }

Grammar CompiledGrammar::GetGrammar() const { return pimpl_->GetGrammar(); }

TokenizerInfo CompiledGrammar::GetTokenizerInfo() const { return pimpl_->GetTokenizerInfo(); }

/*! \brief Return the serialized JSON string of the compiled grammar. */
std::string CompiledGrammar::SerializeJSON() const { return AutoSerializeJSON(*this, true); }

/*! \brief Deserialize a compiled grammar from a JSON string and tokenizer info. */
std::variant<CompiledGrammar, SerializationError> CompiledGrammar::DeserializeJSON(
    const std::string& json_string, const TokenizerInfo& tokenizer_info
) {
  picojson::value json_value;
  if (auto error = picojson::parse(json_value, json_string); !error.empty()) {
    return InvalidJSONError("Failed to parse JSON: " + error);
  }
  if (!json_value.is<picojson::object>()) {
    return DeserializeFormatError("Expect an object");
  }
  const auto& object = json_value.get<picojson::object>();
  if (auto error = SerializeVersion::Check(object)) {
    return error.value();
  }
  auto impl = std::make_shared<CompiledGrammar::Impl>();
  if (auto error = DeserializeJSONValue(impl.get(), json_value, tokenizer_info)) {
    return error.value();
  }
  return CompiledGrammar(std::move(impl));
}

namespace {

constexpr std::string_view kCompactMagic = "XGCompiled\x02";

struct CompactLimit {};
struct InvalidCompact {
  const char* message;
};

bool LittleEndian() {
  const uint32_t one = 1;
  return *reinterpret_cast<const unsigned char*>(&one) == 1;
}

class CompactWriter {
 public:
  explicit CompactWriter(size_t limit) : limit_(limit) {}

  void Append(std::string_view bytes) {
    if (bytes.size() > limit_ - data_.size()) throw CompactLimit{};
    if (!bytes.empty()) data_.append(bytes.data(), bytes.size());
  }

  void U32(uint32_t n) {
    const char bytes[] = {
        static_cast<char>(n), static_cast<char>(n >> 8),
        static_cast<char>(n >> 16), static_cast<char>(n >> 24)
    };
    Append(std::string_view(bytes, sizeof(bytes)));
  }

  void Count(size_t n) {
    if (n > std::numeric_limits<uint32_t>::max()) throw CompactLimit{};
    U32(static_cast<uint32_t>(n));
  }

  template <typename T>
  void Words(const T* data, size_t size) {
    static_assert(sizeof(T) == sizeof(uint32_t));
    if (size == 0) return;
    if (LittleEndian()) {
      Append(std::string_view(reinterpret_cast<const char*>(data), size * sizeof(T)));
    } else {
      for (size_t i = 0; i < size; ++i) U32(static_cast<uint32_t>(data[i]));
    }
  }

  std::string Finish() { return std::move(data_); }

 private:
  size_t limit_;
  std::string data_;
};

class CompactReader {
 public:
  explicit CompactReader(std::string_view data) : data_(data) {}

  size_t Remaining() const { return data_.size(); }

  std::string_view Take(size_t n) {
    if (n > data_.size()) throw InvalidCompact{"Truncated compact artifact"};
    auto value = data_.substr(0, n);
    data_.remove_prefix(n);
    return value;
  }

  uint32_t U32() {
    auto s = Take(4);
    auto p = reinterpret_cast<const unsigned char*>(s.data());
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
           (uint32_t(p[3]) << 24);
  }

  int32_t I32() {
    auto raw = U32();
    int32_t value;
    std::memcpy(&value, &raw, sizeof(value));
    return value;
  }

  template <typename T>
  void Words(T* target, size_t size) {
    static_assert(sizeof(T) == sizeof(uint32_t));
    if (size == 0) return;
    if (LittleEndian()) {
      auto data = Take(size * sizeof(T));
      std::memcpy(target, data.data(), data.size());
    } else {
      for (size_t i = 0; i < size; ++i) {
        const auto raw = U32();
        std::memcpy(target + i, &raw, sizeof(raw));
      }
    }
  }

 private:
  std::string_view data_;
};

std::string_view BitsetBytes(const DynamicBitset& bitset) {
  if (bitset.Size() == 0) return {};
  return std::string_view(
      reinterpret_cast<const char*>(bitset.Words()), MemorySize(bitset)
  );
}

size_t WordHash(const std::vector<int32_t>& v) {
  if (v.empty()) return 0;
  return std::hash<std::string_view>{}(
      std::string_view(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(v[0]))
  );
}

struct CompactMaskHash {
  size_t operator()(const AdaptiveTokenMask* m) const {
    size_t h = static_cast<size_t>(m->store_type);
    auto add = [&](size_t part) { h ^= part + 0x9e3779b9 + (h << 6) + (h >> 2); };
    add(WordHash(m->accepted_indices));
    add(WordHash(m->rejected_indices));
    add(WordHash(m->uncertain_indices));
    add(std::hash<std::string_view>{}(BitsetBytes(m->accepted_bitset)));
    return h;
  }
};

struct CompactMaskEqual {
  bool operator()(const AdaptiveTokenMask* a, const AdaptiveTokenMask* b) const {
    return a->store_type == b->store_type && a->accepted_indices == b->accepted_indices &&
           a->rejected_indices == b->rejected_indices && a->uncertain_indices == b->uncertain_indices &&
           a->accepted_bitset.Size() == b->accepted_bitset.Size() &&
           BitsetBytes(a->accepted_bitset) == BitsetBytes(b->accepted_bitset);
  }
};

picojson::value SerializeGrammarView(const Grammar& grammar) {
  picojson::object result;
  visit_config<Grammar::Impl>([&](auto member, const char* name, size_t) {
    const auto& field = grammar.ImplPtr()->*member;
    if (std::string_view(name) == "per_rule_fsms") {
      result[name] = picojson::value(picojson::array{});
    } else {
      result[name] = AutoSerializeJSONValue(field);
    }
  });
  return picojson::value(std::move(result));
}

picojson::value SerializeRuleViews(const Grammar& grammar) {
  picojson::array rules;
  rules.reserve(grammar->per_rule_fsms.size());
  for (const auto& rule : grammar->per_rule_fsms) {
    if (!rule) {
      rules.emplace_back();
      continue;
    }
    const auto& fsm = rule->GetFsm();
    if (fsm.GetFsm().ImplPtr() != grammar->complete_fsm.ImplPtr()) {
      // Only freshly compiled / compact-restored grammars have this layout.
      throw CompactLimit{};
    }
    picojson::array descriptor;
    descriptor.emplace_back(AutoSerializeJSONValue(fsm.GetStart()));
    descriptor.emplace_back(AutoSerializeJSONValue(fsm.IsMarkedDFA()));
    descriptor.emplace_back(AutoSerializeJSONValue(fsm.GetEnds()));
    descriptor.emplace_back(AutoSerializeJSONValue(rule->GetEdgeNum()));
    descriptor.emplace_back(AutoSerializeJSONValue(rule->GetNodeNum()));
    rules.emplace_back(std::move(descriptor));
  }
  return picojson::value(std::move(rules));
}

void RestoreRuleViews(Grammar* grammar_obj, const picojson::value& source, size_t* budget) {
  auto* grammar = grammar_obj->ImplPtr();
  if (!source.is<picojson::array>() ||
      source.get<picojson::array>().size() != static_cast<size_t>(grammar->NumRules())) {
    throw InvalidCompact{"Invalid compact grammar rule count"};
  }
  auto& rules = grammar->per_rule_fsms;
  rules.clear();
  rules.reserve(grammar->NumRules());
  for (const auto& view : source.get<picojson::array>()) {
    if (view.is<picojson::null>()) {
      rules.emplace_back(std::nullopt);
      continue;
    }
    if (!view.is<picojson::array>() || view.get<picojson::array>().size() != 5) {
      throw InvalidCompact{"Invalid compact rule view"};
    }
    const auto& desc = view.get<picojson::array>();
    int32_t start = -1, edges = -1, nodes = -1;
    bool is_dfa = false;
    std::vector<int32_t> end_indices;
    if (AutoDeserializeJSONValue(&start, desc[0], "CompactGrammarRule") ||
        AutoDeserializeJSONValue(&is_dfa, desc[1], "CompactGrammarRule") ||
        AutoDeserializeJSONValue(&end_indices, desc[2], "CompactGrammarRule") ||
        AutoDeserializeJSONValue(&edges, desc[3], "CompactGrammarRule") ||
        AutoDeserializeJSONValue(&nodes, desc[4], "CompactGrammarRule")) {
      throw InvalidCompact{"Invalid compact rule descriptor"};
    }
    const auto& shared = grammar->complete_fsm;
    if (shared.IsNull() || start < 0 || start >= shared.NumStates() ||
        nodes < 0 || nodes > shared.NumStates() ||
        edges < 0 || static_cast<size_t>(edges) > shared.GetNumEdges()) {
      throw InvalidCompact{"Invalid compact rule bounds"};
    }
    const size_t bytes =
        end_indices.size() * sizeof(int32_t) + sizeof(CompactFSMWithStartEndWithSize);
    if (bytes > *budget) throw InvalidCompact{"Expanded compact grammar exceeds limit"};
    *budget -= bytes;
    for (const auto end : end_indices) {
      if (end < 0 || end >= shared.NumStates()) throw InvalidCompact{"Invalid compact end state"};
    }
    rules.emplace_back(CompactFSMWithStartEndWithSize(
        CompactFSMWithStartEnd(shared, start, std::move(end_indices), is_dfa), edges, nodes
    ));
  }
}

}  // namespace

std::string CompiledGrammar::SerializeCompact(size_t max_bytes) const {
  // The legacy serializer builds a picojson value for every integer in every
  // token mask. Keep only grammar metadata in JSON and write mask words directly.
  // Identical large masks may occur at many parser states.
  try {
    auto metadata = picojson::object{};
    metadata["grammar"] = SerializeGrammarView(pimpl_->grammar);
    metadata["rule_views"] = SerializeRuleViews(pimpl_->grammar);
    metadata["tokenizer_metadata"] = pimpl_->tokenizer_info->DumpMetadataValue();
    SerializeVersion::Apply(&metadata);
    const auto json = picojson::value(std::move(metadata)).serialize();

    CompactWriter out(max_bytes);
    out.Append(kCompactMagic);
    out.Count(json.size());
    out.Append(json);
    out.Count(pimpl_->adaptive_token_mask_cache.size());
    std::unordered_map<const AdaptiveTokenMask*, uint32_t, CompactMaskHash, CompactMaskEqual> ids;
    for (const auto& [state, mask] : pimpl_->adaptive_token_mask_cache) {
      out.U32(state.rule_id);
      out.U32(state.sequence_id);
      out.U32(state.element_id);
      out.U32(state.rule_start_pos);
      out.U32(state.sub_element_id);
      out.U32(state.repeat_count);
      out.U32(state.partial_codepoint);
      auto [it, added] = ids.try_emplace(&mask, static_cast<uint32_t>(ids.size()));
      out.U32(it->second);
      if (!added) continue;
      out.U32(static_cast<uint32_t>(mask.store_type));
      for (const auto* v : {&mask.accepted_indices, &mask.rejected_indices, &mask.uncertain_indices}) {
        out.Count(v->size());
        out.Words(v->data(), v->size());
      }
      out.U32(mask.accepted_bitset.Size());
      out.Words(mask.accepted_bitset.Words(), MemorySize(mask.accepted_bitset) / sizeof(uint32_t));
    }
    return out.Finish();
  } catch (const CompactLimit&) {
    return {};
  }
}

std::variant<CompiledGrammar, SerializationError> CompiledGrammar::DeserializeCompact(
    std::string_view input, const TokenizerInfo& tokenizer_info, size_t max_mask_bytes
) {
  try {
    CompactReader reader(input);
    if (reader.Take(kCompactMagic.size()) != kCompactMagic) {
      throw InvalidCompact{"Invalid compact artifact signature"};
    }
    const auto json = reader.Take(reader.U32());
    picojson::value metadata;
    if (auto error = picojson::parse(metadata, std::string(json)); !error.empty()) {
      return InvalidJSONError("Invalid compact grammar metadata: " + error);
    }
    if (!metadata.is<picojson::object>()) throw InvalidCompact{"Missing compact metadata"};
    const auto& object = metadata.get<picojson::object>();
    if (auto error = SerializeVersion::Check(object)) return *error;
    if (object.count("grammar") == 0 || object.count("tokenizer_metadata") == 0 ||
        object.count("rule_views") == 0) {
      throw InvalidCompact{"Incomplete compact metadata"};
    }
    if (auto error = tokenizer_info->CheckMetadataMatch(object.at("tokenizer_metadata"))) {
      return DeserializeFormatError(std::string("Tokenizer metadata mismatch: ") + error->what());
    }
    auto impl = std::make_shared<CompiledGrammar::Impl>();
    if (auto error =
            AutoDeserializeJSONValue(&impl->grammar, object.at("grammar"), "CompiledGrammar")) {
      return *error;
    }
    if (impl->grammar.IsNull()) {
      throw InvalidCompact{"Missing compact grammar"};
    }
    size_t remaining_budget = max_mask_bytes;
    RestoreRuleViews(&impl->grammar, object.at("rule_views"), &remaining_budget);
    impl->tokenizer_info = tokenizer_info;
    const auto size = reader.U32();
    const size_t sorted_vocab = tokenizer_info.GetSortedDecodedVocab().size();
    const size_t vocab_size = tokenizer_info.GetVocabSize();
    if (size > reader.Remaining() / (8 * sizeof(uint32_t))) {
      throw InvalidCompact{"Invalid compact mask count"};
    }
    auto charge = [&](size_t amount) {
      if (amount > remaining_budget) throw InvalidCompact{"Expanded compact grammar exceeds limit"};
      remaining_budget -= amount;
    };
    std::vector<const AdaptiveTokenMask*> table;
    for (uint32_t i = 0; i < size; ++i) {
      // The explicit list initialization preserves the order of reads.
      const ParserState state{
          reader.I32(), reader.I32(), reader.I32(), reader.I32(),
          reader.I32(), reader.I32(), reader.I32()
      };
      const auto id = reader.U32();
      if (state.rule_id < 0 || state.rule_id >= impl->grammar->NumRules() ||
          state.sequence_id != impl->grammar->GetRule(state.rule_id).body_expr_id ||
          state.element_id < 0 ||
          !impl->grammar->per_rule_fsms[state.rule_id].has_value() ||
          state.element_id >= impl->grammar->per_rule_fsms[state.rule_id]->GetFsm().GetFsm().NumStates() ||
          id > table.size()) {
        throw InvalidCompact{"Invalid compact parser state or mask reference"};
      }
      charge(sizeof(ParserState) + sizeof(AdaptiveTokenMask));
      AdaptiveTokenMask mask;
      if (id < table.size()) {
        charge(MemorySize(*table[id]));
        mask = *table[id];
      } else {
        using Store = AdaptiveTokenMask::StoreType;
        const auto type = reader.U32();
        if (type > static_cast<uint32_t>(Store::kAcceptedBitset)) {
          throw InvalidCompact{"Invalid compact mask store type"};
        }
        mask.store_type = static_cast<Store>(type);
        for (auto* v : {&mask.accepted_indices, &mask.rejected_indices, &mask.uncertain_indices}) {
          const auto n = reader.U32();
          if (n > sorted_vocab || n > reader.Remaining() / sizeof(int32_t)) {
            throw InvalidCompact{"Invalid compact token index count"};
          }
          charge(static_cast<size_t>(n) * sizeof(int32_t));
          v->resize(n);
          reader.Words(v->data(), n);
          if (std::any_of(v->begin(), v->end(), [&](int32_t x) {
                return x < 0 || static_cast<size_t>(x) >= sorted_vocab;
              })) {
            throw InvalidCompact{"Invalid compact token index"};
          }
        }
        const auto bit_count = reader.U32();
        if ((mask.store_type == Store::kAcceptedBitset && bit_count != vocab_size) ||
            (mask.store_type != Store::kAcceptedBitset && bit_count != 0) ||
            bit_count > std::numeric_limits<int>::max() - 31) {
          throw InvalidCompact{"Invalid compact bitset size"};
        }
        const auto words = DynamicBitset::GetBufferSize(bit_count);
        if (static_cast<size_t>(words) > reader.Remaining() / sizeof(uint32_t)) {
          throw InvalidCompact{"Truncated compact bitset"};
        }
        charge(static_cast<size_t>(words) * sizeof(uint32_t));
        mask.accepted_bitset = DynamicBitset(bit_count);
        reader.Words(mask.accepted_bitset.Words(), words);
      }
      auto [it, added] = impl->adaptive_token_mask_cache.try_emplace(state, std::move(mask));
      if (!added) throw InvalidCompact{"Duplicate compact parser state"};
      // References into an unordered_map survive rehashes.
      if (id == table.size()) table.push_back(&it->second);
    }
    if (reader.Remaining()) throw InvalidCompact{"Trailing compact artifact data"};
    impl->BuildInRuleTokenMasks();
    return CompiledGrammar(std::move(impl));
  } catch (const InvalidCompact& e) {
    return DeserializeFormatError(e.message);
  }
}

}  // namespace xgrammar
