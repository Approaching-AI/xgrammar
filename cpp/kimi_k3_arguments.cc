#include "kimi_k3_arguments.h"

#include <picojson.h>

#include <algorithm>
#include <map>
#include <utility>

namespace xgrammar {
namespace {

struct TokenField {
  int token;
  uint64_t fields;
};

struct Node {
  std::map<unsigned char, int> edges;
  uint64_t fields = 0;
  uint64_t terminal = 0;
  int tool = -1;
  std::vector<TokenField> tokens;
};

struct Trie {
  std::vector<Node> nodes{1};

  template <typename Visitor>
  int Insert(std::string_view name, Visitor visit) {
    int node = 0;
    visit(nodes[node]);
    for (unsigned char byte : name) {
      auto found = nodes[node].edges.find(byte);
      if (found == nodes[node].edges.end()) {
        int child = static_cast<int>(nodes.size());
        nodes[node].edges.emplace(byte, child);
        nodes.emplace_back();
        node = child;
      } else {
        node = found->second;
      }
      visit(nodes[node]);
    }
    return node;
  }

  int Advance(int node, std::string_view bytes) const {
    for (unsigned char byte : bytes) {
      if (node < 0) break;
      auto it = nodes[node].edges.find(byte);
      node = it == nodes[node].edges.end() ? -1 : it->second;
    }
    return node;
  }
};

struct Tool {
  Trie keys;
  uint64_t required = 0;
  bool allow_extra = false;
};

using Vocab = std::vector<std::pair<int32_t, std::string>>;

void AddExactMatches(
    const Vocab& vocab, std::string_view text, uint64_t fields, std::vector<TokenField>* out
) {
  auto it = std::lower_bound(
      vocab.begin(), vocab.end(), text,
      [](const auto& entry, std::string_view key) { return std::string_view(entry.second) < key; }
  );
  for (; it != vocab.end() && it->second == text; ++it) out->push_back({it->first, fields});
}

// Walk descendant prefixes, not the vocabulary. The build budget avoids a
// quadratic admission cost for unusually long keys. All token IDs sharing
// the same decoded bytes must survive the lookup.
bool BuildKeyMasks(
    Trie* trie,
    const Vocab& vocab,
    const Vocab& excluded_vocab,
    const std::vector<int>& key_ends,
    size_t* work
) {
  struct Frame {
    int id;
    std::map<unsigned char, int>::const_iterator next;
  };
  std::vector<Frame> stack;
  std::string text;
  for (auto& root : trie->nodes) {
    if (root.terminal != 0) {
      for (int token : key_ends) root.tokens.push_back({token, root.terminal});
    }
    stack.push_back({static_cast<int>(&root - trie->nodes.data()), root.edges.begin()});
    while (!stack.empty()) {
      auto& frame = stack.back();
      const auto& node = trie->nodes[frame.id];
      if (frame.next == node.edges.end()) {
        stack.pop_back();
        if (!text.empty()) text.pop_back();
        continue;
      }
      const auto [byte, child] = *frame.next++;
      text.push_back(static_cast<char>(byte));
      size_t previous = root.tokens.size();
      AddExactMatches(vocab, text, trie->nodes[child].fields, &root.tokens);
      AddExactMatches(excluded_vocab, text, trie->nodes[child].fields, &root.tokens);
      *work += 1 + root.tokens.size() - previous;
      if (*work > 100000) return false;
      stack.push_back({child, trie->nodes[child].edges.begin()});
    }
    std::sort(root.tokens.begin(), root.tokens.end(), [](const auto& a, const auto& b) {
      return a.token < b.token;
    });
  }
  return true;
}

bool ReadTokens(
    const picojson::object& object, const char* name, int vocab_size, std::vector<int>* out
) {
  const auto it = object.find(name);
  if (it == object.end() || !it->second.is<picojson::array>()) return false;
  for (const auto& token : it->second.get<picojson::array>()) {
    if (!token.is<int64_t>() || token.get<int64_t>() < 0 || token.get<int64_t>() >= vocab_size) {
      return false;
    }
    out->push_back(static_cast<int>(token.get<int64_t>()));
  }
  return !out->empty();
}

std::optional<int> ReadToken(const picojson::object& object, const char* name, int vocab_size) {
  const auto it = object.find(name);
  if (it == object.end() || !it->second.is<int64_t>() ||
      it->second.get<int64_t>() < 0 || it->second.get<int64_t>() >= vocab_size) {
    return std::nullopt;
  }
  return static_cast<int>(it->second.get<int64_t>());
}

}  // namespace

struct KimiK3Arguments::Plan {
  bool body_only;
  Trie tool_names;
  std::vector<Tool> tools;
  std::vector<int> tools_open, call_open, argument_open, argument_close, call_close, tools_close;
  std::vector<int> key_ends;
  int call_key_end, header_end;
};

std::shared_ptr<KimiK3Arguments> KimiK3Arguments::Create(
    const std::string& metadata, const TokenizerInfo& tokenizer
) {
  picojson::value json;
  if (!picojson::parse(json, metadata).empty() || !json.is<picojson::object>()) return nullptr;
  const auto& o = json.get<picojson::object>();
  const auto fields = o.find("fields"), body = o.find("body_only");
  if (fields == o.end() || !fields->second.is<picojson::object>() ||
      body == o.end() || !body->second.is<bool>()) return nullptr;
  auto p = std::make_shared<Plan>();
  p->body_only = body->second.get<bool>();
  int vocab_size = tokenizer.GetVocabSize();
  auto call_key_end = ReadToken(o, "call_key_end", vocab_size);
  auto header_end = ReadToken(o, "header_end", vocab_size);
  if (!call_key_end || !header_end ||
      (!p->body_only && !ReadTokens(o, "tools_open", vocab_size, &p->tools_open)) ||
      !ReadTokens(o, "call_open", vocab_size, &p->call_open) ||
      !ReadTokens(o, "argument_open", vocab_size, &p->argument_open) ||
      !ReadTokens(o, "argument_close", vocab_size, &p->argument_close) ||
      !ReadTokens(o, "call_close", vocab_size, &p->call_close) ||
      !ReadTokens(o, "tools_close", vocab_size, &p->tools_close) ||
      !ReadTokens(o, "argument_key_ends", vocab_size, &p->key_ends)) return nullptr;
  p->call_key_end = *call_key_end;
  p->header_end = *header_end;

  Vocab excluded;
  bool built_excluded = false;
  size_t work = 0;
  for (const auto& [tool_name, spec] : fields->second.get<picojson::object>()) {
    if (!spec.is<picojson::object>() || tool_name.size() > 512) return nullptr;
    const auto& tool_spec = spec.get<picojson::object>();
    auto flags = tool_spec.find("fields"), allow = tool_spec.find("allow_extra");
    if (flags == tool_spec.end() || !flags->second.is<picojson::object>() ||
        allow == tool_spec.end() || !allow->second.is<bool>()) return nullptr;
    const auto& keys = flags->second.get<picojson::object>();
    if (keys.size() > 64) return nullptr;  // Use the unbounded Python matcher.
    int node = p->tool_names.Insert(tool_name, [](Node&) {});
    p->tool_names.nodes[node].tool = static_cast<int>(p->tools.size());
    auto& tool = p->tools.emplace_back();
    tool.allow_extra = allow->second.get<bool>();
    unsigned index = 0;
    for (const auto& [key, required] : keys) {
      if (!required.is<bool>() || key.size() > 512) return nullptr;
      uint64_t bit = uint64_t{1} << index++;
      int terminal = tool.keys.Insert(key, [bit](Node& n) { n.fields |= bit; });
      tool.keys.nodes[terminal].terminal = bit;
      if (required.get<bool>()) tool.required |= bit;
    }
    if (tool.allow_extra) continue;
    if (!built_excluded) {
      // Sorted decoded vocabulary omits special and stop IDs. Keep those IDs
      // too, matching the Python filter before intersecting with the core mask.
      const auto& decoded = tokenizer.GetDecodedVocab();
      for (const auto* ids : {&tokenizer.GetSpecialTokenIds(), &tokenizer.GetStopTokenIds()}) {
        for (int id : *ids) {
          if (id >= 0 && static_cast<size_t>(id) < decoded.size() && !decoded[id].empty()) {
            excluded.emplace_back(id, decoded[id]);
          }
        }
      }
      std::sort(excluded.begin(), excluded.end(), [](const auto& a, const auto& b) {
        return a.second < b.second;
      });
      built_excluded = true;
    }
    if (!BuildKeyMasks(&tool.keys, tokenizer.GetSortedDecodedVocab(), excluded, p->key_ends, &work)) {
      return nullptr;
    }
  }
  if (p->tools.empty()) return nullptr;
  return std::shared_ptr<KimiK3Arguments>(new KimiK3Arguments(std::move(p)));
}

KimiK3Arguments::KimiK3Arguments(std::shared_ptr<const Plan> plan) : plan_(std::move(plan)) {
  Reset();
}

std::optional<KimiK3Arguments::State> KimiK3Arguments::Next(
    int token, std::string_view bytes
) const {
  State next = state_;
  const auto& p = *plan_;
  const auto start = [&](Phase phase, const std::vector<int>& marker) {
    next.phase = phase;
    next.remaining = static_cast<int>(marker.size()) - 1;
  };
  if (next.phase == Phase::kOutside) {
    if (token == p.tools_open[next.remaining]) {
      if (++next.remaining == static_cast<int>(p.tools_open.size())) {
        next = State{Phase::kBetweenCalls};
      }
    } else {
      next.remaining = token == p.tools_open.front() ? 1 : 0;
    }
    return next;
  }
  if (next.remaining != 0) {
    --next.remaining;
    return next;
  }
  const Tool* tool = next.tool < 0 ? nullptr : &p.tools[next.tool];
  switch (next.phase) {
    case Phase::kBetweenCalls:
      if (token == p.call_open.front()) {
        next = State{Phase::kToolName};
        next.node = 0;
        start(Phase::kToolName, p.call_open);
      } else if (token == p.tools_close.front()) {
        next = State{Phase::kDone};
      }
      break;
    case Phase::kToolName:
      if (token == p.call_key_end) {
        next.tool = next.node < 0 ? -1 : p.tool_names.nodes[next.node].tool;
        next.node = -1;
        next.phase = Phase::kCallHeader;
      } else {
        next.node = p.tool_names.Advance(next.node, bytes);
      }
      break;
    case Phase::kCallHeader:
      if (token == p.header_end) next.phase = Phase::kBetweenArguments;
      break;
    case Phase::kBetweenArguments:
      if (token == p.call_close.front()) {
        if (tool && (tool->required & ~next.seen)) return std::nullopt;
        next = State{Phase::kBetweenCalls};
        start(Phase::kBetweenCalls, p.call_close);
      } else if (token == p.argument_open.front()) {
        if (tool && !tool->allow_extra && !(tool->keys.nodes[0].fields & ~next.seen)) {
          return std::nullopt;
        }
        next.node = tool ? 0 : -1;
        start(Phase::kArgumentKey, p.argument_open);
      }
      break;
    case Phase::kArgumentKey:
      if (std::find(p.key_ends.begin(), p.key_ends.end(), token) != p.key_ends.end()) {
        uint64_t field = next.node < 0 ? 0 : tool->keys.nodes[next.node].terminal;
        if ((field & next.seen) || (tool && !tool->allow_extra && !field)) return std::nullopt;
        next.phase = Phase::kArgumentValue;
        next.seen |= field;
        next.node = -1;
      } else if (next.node >= 0) {
        next.node = tool->keys.Advance(next.node, bytes);
        if (!tool->allow_extra &&
            (next.node < 0 || !(tool->keys.nodes[next.node].fields & ~next.seen))) {
          return std::nullopt;
        }
      }
      break;
    case Phase::kArgumentValue:
      if (token == p.argument_close.front()) start(Phase::kBetweenArguments, p.argument_close);
      break;
    default: break;
  }
  return next;
}

void KimiK3Arguments::PrepareCommit(const State& next) {
  if (!(state_ == next) && history_.size() == history_.capacity()) {
    history_.reserve(std::max(size_t{8}, history_.size() * 2));
  }
}

void KimiK3Arguments::Commit(size_t position, const State& next) {
  if (state_ == next) return;
  history_.emplace_back(position, state_);
  state_ = next;
}

void KimiK3Arguments::Rollback(size_t position) {
  while (!history_.empty() && history_.back().first > position) {
    state_ = history_.back().second;
    history_.pop_back();
  }
}

void KimiK3Arguments::Reset() {
  history_.clear();
  state_ = State{plan_->body_only ? Phase::kBetweenCalls : Phase::kOutside};
}

void KimiK3Arguments::FilterMask(uint32_t* row, int words) const {
  if (state_.tool < 0 || state_.remaining != 0) return;
  const auto& tool = plan_->tools[state_.tool];
  const auto clear = [&](int id) { row[id / 32] &= ~(uint32_t{1} << (id % 32)); };
  const uint64_t remaining = ~state_.seen;
  if (state_.phase == Phase::kBetweenArguments) {
    if (tool.required & remaining) clear(plan_->call_close.front());
    if (!tool.allow_extra && !(tool.keys.nodes[0].fields & remaining)) {
      clear(plan_->argument_open.front());
    }
  } else if (state_.phase == Phase::kArgumentKey && state_.node >= 0) {
    const auto& node = tool.keys.nodes[state_.node];
    if (tool.allow_extra) {
      if (node.terminal & state_.seen) {
        for (int token : plan_->key_ends) clear(token);
      }
    } else if (state_.seen != 0) {
      int word = -1;
      uint32_t allowed = 0;
      for (const auto& [token, fields] : node.tokens) {
        if (!(fields & remaining)) continue;
        if (token / 32 != word) {
          if (word >= 0) row[word] &= allowed;
          std::fill(row + word + 1, row + token / 32, 0);
          word = token / 32;
          allowed = 0;
        }
        allowed |= uint32_t{1} << (token % 32);
      }
      if (word >= 0) row[word] &= allowed;
      std::fill(row + word + 1, row + words, 0);
    }
  }
}

}  // namespace xgrammar
