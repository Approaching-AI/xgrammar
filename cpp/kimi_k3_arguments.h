/*!
 * \brief Per-call field constraints for Kimi K3's XTML argument sequence.
 */
#ifndef XGRAMMAR_KIMI_K3_ARGUMENTS_H_
#define XGRAMMAR_KIMI_K3_ARGUMENTS_H_

#include <xgrammar/tokenizer_info.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace xgrammar {

class KimiK3Arguments {
 public:
  static std::shared_ptr<KimiK3Arguments> Create(
      const std::string& metadata, const TokenizerInfo& tokenizer
  );

  enum class Phase : uint8_t {
    kOutside, kBetweenCalls, kToolName, kCallHeader, kBetweenArguments,
    kArgumentKey, kArgumentValue, kDone
  };

  struct State {
    Phase phase = Phase::kOutside;
    int remaining = 0;
    int tool = -1;
    int node = -1;
    uint64_t seen = 0;
    bool operator==(const State& other) const {
      return phase == other.phase && remaining == other.remaining &&
             tool == other.tool && node == other.node && seen == other.seen;
    }
  };

  std::optional<State> Next(int token, std::string_view bytes) const;
  void PrepareCommit(const State& next);
  void Commit(size_t position, const State& next);
  void Rollback(size_t position);
  void Reset();
  void FilterMask(uint32_t* row, int words) const;

 private:
  struct Plan;
  explicit KimiK3Arguments(std::shared_ptr<const Plan> plan);

  std::shared_ptr<const Plan> plan_;
  State state_;
  std::vector<std::pair<size_t, State>> history_;
};

}  // namespace xgrammar
#endif  // XGRAMMAR_KIMI_K3_ARGUMENTS_H_
