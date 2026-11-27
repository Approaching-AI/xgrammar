#include <gtest/gtest.h>
#include <picojson.h>

#include <variant>
#include <vector>

#include "tokenizer_info_impl.h"
#include "xgrammar/tokenizer_info.h"

TEST(TokenizerCodepoints, SharedSortedCountsSurviveRoundTrip) {
  xgrammar::TokenizerInfo info(
      {"", "a", "\xe4\xb8", "\xad", "\xad" "a", "\xe4\xb8\xad" "abc", "</s>"},
      xgrammar::VocabType::RAW,
      8,
      std::vector<int32_t>{6}
  );
  auto copy = info;
  EXPECT_EQ(&copy->GetTokenCodepointCounts(), &info->GetTokenCodepointCounts());
  auto check = [](const xgrammar::TokenizerInfo& tokenizer) {
    const auto& vocab = tokenizer.GetSortedDecodedVocab();
    const auto& counts = tokenizer->GetTokenCodepointCounts();
    const std::vector<int32_t> expected_by_id = {-1, 1, 1, 0, 1, 4, -1, -1};
    ASSERT_EQ(vocab.size(), 5);
    ASSERT_EQ(counts.size(), vocab.size());
    EXPECT_EQ(tokenizer->GetMaxTokenCodepoints(), 4);
    for (size_t i = 0; i < vocab.size(); ++i) {
      EXPECT_EQ(counts[i], expected_by_id[vocab[i].first]);
      for (int budget = 0; budget <= tokenizer->kBudgetMaskLimit; ++budget) {
        EXPECT_EQ(tokenizer->GetCodepointLimitMask(budget)[vocab[i].first], counts[i] <= budget);
      }
    }
  };
  check(info);
  auto restored = xgrammar::TokenizerInfo::DeserializeJSON(info.SerializeJSON());
  ASSERT_TRUE(std::holds_alternative<xgrammar::TokenizerInfo>(restored));
  const auto& round_trip = std::get<xgrammar::TokenizerInfo>(restored);
  EXPECT_EQ(round_trip.SerializeJSON(), info.SerializeJSON());
  check(round_trip);
}

TEST(TokenizerCodepoints, RejectsOutOfRangeTokenIDBeforeBuildingMasks) {
  xgrammar::TokenizerInfo info({"a"});
  picojson::value json;
  ASSERT_TRUE(picojson::parse(json, info.SerializeJSON()).empty());
  auto& vocab = json.get<picojson::object>().at("sorted_decoded_vocab").get<picojson::array>();
  auto& entry = vocab.front().get<picojson::array>();
  entry.front() = picojson::value(static_cast<int64_t>(info.GetVocabSize() + 1));
  EXPECT_TRUE(std::holds_alternative<xgrammar::SerializationError>(
      xgrammar::TokenizerInfo::DeserializeJSON(json.serialize())
  ));
}
