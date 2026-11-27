#include <gtest/gtest.h>

#include <memory>

#include "support/container.h"

TEST(List, EraseReleasesPayloadBeforeSlotReuse) {
  xgrammar::List<std::shared_ptr<int>> list;
  auto first = std::make_shared<int>(1);
  auto second = std::make_shared<int>(2);
  auto last = std::make_shared<int>(3);
  list.PushBack(first);
  list.PushBack(second);
  list.PushBack(last);
  EXPECT_EQ(first.use_count(), 2);
  EXPECT_EQ(second.use_count(), 2);

  auto next = list.Erase(list.begin());
  EXPECT_EQ(first.use_count(), 1);
  ASSERT_NE(next, list.end());
  EXPECT_EQ(**next, 2);
  next = list.Erase(next);
  EXPECT_EQ(second.use_count(), 1);
  ASSERT_NE(next, list.end());
  EXPECT_EQ(**next, 3);

  list.PushBack(first);
  EXPECT_EQ(**list.begin(), 3);
  EXPECT_EQ(**(++list.begin()), 1);
}
