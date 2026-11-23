// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
//
// ImageWavePolicy (slice IMGB): a wave runs only where its measured cost an
// image-step wins by 1.05x over the single image's at the same size.

#include "runtime/image_wave_policy.h"

#include <gtest/gtest.h>

namespace llmp::runtime {
namespace {

TEST(ImageWavePolicy, LearnsTheSingleImageThenTheWaveThenKeepsTheWinner) {
  ImageWavePolicy policy;
  const ImageWavePolicy::Key small{"qwen-image", 512, 512, 20}, large{"qwen-image", 1024, 1024, 20};
  EXPECT_EQ(policy.Choose(small, 1, 16), 1U);
  EXPECT_EQ(policy.Choose(small, 0, 16), 0U);
  // Nothing measured: the single image first, until it has two samples.
  EXPECT_EQ(policy.Choose(small, 4, 16), 1U);
  policy.Record(small, 1, 0.9);  // the cold run pays its plans
  EXPECT_EQ(policy.Choose(small, 4, 16), 1U);
  policy.Record(small, 1, 0.5);
  // Then the wave the queue offers (within the capacity), twice.
  EXPECT_EQ(policy.Choose(small, 4, 16), 4U);
  EXPECT_EQ(policy.Choose(small, 4, 2), 2U);
  policy.Record(small, 4, 0.6);
  EXPECT_EQ(policy.Choose(small, 4, 16), 4U);
  policy.Record(small, 4, 0.4);  // 1.25x: the wave wins
  EXPECT_EQ(policy.Choose(small, 4, 16), 4U);
  // A queue of 3 tries its own wave; once it loses, no other size is explored
  // and the cheapest measured winner within the queue is kept.
  EXPECT_EQ(policy.Choose(small, 3, 16), 3U);
  policy.Record(small, 3, 0.49);
  policy.Record(small, 3, 0.49);  // 1.02x: not a win
  EXPECT_EQ(policy.Choose(small, 3, 16), 1U);
  EXPECT_EQ(policy.Choose(small, 2, 16), 1U);  // 2 unmeasured, but a wave lost here
  EXPECT_EQ(policy.Choose(small, 5, 16), 4U);  // 5 unmeasured: the winner within 5
  // Another size learns on its own: a wave within 1.05x stays one image.
  policy.Record(large, 1, 1.0);
  policy.Record(large, 1, 1.0);
  EXPECT_EQ(policy.Choose(large, 2, 16), 2U);
  policy.Record(large, 2, 0.97);
  policy.Record(large, 2, 0.97);
  EXPECT_EQ(policy.Choose(large, 2, 16), 1U);
  // Invalid samples are ignored.
  policy.Record(large, 0, 1.0);
  policy.Record(large, 4, 0.0);
  EXPECT_EQ(policy.Choose(large, 2, 16), 1U);
  // Another model, step count, or edit mode at a measured size learns on its own.
  EXPECT_EQ(policy.Choose({"other", 512, 512, 20}, 4, 16), 1U);
  EXPECT_EQ(policy.Choose({"qwen-image", 512, 512, 4}, 4, 16), 1U);
  const ImageWavePolicy::Key small_edit{"qwen-image", 512, 512, 20, true};
  EXPECT_EQ(policy.Choose(small_edit, 4, 16), 1U);
  policy.Record(small_edit, 1, 1.0);
  policy.Record(small_edit, 1, 1.0);
  EXPECT_EQ(policy.Choose(small_edit, 4, 16), 4U);
  policy.Record(small_edit, 4, 0.7);
  policy.Record(small_edit, 4, 0.7);
  EXPECT_EQ(policy.Choose(small_edit, 4, 16), 4U);
  EXPECT_EQ(policy.Choose(small, 3, 16), 1U);  // T2I key unaffected by edit key
}

}  // namespace
}  // namespace llmp::runtime
