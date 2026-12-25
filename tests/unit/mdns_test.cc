// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "platform/mdns.h"

#include <gtest/gtest.h>

namespace {
const llmp::platform::MdnsService kService{
    {.interface = "lan", .bytes = {192, 168, 1, 2}, .up = true}, 8114, "0.2.0", false};

TEST(Mdns, AnnouncementsAndGoodbye) {
  for (bool goodbye : {true, false}) {
    const auto p = kService.Packet(goodbye);
    ASSERT_GT(p.size(), 12U);
    EXPECT_EQ(p[7], 9);
    std::size_t i = 12;
    auto word = [&]() {
      auto value = p.at(i) * 256 + p.at(i + 1);
      i += 2;
      return value;
    };
    auto label = [&]() {
      auto size = p.at(i++);
      std::string s(reinterpret_cast<const char*>(&p.at(i)), size);
      i += size;
      return s;
    };
    auto host = [&]() {
      EXPECT_EQ(label(), "llmp-192-168-1-2");
      EXPECT_EQ(label(), "local");
      EXPECT_EQ(p.at(i++), 0);
    };
    auto record = [&](int type) {
      EXPECT_EQ(word(), type);
      EXPECT_EQ(word(), type == 12 ? 1 : 0x8001);
      EXPECT_EQ(word(), 0);
      EXPECT_EQ(word(), goodbye ? 0 : 120);
      const auto length = word();
      return i + static_cast<std::size_t>(length);
    };
    for (auto service : {"_llmp", "_openai"}) {
      const auto owner = i;
      EXPECT_EQ(label(), service);
      EXPECT_EQ(label(), "_tcp");
      EXPECT_EQ(label(), "local");
      EXPECT_EQ(p.at(i++), 0);
      auto end = record(12);
      const auto instance = i;
      EXPECT_EQ(label(), "llmp-192-168-1-2-8114");
      EXPECT_EQ(word(), 0xc000 + static_cast<int>(owner));
      EXPECT_EQ(i, end);
      EXPECT_EQ(word(), 0xc000 + static_cast<int>(instance));
      end = record(33);
      EXPECT_EQ(word(), 0);
      EXPECT_EQ(word(), 0);
      EXPECT_EQ(word(), 8114);
      host();
      EXPECT_EQ(i, end);
      EXPECT_EQ(word(), 0xc000 + static_cast<int>(instance));
      end = record(16);
      EXPECT_EQ(label(), "path=/v1");
      EXPECT_EQ(label(), "version=0.2.0");
      EXPECT_EQ(label(), "scheme=http");
      EXPECT_EQ(i, end);
    }
    host();
    const auto address_end = record(1);
    EXPECT_EQ(address_end, i + 4);
    EXPECT_EQ(word(), 0xc0a8);
    EXPECT_EQ(word(), 258);
    for (auto service : {"_llmp", "_openai"}) {
      for (auto part : {"_services", "_dns-sd", "_udp", "local"}) EXPECT_EQ(label(), part);
      EXPECT_EQ(p.at(i++), 0);
      auto end = record(12);
      EXPECT_EQ(label(), service);
      EXPECT_EQ(label(), "_tcp");
      EXPECT_EQ(label(), "local");
      EXPECT_EQ(p.at(i++), 0);
      EXPECT_EQ(i, end);
    }
    EXPECT_EQ(i, p.size());
  }
}

TEST(Mdns, CompressedQuestionsAndInvalidLabels) {
  std::vector<std::uint8_t> q(12);
  q[5] = 2;
  q.insert(q.end(), {1,  'x', 4, '_', 't', 'c', 'p', 5,   'l', 'o',  'c', 'a', 'l', 0, 0,
                     12, 0,   1, 5,   '_', 'L', 'L', 'M', 'P', 0xc0, 14,  0,   12,  0, 1});
  EXPECT_TRUE(!kService.Reply(q, 5353).empty());
  q[2] = 0x80;
  EXPECT_FALSE(!kService.Reply(q, 5353).empty());
  q[2] = 0;
  q[q.size() - 5] = static_cast<std::uint8_t>(q.size() - 6);
  EXPECT_FALSE(!kService.Reply(q, 5353).empty());
  q[12] = 64;
  EXPECT_FALSE(!kService.Reply(q, 5353).empty());
}

TEST(Mdns, BrowseAndLegacyReply) {
  std::vector<std::uint8_t> q{42, 12, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0};
  for (std::string_view part : {"_services", "_dns-sd", "_udp", "local"}) {
    q.push_back(static_cast<std::uint8_t>(part.size()));
    q.insert(q.end(), part.begin(), part.end());
  }
  q.insert(q.end(), {0, 0, 12, 0, 1});
  EXPECT_EQ(kService.Reply(q, 5353), kService.Packet(false));
  const auto reply = kService.Reply(q, 43210);
  ASSERT_GT(reply.size(), q.size());
  EXPECT_EQ(reply[0], 42);
  EXPECT_EQ(reply[1], 12);
  EXPECT_EQ(reply[5], 1);
  EXPECT_TRUE(std::equal(q.begin() + 12, q.end(), reply.begin() + 12));
  EXPECT_EQ(reply.at(q.size() + 20), 0);
  EXPECT_EQ(reply.at(q.size() + 25), 10);
}

TEST(Mdns, ZeroPort) {
  auto service = kService;
  service.port = 0;
  EXPECT_TRUE(service.Packet(false).empty());
  EXPECT_FALSE(llmp::platform::Advertise(service));
}

TEST(Mdns, RefusesLoopbackBeforeOpeningSocket) {
  auto service = kService;
  service.address.bytes = {127, 0, 0, 1};
  EXPECT_FALSE(llmp::platform::Advertise(service));
}
}  // namespace
