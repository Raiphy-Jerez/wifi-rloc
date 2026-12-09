#pragma once
#include "wire.h"
namespace cps {
inline bool same_packet(const RfMeta &c, uint32_t rx, const uint8_t *mac, uint8_t channel) {
  return c.rx_us == rx && c.channel == channel && memcmp(c.mac, mac, 6) == 0;
}
} // namespace cps
