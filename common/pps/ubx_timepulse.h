#pragma once
#include <cstdint>

namespace cps {
// UBX-TIM-TP reports the next pulse on the configured GPS second grid.
class UbxTimepulse {
  uint8_t header_[4] = {}, payload_[16] = {}, a_ = 0, b_ = 0;
  unsigned index_ = 0, length_ = 0;

public:
  // Return true when the byte belongs to a UBX frame, including its sync bytes.
  bool feed(uint8_t byte, int gps_utc_seconds, int64_t &epoch_us) {
    if (index_ == 0) {
      if (byte != 0xb5)
        return false;
      index_ = 1;
      return true;
    }
    if (index_ == 1) {
      index_ = byte == 0x62 ? 2 : byte == 0xb5 ? 1 : 0;
      a_ = b_ = 0;
      return index_ != 0;
    }
    const unsigned pos = index_++ - 2;
    if (pos < 4) {
      header_[pos] = byte;
      if (pos == 3) {
        length_ = unsigned(header_[2]) + 256u * header_[3];
        if (length_ > 1024) {
          index_ = 0;
          return true;
        }
      }
    } else if (pos < 4 + length_) {
      if (pos - 4 < sizeof(payload_))
        payload_[pos - 4] = byte;
    } else if (pos == 4 + length_) {
      if (byte != a_)
        index_ = 0;
      return true;
    } else {
      index_ = 0;
      if (byte == b_ && header_[0] == 0x0d && header_[1] == 0x01 && length_ == 16 &&
          !(payload_[14] & 1)) {
        const unsigned tow_ms = unsigned(payload_[0]) | unsigned(payload_[1]) << 8 |
                                unsigned(payload_[2]) << 16 | unsigned(payload_[3]) << 24;
        const unsigned week = unsigned(payload_[12]) + 256u * payload_[13];
        if (week >= 1024 && tow_ms < 604800000 && tow_ms % 1000 == 0)
          epoch_us = (315964800LL + 604800LL * week + tow_ms / 1000 - gps_utc_seconds) * 1000000;
      }
      return true;
    }
    a_ += byte;
    b_ += a_;
    return true;
  }
};
} // namespace cps
