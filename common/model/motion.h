#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
namespace cps {
// Integrate linearly varying ENU acceleration between decision epochs.
// A frame's interval ends at frame*25000+20000 us. No attitude estimation here.
struct MotionBin {
  int64_t frame = -1;
  float dv[3] = {}, dp[3] = {}, seconds = 0;
};
class MotionAccumulator {
  MotionBin bins[4];
  int64_t previous_us = 0;
  bool has_previous = false;
  float previous_acc[3] = {};

public:
  void add(int64_t utc_us, const float *acc) {
    bool finite = true;
    for (int j = 0; j < 3; j++)
      finite &= std::isfinite(acc[j]);
    if (!has_previous || !finite || utc_us <= previous_us || utc_us - previous_us > 20000) {
      has_previous = finite;
      previous_us = finite ? utc_us : 0;
      for (int j = 0; j < 3; j++)
        previous_acc[j] = acc[j];
      return;
    }
    int64_t begin = previous_us, total = utc_us - begin;
    while (begin < utc_us) {
      int64_t frame = (begin + 5000) / 25000, end = std::min(utc_us, frame * 25000 + 20000);
      if (end <= begin)
        break;
      auto &b = bins[frame % 4];
      if (b.frame != frame) {
        b = MotionBin{};
        b.frame = frame;
      }
      float dt = (end - begin) * 1e-6f, u = float(begin - previous_us) / total;
      for (int j = 0; j < 3; j++) {
        float a = previous_acc[j] + (acc[j] - previous_acc[j]) * u,
              jerk = (acc[j] - previous_acc[j]) / (total * 1e-6f);
        b.dp[j] += b.dv[j] * dt + .5f * a * dt * dt + jerk * dt * dt * dt / 6;
        b.dv[j] += a * dt + .5f * jerk * dt * dt;
      }
      b.seconds += dt;
      begin = end;
    }
    previous_us = utc_us;
    for (int j = 0; j < 3; j++)
      previous_acc[j] = acc[j];
  }
  MotionBin get(int64_t frame) const {
    auto b = bins[frame % 4];
    if (b.frame != frame) {
      b = MotionBin{};
      b.frame = frame;
    }
    return b;
  }
};
} // namespace cps
