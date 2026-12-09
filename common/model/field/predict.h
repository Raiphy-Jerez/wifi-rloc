#pragma once
#include <cmath>
#include <cstddef>

namespace cps::field {
template<std::size_t Units>
inline void predict_rbf(const float input[50], const float (&center)[50], const float (&scale)[50],
                        const float (&gain)[50], const float (&clip)[50],
                        const float (&centers)[Units * 50], const float (&inverse_width)[Units],
                        const float (&readout)[Units * 2], const float (&bias)[2], float xy[2]) {
  float values[50];
  for (int i = 0; i < 50; ++i) {
    float v = (input[i] - center[i]) / scale[i];
    if (clip[i]) v = std::fmin(6.f, std::fmax(-6.f, v));
    values[i] = v * gain[i];
  }
  xy[0] = bias[0];
  xy[1] = bias[1];
  for (std::size_t j = 0; j < Units; ++j) {
    float squared = 0.f;
    for (int i = 0; i < 50; ++i) {
      const float delta = values[i] - centers[j * 50 + i];
      squared += delta * delta;
    }
    const float response = std::exp(-squared * inverse_width[j]);
    xy[0] += response * readout[j * 2];
    xy[1] += response * readout[j * 2 + 1];
  }
}
} // namespace cps::field
