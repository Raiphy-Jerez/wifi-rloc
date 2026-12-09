#pragma once

#include <stddef.h>
#include <stdint.h>

namespace cps {
namespace park {

constexpr size_t Anchors = 4;
constexpr size_t Frames = 40;
constexpr size_t Descriptors = 9;
constexpr size_t Features = 50;

struct Model {
    size_t templates;
    const float* vectors;  // templates x Features, scaled model space
    const float* weights;  // templates x 2
    const float* centers;
    const float* inverse_scales;
    const float* feature_weights;  // includes normalization for block size
    float trend[2];
    float inverse_two_width_squared;
};

// Advance once per GNSS frame with received data. The caller selects the final
// valid packet per anchor and releases the estimate at the end of the RF frame.
// Run these methods on a worker task. The high-rate callbacks only enqueue data.
class Fingerprint {
  public:
    void advance(uint64_t frame);
    bool observe(unsigned anchor, int8_t rssi, const int8_t* qi, size_t bytes);
    // Raw features ordered as 5 signal, 9 fading, then 9 CSI values per anchor.
    bool extract(float out[Features]) const;
    bool predict(const Model& model, float xy[2]) const;

  private:
    struct Observation {
        float shape[Descriptors];
        int8_t rssi;
        bool valid;
    };
    struct Frame { Observation obs[Anchors]; };
    Frame history_[Frames] = {};
    uint64_t frame_ = 0;
    unsigned count_ = 0;
};

} // namespace park
} // namespace cps
