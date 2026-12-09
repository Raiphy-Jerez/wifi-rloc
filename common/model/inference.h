#pragma once
#include "common/protocol/wire.h"
namespace cps {
struct ModelWorkspace {
  float input[BINS * FEATURES], f1[BINS * 8], f2[BINS * 8], t1[HISTORY * 16], t2[HISTORY * 16],
      sensor[HISTORY * 8], sensor_t[HISTORY * 8], anchor[8 * 16];
};
void model_encode(const float *features, const float *meta, float *embedding, ModelWorkspace &ws);
void model_predict(const float *embeddings, const float *mask, const float *sensor, float *output,
                   float *weights, ModelWorkspace &ws);
} // namespace cps
extern "C" void cps_infer(const float *rf, const float *meta, const float *mask,
                          const float *sensor, float *out, float *weights);
