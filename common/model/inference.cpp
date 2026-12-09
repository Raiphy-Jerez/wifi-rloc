#include "inference.h"
#ifdef CPS_MODEL_HEADER
#include CPS_MODEL_HEADER
#else
#include "generated_model.h"
#endif
#include <algorithm>
#include <cmath>
namespace cps {
static_assert(model::MODEL_VERSION == 2, "v2 feature/weight ABI required");
static_assert(sizeof(model::embed_weight) / sizeof(float) == (64 + META) * 16,
              "RF metadata/model ABI");
static_assert(sizeof(model::sensor1_weight) / sizeof(float) == SENSORS * 8, "sensor/model ABI");
static void conv(const float *x, int time, int ni, int no, const float *w, const float *b,
                 int kernel, int dilation, bool causal, bool residual, float *y) {
  for (int t = 0; t < time; t++)
    for (int o = 0; o < no; o++) {
      float sum = b[o];
      for (int i = 0; i < ni; i++)
        for (int k = 0; k < kernel; k++) {
          int at = causal ? t - (kernel - 1 - k) * dilation : t + k - kernel / 2;
          if (at >= 0 && at < time)
            sum += x[at * ni + i] * w[(o * ni + i) * kernel + k];
        }
      if (residual)
        sum += x[t * ni + o];
      y[t * no + o] = std::max(0.f, sum);
    }
}
static void linear(const float *x, int ni, int no, const float *w, const float *b, float *y,
                   bool relu) {
  for (int o = 0; o < no; o++) {
    float v = b[o];
    for (int i = 0; i < ni; i++)
      v += w[o * ni + i] * x[i];
    y[o] = relu ? std::max(0.f, v) : v;
  }
}
static float softplus(float x) { return x > 20 ? x : log1pf(expf(x)); }
void model_encode(const float *f, const float *m, float *out, ModelWorkspace &s) {
  for (int i = 0; i < BINS * FEATURES; i++)
    s.input[i] = (f[i] - model::feature_mean[i % FEATURES]) / model::feature_scale[i % FEATURES];
  for (int block = 0; block < 2; block++)
    for (int j = 0; j < 32; j++)
      for (int k = 0; k < FEATURES; k++)
        std::swap(s.input[(block * 64 + j) * FEATURES + k],
                  s.input[(block * 64 + j + 32) * FEATURES + k]);
  for (int block = 0; block < 2; block++) {
    conv(s.input + block * 64 * FEATURES, 64, FEATURES, 8, model::freq1_weight, model::freq1_bias,
         3, 1, false, false, s.f1 + block * 64 * 8);
    conv(s.f1 + block * 64 * 8, 64, 8, 8, model::freq2_weight, model::freq2_bias, 3, 1, false,
         false, s.f2 + block * 64 * 8);
  }
  float v[64 + META] = {};
  for (int band = 0; band < 8; band++) {
    float count = 0;
    for (int j = band * 16; j < (band + 1) * 16; j++) {
      float valid = std::max(0.f, std::min(1.f, s.input[j * FEATURES + 17]));
      count += valid;
      for (int k = 0; k < 8; k++)
        v[band * 8 + k] += s.f2[j * 8 + k] * valid;
    }
    for (int k = 0; k < 8; k++)
      v[band * 8 + k] /= std::max(1.f, count);
  }
  for (int j = 0; j < META; j++)
    v[64 + j] = m[j];
  linear(v, 64 + META, 16, model::embed_weight, model::embed_bias, out, true);
  out[16] = m[5];
  out[17] = m[6];
  out[18] = m[8];
  out[19] = m[9];
  out[20] = m[37];
}
static void geometry(const float coords[8][2], const float *ranges, const float *w, float *p) {
  float c[2] = {};
  for (int a = 0; a < 8; a++)
    for (int j = 0; j < 2; j++)
      c[j] += w[a] * coords[a][j];
  float x[8], y[8], v[8], mean = 0;
  for (int a = 0; a < 8; a++) {
    x[a] = coords[a][0] - c[0];
    y[a] = coords[a][1] - c[1];
    v[a] = .5f * (x[a] * x[a] + y[a] * y[a] - ranges[a] * ranges[a]);
    mean += w[a] * v[a];
  }
  float xx = 0, xy = 0, yy = 0, bx = 0, by = 0;
  for (int a = 0; a < 8; a++) {
    xx += w[a] * x[a] * x[a];
    yy += w[a] * y[a] * y[a];
    xy += w[a] * x[a] * y[a];
    bx += w[a] * x[a] * (v[a] - mean);
    by += w[a] * y[a] * (v[a] - mean);
  }
  float reg = 1e-4f * (xx + yy) + 1e-3f;
  xx += reg;
  yy += reg;
  float det = std::max(1e-8f, xx * yy - xy * xy);
  p[0] = c[0] + (yy * bx - xy * by) / det;
  p[1] = c[1] + (xx * by - xy * bx) / det;
}
void model_predict(const float *e, const float *mask, const float *sensor, float *out,
                   float *weights, ModelWorkspace &s) {
  const float *tw[4] = {model::time_0_weight, model::time_1_weight, model::time_2_weight,
                        model::time_3_weight};
  const float *tb[4] = {model::time_0_bias, model::time_1_bias, model::time_2_bias,
                        model::time_3_bias};
  const float *sw[4] = {model::sensor_time_0_weight, model::sensor_time_1_weight,
                        model::sensor_time_2_weight, model::sensor_time_3_weight};
  const float *sb[4] = {model::sensor_time_0_bias, model::sensor_time_1_bias,
                        model::sensor_time_2_bias, model::sensor_time_3_bias};
  float logits[8], ranges[8], coords[8][2], maxlog = -1e9f;
  bool available[8] = {};
  int count_anchors = 0;
  for (int a = 0; a < 8; a++) {
    int last = 0;
    float count = 0;
    for (int t = 0; t < 16; t++) {
      count += mask[a * 16 + t];
      if (mask[a * 16 + t] > 0) {
        available[a] = true;
        last = t;
      }
      for (int j = 0; j < 16; j++)
        s.t1[t * 16 + j] = e[(a * 16 + t) * EMBED + j] * mask[a * 16 + t];
    }
    const float *state = e + (a * 16 + last) * EMBED;
    float age = (15 - last) * .025f + state[20] * .025f;
    for (int j = 0; j < 2; j++)
      coords[a][j] = state[16 + j] * 20 + state[18 + j] * 10 * age;
    if (!available[a]) {
      memset(s.anchor + a * 16, 0, 16 * sizeof(float));
      ranges[a] = 0;
      logits[a] = -1e9f;
      continue;
    }
    float *src = s.t1;
    float *dst = s.t2;
    for (int l = 0; l < 4; l++) {
      conv(src, 16, 16, 16, tw[l], tb[l], 2, 1 << l, true, true, dst);
      std::swap(src, dst);
    }
    memcpy(s.anchor + a * 16, src + 15 * 16, 16 * sizeof(float));
    linear(s.anchor + a * 16, 16, 1, model::quality_weight, model::quality_bias, logits + a, false);
    logits[a] += logf(std::max(1.f, count) / 16);
    float r;
    linear(s.anchor + a * 16, 16, 1, model::range_weight, model::range_bias, &r, false);
    ranges[a] = softplus(r) * 20;
    if (available[a]) {
      maxlog = std::max(maxlog, logits[a]);
      count_anchors++;
    }
  }
  float sum = 0;
  for (int a = 0; a < 8; a++) {
    weights[a] = available[a] ? expf(logits[a] - maxlog) : 0;
    sum += weights[a];
  }
  for (int a = 0; a < 8; a++)
    weights[a] /= std::max(sum, 1e-8f);
  float geo[2];
  geometry(coords, ranges, weights, geo);
  sum = 0;
  for (int a = 0; a < 8; a++) {
    float dx = geo[0] - coords[a][0], dy = geo[1] - coords[a][1];
    float residual = fabsf(sqrtf(dx * dx + dy * dy) - ranges[a]);
    weights[a] /= 1 + residual / 3;
    sum += weights[a];
  }
  for (int a = 0; a < 8; a++)
    weights[a] /= std::max(sum, 1e-8f);
  geometry(coords, ranges, weights, geo);
  float fused[28] = {};
  for (int a = 0; a < 8; a++)
    for (int j = 0; j < 16; j++)
      fused[j] += weights[a] * s.anchor[a * 16 + j];
#ifdef CPS_GENERATED_MODEL_HAS_RF_ONLY
  constexpr bool rf_only = model::RF_ONLY;
#else
  constexpr bool rf_only = false;
#endif
  const float zero_sensor[SENSORS] = {};
  for (int t = 0; t < 16; t++)
    linear(rf_only ? zero_sensor : sensor + t * SENSORS, SENSORS, 8, model::sensor1_weight,
           model::sensor1_bias, s.sensor + t * 8, true);
  float *src = s.sensor;
  float *dst = s.sensor_t;
  for (int l = 0; l < 4; l++) {
    conv(src, 16, 8, 8, sw[l], sb[l], 2, 1 << l, true, true, dst);
    std::swap(src, dst);
  }
  for (int j = 0; j < 8; j++)
    fused[16 + j] = src[15 * 8 + j];
  fused[24] = geo[0] / 20;
  fused[25] = geo[1] / 20;
  for (int a = 0; a < 8; a++) {
    float dx = geo[0] - coords[a][0], dy = geo[1] - coords[a][1];
    fused[26] += weights[a] * fabsf(sqrtf(dx * dx + dy * dy) - ranges[a]) / 10;
  }
  fused[27] = count_anchors / 8.f;
  float hidden[32];
  linear(fused, 28, 32, model::head1_weight, model::head1_bias, hidden, true);
  linear(hidden, 32, 6, model::head2_weight, model::head2_bias, out, false);
  out[0] = geo[0] + out[0] * 5;
  out[1] = geo[1] + out[1] * 5;
  out[2] *= 5;
  out[3] *= 5;
  for (int j = 4; j < 6; j++)
    out[j] = softplus(std::min(6.f, std::max(-6.f, out[j]))) * 2 + .02f;
}
} // namespace cps
extern "C" void cps_infer(const float *rf, const float *meta, const float *mask,
                          const float *sensor, float *out, float *weights) {
  cps::ModelWorkspace s;
  float e[8 * 16 * cps::EMBED];
  for (int i = 0; i < 8 * 16; i++)
    cps::model_encode(rf + i * 128 * cps::FEATURES, meta + i * cps::META, e + i * cps::EMBED, s);
  cps::model_predict(e, mask, sensor, out, weights, s);
}
