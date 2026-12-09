#pragma once
#include "common/protocol/wire.h"
#include <cmath>
#include <cstring>
namespace cps {
// IDF HT20 order: 0..31, -32..-1 in each 64-complex block.
inline int subcarrier(int j) {
  j %= 64;
  return j < 32 ? j : j - 64;
}
inline bool bin_valid(int j, int n, bool bad) {
  int k = subcarrier(j);
  return 2 * j + 1 < n && k != 0 && std::abs(k) <= (j < 64 ? 26 : 28) && !(bad && j < 2);
}
inline void features(const int8_t *qi, int n, bool bad, float *out, int channel = 6) {
  float mag[BINS] = {}, phase[BINS] = {}, scale = 0;
  int valid = 0;
  memset(out, 0, BINS * FEATURES * sizeof(float));
  for (int j = 0; j < BINS; j++)
    if (bin_valid(j, n, bad)) {
      float q = qi[2 * j], i = qi[2 * j + 1];
      mag[j] = sqrtf(i * i + q * q);
      phase[j] = atan2f(q, i);
      scale += mag[j];
      valid++;
    }
  scale = fmaxf(scale / (valid ? valid : 1), 1.0f);
  for (int block = 0; block < 2; block++) {
    int ref = block * 64 + 8;
    if (!bin_valid(ref, n, bad))
      continue;
    float slope = 0, ms = 0;
    int pairs = 0;
    for (int j = block * 64 + 1; j < (block + 1) * 64; j++)
      if (bin_valid(j, n, bad) && bin_valid(j - 1, n, bad) &&
          subcarrier(j) == subcarrier(j - 1) + 1) {
        slope += atan2f(sinf(phase[j] - phase[j - 1]), cosf(phase[j] - phase[j - 1]));
        ms += (mag[j] - mag[j - 1]) / scale;
        pairs++;
      }
    slope /= pairs ? pairs : 1;
    ms /= pairs ? pairs : 1;
    for (int j = block * 64; j < (block + 1) * 64; j++)
      if (bin_valid(j, n, bad)) {
        float *f = out + j * FEATURES;
        float p = phase[j], rel = p - phase[ref], dp = 0;
        bool adjacent =
            j > block * 64 && bin_valid(j - 1, n, bad) && subcarrier(j) == subcarrier(j - 1) + 1;
        if (adjacent)
          dp = p - phase[j - 1];
        f[0] = mag[j] / scale * cosf(rel);
        f[1] = mag[j] / scale * sinf(rel);
        f[2] = logf(fmaxf(mag[j] / scale, 1e-4f));
        f[3] = sinf(p);
        f[4] = cosf(p);
        f[5] = adjacent ? sinf(dp) : 0;
        f[6] = adjacent ? cosf(dp) : 0;
        f[7] = sinf(rel);
        f[8] = cosf(rel);
        f[9] = mag[j] / scale - 1;
        f[10] = slope;
        f[11] = ms;
        int other = j < 64 ? j + 64 : j - 64;
        if (bin_valid(other, n, bad)) {
          f[12] = (mag[j] - mag[other]) / scale;
          f[13] = sinf(p - phase[other]);
        }
      }
  }
  for (int j = 0; j < BINS; j++) {
    float *f = out + j * FEATURES;
    int k = subcarrier(j);
    f[14] = k / 32.f;
    f[15] = j / 64;
    f[16] = ((2412 + 5 * (channel - 1) - 2437) + k * .3125f) / 35;
    f[17] = bin_valid(j, n, bad);
  }
}
inline void metadata(const RfRecord &r, float *m) {
  auto &b = r.beacon;
  auto &c = r.meta;
  memset(m, 0, META * sizeof(float));
  m[0] = c.rssi / 100.f;
  m[1] = c.noise / 100.f;
  m[2] = (c.channel - 6) / 5.f;
  m[3] = sinf(2 * 3.14159265358979323846f * (c.channel - 1) / 11);
  m[4] = cosf(2 * 3.14159265358979323846f * (c.channel - 1) / 11);
  for (int i = 0; i < 3; i++) {
    m[5 + i] = b.position[i] / 20;
    m[8 + i] = b.velocity[i] / 10;
    m[15 + i] = b.uncertainty[i] / 10;
  }
  for (int i = 0; i < 4; i++)
    m[11 + i] = b.quaternion[i];
  m[18] = b.lock;
  m[19] = b.clock_rms_us / 150;
  m[20] = c.mcs / 7.f;
  m[21] = c.sig_mode;
  m[22] = c.first_invalid;
  m[23] = c.csi_length / 384.f;
  m[24] = b.flags / 31.f;
  m[25] = b.position_source / 4.f;
  m[26] = c.secondary;
  m[27] = c.rate / 31.f;
  m[28] = c.bandwidth;
  m[29] = c.stbc / 3.f;
  m[30] = c.sgi;
  m[31] = c.fec;
  m[32] = c.aggregation;
  m[33] = c.antenna;
  m[34] = c.rx_state / 255.f;
  m[35] = c.ampdu / 255.f;
  m[36] = c.packet_length / 4095.f;
  m[37] = fmaxf(-1.f, fminf(1.f, (double(b.frame) * 25000 + 20000 - b.scheduled_us) / 25000));
  if (!(b.flags & VELOCITY))
    for (int i = 8; i < 11; i++)
      m[i] = 0;
  if (!(b.flags & ATTITUDE)) {
    m[11] = 1;
    for (int i = 12; i < 15; i++)
      m[i] = 0;
  }
  if (!(b.flags & UNCERTAINTY))
    for (int i = 15; i < 18; i++)
      m[i] = 0;
}
inline void sensors(const ImuRecord &s, const EnvRecord &e, float *f,
                    const float *motion = nullptr) {
  for (int i = 0; i < 4; i++)
    f[i] = s.q[i];
  for (int i = 0; i < 3; i++) {
    f[4 + i] = s.gyro[i] / 200;
    f[7 + i] = s.acc[i];
    f[10 + i] = s.mag[i] / 100;
    f[13 + i] = s.enu_acc[i] / 10;
    f[16 + i] = s.rpy[i] / 180;
    f[19 + i] = e.mag[i] / 100;
  }
  f[22] = e.altitude / 100;
  f[23] = e.temperature / 50;
  for (int i = 0; i < 3; i++) {
    f[24 + i] = s.raw_acc[i];
    f[27 + i] = s.raw_gyro[i] / 200;
  }
  f[30] = std::isfinite(s.temperature) ? s.temperature / 50 : 0;
  f[31] = (e.pressure - 101325) / 10000;
  f[32] = std::isfinite(s.temperature);
  for (int j = 0; j < 7; j++)
    f[33 + j] = motion ? motion[j] : 0;
}
} // namespace cps
