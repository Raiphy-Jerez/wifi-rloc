#pragma once
#include <cmath>
namespace cps {
// Independent two-axis constant-acceleration Kalman filter. RF measurement is modular.
struct AxisFusion {
  float p = 0, v = 0, P00 = 100, P01 = 0, P11 = 25;
  bool initialized = false;
  void predict(float a, float dt) {
    if (!initialized || dt <= 0 || dt > .2f)
      return;
    p += v * dt + .5f * a * dt * dt;
    v += a * dt;
    P00 += 2 * dt * P01 + dt * dt * P11 + .25f * dt * dt * dt * dt;
    P01 += dt * P11 + .5f * dt * dt * dt;
    P11 += dt * dt;
  }
  void update(float z, float speed, float sigma) {
    if (!std::isfinite(z) || !std::isfinite(speed) || !std::isfinite(sigma) || sigma <= 0)
      return;
    if (!initialized) {
      p = z;
      v = speed;
      initialized = true;
    }
    float R = fmaxf(sigma * sigma, .0025f), S = P00 + R, r = z - p;
    if (r * r > 25 * S)
      return;
    float a = P00 / S, b = P01 / S, old = P01;
    p += a * r;
    v += b * r;
    P00 *= 1 - a;
    P01 *= 1 - a;
    P11 -= b * old;
    float Kv = P11 / (P11 + 1);
    p += P01 / (P11 + 1) * (speed - v);
    v += Kv * (speed - v);
    P00 -= P01 * P01 / (P11 + 1);
    P01 *= 1 - Kv;
    P11 *= 1 - Kv;
  }
};
struct Fusion {
  AxisFusion x, y;
  void predict(float ax, float ay, float dt) {
    x.predict(ax, dt);
    y.predict(ay, dt);
  }
  void update(const float *o) {
    x.update(o[0], o[2], o[4]);
    y.update(o[1], o[3], o[5]);
  }
};
} // namespace cps
