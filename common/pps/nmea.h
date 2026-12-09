#pragma once
#include "clock.h"
#include "common/protocol/wire.h"
namespace cps {
// RMC date/time, GGA quality/altitude, GST standard deviations at solution epoch.
class NmeaDecoder {
  int64_t date_epoch = 0, gst_epoch = 0;
  float gst[3] = {NAN, NAN, NAN};
  uint8_t role = 0;
  GnssRecord state;
  int64_t epoch(const char *tod) const {
    if (!date_epoch || strlen(tod) < 6)
      return 0;
    double v = atof(tod);
    int h = int(v / 10000), m = int(v / 100) % 100;
    double s = v - h * 10000 - m * 100;
    if (h > 23 || m > 59 || s < 0 || s >= 60)
      return 0;
    int64_t e =
        (date_epoch / 86400000000ll) * 86400000000ll + llround((h * 3600 + m * 60 + s) * 1e6);
    if (e - date_epoch > 43200000000ll)
      e -= 86400000000ll;
    if (date_epoch - e > 43200000000ll)
      e += 86400000000ll;
    return e;
  }
  static double coordinate(const char *c) {
    double v = atof(c);
    return int(v / 100) + (v - int(v / 100) * 100) / 60;
  }
  void quality() {
    for (int i = 0; i < 3; i++)
      state.accuracy[i] = (gst_epoch == state.solution_us) ? gst[i] : NAN;
    state.truth = role == 1 && state.fix == 4 && std::isfinite(state.accuracy[0]) &&
                  std::isfinite(state.accuracy[1]) && state.accuracy[0] >= 0 &&
                  state.accuracy[1] >= 0;
    state.reserved = role;
  }

public:
  explicit NmeaDecoder(uint8_t role_ = 0) : role(role_) {}
  bool feed(const char *line, GnssRecord &output) {
    UtcFix fix;
    if (parse_rmc(line, fix)) {
      date_epoch = fix.epoch_us;
      if (state.solution_us != fix.epoch_us) {
        state = GnssRecord{};
        state.altitude = NAN;
        state.fix = fix.position ? 1 : 0;
        state.source = role ? OTHER : GPS;
      }
      state.velocity[2] = NAN;
      state.solution_us = fix.epoch_us;
      state.latitude = fix.lat;
      state.longitude = fix.lon;
      state.velocity[0] = fix.speed * sinf(fix.course * .01745329251994f);
      state.velocity[1] = fix.speed * cosf(fix.course * .01745329251994f);
      if (fix.speed == 0)
        state.velocity[0] = state.velocity[1] = 0;
      quality();
      output = state;
      return true;
    }
    if (!line || line[0] != '$' || strlen(line) > 160)
      return false;
    auto star = strchr(line, '*');
    if (!star || strlen(star) < 3)
      return false;
    uint8_t check = 0;
    for (auto p = line + 1; p < star; p++)
      check ^= *p;
    char *end;
    unsigned expected = strtoul(star + 1, &end, 16);
    if (end != star + 3 || check != expected)
      return false;
    char copy[164];
    size_t n = star - line - 1;
    memcpy(copy, line + 1, n);
    copy[n] = 0;
    char *f[20] = {};
    int nf = 0;
    f[nf++] = copy;
    for (size_t i = 0; i < n && nf < 20; i++)
      if (copy[i] == ',') {
        copy[i] = 0;
        f[nf++] = copy + i + 1;
      }
    if (strlen(f[0]) != 5 || nf < 2)
      return false;
    int64_t e = epoch(f[1]);
    if (!e)
      return false;
    if (!strcmp(f[0] + 2, "GGA") && nf >= 11) {
      if (state.solution_us != e) {
        state.velocity[0] = state.velocity[1] = state.velocity[2] = NAN;
      }
      state.solution_us = e;
      state.latitude = coordinate(f[2]) * (f[3][0] == 'S' ? -1 : 1);
      state.longitude = coordinate(f[4]) * (f[5][0] == 'W' ? -1 : 1);
      state.fix = atoi(f[6]);
      state.altitude = *f[9] ? atof(f[9]) : NAN;
      state.source = role ? (state.fix == 4 ? RTK_FIXED : state.fix == 5 ? RTK_FLOAT : GPS) : GPS;
      quality();
      output = state;
      return true;
    }
    if (!strcmp(f[0] + 2, "GST") && nf >= 9) {
      gst_epoch = e;
      gst[0] = *f[7] ? atof(f[7]) : NAN;
      gst[1] = *f[6] ? atof(f[6]) : NAN;
      gst[2] = *f[8] ? atof(f[8]) : NAN; // E=longitude, N=latitude
      if (state.solution_us == e) {
        quality();
        output = state;
        return true;
      }
    }
    return false;
  }
};
} // namespace cps
