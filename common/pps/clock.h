#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
namespace cps {
struct UtcFix {
  int64_t epoch_us = 0;
  double lat = 0, lon = 0;
  float speed = NAN, course = NAN;
  bool position = false;
};
// Gregorian civil day conversion, independent of libc timezone.
inline int64_t civil_days(int y, unsigned m, unsigned d) {
  y -= m <= 2;
  int era = (y >= 0 ? y : y - 399) / 400;
  unsigned yy = y - era * 400, dd = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
  return era * 146097 + (yy * 365 + yy / 4 - yy / 100 + dd) - 719468;
}
inline bool parse_rmc(const char *s, UtcFix &o) {
  if (!s || *s != '$' || strlen(s) > 160)
    return false;
  const char *star = strchr(s, '*');
  if (!star || strlen(star) < 3)
    return false;
  uint8_t check = 0;
  for (auto p = s + 1; p < star; p++)
    check ^= *p;
  char *end;
  unsigned expected = strtoul(star + 1, &end, 16);
  if (end != star + 3 || check != expected)
    return false;
  char copy[164];
  size_t n = star - s - 1;
  memcpy(copy, s + 1, n);
  copy[n] = 0;
  char *f[20] = {};
  int nf = 0;
  f[nf++] = copy;
  for (size_t i = 0; i < n && nf < 20; i++)
    if (copy[i] == ',') {
      copy[i] = 0;
      f[nf++] = copy + i + 1;
    }
  if (nf < 10 || strlen(f[0]) != 5 || strcmp(f[0] + 2, "RMC") || strlen(f[1]) < 6 ||
      strlen(f[9]) != 6)
    return false;
  for (auto p = f[9]; *p; p++)
    if (*p < '0' || *p > '9')
      return false;
  if (strlen(f[1]) > 6 && (f[1][6] != '.' || strlen(f[1]) == 7))
    return false;
  for (size_t i = 0; i < strlen(f[1]); i++)
    if (!((f[1][i] >= '0' && f[1][i] <= '9') || (i == 6 && f[1][i] == '.')))
      return false;
  double tod = atof(f[1]);
  int h = int(tod / 10000), m = int(tod / 100) % 100;
  double sec = tod - h * 10000 - m * 100;
  int date = atoi(f[9]), day = date / 10000, month = date / 100 % 100, y = date % 100;
  y += y >= 80 ? 1900 : 2000;
  int md[] = {
      31, 28 + (y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)), 31, 30, 31, 30, 31, 31, 30, 31, 30,
      31};
  if (h > 23 || m > 59 || sec < 0 || sec >= 60 || month < 1 || month > 12 || day < 1 ||
      day > md[month - 1])
    return false; // leap seconds require explicit time-source policy
  o = UtcFix{};
  o.epoch_us =
      (civil_days(y, month, day) * 86400 + h * 3600 + m * 60) * 1000000 + llround(sec * 1e6);
  auto coord = [](const char *c) {
    double v = atof(c);
    int d = int(v / 100);
    return d + (v - d * 100) / 60;
  };
  o.position = !strcmp(f[2], "A") && *f[3] && *f[5] && strlen(f[4]) == 1 && strlen(f[6]) == 1;
  if (o.position) {
    if ((f[4][0] != 'N' && f[4][0] != 'S') || (f[6][0] != 'E' && f[6][0] != 'W'))
      return false;
    for (int j = 3; j <= 5; j += 2) {
      const char *p = f[j];
      if (*p < '0' || *p > '9' || strlen(p) < (j == 3 ? 4u : 5u))
        return false;
      bool dot = false;
      while (*p) {
        if (*p == '.' && !dot)
          dot = true;
        else if (*p < '0' || *p > '9')
          return false;
        p++;
      }
      if (fmod(atof(f[j]), 100) >= 60)
        return false;
    }
    o.lat = coord(f[3]) * (f[4][0] == 'S' ? -1 : 1);
    o.lon = coord(f[5]) * (f[6][0] == 'W' ? -1 : 1);
    if (fabs(o.lat) > 90 || fabs(o.lon) > 180)
      return false;
  }
  o.speed = *f[7] ? atof(f[7]) * 0.514444f : NAN;
  o.course = *f[8] ? atof(f[8]) : NAN;
  return true;
}
class Clock {
  uint64_t x[16] = {};
  int64_t y[16] = {};
  int count = 0;
  double scale = 1, offset = 0;

public:
  uint64_t last_edge = 0;
  float rms = 0;
  uint32_t rejected = 0;
  double rate() const { return scale; }
  int samples() const { return count; }
  bool locked(uint64_t now) const {
    return count >= 4 && now >= last_edge && now - last_edge <= 1500000 && rms < 150 &&
           fabs(scale - 1) < 0.001;
  }
  int64_t utc(uint64_t t) const {
    return count ? y[0] + llround(offset + scale * double(int64_t(t) - int64_t(x[0]))) : 0;
  }
  bool add(uint64_t local, int64_t epoch) {
    if (count && local <= last_edge) {
      rejected++;
      return false;
    }
    if (count && (local - last_edge > 2500000)) {
      count = 0;
      scale = 1;
      offset = 0;
    }
    if (count) {
      int64_t du = epoch - y[count - 1];
      if (du <= 0 || llabs(du - int64_t(local - last_edge)) > 2000) {
        rejected++;
        return false;
      }
    }
    if (count >= 4 && llabs(utc(local) - epoch) > 500) {
      rejected++;
      return false;
    }
    if (count == 16) {
      for (int i = 0; i < 15; i++) {
        x[i] = x[i + 1];
        y[i] = y[i + 1];
      }
      count--;
    }
    x[count] = local;
    y[count] = epoch;
    count++;
    last_edge = local;
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int i = 0; i < count; i++) {
      double a = double(x[i] - x[0]), b = double(y[i] - y[0]);
      sx += a;
      sy += b;
      sxx += a * a;
      sxy += a * b;
    }
    if (count > 1) {
      double den = count * sxx - sx * sx;
      scale = (count * sxy - sx * sy) / den;
      offset = (sy - scale * sx) / count;
    } else {
      scale = 1;
      offset = 0;
    }
    double ss = 0;
    for (int i = 0; i < count; i++) {
      double r = (y[i] - y[0]) - offset - scale * double(x[i] - x[0]);
      ss += r * r;
    }
    rms = sqrt(ss / count);
    return true;
  }
  // Configured relation: RMC integer UTC second belongs to latest PPS + offset seconds.
  bool associate(const UtcFix &fix, uint64_t edge, uint64_t arrival, int offset_seconds = 0) {
    if (!edge || arrival < edge || arrival - edge > 850000) {
      rejected++;
      return false;
    }
    return add(edge, (fix.epoch_us / 1000000 + offset_seconds) * 1000000);
  }
};
constexpr uint32_t FRAME_US = 25000;
inline uint64_t frame_of(int64_t utc_us) { return utc_us > 0 ? uint64_t(utc_us) / FRAME_US : 0; }
inline uint8_t channel_of(uint64_t frame) { return frame % 11 + 1; }
inline uint32_t slot_of(unsigned anchor) {
  constexpr uint32_t slots[8] = {3000, 6000, 9000, 12000, 15000, 18000, 21000, 23000};
  return slots[anchor % 8];
}
} // namespace cps
