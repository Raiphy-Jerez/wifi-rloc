#include "common/model/fusion.h"
#include "common/model/motion.h"
#include "common/pps/clock.h"
#include "common/pps/nmea.h"
#include "common/pps/ubx_timepulse.h"
#include "common/protocol/association.h"
#include "common/protocol/wire.h"
#include "common/rf_features/features.h"
#include "firmware/rtcm_base_relay/survey_status.h"
#include <cassert>
extern "C" {
int64_t timepulse_epoch(const uint8_t *bytes, unsigned count) {
  cps::UbxTimepulse pulse;
  int64_t epoch = 0;
  for (unsigned i = 0; i < count; ++i)
    pulse.feed(bytes[i], 18, epoch);
  return epoch;
}

void relay_survey(const uint8_t *data, const unsigned *sizes, const uint32_t *times,
                  unsigned count, uint8_t *out) {
  cps::SurveyStatus status;
  for (unsigned i = 0; i < count; ++i) {
    status.feed(data, sizes[i], times[i]);
    data += sizes[i];
    out[2 * i] = static_cast<uint8_t>(status.state(times[i]));
    out[2 * i + 1] = status.orange(times[i]);
  }
}

void motion_accumulate(const int64_t *times, const float *acc, int n, int64_t frame, float *out) {
  cps::MotionAccumulator m;
  for (int i = 0; i < n; i++)
    m.add(times[i], acc + i * 3);
  auto b = m.get(frame);
  for (int j = 0; j < 3; j++) {
    out[j] = b.dv[j];
    out[j + 3] = b.dp[j] / .025f;
  }
  out[6] = b.seconds / .025f;
}
void extract_features_channel(const int8_t *qi, int n, int bad, int ch, float *out) {
  cps::features(qi, n, bad, out, ch);
}

void extract_features(const int8_t *qi, int n, int bad, float *out) {
  cps::features(qi, n, bad, out);
}
void extract_meta(const uint8_t *data, float *out) {
  cps::RfRecord r;
  memcpy(&r, data, sizeof(r));
  cps::metadata(r, out);
}
void extract_sensor(const uint8_t *si, const uint8_t *se, float *out) {
  cps::ImuRecord i;
  cps::EnvRecord e;
  memcpy(&i, si, sizeof(i));
  memcpy(&e, se, sizeof(e));
  cps::sensors(i, e, out);
}
int parse_epoch(const char *line, int64_t *epoch) {
  cps::UtcFix f;
  if (!cps::parse_rmc(line, f))
    return 0;
  *epoch = f.epoch_us;
  return 1;
}
int beacon_valid(const uint8_t *data) {
  cps::Beacon b;
  memcpy(&b, data, sizeof(b));
  return b.valid();
}
int nmea_sequence(const char *rmc, const char *gga, const char *gst, uint8_t *output) {
  cps::NmeaDecoder p(1);
  cps::GnssRecord g;
  assert(p.feed(rmc, g));
  assert(p.feed(gga, g));
  assert(p.feed(gst, g));
  memcpy(output, &g, sizeof(g));
  return 1;
}
int association_checks() {
  cps::RfMeta m;
  m.rx_us = 0xffffffff;
  m.channel = 11;
  uint8_t mac[6] = {2, 3, 4, 5, 6, 7};
  memcpy(m.mac, mac, 6);
  assert(cps::same_packet(m, 0xffffffff, mac, 11));
  assert(!cps::same_packet(m, 0, mac, 11));
  assert(!cps::same_packet(m, 0xffffffff, mac, 10));
  mac[5]++;
  assert(!cps::same_packet(m, 0xffffffff, mac, 11));
  return 1;
}
int clock_checks() {
  cps::Clock c;
  int64_t base = 8000000;
  for (int i = 0; i < 12; i++)
    assert(c.add(1000000 + 1000020ull * i, base + 1000000ll * i));
  assert(c.locked(12000220));
  assert(fabs(c.rate() - 1 / 1.00002) < 1e-9);
  assert(llabs(c.utc(6500110) - (base + 5500000)) < 2);
  assert(!c.locked(15000000));
  assert(!c.add(12000220, base + 11000000));
  assert(c.add(20000000, base + 19000000));
  assert(!c.locked(20000000));
  for (int i = 1; i <= 4; i++)
    assert(c.add(20000000 + 1000020ull * i, base + 19000000 + 1000000ll * i));
  assert(c.locked(24000080));
  cps::Clock a;
  cps::UtcFix f;
  f.epoch_us = base;
  assert(a.associate(f, 2000000, 2200000));
  assert(a.utc(2000000) == base);
  assert(!a.associate(f, 3000000, 4000000));
  assert(cps::frame_of(1000000) == 40);
  for (int i = 0; i < 44; i++)
    assert(cps::channel_of(i) == i % 11 + 1);
  assert(cps::slot_of(3) == 12000);
  return 1;
}
int fusion_checks() {
  cps::Fusion f;
  float z[] = {2, 3, 0, 0, .1, .1};
  f.update(z);
  f.predict(1, 0, .1);
  assert(f.x.p > 2);
  assert(f.y.p == 3);
  float old = f.x.p;
  z[0] = 10000;
  f.update(z);
  assert(f.x.p == old);
  return 1;
}
}
