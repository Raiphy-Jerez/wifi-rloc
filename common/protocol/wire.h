#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
namespace cps {
constexpr uint32_t BEACON_MAGIC = 0x31535043, LOG_MAGIC = 0x4c535043;
constexpr int MAX_CSI = 384, HISTORY = 16, MAX_ANCHORS = 8, BINS = 128, FEATURES = 18, META = 38,
              SENSORS = 40, EMBED = 21;
inline uint32_t crc32(const void *p, size_t n) {
  auto b = (const uint8_t *)p;
  uint32_t c = ~0u;
  while (n--) {
    c ^= *b++;
    for (int k = 0; k < 8; k++)
      c = (c >> 1) ^ (0xedb88320u & -(c & 1));
  }
  return ~c;
}
#pragma pack(push, 1)
struct Beacon {
  uint32_t magic = BEACON_MAGIC;
  uint8_t version = 1, anchor = 0;
  uint16_t length = sizeof(Beacon);
  uint32_t coordinate_frame = 1;
  int64_t utc_second = 0;
  uint64_t frame = 0;
  uint8_t channel = 1, sequence = 0, lock = 0, time_source = 1;
  float clock_rms_us = 0, clock_ppm = 0;
  int64_t scheduled_us = 0, send_us = 0;
  uint64_t send_local_us = 0;
  float position[3] = {}, velocity[3] = {}, quaternion[4] = {1, 0, 0, 0}, uncertainty[3] = {};
  uint8_t position_source = 0;
  uint16_t flags = 0;
  uint32_t crc = 0;
  void seal() { crc = crc32(this, sizeof(*this) - 4); }
  bool valid() const {
    return magic == BEACON_MAGIC && version == 1 && length == sizeof(*this) && anchor < 8 &&
           crc == crc32(this, sizeof(*this) - 4);
  }
};
enum Flags : uint16_t {
  POSITION = 1,
  VELOCITY = 2,
  ATTITUDE = 4,
  UNCERTAINTY = 8,
  PHASE_CENTER = 16
};
enum Source : uint8_t { SURVEYED = 0, RTK_FIXED = 1, RTK_FLOAT = 2, GPS = 3, OTHER = 4 };
enum Record : uint8_t {
  RF = 1,
  IMU = 2,
  ENV = 3,
  GNSS = 4,
  EVENT = 5,
  PPS = 6,
  PREDICTION = 7,
  RAW_NMEA = 8,
  CONFIG = 9,
  PARK_XY = 10
};
struct Header {
  uint32_t magic = LOG_MAGIC;
  uint8_t version = 1, type = 0;
  uint16_t length = 0;
  uint64_t local_us = 0;
  int64_t utc_us = 0;
  uint32_t sequence = 0;
  uint16_t flags = 0;
};
// CSI Q,I order is preserved exactly as supplied by IDF. No averaging/truncation.
struct RfMeta {
  uint32_t rx_us = 0;
  uint8_t mac[6] = {};
  int8_t rssi = 0, noise = 0;
  uint8_t channel = 0, secondary = 0, mcs = 0, rate = 0, bandwidth = 0, stbc = 0, sgi = 0, fec = 0,
          aggregation = 0, antenna = 0, rx_state = 0, ampdu = 0, sig_mode = 0, first_invalid = 0;
  uint16_t packet_length = 0, csi_length = 0;
};
struct RfRecord {
  Beacon beacon;
  RfMeta meta;
  int8_t csi[MAX_CSI] = {};
};
struct ImuRecord {
  uint32_t sample_us = 0;
  float raw_acc[3], raw_gyro[3], temperature, acc[3], gyro[3], mag[3], q[4], rpy[3], enu_acc[3];
  int16_t adc_acc[3], adc_gyro[3];
};
struct EnvRecord {
  uint32_t mag_us = 0, bar_us = 0;
  float mag[3], pressure, temperature, altitude;
};
struct GnssRecord {
  int64_t solution_us = 0;
  double latitude = 0, longitude = 0, altitude = 0;
  float velocity[3] = {}, accuracy[3] = {};
  uint8_t source = GPS, fix = 0, truth = 0, reserved = 0;
};
struct ClockRecord {
  uint64_t edge_us = 0;
  int64_t epoch_us = 0;
  double rate = 1;
  float rms_us = 0;
  uint32_t rejected = 0;
  uint8_t lock = 0, source = 0;
};
struct EventRecord {
  uint32_t code = 0, rf_drop = 0, imu_drop = 0, join_miss = 0, sd_errors = 0;
  uint32_t tx_errors = 0, free_heap = 0, min_heap = 0, pps_drop = 0, inference_missed = 0;
};
struct ParkPosition {
  uint8_t version = 1, history_frames = 0;
  uint16_t reserved = 0;
  uint32_t coordinate_frame = 2;
  uint64_t frame = 0;
  float x = 0, y = 0;
  uint32_t inference_us = 0, input_drops = 0;
};
struct Prediction {
  uint64_t frame = 0;
  float x = 0, y = 0, vx = 0, vy = 0, sx = 0, sy = 0;
  float attention[8] = {};
  uint32_t cost_us = 0;
  uint8_t valid = 0;
};
#pragma pack(pop)
static_assert(sizeof(Beacon) == 123, "wire ABI");
static_assert(sizeof(ParkPosition) == 32, "park position ABI");
static_assert(sizeof(Header) == 30, "log ABI");
} // namespace cps
