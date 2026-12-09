#include "common/protocol/wire.h"
#include <Arduino.h>
#include <esp_timer.h>

namespace {
constexpr char READY[] = "CPS USB BENCH v1\n";
constexpr uint32_t FRAMES = 60 * 40, FRAME_US = 25000;
constexpr size_t overhead = sizeof(cps::Header) + sizeof(uint32_t);
uint8_t batch[4 * (sizeof(cps::RfRecord) + overhead) + 20 * (sizeof(cps::ImuRecord) + overhead)];

template <typename Payload>
uint8_t *append(uint8_t *dest, cps::Record type, const Payload &payload, uint64_t local_us,
                uint32_t sequence) {
  const cps::Header header{cps::LOG_MAGIC, 1, type, sizeof(payload), local_us, 0, sequence, 0};
  memcpy(dest, &header, sizeof(header));
  memcpy(dest + sizeof(header), &payload, sizeof(payload));
  constexpr size_t protected_size = sizeof(header) + sizeof(payload);
  const uint32_t crc = cps::crc32(dest, protected_size);
  memcpy(dest + protected_size, &crc, sizeof(crc));
  return dest + protected_size + sizeof(crc);
}

void run_bench() {
  if (Serial.write(reinterpret_cast<const uint8_t *>(READY), sizeof(READY) - 1) !=
      sizeof(READY) - 1)
    return;

  const int64_t start = esp_timer_get_time();
  uint32_t sequence = 0;
  for (uint32_t frame = 0; frame < FRAMES; ++frame) {
    const int64_t epoch = start + int64_t(frame) * FRAME_US;
    while (esp_timer_get_time() < epoch)
      delay(1);
    if (!Serial || esp_timer_get_time() - epoch >= FRAME_US)
      return;

    uint8_t *dest = batch;
    cps::RfRecord rf{};
    rf.beacon.frame = frame;
    rf.meta.channel = rf.beacon.channel = frame % 11 + 1;
    rf.meta.csi_length = sizeof(rf.csi);
    for (size_t i = 0; i < sizeof(rf.csi); ++i)
      rf.csi[i] = int8_t((frame + i) & 0x7f);
    for (uint8_t anchor = 0; anchor < 4; ++anchor) {
      rf.beacon.anchor = anchor;
      rf.beacon.seal();
      dest = append(dest, cps::RF, rf, epoch + 3000 * (anchor + 1), sequence++);
    }

    cps::ImuRecord imu{};
    for (uint32_t i = 0; i < 20; ++i) {
      const uint64_t sample = epoch + i * 1250;
      imu.sample_us = uint32_t(sample);
      dest = append(dest, cps::IMU, imu, sample, sequence++);
    }
    if (Serial.write(batch, sizeof(batch)) != sizeof(batch))
      return;
  }
}
} // namespace

void setup() {
  Serial.begin();
  if (Serial.setTxBufferSize(16 * 1024) != 16 * 1024)
    Serial.println("CPS USB BENCH: TX buffer allocation failed");
  Serial.setTxTimeoutMs(25);
}

void loop() {
  if (Serial.read() == 'G')
    run_bench();
  delay(10);
}
