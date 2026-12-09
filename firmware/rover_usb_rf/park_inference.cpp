#include "park_inference.h"
#include "common/model/field/field_rbf.h"
#include "common/model/park_fingerprint.h"
#include "firmware/shared/runtime.h"
#include <new>

namespace cps {
namespace {
struct Packet {
  uint64_t frame;
  uint64_t local_us;
  int8_t qi[256];
  int8_t rssi;
  uint8_t anchor, sequence;
};
struct Pending {
  uint64_t frame = 0;
  uint8_t mask = 0;
  Packet packets[4];
};

QueueHandle_t inputs;
uint32_t input_drops = 0;
park::Fingerprint history;
Pending pending[4] = {};
constexpr int64_t join_grace_us = 5000;

void reset_history() {
  history.~Fingerprint();
  new (&history) park::Fingerprint;
}

void accept(const Packet &p) {
  auto &slot = pending[p.frame % 4];
  if (slot.frame != p.frame) {
    if (slot.mask && slot.frame > p.frame)
      return;
    slot.frame = p.frame;
    slot.mask = 0;
  }
  const auto &prior = slot.packets[p.anchor];
  if ((slot.mask & (1u << p.anchor)) && (prior.sequence > p.sequence ||
      (prior.sequence == p.sequence && prior.local_us >= p.local_us)))
    return;
  slot.mask |= 1u << p.anchor;
  slot.packets[p.anchor] = p;
}

void inference(void *) {
  uint64_t last_closed = 0, first_signal = 0, last_signal = 0;
  for (;;) {
    Packet p;
    for (unsigned budget = 0; budget < 32 && xQueueReceive(inputs, &p, 0); ++budget) {
      if (p.frame > last_closed)
        accept(p);
      else
        __atomic_add_fetch(&input_drops, 1, __ATOMIC_RELAXED);
    }
    int64_t utc;
    if (!locked_time(esp_timer_get_time(), utc)) {
      if (first_signal || last_closed) {
        reset_history();
        for (auto &slot : pending)
          slot.mask = 0;
        first_signal = last_signal = last_closed = 0;
      }
      vTaskDelay(1);
      continue;
    }
    // Delay release to give the CSI/data join time to finish. Use only closed frames.
    const uint64_t closed = frame_of(utc - join_grace_us) - 1;
    if (last_closed && closed < last_closed) {
      reset_history();
      for (auto &slot : pending)
        slot.mask = 0;
      first_signal = last_signal = last_closed = 0;
    }
    if (closed != last_closed) {
      if (last_closed && closed > last_closed + 1)
        inference_missed += closed - last_closed - 1;
      last_closed = closed;
      auto &slot = pending[closed % 4];
      const bool received = slot.frame == closed && slot.mask;
      if (received) {
        if (!last_signal || closed - last_signal > 16) {
          reset_history();
          first_signal = closed;
        }
        last_signal = closed;
      }
      if (last_signal && closed - last_signal < 16) {
        const uint64_t begin = esp_timer_get_time();
        history.advance(closed);
        if (received) {
          for (unsigned a = 0; a < 4; ++a) {
            if (slot.mask & (1u << a)) {
              const Packet &s = slot.packets[a];
              history.observe(a, s.rssi, s.qi, sizeof(s.qi));
            }
          }
          slot.mask = 0;
        }
        float features[park::Features];
        if (history.extract(features)) {
          float xy[2];
          field_rbf_predict(features, xy);
          ParkPosition pos;
          pos.frame = closed;
          pos.x = xy[0];
          pos.y = xy[1];
          pos.input_drops = __atomic_load_n(&input_drops, __ATOMIC_RELAXED);
          pos.history_frames = std::min<uint64_t>(park::Frames, closed - first_signal + 1);
          pos.inference_us = esp_timer_get_time() - begin;
          // Leave log slots for raw RF, timing and GNSS records when USB falls behind.
          if (uxQueueSpacesAvailable(logq) <= 4 || !enqueue(PARK_XY, &pos, sizeof(pos)))
            ++inference_missed;
        }
      }
    }
    vTaskDelay(1);
  }
}
} // namespace

void queue_park_packet(const RfRecord &rf, uint64_t callback_us) {
  const auto &b = rf.beacon;
  int64_t utc;
  if (!b.lock || !(b.flags & POSITION) || b.anchor >= 4 || rf.meta.rx_state ||
      rf.meta.bandwidth || rf.meta.csi_length != 256 || !locked_time(callback_us, utc) ||
      frame_of(utc) != b.frame)
    return;
  Packet p;
  p.frame = b.frame;
  p.anchor = b.anchor;
  p.sequence = b.sequence;
  p.local_us = callback_us;
  p.rssi = rf.meta.rssi;
  memcpy(p.qi, rf.csi, sizeof(p.qi));
  if (xQueueSend(inputs, &p, 0) != pdTRUE)
    __atomic_add_fetch(&input_drops, 1, __ATOMIC_RELAXED);
}

void start_park_inference() {
  inputs = xQueueCreate(24, sizeof(Packet));
  configASSERT(inputs);
  const auto ok = xTaskCreatePinnedToCore(inference, "park_xy", 8192, nullptr, 1, nullptr, 1);
  configASSERT(ok == pdPASS);
}
} // namespace cps
