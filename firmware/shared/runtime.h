#pragma once
#include "common/pps/clock.h"
#include "common/protocol/wire.h"
#include "settings.h"
#include <Arduino.h>
#include <esp_event.h>
#include <esp_netif.h>
#include <esp_private/wifi.h>
#include <esp_timer.h>
#include <esp_wifi.h>
#include <nvs_flash.h>
namespace cps {
extern QueueHandle_t logq, pps_queue;
extern Clock clock_map;
extern portMUX_TYPE clock_mux;
extern volatile uint32_t rf_drop, join_miss, tx_errors, pps_drop, inference_missed;
#ifdef CPS_ANCHOR
void start_anchor_led(unsigned id);
extern volatile uint32_t anchor_pps_edges, anchor_nmea_lines, anchor_rmc_valid, anchor_rmc_fix;
extern TaskHandle_t anchor_time_task;
extern QueueHandle_t anchor_aid_queue;
constexpr uint8_t ANCHOR_GNSS_DIAGNOSTIC = 250; // USB diagnostic only, outside the binary log ABI.
constexpr uint8_t ANCHOR_GNSS_AID_RESULT = 251;
struct AnchorAid {
  uint8_t size;
  uint8_t bytes[112];
};
#endif
struct LogItem {
  Header header;
  uint8_t data[sizeof(RfRecord)] = {};
};
struct Edge {
  uint64_t local;
  uint8_t source;
};
inline bool locked_time(uint64_t now, int64_t &utc) {
  portENTER_CRITICAL(&clock_mux);
  bool ok = clock_map.locked(now);
  utc = clock_map.utc(now);
  portEXIT_CRITICAL(&clock_mux);
  return ok;
}
inline bool enqueue(uint8_t type, const void *data, uint16_t n, uint64_t local = 0) {
  if (!logq || n > sizeof(LogItem::data))
    return false;
  LogItem i;
  i.header.type = type;
  i.header.local_us = local ? local : esp_timer_get_time();
  i.header.length = n;
  i.header.flags = locked_time(i.header.local_us, i.header.utc_us) ? 1 : 0;
  memcpy(i.data, data, n);
  return xQueueSend(logq, &i, 0) == pdTRUE;
}
void start_time();
void start_logger();
void start_radio(bool anchor);
#ifdef CPS_USB_LOGGER
void print_radio_health();
#endif
#if CPS_USB_GNSS
struct UsbNmea {
  char text[164];
  uint64_t arrival;
};
extern QueueHandle_t usb_nmea_queue;
#endif
void radio_frame_task(void *);
} // namespace cps
