#include "firmware/shared/runtime.h"

#ifdef CPS_ROVER_PPS_LED
#include <driver/rmt.h>

namespace {
constexpr gpio_num_t led_pins[] = {GPIO_NUM_38, GPIO_NUM_48};
bool led_ready[2] = {};

void start_pps_led() {
  for (unsigned i = 0; i < sizeof(led_pins) / sizeof(led_pins[0]); ++i) {
    rmt_config_t config = RMT_DEFAULT_CONFIG_TX(led_pins[i], rmt_channel_t(i));
    config.clk_div = 8;
    esp_err_t result = rmt_config(&config);
    if (result == ESP_OK)
      result = rmt_driver_install(config.channel, 0, 0);
    led_ready[i] = result == ESP_OK;
  }
}

void update_pps_led() {
  static int previous = -1;
  int64_t utc;
  const bool locked = cps::locked_time(esp_timer_get_time(), utc);
  const bool purple = locked || millis() % 1000 < 500;
  if (purple == previous)
    return;
  previous = purple;

  constexpr uint8_t grb[] = {0, 80, 128};
  rmt_item32_t bits[24] = {};
  for (unsigned i = 0; i < 24; ++i) {
    const bool bit = purple && (grb[i / 8] & (0x80u >> (i % 8)));
    bits[i].level0 = 1;
    bits[i].duration0 = bit ? 8 : 4;
    bits[i].duration1 = bit ? 4 : 8;
  }
  bits[23].duration1 += 1000; // Latch with a 100 µs low pulse.
  for (unsigned i = 0; i < sizeof(led_ready) / sizeof(led_ready[0]); ++i)
    if (led_ready[i])
      rmt_write_items(rmt_channel_t(i), bits, 24, true);
}
} // namespace
#endif

#ifdef CPS_PARK_INFERENCE
#include "park_inference.h"
#endif

void setup() {
  Serial.begin();
  configASSERT(Serial.setTxBufferSize(16 * 1024) == 16 * 1024);
  Serial.setTxTimeoutMs(25);
  cps::start_logger();
  cps::start_time();
#ifdef CPS_PARK_INFERENCE
  cps::start_park_inference();
#endif
  cps::start_radio(false);
#ifdef CPS_ROVER_PPS_LED
  start_pps_led();
#endif
}

void loop() {
#ifdef CPS_ROVER_PPS_LED
  update_pps_led();
  delay(20);
#else
  delay(100);
#endif
}
