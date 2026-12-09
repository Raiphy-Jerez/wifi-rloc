#include "firmware/shared/runtime.h"
#include <driver/rmt.h>

namespace cps {
#ifdef CPS_ANCHOR_RGB_PIN
namespace {
constexpr unsigned anchor_count = 4;
constexpr int64_t loop_us = 2000000;
constexpr int64_t white_us = 250000;
// WS2812/SK6812 use GRB byte order. Preserve yellow's green-to-red ratio.
constexpr uint8_t colors[anchor_count][3] = {{0, 0, 128}, {128, 0, 0}, {0, 128, 0}, {102, 128, 0}};
constexpr uint8_t white_color[] = {255, 255, 255};
constexpr const char *names[] = {"blue", "green", "red", "yellow"};
constexpr int pins[] = {CPS_ANCHOR_RGB_PIN, CPS_ANCHOR_RGB_ALT_PIN};
bool ready[sizeof(pins) / sizeof(pins[0])] = {};
unsigned led_id = anchor_count;
bool showing_white = false;

constexpr bool white_at(unsigned id, int64_t utc) {
  return id < anchor_count && utc >= 0 && utc % loop_us / white_us == id;
}
static_assert(white_at(0, 0) && white_at(0, 249999) && !white_at(0, 250000));
static_assert(white_at(1, 250000) && white_at(1, 499999) && !white_at(1, 500000));
static_assert(white_at(2, 500000) && white_at(2, 749999) && !white_at(2, 750000));
static_assert(white_at(3, 750000) && white_at(3, 999999) && !white_at(3, 1000000));
static_assert(!white_at(0, 1999999) && white_at(0, 2000000) && !white_at(4, 1000000));

esp_err_t write_color(rmt_channel_t channel, const uint8_t *grb) {
  rmt_item32_t bits[24] = {};
  for (unsigned i = 0; i < 24; ++i) {
    const bool set = grb[i / 8] & (0x80u >> (i % 8));
    bits[i].level0 = 1;
    bits[i].duration0 = set ? 8 : 4;
    bits[i].duration1 = set ? 4 : 8;
  }
  bits[23].duration1 += 1000; // Latch the frame with a 100 µs low pulse.
  return rmt_write_items(channel, bits, 24, true);
}
} // namespace
#endif

void start_anchor_led(unsigned id) {
#ifdef CPS_ANCHOR_RGB_PIN
  if (id >= anchor_count)
    return;
  led_id = id;
  for (unsigned i = 0; i < sizeof(pins) / sizeof(pins[0]); ++i) {
    if (pins[i] < 0 || (i > 0 && pins[i] == pins[0]))
      continue;
    rmt_config_t config = RMT_DEFAULT_CONFIG_TX(gpio_num_t(pins[i]), rmt_channel_t(i));
    config.clk_div = 8; // 100 ns at the ESP32-S3's 80 MHz APB clock.
    esp_err_t rc = rmt_config(&config);
    if (rc == ESP_OK)
      rc = rmt_driver_install(config.channel, 0, 0);
    ready[i] = rc == ESP_OK;
    if (ready[i])
      rc = write_color(config.channel, colors[id]);
    Serial.printf("CPS A%u LED %s gpio=%d result=%s\n", id, names[id], pins[i], esp_err_to_name(rc));
  }
#else
  (void)id;
#endif
}

void update_anchor_led() {
#ifdef CPS_ANCHOR_RGB_PIN
  if (led_id >= anchor_count)
    return;
  int64_t utc;
  const bool white = locked_time(esp_timer_get_time(), utc) && white_at(led_id, utc);
  if (white == showing_white)
    return;
  showing_white = white;
  for (unsigned i = 0; i < sizeof(ready) / sizeof(ready[0]); ++i)
    if (ready[i])
      write_color(rmt_channel_t(i), white ? white_color : colors[led_id]);
#endif
}
} // namespace cps

void setup() {
  Serial.begin(115200);
  cps::start_logger();
  cps::start_time();
  cps::start_radio(true);
}
void loop() {
  cps::update_anchor_led();
  delay(5);
}
