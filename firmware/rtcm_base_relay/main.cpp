#include <Arduino.h>
#include <WiFi.h>
#include <driver/rmt.h>
#include <esp_wifi.h>
#include <sys/socket.h>
#include "firmware/rtcm_base_relay/survey_status.h"

#ifndef CPS_RTCM_RX_PIN
#define CPS_RTCM_RX_PIN 8
#endif
#ifndef CPS_RTCM_BAUD
#define CPS_RTCM_BAUD 115200
#endif
#include <rloc_relay_credentials.h>

namespace {
constexpr uint16_t kPort = 2101;
constexpr uint8_t kChannel = 1;
// GPIO17 is reserved here because the Arduino UART can select its default TX
// when no pin is passed. Leave it physically disconnected from the base.
constexpr int kUnwiredTx = 17;
WiFiServer server(kPort);
WiFiClient laptop;
uint32_t uart_bytes = 0;
uint32_t network_bytes = 0;
uint32_t reconnects = 0;
uint32_t last_report = 0;
bool usb_capture = false;
cps::SurveyStatus survey;
constexpr gpio_num_t led_pins[] = {GPIO_NUM_38, GPIO_NUM_48};
bool led_ready[2] = {};
bool led_on = false;

void set_relay_led(bool on) {
    if (on == led_on)
        return;
    led_on = on;
    // GRB byte order. Lower duty and less green for a deeper orange.
    constexpr uint8_t orange[] = {12, 80, 0};
    rmt_item32_t bits[24] = {};
    for (unsigned i = 0; i < 24; ++i) {
        const bool set = on && (orange[i / 8] & (0x80u >> (i % 8)));
        bits[i].level0 = 1;
        bits[i].duration0 = set ? 8 : 4;
        bits[i].duration1 = set ? 4 : 8;
    }
    bits[23].duration1 += 1000; // Latch the frame with a 100 µs low pulse.

    for (unsigned i = 0; i < sizeof(led_ready) / sizeof(led_ready[0]); ++i)
        if (led_ready[i])
            rmt_write_items(rmt_channel_t(i), bits, 24, true);
}

void start_relay_led() {
    for (unsigned i = 0; i < sizeof(led_pins) / sizeof(led_pins[0]); ++i) {
        rmt_config_t config = RMT_DEFAULT_CONFIG_TX(led_pins[i], rmt_channel_t(i));
        config.clk_div = 8;
        esp_err_t result = rmt_config(&config);
        if (result == ESP_OK)
            result = rmt_driver_install(config.channel, 0, 0);
        led_ready[i] = result == ESP_OK;
        Serial.printf("RTCM relay LED orange gpio=%d result=%s\n", led_pins[i], esp_err_to_name(result));
    }
    led_on = true;
    set_relay_led(false);
}
}  // namespace

void setup() {
    Serial.begin(115200);
    Serial1.setRxBufferSize(4096);
    Serial1.begin(CPS_RTCM_BAUD, SERIAL_8N1, CPS_RTCM_RX_PIN, kUnwiredTx);
    // Initialize optional AP settings too. The Arduino 2.x softAP helper
    // fills only some fields of its stack-allocated wifi_config_t.
    constexpr char ssid[] = CPS_RTCM_AP_SSID;
    constexpr char password[] = CPS_RTCM_AP_PASSWORD;
    static_assert(sizeof(password) >= 9 && sizeof(password) <= 64, "WPA2 passphrase length");
    wifi_config_t config = {};
    static_assert(sizeof(ssid) > 1 && sizeof(ssid) - 1 <= sizeof(config.ap.ssid), "SSID length");
    memcpy(config.ap.ssid, ssid, sizeof(ssid) - 1);
    memcpy(config.ap.password, password, sizeof(password));
    config.ap.ssid_len = sizeof(ssid) - 1;
    config.ap.channel = kChannel;
    config.ap.authmode = WIFI_AUTH_WPA2_PSK;
    config.ap.pairwise_cipher = WIFI_CIPHER_TYPE_CCMP;
    config.ap.max_connection = 1;
    config.ap.beacon_interval = 100;
    WiFi.persistent(false);
    esp_err_t result = WiFi.mode(WIFI_AP) ? esp_wifi_set_config(WIFI_IF_AP, &config) : ESP_FAIL;
    if (result == ESP_OK)
        result = esp_wifi_set_bandwidth(WIFI_IF_AP, WIFI_BW_HT20);
    if (result == ESP_OK)
        result = esp_wifi_set_protocol(WIFI_IF_AP, WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G);
    if (result != ESP_OK) {
        Serial.printf("RTCM relay AP startup failed: %s\n", esp_err_to_name(result));
        return;
    }
    server.begin();
    start_relay_led();
    Serial.printf("RTCM relay %s:%u, UART RX GPIO%d at %d baud\n",
                  WiFi.softAPIP().toString().c_str(), kPort,
                  CPS_RTCM_RX_PIN, CPS_RTCM_BAUD);
}

void loop() {
    if (!laptop.connected() && server.hasClient()) {
        laptop = server.accept();
        laptop.setNoDelay(true);
        ++reconnects;
    }

    uint8_t bytes[512];
    size_t size = Serial1.read(bytes, sizeof(bytes));
    const uint32_t now_ms = millis();
    uart_bytes += size;
    survey.feed(bytes, size, now_ms);
    set_relay_led(survey.orange(now_ms));
    if (Serial.available()) {
        int command = Serial.read();
        if (command == 'G')
            usb_capture = true;
        if (command == 'S')
            usb_capture = false;
    }
    if (usb_capture && size && Serial.availableForWrite() >= static_cast<int>(size))
        Serial.write(bytes, size);
    if (size && laptop.connected()) {
        // Drop a stalled connection instead of accumulating stale corrections.
        // The laptop discards its partial RTCM frame when it reconnects.
        ssize_t sent = send(laptop.fd(), bytes, size, MSG_DONTWAIT);
        if (sent > 0) {
            network_bytes += sent;
        }
        if (sent != static_cast<ssize_t>(size)) {
            laptop.stop();
        }
    }
    if (now_ms - last_report >= 5000) {
        last_report = now_ms;
        constexpr const char *survey_names[] = {"unknown", "invalid", "surveying", "valid"};
        if (!usb_capture)
            Serial.printf("RTCM uart_bytes=%lu network_bytes=%lu connections=%lu wifi_clients=%u survey=%s\n",
                          static_cast<unsigned long>(uart_bytes),
                          static_cast<unsigned long>(network_bytes),
                          static_cast<unsigned long>(reconnects), WiFi.softAPgetStationNum(),
                          survey_names[static_cast<unsigned>(survey.state(now_ms))]);
    }
    delay(2);
}
