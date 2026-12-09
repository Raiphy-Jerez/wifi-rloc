#include "common/protocol/association.h"
#include "runtime.h"
#ifdef CPS_PARK_INFERENCE
#include "firmware/rover_usb_rf/park_inference.h"
#endif
namespace cps {
static bool is_anchor = false, radio_ready = false;
static int anchor_id = 0;
struct RawCsi {
  RfMeta meta;
  int8_t csi[MAX_CSI];
  uint64_t local;
};
struct RawPacket {
  Beacon b;
  uint32_t rx;
  uint8_t mac[6];
  uint64_t local;
};
static QueueHandle_t csiq, pktq;
#ifdef CPS_USB_LOGGER
static volatile uint32_t csi_callbacks, data_callbacks, beacon_candidates, beacons_valid,
    csi_matched;
static uint8_t last_beacon_mac[6]; // Updated by the two callbacks on the same Wi-Fi task.
static bool beacon_mac_known;
static volatile uint32_t source_csi, last_source_counter, last_packet_counter;
static volatile uint8_t last_packet_phy, last_packet_rate, last_packet_mcs;
void print_radio_health() {
  uint8_t channel = 0;
  wifi_second_chan_t secondary;
  esp_wifi_get_channel(&channel, &secondary);
  Serial.printf("CPS RF ch=%u csi=%u data=%u candidates=%u valid=%u matched=%u "
                "source_csi=%u csi_counter=%u packet_counter=%u phy=%u rate=%u mcs=%u\n",
                channel, csi_callbacks, data_callbacks, beacon_candidates, beacons_valid,
                csi_matched, source_csi, last_source_counter, last_packet_counter, last_packet_phy,
                last_packet_rate, last_packet_mcs);
}
#endif
static void csi_cb(void *, wifi_csi_info_t *info) {
  if (!info || !info->buf || info->len > MAX_CSI) {
    rf_drop++;
    return;
  }
#ifdef CPS_USB_LOGGER
  csi_callbacks++;
  if (beacon_mac_known && memcmp(last_beacon_mac, info->mac, 6) == 0) {
    source_csi++;
    last_source_counter = info->rx_ctrl.timestamp;
  }
#endif
  RawCsi r{};
  r.local = esp_timer_get_time();
  auto &m = r.meta;
  auto &c = info->rx_ctrl;
  m.rx_us = c.timestamp;
  memcpy(m.mac, info->mac, 6);
  m.rssi = c.rssi;
  m.noise = c.noise_floor;
  m.channel = c.channel;
  m.secondary = c.secondary_channel;
  m.mcs = c.mcs;
  m.rate = c.rate;
  m.bandwidth = c.cwb;
  m.stbc = c.stbc;
  m.sgi = c.sgi;
  m.fec = c.fec_coding;
  m.aggregation = c.aggregation;
  m.antenna = c.ant;
  m.rx_state = c.rx_state;
  m.ampdu = c.ampdu_cnt;
  m.sig_mode = c.sig_mode;
  m.first_invalid = info->first_word_invalid;
  m.packet_length = c.sig_len;
  m.csi_length = info->len;
  memcpy(r.csi, info->buf, info->len);
  if (xQueueSend(csiq, &r, 0) != pdTRUE)
    rf_drop++;
}
static void packet_cb(void *data, wifi_promiscuous_pkt_type_t type) {
  if (type != WIFI_PKT_DATA)
    return;
#ifdef CPS_USB_LOGGER
  data_callbacks++;
#endif
  auto *p = (wifi_promiscuous_pkt_t *)data;
  // Fixed non-QoS broadcast data header (24), LLC/SNAP (8), then versioned beacon.
  if (p->rx_ctrl.sig_len < 32 + sizeof(Beacon) + 4 || p->payload[0] != 0x08 || p->payload[1] != 0)
    return;
  const uint8_t llc[8] = {0xaa, 0xaa, 3, 0, 0, 0, 0x88, 0xb5};
  if (memcmp(p->payload + 24, llc, 8))
    return;
#ifdef CPS_USB_LOGGER
  beacon_candidates++;
  memcpy(last_beacon_mac, p->payload + 10, 6);
  beacon_mac_known = true;
  last_packet_counter = p->rx_ctrl.timestamp;
  last_packet_phy = p->rx_ctrl.sig_mode;
  last_packet_rate = p->rx_ctrl.rate;
  last_packet_mcs = p->rx_ctrl.mcs;
#endif
  RawPacket r;
  memcpy(&r.b, p->payload + 32, sizeof(Beacon));
  r.rx = p->rx_ctrl.timestamp;
  memcpy(r.mac, p->payload + 10, 6);
  r.local = esp_timer_get_time();
  if (xQueueSend(pktq, &r, 0) != pdTRUE)
    rf_drop++;
}
static void join_task(void *) {
  static RawPacket packets[16] = {};
  static RawCsi csis[16] = {};
  bool pv[16] = {}, cv[16] = {};
  unsigned pi = 0, ci = 0;
  for (;;) {
    RawPacket p;
    while (xQueueReceive(pktq, &p, 0)) {
      if (!p.b.valid() || p.b.coordinate_frame != SITE_FRAME ||
          p.b.channel != CHANNELS[p.b.frame % (sizeof(CHANNELS) / sizeof(CHANNELS[0]))])
        continue;
#ifdef CPS_USB_LOGGER
      beacons_valid++;
#endif
      if (pv[pi])
        join_miss++;
      packets[pi] = p;
      pv[pi] = true;
      pi = (pi + 1) % 16;
    }
    RawCsi c;
    while (xQueueReceive(csiq, &c, 0)) {
      if (cv[ci])
        join_miss++;
      csis[ci] = c;
      cv[ci] = true;
      ci = (ci + 1) % 16;
    }
    uint64_t now = esp_timer_get_time();
    for (int i = 0; i < 16; i++)
      if (pv[i]) {
        auto &p = packets[i];
        bool joined = false;
        for (int j = 0; j < 16; j++)
          if (cv[j] && same_packet(csis[j].meta, p.rx, p.mac, p.b.channel)) {
#ifdef CPS_USB_LOGGER
            csi_matched++;
#endif
            RfRecord r;
            r.beacon = p.b;
            r.meta = csis[j].meta;
            memcpy(r.csi, csis[j].csi, MAX_CSI);
            if (!enqueue(RF, &r, sizeof(r), csis[j].local))
              rf_drop++;
#ifdef CPS_PARK_INFERENCE
            queue_park_packet(r, csis[j].local);
#endif
            cv[j] = false;
            pv[i] = false;
            joined = true;
            break;
          }
        if (!joined && now - p.local > 50000) {
          pv[i] = false;
          join_miss++;
        }
      }
    for (int j = 0; j < 16; j++)
      if (cv[j] && now - csis[j].local > 50000) {
        cv[j] = false;
        join_miss++;
      }
    vTaskDelay(1);
  }
}
void start_radio(bool anchor) {
  is_anchor = anchor;
  ESP_ERROR_CHECK(nvs_flash_init());
  ESP_ERROR_CHECK(esp_netif_init());
  ESP_ERROR_CHECK(esp_event_loop_create_default());
  wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
  if (anchor)
    cfg.ampdu_tx_enable = 0; // The IDF fixed-rate TX path requires aggregation disabled.
  ESP_ERROR_CHECK(esp_wifi_init(&cfg));
  ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
  ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
  wifi_country_t country = {"US", 1, 11, 20, WIFI_COUNTRY_POLICY_MANUAL};
  ESP_ERROR_CHECK(esp_wifi_set_country(&country));
  ESP_ERROR_CHECK(esp_wifi_set_protocol(WIFI_IF_STA,
                                        WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N));
  ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20));
  if (anchor) // Set the rate of raw broadcasts explicitly before starting Wi-Fi.
    ESP_ERROR_CHECK(esp_wifi_config_80211_tx_rate(WIFI_IF_STA, WIFI_PHY_RATE_MCS0_LGI));
  ESP_ERROR_CHECK(esp_wifi_start());
  ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
  if (anchor) {
    if (CPS_ANCHOR_ID >= 0) {
      anchor_id = CPS_ANCHOR_ID;
    } else if (CPS_ANCHOR_J0 >= 0 && CPS_ANCHOR_J1 >= 0) {
      pinMode(CPS_ANCHOR_J0, INPUT_PULLUP);
      pinMode(CPS_ANCHOR_J1, INPUT_PULLUP);
      anchor_id = !digitalRead(CPS_ANCHOR_J0) + 2 * !digitalRead(CPS_ANCHOR_J1);
    } else {
      Serial.println("CONFIG_REQUIRED: anchor ID jumpers or compile-time ID");
      return;
    }
    if (anchor_id < 0 || anchor_id >= int(ANCHOR_COUNT)) {
      Serial.println("CONFIG_REQUIRED: anchor coordinate missing");
      return;
    }
    Serial.printf("CPS A%d gnss_rx=%d gnss_tx=%d pps=%d baud=%d rmc_pps_offset=%d\n", anchor_id,
                  CPS_GNSS_RX, CPS_GNSS_TX, CPS_PPS_PIN, CPS_GNSS_BAUD, CPS_NMEA_PPS_OFFSET);
#ifdef CPS_ANCHOR
    start_anchor_led(anchor_id);
#endif
    // Pinned IDF private API. Bench verify HT packets actually produce LLTF+HTLTF.
    ESP_ERROR_CHECK(esp_wifi_internal_set_fix_rate(WIFI_IF_STA, true, WIFI_PHY_RATE_MCS0_LGI));
  } else {
    if (CPS_ROVER_FIXED_CHANNEL) {
      static_assert(CPS_ROVER_FIXED_CHANNEL <= 11, "fixed US Wi-Fi channel");
      ESP_ERROR_CHECK(esp_wifi_set_channel(CPS_ROVER_FIXED_CHANNEL, WIFI_SECOND_CHAN_NONE));
    }
    csiq = xQueueCreate(16, sizeof(RawCsi));
    pktq = xQueueCreate(16, sizeof(RawPacket));
    wifi_csi_config_t c = {};
    c.lltf_en = true;
    c.htltf_en = true;
    c.stbc_htltf2_en = true;
    c.ltf_merge_en = false;
    c.channel_filter_en = false;
    c.manu_scale = false;
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(csi_cb, nullptr));
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&c));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_rx_cb(packet_cb));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));
    xTaskCreatePinnedToCore(join_task, "rf_join", 4096, nullptr, 3, nullptr, 0);
  }
  radio_ready = true;
  if (anchor || !CPS_ROVER_FIXED_CHANNEL)
    xTaskCreatePinnedToCore(radio_frame_task, "tdma", 4096, nullptr, 5, nullptr, 0);
}
void radio_frame_task(void *) {
  uint64_t previous = ~0ull, sent = ~0ull;
  int channel = 0;
  uint8_t mac[6];
  esp_wifi_get_mac(WIFI_IF_STA, mac);
  for (;;) {
    uint64_t now = esp_timer_get_time();
    int64_t utc;
    bool lock = locked_time(now, utc);
    if (!radio_ready || !lock) {
      vTaskDelay(1);
      continue;
    }
    uint64_t frame = frame_of(utc);
    int ch = CHANNELS[frame % (sizeof(CHANNELS) / sizeof(CHANNELS[0]))];
    if (frame != previous) {
      if (ch != channel) {
        if (esp_wifi_set_channel(ch, WIFI_SECOND_CHAN_NONE) != ESP_OK) {
          tx_errors++;
          vTaskDelay(1);
          continue;
        }
        channel = ch;
      }
      previous = frame;
    }
    if (is_anchor && sent != frame) {
      int64_t scheduled = frame * FRAME_US + SLOTS[anchor_id], wait = scheduled - utc;
      if (wait > 0 && wait < 1100) {
        delayMicroseconds(wait);
        now = esp_timer_get_time();
        if (!locked_time(now, utc))
          continue;
      }
      if (utc >= scheduled) {
        sent = frame;
        if (utc - scheduled > 500) {
          tx_errors++;
          continue;
        }
        for (int seq = 0; seq < CPS_BEACONS_PER_SLOT; seq++) {
          Beacon b;
          b.anchor = anchor_id;
          b.coordinate_frame = SITE_FRAME;
          b.utc_second = utc / 1000000;
          b.frame = frame;
          b.channel = ch;
          b.sequence = seq;
          b.lock = 1;
          b.scheduled_us = scheduled + seq * 600;
          b.send_local_us = esp_timer_get_time();
          if (!locked_time(b.send_local_us, b.send_us))
            break;
          portENTER_CRITICAL(&clock_mux);
          b.clock_rms_us = clock_map.rms;
          b.clock_ppm = (clock_map.rate() - 1) * 1e6;
          portEXIT_CRITICAL(&clock_mux);
          memcpy(b.position, ANCHORS[anchor_id], 12);
          b.position_source = SURVEYED;
          b.flags = POSITION | VELOCITY;
          b.seal();
          uint8_t packet[32 + sizeof(Beacon)] = {};
          packet[0] = 0x08;
          memset(packet + 4, 255, 6);
          memcpy(packet + 10, mac, 6);
          memset(packet + 16, 255, 6);
          const uint8_t llc[8] = {0xaa, 0xaa, 3, 0, 0, 0, 0x88, 0xb5};
          memcpy(packet + 24, llc, 8);
          memcpy(packet + 32, &b, sizeof(b));
          if (esp_wifi_80211_tx(WIFI_IF_STA, packet, sizeof(packet), true) != ESP_OK)
            tx_errors++;
          if (seq + 1 < CPS_BEACONS_PER_SLOT) {
            delayMicroseconds(600);
            utc += 600;
          }
        }
      }
    }
    vTaskDelay(1);
  }
}
} // namespace cps
