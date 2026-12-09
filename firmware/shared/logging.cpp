#include "runtime.h"
#ifdef CPS_USB_LOGGER
#include "rf_build_metadata.h"
#endif
namespace cps {
QueueHandle_t logq = nullptr;
#ifdef CPS_USB_LOGGER
static size_t encode_log(uint8_t *bytes, const LogItem &item) {
  const size_t size = sizeof(Header) + item.header.length;
  memcpy(bytes, &item.header, sizeof(Header));
  memcpy(bytes + sizeof(Header), item.data, item.header.length);
  uint32_t crc = crc32(bytes, size);
  memcpy(bytes + size, &crc, sizeof(crc));
  return size + sizeof(crc);
}

static EventRecord health(uint32_t code = 0) {
  // Keep the version-1 event layout for USB readers.
  return {code, rf_drop, 0, join_miss, 0, tx_errors, ESP.getFreeHeap(), ESP.getMinFreeHeap(),
          pps_drop, inference_missed};
}

static bool write_usb(const LogItem &item) {
  uint8_t bytes[sizeof(Header) + sizeof(RfRecord) + sizeof(uint32_t)];
  const size_t size = encode_log(bytes, item);
  return Serial && Serial.write(bytes, size) == size;
}

#if CPS_USB_GNSS
static int read_usb_command() {
  static UsbNmea packet{};
  static size_t length = 0;
  for (unsigned budget = 0; budget < 256 && Serial.available(); ++budget) {
    int byte = Serial.read();
    if (byte == '$') {
      length = 1;
      packet.text[0] = '$';
    } else if (!length) {
      return byte;
    } else if (byte == '\n') {
      if (packet.text[length - 1] == '\r')
        --length;
      packet.text[length] = 0;
      packet.arrival = esp_timer_get_time();
      if (usb_nmea_queue && xQueueSend(usb_nmea_queue, &packet, 0) != pdTRUE)
        pps_drop++;
      length = 0;
    } else if (length < sizeof(packet.text) - 1) {
      packet.text[length++] = char(byte);
    } else {
      length = 0;
    }
  }
  return -1;
}
#endif

static void log_task(void *) {
  static constexpr char READY[] = "CPS USB RF v1\n";
  bool recording = false;
  uint32_t sequence = 0, last_health = millis();
  LogItem item;
  for (;;) {
#if CPS_USB_GNSS
    const int command = read_usb_command();
#else
    const int command = Serial.read();
#endif
    if (command == '?' && !recording)
      print_radio_health();
    if (command == 'G' && !recording && Serial) {
      xQueueReset(logq);
      sequence = 0;
      last_health = millis();
      if (Serial.write(reinterpret_cast<const uint8_t *>(READY), sizeof(READY) - 1) ==
          sizeof(READY) - 1) {
        Serial.printf("{\"build\":%s,\"capture_profile\":\"usb_rf\",\"wiring\":{\"gnss_rx\":%d,"
                      "\"gnss_tx\":%d,\"pps\":%d,\"baud\":%d,\"rmc_pps_offset_seconds\":%d,"
                      "\"truth_rx\":%d,\"truth_tx\":%d,\"truth_pps\":%d,\"truth_baud\":%d},"
                      "\"fixed_channel\":%d,\"main_gnss_is_truth\":%d,\"usb_gnss\":%d}\n",
                      BUILD_METADATA, CPS_GNSS_RX, CPS_GNSS_TX, CPS_PPS_PIN, CPS_GNSS_BAUD,
                      CPS_NMEA_PPS_OFFSET, CPS_TRUTH_RX, CPS_TRUTH_TX, CPS_TRUTH_PPS,
                      CPS_TRUTH_BAUD, CPS_ROVER_FIXED_CHANNEL, CPS_MAIN_GNSS_IS_TRUTH,
                      CPS_USB_GNSS);
        recording = true;
      }
    }
    if (recording && command == 'S') {
      const UBaseType_t queued = uxQueueMessagesWaiting(logq);
      for (UBaseType_t i = 0; i < queued && recording; ++i) {
        if (!xQueueReceive(logq, &item, 0))
          break;
        item.header.sequence = sequence++;
        recording = write_usb(item);
        if (!recording)
          tx_errors++;
      }
    }
    if (recording && (command == 'S' || millis() - last_health >= 1000)) {
      LogItem status;
      status.header.type = EVENT;
      status.header.local_us = esp_timer_get_time();
      status.header.flags = locked_time(status.header.local_us, status.header.utc_us) ? 1 : 0;
      status.header.sequence = sequence++;
      const EventRecord event = health(command == 'S' ? 1 : 0);
      status.header.length = sizeof(event);
      memcpy(status.data, &event, sizeof(event));
      recording = write_usb(status) && command != 'S';
      last_health = millis();
    }
    if (xQueueReceive(logq, &item, pdMS_TO_TICKS(10)) && recording) {
      item.header.sequence = sequence++;
      recording = write_usb(item);
      if (!recording)
        tx_errors++;
    }
  }
}
#elif defined(CPS_ANCHOR)
static bool valid_aid(const AnchorAid &aid) {
  if (aid.size < 8 || aid.bytes[0] != 0xb5 || aid.bytes[1] != 0x62 || aid.bytes[2] != 0x0b ||
      aid.bytes[5] != 0 || aid.bytes[4] != aid.size - 8)
    return false;
  const uint8_t id = aid.bytes[3], size = aid.bytes[4];
  if (!((id == 0x31 && (size == 104 || size == 1 || size == 0)) || (id == 0x01 && size == 48)))
    return false;
  uint8_t a = 0, b = 0;
  for (unsigned i = 2; i < aid.size - 2u; ++i) {
    a += aid.bytes[i];
    b += a;
  }
  return a == aid.bytes[aid.size - 2] && b == aid.bytes[aid.size - 1];
}

static void service_anchor_console() {
  static AnchorAid aid{};
  static int digits = -1;
  for (unsigned budget = 0; budget < 256 && Serial.available(); ++budget) {
    int c = Serial.read();
    if (c == '+') {
      digits = 0;
    } else if (c == '?' && digits < 0 && anchor_time_task) {
      Serial.println("CPS GNSS POLL");
      xTaskNotifyGive(anchor_time_task);
    } else if (digits >= 0 && c == '\n') {
      aid.size = digits / 2;
      if (digits % 2 || !valid_aid(aid) || !anchor_aid_queue || CPS_GNSS_TX < 0 ||
          !xQueueSend(anchor_aid_queue, &aid, 0))
        Serial.println("CPS GNSS AID 0");
      digits = -1;
    } else if (digits >= 0) {
      int nibble = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
      if (nibble < 0 || unsigned(digits) >= 2 * sizeof(aid.bytes)) {
        Serial.println("CPS GNSS AID 0");
        digits = -1;
      } else {
        if (digits % 2)
          aid.bytes[digits / 2] |= nibble;
        else
          aid.bytes[digits / 2] = nibble << 4;
        ++digits;
      }
    }
  }
}
static void log_task(void *) {
  uint32_t last_health = 0;
  for (;;) {
    service_anchor_console();
    LogItem item;
    if (xQueueReceive(logq, &item, pdMS_TO_TICKS(10))) {
      if (item.header.type == ANCHOR_GNSS_DIAGNOSTIC) {
        constexpr char hex[] = "0123456789abcdef";
        char line[2 * 128 + 1];
        for (unsigned i = 0; i < item.header.length; ++i) {
          line[2 * i] = hex[item.data[i] >> 4];
          line[2 * i + 1] = hex[item.data[i] & 15];
        }
        line[2 * item.header.length] = '\0';
        Serial.printf("CPS GNSS RAW %s\n", line);
      }
      if (item.header.type == ANCHOR_GNSS_AID_RESULT)
        Serial.printf("CPS GNSS AID %u\n", item.data[0]);
    }
    if (millis() - last_health > 1000) {
      uint64_t now = esp_timer_get_time();
      int64_t utc;
      bool lock = locked_time(now, utc);
      Serial.printf("CPS lock=%d utc=%lld frame=%llu ch=%u rf_drop=%u imu_drop=0 join_miss=%u "
                    "sd_errors=0 tx_errors=%u\n",
                    lock, (long long)utc, (unsigned long long)frame_of(utc),
                    CHANNELS[frame_of(utc) % (sizeof(CHANNELS) / sizeof(CHANNELS[0]))], rf_drop,
                    join_miss, tx_errors);
      Serial.printf("CPS GNSS pps_edges=%u nmea=%u rmc_valid=%u rmc_fix=%u\n", anchor_pps_edges,
                    anchor_nmea_lines, anchor_rmc_valid, anchor_rmc_fix);
      last_health = millis();
    }
  }
}
#endif
void start_logger() {
  logq = xQueueCreate(32, sizeof(LogItem));
  configASSERT(logq);
  xTaskCreatePinnedToCore(log_task, "log_writer", 6144, nullptr, 1, nullptr, 0);
}
} // namespace cps
