#include "common/pps/nmea.h"
#include "runtime.h"
#ifdef CPS_ANCHOR_GPS_UTC_SECONDS
#include "common/pps/ubx_timepulse.h"
#endif
namespace cps {
QueueHandle_t pps_queue = nullptr;
#if CPS_USB_GNSS
QueueHandle_t usb_nmea_queue = nullptr;
#endif
Clock clock_map;
portMUX_TYPE clock_mux = portMUX_INITIALIZER_UNLOCKED;
volatile uint32_t rf_drop = 0, join_miss = 0, tx_errors = 0, pps_drop = 0, inference_missed = 0;
#ifdef CPS_ANCHOR
volatile uint32_t anchor_pps_edges = 0, anchor_nmea_lines = 0, anchor_rmc_valid = 0,
                  anchor_rmc_fix = 0;
TaskHandle_t anchor_time_task = nullptr;
QueueHandle_t anchor_aid_queue = nullptr;
static uint32_t diagnostic_until = 0;
static void poll_ubx(HardwareSerial &serial, uint8_t cls, uint8_t id, const uint8_t *payload,
                     uint8_t size) {
  uint8_t packet[11] = {0xb5, 0x62, cls, id, size, 0};
  if (size > sizeof(packet) - 8)
    return;
  if (size)
    memcpy(packet + 6, payload, size);
  uint8_t a = 0, b = 0;
  for (unsigned i = 2; i < 6u + size; ++i) {
    a += packet[i];
    b += a;
  }
  packet[6 + size] = a;
  packet[7 + size] = b;
  serial.write(packet, 8 + size);
}
#endif
static void IRAM_ATTR edge_isr(void *p) {
  Edge e{uint64_t(esp_timer_get_time()), uint8_t(uintptr_t(p))};
  BaseType_t wake = pdFALSE;
  if (xQueueSendFromISR(pps_queue, &e, &wake) != pdTRUE)
    pps_drop++;
  if (wake)
    portYIELD_FROM_ISR();
}
struct NmeaPort {
  HardwareSerial *serial;
  char line[164] = {};
  int n = 0;
  uint64_t edge = 0;
  uint8_t source = GPS;
  NmeaDecoder decoder;
#ifdef CPS_ANCHOR_GPS_UTC_SECONDS
  UbxTimepulse pulse;
  int64_t next_pulse_utc = 0;
  uint64_t next_pulse_message = 0;
#endif
};
static void service(NmeaPort &p) {
  if (!p.serial)
    return;
  int budget = 512;
#ifdef CPS_ANCHOR
  const bool diagnostic = p.source == GPS && int32_t(diagnostic_until - millis()) > 0;
  uint8_t diagnostic_bytes[128];
  unsigned captured = 0;
#endif
  while (budget-- && p.serial->available()) {
    char c = p.serial->read();
#ifdef CPS_ANCHOR
    if (diagnostic) {
      diagnostic_bytes[captured++] = uint8_t(c);
      if (captured == sizeof(diagnostic_bytes)) {
        enqueue(ANCHOR_GNSS_DIAGNOSTIC, diagnostic_bytes, captured);
        captured = 0;
      }
    }
#endif
#ifdef CPS_ANCHOR_GPS_UTC_SECONDS
    int64_t pulse_epoch = 0;
    if (p.pulse.feed(uint8_t(c), CPS_ANCHOR_GPS_UTC_SECONDS, pulse_epoch)) {
      if (p.source == GPS && pulse_epoch) {
        p.next_pulse_utc = pulse_epoch;
        p.next_pulse_message = esp_timer_get_time();
      }
      continue;
    }
#endif
    if (c == '$') {
      p.n = 0;
      p.line[p.n++] = c;
    } else if (c == '\n' && p.n) {
      p.line[p.n] = 0;
      uint64_t arrival = esp_timer_get_time();
#ifdef CPS_ANCHOR
      if (p.source == GPS)
        anchor_nmea_lines++;
#endif
      // Preserve raw NMEA, including GGA/GST and receiver-specific status for offline truth
      // decoding.
      uint8_t raw[165];
      raw[0] = p.source == GPS && !CPS_MAIN_GNSS_IS_TRUTH ? 0 : 1;
      memcpy(raw + 1, p.line, p.n);
      enqueue(RAW_NMEA, raw, p.n + 1, arrival);
      UtcFix fix;
      if (parse_rmc(p.line, fix)) {
#ifdef CPS_ANCHOR
        if (p.source == GPS) {
          anchor_rmc_valid++;
          if (fix.position)
            anchor_rmc_fix++;
        }
#endif
#ifndef CPS_ANCHOR_GPS_UTC_SECONDS
        if (p.source == GPS && fix.position) {
          portENTER_CRITICAL(&clock_mux);
          bool accepted = clock_map.associate(fix, p.edge, arrival, CPS_NMEA_PPS_OFFSET);
          ClockRecord cr{p.edge,        fix.epoch_us,       clock_map.rate(),
                         clock_map.rms, clock_map.rejected, uint8_t(clock_map.locked(arrival))};
          portEXIT_CRITICAL(&clock_mux);
          enqueue(PPS, &cr, sizeof(cr), arrival);
          (void)accepted;
        }
#endif
      }
      GnssRecord g;
      if (p.decoder.feed(p.line, g))
        enqueue(GNSS, &g, sizeof(g), arrival);
      p.n = 0;
    } else if (p.n && p.n < 162)
      p.line[p.n++] = c;
    else
      p.n = 0;
  }
#ifdef CPS_ANCHOR
  if (captured)
    enqueue(ANCHOR_GNSS_DIAGNOSTIC, diagnostic_bytes, captured);
#endif
}
static void time_task(void *) {
  NmeaPort gnss, truth;
  gnss.serial = CPS_GNSS_RX >= 0 ? &Serial1 : nullptr;
  if (CPS_MAIN_GNSS_IS_TRUTH)
    gnss.decoder = NmeaDecoder(1);
  truth.serial = CPS_TRUTH_RX >= 0 ? &Serial2 : nullptr;
  truth.source = OTHER;
  truth.decoder = NmeaDecoder(1);
  if (gnss.serial)
    gnss.serial->begin(CPS_GNSS_BAUD, SERIAL_8N1, CPS_GNSS_RX, CPS_GNSS_TX);
  if (truth.serial)
    truth.serial->begin(CPS_TRUTH_BAUD, SERIAL_8N1, CPS_TRUTH_RX, CPS_TRUTH_TX);
#ifdef CPS_ANCHOR_GPS_UTC_SECONDS
  uint32_t last_timepulse_config = millis() - 5000;
#endif
  for (;;) {
#ifdef CPS_ANCHOR_GPS_UTC_SECONDS
    if (gnss.serial && CPS_GNSS_TX >= 0 && !gnss.next_pulse_message &&
        millis() - last_timepulse_config >= 5000) {
      const uint8_t timepulse[] = {0x0d, 0x01, 1};
      poll_ubx(*gnss.serial, 0x06, 0x01, timepulse, sizeof(timepulse));
      last_timepulse_config = millis();
    }
#endif
#ifdef CPS_ANCHOR
    if (ulTaskNotifyTake(pdTRUE, 0) && gnss.serial && CPS_GNSS_TX >= 0) {
      diagnostic_until = millis() + 6000;
      const uint8_t uart[] = {1}, rmc[] = {0xf0, 0x04};
      poll_ubx(*gnss.serial, 0x0a, 0x04, nullptr, 0); // MON-VER
      poll_ubx(*gnss.serial, 0x06, 0x00, uart, sizeof(uart)); // CFG-PRT (UART1)
      poll_ubx(*gnss.serial, 0x06, 0x01, rmc, sizeof(rmc)); // CFG-MSG (RMC)
      poll_ubx(*gnss.serial, 0x06, 0x08, nullptr, 0); // CFG-RATE
      poll_ubx(*gnss.serial, 0x06, 0x31, nullptr, 0); // CFG-TP5
      poll_ubx(*gnss.serial, 0x06, 0x3e, nullptr, 0); // CFG-GNSS
      poll_ubx(*gnss.serial, 0x01, 0x20, nullptr, 0); // NAV-TIMEGPS
      poll_ubx(*gnss.serial, 0x01, 0x30, nullptr, 0); // NAV-SVINFO
    }
    AnchorAid aid;
    if (gnss.serial && CPS_GNSS_TX >= 0 && xQueueReceive(anchor_aid_queue, &aid, 0)) {
      diagnostic_until = millis() + 6000;
      uint8_t result = gnss.serial->write(aid.bytes, aid.size) == aid.size ? aid.size : 0;
      enqueue(ANCHOR_GNSS_AID_RESULT, &result, sizeof(result));
    }
#endif
    Edge e;
    while (xQueueReceive(pps_queue, &e, 0)) {
      if (e.source == 0) {
        gnss.edge = e.local;
#ifdef CPS_ANCHOR
        anchor_pps_edges++;
#endif
#ifdef CPS_ANCHOR_GPS_UTC_SECONDS
        if (gnss.next_pulse_utc && e.local >= gnss.next_pulse_message &&
            e.local - gnss.next_pulse_message < 1000000) {
          portENTER_CRITICAL(&clock_mux);
          const bool accepted = clock_map.add(e.local, gnss.next_pulse_utc);
          ClockRecord cr{e.local, gnss.next_pulse_utc, clock_map.rate(), clock_map.rms,
                         clock_map.rejected, uint8_t(clock_map.locked(e.local))};
          portEXIT_CRITICAL(&clock_mux);
          if (accepted)
            enqueue(PPS, &cr, sizeof(cr), e.local);
        }
        gnss.next_pulse_utc = 0;
#endif
      } else
        truth.edge = e.local;
      ClockRecord cr;
      cr.edge_us = e.local;
      cr.source = e.source;
      cr.lock = 0;
      enqueue(PPS, &cr, sizeof(cr), e.local);
    }
#if CPS_USB_GNSS
    UsbNmea pkt;
    while (xQueueReceive(usb_nmea_queue, &pkt, 0)) {
      UtcFix fix;
      if (parse_rmc(pkt.text, fix) && fix.position) {
        portENTER_CRITICAL(&clock_mux);
        const bool accepted = clock_map.associate(fix, gnss.edge, pkt.arrival, CPS_NMEA_PPS_OFFSET);
        ClockRecord cr{gnss.edge, fix.epoch_us, clock_map.rate(), clock_map.rms,
                       clock_map.rejected, uint8_t(clock_map.locked(esp_timer_get_time()))};
        portEXIT_CRITICAL(&clock_mux);
        if (accepted)
          enqueue(PPS, &cr, sizeof(cr), pkt.arrival);
      }
      GnssRecord record;
      if (gnss.decoder.feed(pkt.text, record))
        enqueue(GNSS, &record, sizeof(record), pkt.arrival);
    }
#endif
    service(gnss);
    service(truth);
    vTaskDelay(1);
  }
}
void start_time() {
  pps_queue = xQueueCreate(16, sizeof(Edge));
#if CPS_USB_GNSS
  usb_nmea_queue = xQueueCreate(8, sizeof(UsbNmea));
  configASSERT(usb_nmea_queue);
#endif
  if (CPS_PPS_PIN >= 0) {
    pinMode(CPS_PPS_PIN, INPUT);
    attachInterruptArg(CPS_PPS_PIN, edge_isr, (void *)0, RISING);
  } else if (!CPS_ROVER_FIXED_CHANNEL)
    Serial.println("CONFIG_REQUIRED: PPS GPIO missing");
  if (CPS_TRUTH_PPS >= 0) {
    pinMode(CPS_TRUTH_PPS, INPUT);
    attachInterruptArg(CPS_TRUTH_PPS, edge_isr, (void *)1, RISING);
  }
#ifdef CPS_ANCHOR
  anchor_aid_queue = xQueueCreate(2, sizeof(AnchorAid));
  configASSERT(anchor_aid_queue);
  xTaskCreatePinnedToCore(time_task, "pps_gnss", 6144, nullptr, 6, &anchor_time_task, 0);
#else
  xTaskCreatePinnedToCore(time_task, "pps_gnss", 6144, nullptr, 6, nullptr, 0);
#endif
}
} // namespace cps
