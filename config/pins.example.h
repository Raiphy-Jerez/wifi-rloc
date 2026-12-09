#pragma once
// Copy to local_pins.h, then enter verified wiring. -1 disables a connection.
#define CPS_GNSS_RX -1
#define CPS_GNSS_TX -1
#define CPS_PPS_PIN -1
#define CPS_GNSS_BAUD 9600
// RMC integer UTC epoch belongs to latest PPS plus this receiver-specific offset.
// Bench-verify using receiver protocol documentation and captured PPS/RMC.
#define CPS_NMEA_PPS_OFFSET 0
#define CPS_ANCHOR_J0 -1
#define CPS_ANCHOR_J1 -1
// Optional dedicated training truth receiver on UART2 (not production GNSS).
#define CPS_TRUTH_RX -1
#define CPS_TRUTH_TX -1
#define CPS_TRUTH_PPS -1
#define CPS_TRUTH_BAUD 115200
