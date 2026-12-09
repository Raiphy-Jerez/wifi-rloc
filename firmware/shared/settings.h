#pragma once
#if __has_include("config/local_pins.h")
#include "config/local_pins.h"
#endif
#ifndef CPS_GNSS_RX
#define CPS_GNSS_RX -1
#endif
#ifndef CPS_GNSS_TX
#define CPS_GNSS_TX -1
#endif
#ifndef CPS_PPS_PIN
#define CPS_PPS_PIN -1
#endif
#ifndef CPS_GNSS_BAUD
#define CPS_GNSS_BAUD 9600
#endif
#ifndef CPS_NMEA_PPS_OFFSET
#define CPS_NMEA_PPS_OFFSET 0
#endif
#ifndef CPS_ANCHOR_J0
#define CPS_ANCHOR_J0 -1
#endif
#ifndef CPS_ANCHOR_J1
#define CPS_ANCHOR_J1 -1
#endif
#ifndef CPS_ANCHOR_ID
#define CPS_ANCHOR_ID -1
#endif
#ifndef CPS_ANCHOR_RGB_ALT_PIN
#define CPS_ANCHOR_RGB_ALT_PIN -1
#endif
#ifndef CPS_TRUTH_RX
#define CPS_TRUTH_RX -1
#endif
#ifndef CPS_TRUTH_TX
#define CPS_TRUTH_TX -1
#endif
#ifndef CPS_TRUTH_BAUD
#define CPS_TRUTH_BAUD 115200
#endif
#ifndef CPS_TRUTH_PPS
#define CPS_TRUTH_PPS -1
#endif
#ifndef CPS_BEACONS_PER_SLOT
#define CPS_BEACONS_PER_SLOT 1
#endif
#ifndef CPS_ROVER_FIXED_CHANNEL
#define CPS_ROVER_FIXED_CHANNEL 0
#endif
#ifndef CPS_MAIN_GNSS_IS_TRUTH
#define CPS_MAIN_GNSS_IS_TRUTH 0
#endif
#ifndef CPS_USB_GNSS
#define CPS_USB_GNSS 0
#endif
#include "config/site_generated.h"
