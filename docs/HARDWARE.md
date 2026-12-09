# Field hardware

Four battery-powered ESP32-S3 N16R8 anchors use external Wi-Fi antennas and GNSS receivers with PPS and UART. The jumper-selected anchor firmware and the individually configured A0–A3 builds use the same broadcast protocol. In the field wiring, the receiver TX connects to ESP GPIO46, receiver RX to GPIO3, and PPS to GPIO8.

The hand-carried rover uses a separate ESP32-S3 with an external dipole. The RTK receiver supplies PPS on GPIO21. The laptop captures the receiver solutions and USB radio log. The rover has no IMU, magnetometer or barometer. The base relay carries correction messages from its UART to the laptop over TCP.

Anchor coordinates come from a local survey. The example site configuration specifies a 20 m square. Use a measured layout for a field session. [Setup and collection](FIELD_HANDOFF.md) · [Build profiles](../platformio.ini)
