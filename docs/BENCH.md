# Checking the RF field hardware

1. Verify the GNSS UART and PPS wiring for each board. Read the clock lock and quality counters after acquisition. Check the UTC-second association against another locked node.
2. Confirm that every anchor broadcasts in its assigned slot and that the rover receives all four anchors while hopping through channels 1–11. Check sequence gaps, missing CSI and CRC errors.
3. Exercise both USB capture streams together. Verify that the radio and reference logs end at complete records, and that RTK solution epochs line up with the radio frames.
4. Survey the antenna positions and mark the survey holds separately from the scored walk. Save RTK fix status and the reference quality throughout the recording.
5. For the optional embedded field estimator, compare its local X/Y outputs with the host implementation and measure timing and dropped frames on the actual board.

[Field setup and commands](FIELD_HANDOFF.md) · [Recorded bench observations](../data/bench/README.md)
