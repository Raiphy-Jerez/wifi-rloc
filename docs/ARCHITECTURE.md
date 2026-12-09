# Passive field localization

```mermaid
flowchart LR
 A[Four fixed anchors with GNSS PPS] --> B[Scheduled HT20 broadcasts]
 B --> C[Passive ESP32-S3 rover]
 C --> D[CSI and beacon callback queues]
 D --> E[Match frame, source, channel and RX timestamp]
 E --> F[USB capture on host]
 R[RTK reference with solution epochs] --> F
 F --> G[Radio features over 40 frames]
 G --> H[Field estimator]
 H --> P[Local X and Y in meters]
 R --> V[Held-out scoring]
 P --> V
```

Every 25 ms all four anchors select a channel from the shared 1–11 sequence. Each anchor broadcasts in its own slot. Any number of listening receivers can use the same beacon. The rover copies CSI and metadata into bounded queues. A separate task associates each CSI callback with its beacon. The receiver clock and the RTK solution epoch align the training and evaluation records.

The host field estimator compares the current RF history with labeled training references and accounts for missed scheduled beacons. The field rover carried no inertial or barometric sensor. The optional embedded radial-basis estimator is a separate model for the same radio measurements. [Field estimator](../experiments/field/README.md) · [Benchmark protocols](../results/field/README.md) · [Embedded estimator](SOFTWARE.md)

Synthetic trajectories include orientation because it changes antenna response. New episodes simulate radio observations. Archived multimodal episodes additionally preserve numerical sensor features for reproducing the historical comparison. [RF simulator](RF_MODEL.md) · [Synthetic data](../data/simulation/README.md)
