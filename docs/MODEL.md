# Model and deployment contract — v2

This document describes the temporal simulation model and its historical feature layout. The measured field estimator consumes radio observations. [Field estimator](../experiments/field/README.md)

Version 2 corrects a v1 error: a 16-frame buffer did not imply a 16-frame receptive field. V1 used two kernel3/dilation1,2 layers and only the last 7 RF frames (175 ms); its sensor branch sampled an even shorter history. Both v2 branches have four residual causal layers, kernel2/dilations1,2,4,8: exactly 16 frames. Regression tests require a nonzero path from every frame. A frame's stored state is never overwritten by a different epoch without updating its mask.

## Inputs

Python RF `[batch,anchor,time,128,18]`, metadata `[batch,anchor,time,38]`, mask `[batch,anchor,time]`, sensors `[batch,time,40]`. Up to 8 anchors; shared weights, no learned ID embedding. Training can trim trailing entirely unused anchor slots for efficiency without discarding valid observations.

RF features 0–13 retain v1: common-reference normalized I/Q; log magnitude; raw phase sin/cos; adjacent-tone phase sin/cos; reference-subcarrier phase sin/cos; relative magnitude; mean phase and magnitude slopes; LLTF/HT-LTF magnitude and phase differences. Additional features:14=subcarrier index/32,15=LTF type (0 LLTF,1 HT-LTF),16=absolute frequency relative2437 MHz /35 MHz,17=bin-valid mask. Invalid bins keep zero data features but explicit coordinates and mask. First-word-invalid masks the first two complex samples; their raw bytes are retained. Reference bin8 is per LTF. Mean magnitude floor1/log floor1e-4 reduce AGC dependence. The input uses raw complex phase only with realistic phase corruption, never assumed coherent across hops.

Metadata 0–36 retain v1: RSSI/100, noise/100, channel centered/scaled and sin/cos, anchor XYZ/20, velocity XYZ/10, quaternion wxyz, uncertainty XYZ/10, lock, clock RMS/150, MCS/7, PHY mode, first-invalid, CSI length/384, flags/31, source/4, secondary channel, rate/31, bandwidth, STBC/3, GI, FEC, aggregation, antenna, RX_state/255, AMPDU_count/255, length/4095. Field37 is `(frame_decision_epoch−scheduled_TX_epoch)/25000`, clamped to±1. Invalid optional anchor states use neutral finite values plus flags. Position/frame validity is checked before history insertion. MAC is retained only in raw logs.

Sensors 0–32 retain v1: archived body→NED quaternion; filtered gyro/200 deg/s, acc in g, mag/100; ENU acceleration/10; RPY/180 deg; driver mag/100; barometric altitude/100m, temperature/50°C; raw aligned acc, raw gyro/200 deg/s; BMI270 temperature/50°C or0; pressure offset/10000Pa; BMI270 temperature-presence flag. Features 33–35 are integrated ENU delta-v (m/s);36–38 are delta-p/.025 (m/s);39 is covered interval duration/.025. They summarize the 25 ms interval ending at decision epoch frame+20 ms, using the recorded high-rate acceleration. No new attitude estimator exists.

`common/model/motion.{h,py}` integrate linearly varying acceleration, splitting at decision boundaries and rejecting gaps>20 ms/nonmonotonic/nonfinite samples. Unknown startup/partial coverage is explicit; real-data conversion requires>90% coverage. Raw high-rate records remain unchanged. A missing preintegral is zero with coverage0, not invented from nonexistent high-rate data.

## Network

Each LTF is reordered to ascending physical subcarrier frequency and convolved separately, so adjacent LLTF/HT-LTF blocks are not treated as contiguous frequency. Shared frequency Conv18→8/kernel3/ReLU, Conv8→8/kernel3/ReLU. Four masked pooled regions per LTF retain8 spectral regions ×8 values. Concatenate38 metadata fields, Linear 102→16/ReLU. Cache this embedding plus5 explicit state values (anchor XY, velocity XY, TX-to-decision offset):21 floats/anchor/frame.

Mask learned embeddings; four residual causal Conv16→16/kernel2/dilations1,2,4,8/ReLU layers encode the complete sweep. Per-anchor heads estimate positive horizontal range and quality. Quality accounts for valid observation count. Missing current packets use the latest valid anchor state and propagate its velocity to the decision epoch; zeros in a missing frame cannot masquerade as anchor coordinates.

Masked softmax quality weights feed a centered, regularized weighted least-squares multilateration solve. A second solve downweights inconsistent ranges by `1/(1+abs(range_residual)/3m)`. This uses configured geometry explicitly. Fewer than3 noncollinear anchors do not establish a unique geometric position; the regularizer and learned prior keep output finite, while data availability/uncertainty still require validation. The same math runs in Python and C++.

Rover Linear40→8/ReLU plus four residual causal Conv8→8 layers with identical16-frame coverage provide sensor context. Pool16 RF values using refined weights; concatenate sensor8, geometric XY/20, weighted range residual/10 and anchor count/8. Linear28→32/ReLU→6 predicts a geometric position correction (×5m), velocity (×5m/s), and sigma=`2*softplus(clamp(raw,−6,6))+.02m`. Geometry/ranges are part of inference, not a training-only auxiliary. Head initialization starts with zero correction/velocity and a modest range prior.

## Training and comparison

Loss: robust position +0.3 robust velocity +0.1 Gaussian position NLL +0.2 per-anchor horizontal range loss +0.05 range/position consistency. Adjacent-window training adds position/velocity kinematic consistency and measured delta-v consistency when preintegration coverage is valid. These paired windows stay entirely within a training session; they never cross splits. Whole-anchor dropout across both paired windows and missing-preintegration augmentation train explicit fallbacks. Early RF layers can freeze briefly for real fine-tuning.

The campaign has32 clean,32 ground,96 moderate and384 full-corruption episodes,10s each. Each stage has independent whole-session train/val/test partitions. Curriculum trains10/10/20/60 epochs with cosine learning-rate decay and randomized windows per epoch. Checkpoints use validation `position_RMSE + .25*p95`; test data is never used for selection. The public campaign evaluates its final checkpoint on the full-corruption held-out sessions and optionally compares a supplied baseline on a second split.

Checkpoints include model version 2, weights/optimizer/normalization, seed, source Git state/hashes, effective configuration and parent-checkpoint hash. `LegacyLocalizer` preserves v1 loading for comparison. Old v1 NPZ lacks high-rate preintegration, so its new context fields are explicitly unavailable; original binary logs can be reconverted to recover them. Training feature caches use float16 to bound host RAM; execution/features/export use float32. Raw CSI is never replaced by the cache.

## Deployment

Generated float32 C++ kernels have no heavyweight runtime. Weight/model-version assertions prevent deploying v1 weights with v2 inputs. Input feature order, frequency sorting, masked spectral pooling, residual temporal convolutions, state selection, range solve, normalization and uncertainty match Python; fixed-vector export tests cover missing anchors and all-missing input. Cached packet embeddings keep work independent of rover swarm size. Inactive anchors skip temporal processing. The export command checks numerical equivalence and records model size and host timing. Device timing requires a hardware measurement.
