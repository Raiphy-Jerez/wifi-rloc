# Implementation index

Original module names are retained so imports and related methods can be traced across experiments.

[Fingerprinting, calibration and replay](#fingerprinting-calibration-and-replay) · [Host variants](#host-variants) · [Result analyses](#result-analyses)

## Fingerprinting, calibration and replay

| Source | Purpose |
| --- | --- |
| [audit_followup.py](variants/audit_followup.py) | Measure training-only RSSI repeatability across separated visits. |
| [audit_followup_capture_cv.py](variants/audit_followup_capture_cv.py) | Leave out each complete capture with the preselected combined RF recipe. |
| [calibrate_rssi.py](variants/calibrate_rssi.py) | Fit field RSSI path loss, then test a small CSI correction on identical epochs. |
| [capture_baseline.py](variants/capture_baseline.py) | Refit the previous short RSSI model on identical whole-capture folds. |
| [chrono_tracker.py](variants/chrono_tracker.py) | Continuous 10 Hz RF-only nowcasting on the field chronological partition. |
| [combined_history.py](variants/combined_history.py) | Fit one-second field fingerprints using safeguarded interpolation labels. |
| [combined_history_chronology.py](variants/combined_history_chronology.py) | Refit a frozen one-second fingerprint on chronological training captures. |
| [combined_history_cpp_verify.py](variants/combined_history_cpp_verify.py) | Validate the independent C++ raw-to-position path against held-out NumPy predictions. |
| [combined_history_replay.py](variants/combined_history_replay.py) | Apply the calibrated one-second RSSI/CSI fingerprint to raw passive recordings. |
| [combined_history_verify.py](variants/combined_history_verify.py) | Compare saved full-recording replay to the frozen fingerprint evaluation. |
| [continuity_fit.py](variants/continuity_fit.py) | Evaluate causal radio-map tracking on the frozen held-out location bins. |
| [verify.py](variants/csi_research/verify.py) | Check the saved CSI model against the held-out predictions from the fit. |
| [csi_research.py](variants/csi_research.py) | Frequency-aligned CSI fingerprints for the frozen field location experiment. |
| [verify_replay.py](variants/csi_research_fusion/verify_replay.py) | Verify that the raw-radio ensemble replay reproduces the frozen split estimates. |
| [csi_research_fusion.py](variants/csi_research_fusion.py) | Blend the four fixed estimators using validation-only convex regression. |
| [csi_research_fusion_replay.py](variants/csi_research_fusion_replay.py) | Apply the frozen ensemble to screened RF episodes without opening truth. |
| [dense_train.py](variants/dense_train.py) | Fit a 16-frame fingerprint using guarded interpolation of field training fixes. |
| [fit_and_compare.py](variants/fit_and_compare.py) | Fine-tune on field training blocks and compare on untouched later epochs. |
| [history_rf.py](variants/history_rf.py) | Use 0.4 to 1 second of causal radio measurements on the frozen field split. |
| [history_rf_chronology.py](variants/history_rf_chronology.py) | Apply the frozen spatial-validation recipe to the earlier chronological split. |
| [history_rf_replay.py](variants/history_rf_replay.py) | Replay the field's calibrated one-second RSSI fingerprint on passive Wi-Fi logs. |
| [location_fit.py](variants/location_fit.py) | One-site fingerprint experiment with position bins reserved before model fitting. |
| [neural_field.py](variants/neural_field.py) | Train a compact radial-basis network on guarded 1 s RF summaries. |
| [neural_field_chronology.py](variants/neural_field_chronology.py) | Refit the selected compact network on the field chronological training partition. |
| [neural_field_replay.py](variants/neural_field_replay.py) | Replay original field RF bytes through a generated compact C neural localizer. |
| [neural_field_verify.py](variants/neural_field_verify.py) | Verify full RF replay against the spatial model's frozen PyTorch results. |
| [phase_delay.py](variants/phase_delay.py) | One-second field fingerprints from calibrated CSI slope and RSSI statistics. |
| [phase_delay_replay.py](variants/phase_delay_replay.py) | Replay the saved phase/RSSI model using only screened RF episodes. |
| [plot_spatial.py](variants/plot_spatial.py) | Render the fixed field partition and the matched held-out comparison. |
| [replay_dense.py](variants/replay_dense.py) | Replay the dense fingerprint from original passive RF records. |
| [replay_fingerprint.py](variants/replay_fingerprint.py) | Replay passive field RF logs into local XY without opening a truth stream. |
| [spatial_neural.py](variants/spatial_neural.py) | Fine-tune the simulation checkpoint on training locations only. |
| [surface_fit.py](variants/surface_fit.py) | Fit spatial RF signatures and invert them on the frozen field location split. |
| [verify_compact_raw.py](variants/verify_compact_raw.py) | Cross-check raw field CSI -> production C++ features -> compact neural model. |

## Host variants

| Source | Purpose |
| --- | --- |
| [host_abc_site.py](variants/host_abc_site.py) | Site-level approximate Bayesian simulation inferred from training-only RF distance summaries. |
| [host_adc.py](variants/host_adc.py) | Test field CSI code occupancy and residual hardware-state features in ordinal localization. |
| [host_adversarial.py](variants/host_adversarial.py) | Conditional gradient reversal on range- and geometry-matched synthetic and field RF links. |
| [host_affine_calibration.py](variants/host_affine_calibration.py) | Learn directional bias and regression shrinkage from strictly out-of-fold predictions. |
| [host_anchor_proximity.py](variants/host_anchor_proximity.py) | Use a train-calibrated known-anchor proximity event in a continuously valued RF position posterior. |
| [host_anchor_proximity_transfer.py](variants/host_anchor_proximity_transfer.py) | Measure which anchor-proximity detections transfer beyond the original anchor/capture. |
| [host_anchor_rank_encoder.py](variants/host_anchor_rank_encoder.py) | Make a site comparator insensitive to channel-dependent receiver gain using robust anchor ranks. |
| [host_anchor_subsets.py](variants/host_anchor_subsets.py) | Train a position model with randomized individual-anchor dropout and consistency. |
| [host_ard.py](variants/host_ard.py) | Learn anisotropic anchor-pair kernels on held-out areas inside training only. |
| [host_bias_map.py](variants/host_bias_map.py) | Learn spatial bias calibration from purged out-of-fold training predictions. |
| [host_bin_audit.py](variants/host_bin_audit.py) | Inspect signed IQ packet storage and OFDM bin support in RF captures and pretraining. |
| [host_bin_audit_fit.py](variants/host_bin_audit_fit.py) | Evaluate measured inter-LTF gain and spectral noise mismatch with fixed training. |
| [host_bisectors.py](variants/host_bisectors.py) | Localize by jointly ranking heterogeneous pairs of measured training references. |
| [host_body_shadow.py](variants/host_body_shadow.py) | Marginalize a shared latent body-shadow angle independent of vehicle motion. |
| [host_boost_pairs.py](variants/host_boost_pairs.py) | Gradient-boosted pairwise coordinate offsets with independent support cells. |
| [host_cell_function_prior.py](variants/host_cell_function_prior.py) | A coordinate-function prior on site geometry, sampled via Gaussian processes and Laplace sign updates. |
| [host_cell_jackknife.py](variants/host_cell_jackknife.py) | Estimate geographic sampling bias via a balanced delete-group jackknife. |
| [host_censored_power.py](variants/host_censored_power.py) | Infer link-power maps jointly from reported RSSI and scheduled but undecoded packets. |
| [host_cepstral.py](variants/host_cepstral.py) | Estimate excess-delay signatures from overlap-calibrated wideband RF power. |
| [host_clock_limits.py](variants/host_clock_limits.py) | Assess whether logged Wi-Fi RX and software TX times distinguish geometric ranges. |
| [host_coarse_to_fine.py](variants/host_coarse_to_fine.py) | Predict a bounded local coordinate refinement from channel-specific RF after coarse localization. |
| [host_coherent_overlap.py](variants/host_coherent_overlap.py) | Test phase-consistent stitching of adjacent hopping packets on shared RF bins. |
| [host_complex.py](variants/host_complex.py) | Match complex OFDM packets to training landmarks with unknown delay and phase. |
| [host_conditional_fades.py](variants/host_conditional_fades.py) | Use dependence between beacon dropouts conditional on the observed marginal loss rates. |
| [host_consensus.py](variants/host_consensus.py) | Compare precision and calibration of validation-weighted independent RF predictions. |
| [host_context.py](variants/host_context.py) | Learn a conditional site interpolator with labelled RF/XY context per episode. |
| [host_continued_replay.py](variants/host_continued_replay.py) | Bundle, replay and verify the frozen 110-update ordinal model and transport adjustment. |
| [host_correlated_fix_filter.py](variants/host_correlated_fix_filter.py) | Test a causal Kalman filter with position bias and measured cross-covariance of RF motion and position errors. |
| [host_crossanchor.py](variants/host_crossanchor.py) | Cross-anchor residual regression using only contemporaneous, passive packet snapshots. |
| [host_cycle_order.py](variants/host_cycle_order.py) | Transfer the antisymmetric comparator to a globally consistent coordinate potential. |
| [host_dense_epochs.py](variants/host_dense_epochs.py) | Mass-matched 5 and 40 Hz RTK supervision with guarded Hermite interpolation. |
| [host_dense_epochs_control.py](variants/host_dense_epochs_control.py) | Report the validation-selected dense-only challenger, including the chronological refit. |
| [host_diffusion.py](variants/host_diffusion.py) | Inductive RF diffusion maps with a train-only temporal-edge graph. |
| [host_direction.py](variants/host_direction.py) | Infer position from RF by integrating a learned spatial signature over unknown course. |
| [host_direction_chronology.py](variants/host_direction_chronology.py) | Score the frozen directional likelihood on the chronological field holdout. |
| [host_directional_comparator.py](variants/host_directional_comparator.py) | Compare locations in projected coordinates, enforcing rotational consistency of signed offsets. |
| [host_domain.py](variants/host_domain.py) | Conditional RF domain calibration, using field training labels only. |
| [host_domain_capture.py](variants/host_domain_capture.py) | Six independent whole-capture refits of the frozen two-seed domain recipe. |
| [host_domain_capture_report.py](variants/host_domain_capture_report.py) | Compare the six-capture predictions against an existing model at identical epochs. |
| [host_doppler.py](variants/host_doppler.py) | Evaluate within-channel CSI decorrelation at fixed lags on guarded field windows. |
| [host_doppler_stitch.py](variants/host_doppler_stitch.py) | Joint frequency profiles from overlapping channels, with per-packet nuisance rejection. |
| [host_dro.py](variants/host_dro.py) | Mitigate track and survey imbalance by emphasizing hard training groups. |
| [host_dual_ltf_denoise.py](variants/host_dual_ltf_denoise.py) | Learn training-only LLTF-to-HT amplitude/slope response; fill withheld HT carriers. |
| [host_edges.py](variants/host_edges.py) | Learn oriented boundary distances and reconstruct XY without clipping to the hull. |
| [host_elliptical_update.py](variants/host_elliptical_update.py) | Use independent training-fold errors to calibrate the direction of continuous RF likelihood updates. |
| [host_elliptical_walk.py](variants/host_elliptical_walk.py) | Four blocked refits of the validation-selected uncertainty ellipse. |
| [host_epoch_alignment.py](variants/host_epoch_alignment.py) | Test RTK solution epoch versus the motion represented by causal RF histories. |
| [host_erasure_replay.py](variants/host_erasure_replay.py) | Causal host replay of conditional link erasures atop the frozen 110-update RF position. |
| [host_exterior_detector.py](variants/host_exterior_detector.py) | Independent RF exterior detector with location-cell and contiguous-time cross-fitting. |
| [host_extra_comparator.py](variants/host_extra_comparator.py) | Include the three independently recovered measured RTK reference positions. |
| [host_extra_labels.py](variants/host_extra_labels.py) | Evaluate additional local-meter fixed-reference labels against frozen split guards. |
| [host_fading.py](variants/host_fading.py) | Robust fading distribution summaries as a residual model on the host domain ensemble. |
| [host_flow_track.py](variants/host_flow_track.py) | Fuse split-isolated ordinal RF positions and overlap-subcarrier RF velocity causally. |
| [host_forest.py](variants/host_forest.py) | Compare local XY estimators using the learned forest proximity on packet summaries. |
| [host_fourier_position.py](variants/host_fourier_position.py) | Learn characteristic functions of local position given RF and invert their phases. |
| [host_generative.py](variants/host_generative.py) | Conditional variational simulator for 40-frame channel-tagged passive RF windows. |
| [host_geometric_loss.py](variants/host_geometric_loss.py) | Fine-tune an RF encoder for horizontal distance with balanced training visits. |
| [host_geometry_metric.py](variants/host_geometry_metric.py) | Learn a local RF distance function from inner spatial folds of the training data. |
| [host_gp_inverse.py](variants/host_gp_inverse.py) | Invert a multivariate RF Gaussian process with correlated predictive residuals. |
| [host_handling_orientation.py](variants/host_handling_orientation.py) | Test a walking-course proxy for body shadow on matched train-only survey revisits. |
| [host_handling_transport.py](variants/host_handling_transport.py) | Estimate a geometry-matched survey/walking RF nuisance transform and test it. |
| [host_learned_dynamics.py](variants/host_learned_dynamics.py) | End-to-end causal RF dynamics from isolated, contiguous training fixes. |
| [host_learning_curve.py](variants/host_learning_curve.py) | Location-cell learning curve for the frozen 200-step field ordinal estimator. |
| [host_learning_curve_plot.py](variants/host_learning_curve_plot.py) | Render ordinal location-density learning curves and measured subset variation. |
| [host_link_copula.py](variants/host_link_copula.py) | Transfer within-link spectral dependence to a small field residual encoder. |
| [host_link_erasures.py](variants/host_link_erasures.py) | Model the conditional spatial information in missed scheduled transmissions. |
| [host_local_gat.py](variants/host_local_gat.py) | Fully connected retrieved support graph over frozen synthetic RF representations. |
| [host_local_radio_information.py](variants/host_local_radio_information.py) | Estimate an optimistic local spatial resolution using train-only empirical RF gradients. |
| [host_local_reconstruction.py](variants/host_local_reconstruction.py) | Localize by reconstructing a causal RF fingerprint from nearby surveyed examples. |
| [host_local_reconstruction_walk.py](variants/host_local_reconstruction_walk.py) | Verify the validation-selected local dictionary against all four existing held walk blocks. |
| [host_local_velocity.py](variants/host_local_velocity.py) | Estimate site-conditioned walking velocity from differential hopping Wi-Fi CSI. |
| [host_local_velocity_dense.py](variants/host_local_velocity_dense.py) | Fit a differential vector field on guarded training-only pseudo-displacements. |
| [host_location_ratio.py](variants/host_location_ratio.py) | Estimate an RF/location likelihood ratio against a site-matched product of marginals. |
| [host_location_ratio_walk.py](variants/host_location_ratio_walk.py) | Four frozen, field-refit matched walk blocks for the RF/location density-ratio update. |
| [host_los.py](variants/host_los.py) | Range mixture density from per-channel RF, learned reliability and grid fusion. |
| [host_ltf.py](variants/host_ltf.py) | Compare packet models with and without affine-invariant relative LTF spectra. |
| [host_ltf_repeatability.py](variants/host_ltf_repeatability.py) | Training-only diagnostic of residual LTF shape repeatability on revisits. |
| [host_manysite.py](variants/host_manysite.py) | Pretrain site-conditioned attention across full multi-transect surveyed simulations. |
| [host_manysite_scale.py](variants/host_manysite_scale.py) | Scale paired site-conditioned pretraining with train-only field calibration. |
| [host_metric.py](variants/host_metric.py) | Learn shared packet encoders from disjoint training-frame sets. |
| [host_metric_bags.py](variants/host_metric_bags.py) | Estimate XY using kernel mean embeddings of channel-tagged packet distributions. |
| [host_metric_capture.py](variants/host_metric_capture.py) | Run the frozen packet encoder in leave-one-capture-out evaluation. |
| [host_mixture.py](variants/host_mixture.py) | Conditional mixture of local Gaussian affine predictions in a synthetic RF representation. |
| [host_mixture_adapt.py](variants/host_mixture_adapt.py) | Train-only selection and whole-capture tests of an adaptive Gaussian mixture readout. |
| [host_motion.py](variants/host_motion.py) | Causal position, walking-speed and heading particle tracker with a learned radio likelihood. |
| [host_motion_experts.py](variants/host_motion_experts.py) | Estimate motion from hopping CSI and route query/reference comparisons by state. |
| [host_motion_experts_capture.py](variants/host_motion_experts_capture.py) | Leave one complete capture out with fixed all-motion continuation and OT recipe. |
| [host_multiscale.py](variants/host_multiscale.py) | Fit a role-isolated, causal multiscale radio fingerprint to the field captures. |
| [host_odometry.py](variants/host_odometry.py) | Estimate one-second displacement from successive disjoint passive RF histories. |
| [host_offset_intervals.py](variants/host_offset_intervals.py) | Predict a monotone distribution of signed inter-reference offsets and fuse quantiles. |
| [host_ord_balance.py](variants/host_ord_balance.py) | Stack the ordinal and balanced estimators using spatially purged training predictions. |
| [host_ord_spectra.py](variants/host_ord_spectra.py) | Compare field reference fingerprints with shared-frequency power and relative phase. |
| [host_ordinal.py](variants/host_ordinal.py) | Invert RF-only antisymmetric pair comparisons against labeled site references. |
| [host_ordinal_capture.py](variants/host_ordinal_capture.py) | Refit the frozen ordinal recipe for each complete field capture. |
| [host_ordinal_decision.py](variants/host_ordinal_decision.py) | Train through constrained inversion of signed RF comparisons to site coordinates. |
| [host_ordinal_joint.py](variants/host_ordinal_joint.py) | Fine-tune synthetic packet encoders end to end with the original ordinal head. |
| [host_ordinal_replay.py](variants/host_ordinal_replay.py) | Prepare a field RF reference library; replay the frozen ordinal model from screened RF episodes. |
| [host_ordinal_sim.py](variants/host_ordinal_sim.py) | Pretrain the antisymmetric ordering/offset comparator within simulated environments. |
| [host_ot.py](variants/host_ot.py) | Condition ordinal pair reliability on the sliced Wasserstein distance of receiver packets. |
| [host_outside.py](variants/host_outside.py) | Train on symmetric interior/exterior simulations, choose on validation, score whole field partitions. |
| [host_overlap_flow.py](variants/host_overlap_flow.py) | Estimate motion cues from physical subcarriers shared by consecutive hopping frames. |
| [host_packet_conv.py](variants/host_packet_conv.py) | Shared within-packet complex-spectrum convolution with synthetic geometry supervision. |
| [host_paired_simulation_transfer.py](variants/host_paired_simulation_transfer.py) | Frozen simulation-only ranking on independent RSSI-matched field returns. |
| [host_path_signature.py](variants/host_path_signature.py) | Order-sensitive second-level radio path signatures on repeated and adjacent hops. |
| [host_phase_closure.py](variants/host_phase_closure.py) | Training-only revisit test using multiscale phase products invariant to gain and timing slopes. |
| [host_polar_rep.py](variants/host_polar_rep.py) | Center the learned representation on the reference anchor, predicting bearing and distance. |
| [host_polar_rf_map.py](variants/host_polar_rf_map.py) | Compare a Cartesian and antenna-relative log-polar map with matched RF statistics and fit. |
| [host_position_denoising.py](variants/host_position_denoising.py) | Train an RF-conditioned denoiser against out-of-fold and simulated spatial errors. |
| [host_position_density.py](variants/host_position_density.py) | Estimate the joint continuous conditional position density with a normalizing flow. |
| [host_posterior.py](variants/host_posterior.py) | Train a coordinate-conditioned posterior and supervised local RF lookup. |
| [host_power_tail_transfer.py](variants/host_power_tail_transfer.py) | Training-only matched test of same-channel RSSI tail orientation. |
| [host_pretrain.py](variants/host_pretrain.py) | Compare masked RF contrastive pretraining and matched scratch fits. |
| [host_privileged_future.py](variants/host_privileged_future.py) | Gate a future-view teacher on grouped training cells before distilling its OOF posterior. |
| [host_prototype_axes.py](variants/host_prototype_axes.py) | Distance-to-landmark supervision at actual geometric landmarks independent of anchor IDs. |
| [host_purged.py](variants/host_purged.py) | Compare full four- and eight-second causal radio histories against matched one-second controls. |
| [host_radial_reference.py](variants/host_radial_reference.py) | Compare each passive RF observation to surveyed reference radii from each anchor. |
| [host_radio_codebook.py](variants/host_radio_codebook.py) | Fit a per-anchor discrete channel-state likelihood with train-only CSI dictionaries. |
| [host_radio_quality.py](variants/host_radio_quality.py) | Modulate received packet evidence by relative RF noise and delivery quality. |
| [host_range_differences.py](variants/host_range_differences.py) | Integrate learned pairwise range differences with an existing passive RF estimate. |
| [host_range_information.py](variants/host_range_information.py) | Diagnostic only: condition a frozen RF estimate on reference-derived horizontal ranges. |
| [host_rangecdf.py](variants/host_rangecdf.py) | Fit monotone distance-threshold probabilities and invert them on the survey geometry. |
| [host_rank_calibration.py](variants/host_rank_calibration.py) | Calibrate an RF comparator's expected win fraction against the survey coordinate CDF. |
| [host_ratio_quality.py](variants/host_ratio_quality.py) | Learn the influence of local likelihood evidence from purged out-of-fold training cases. |
| [host_ray_attenuation.py](variants/host_ray_attenuation.py) | Fit common spatial shadowing along anchor-to-rover rays and invert the RF likelihood. |
| [host_relative_heading.py](variants/host_relative_heading.py) | Marginalize relative orientation of two RF windows in a circular learned comparison space. |
| [host_repeat_site.py](variants/host_repeat_site.py) | Training-only repeat-visit RF diagnostic with RSSI-matched controls. |
| [host_repeated_measurements.py](variants/host_repeated_measurements.py) | Correct RF-to-position regression for within-window measurement error using disjoint sweeps. |
| [host_resample.py](variants/host_resample.py) | Test-time uncertainty integration by resampling received packets in a causal window. |
| [host_resample_quality.py](variants/host_resample_quality.py) | Probe whether hop-deletion prediction scatter identifies unreliable RF measurements. |
| [host_revisits.py](variants/host_revisits.py) | Site-specific supervised augmentation from channel-aligned repeated visits. |
| [host_ridge_ordinals.py](variants/host_ridge_ordinals.py) | Fit smooth conditional log odds of relative position by antisymmetric random feature maps. |
| [host_rover_offset.py](variants/host_rover_offset.py) | Explore whether a residual component rotates with walking course; no pose was measured. |
| [host_scene_symmetry.py](variants/host_scene_symmetry.py) | Learn from rigid changes to the local coordinate system during field adaptation. |
| [host_seed_stability.py](variants/host_seed_stability.py) | Fixed nested initialization ensembles with raw probability or position pooling. |
| [host_sequence_retrieval.py](variants/host_sequence_retrieval.py) | Causal DTW matching of RF changes against split-isolated, measured field trajectories. |
| [host_short_ordinal.py](variants/host_short_ordinal.py) | Compare 4, 11 and 20-frame RF inputs for ordinal decoding on the field splits. |
| [host_signal_speed_check.py](variants/host_signal_speed_check.py) | Compare RF-derived speed with fixed training-set walking speed on spatial and later-walk fixes. |
| [host_sim_metric.py](variants/host_sim_metric.py) | Compare synthetic-first and random initialization of a shared field RF encoder. |
| [host_sim_metric_extend.py](variants/host_sim_metric_extend.py) | Pretrain on a larger simulator corpus with site-persistent shadows and train-only RF calibration. |
| [host_sim_metric_replay.py](variants/host_sim_metric_replay.py) | Replay the two-seed field model on causal RF episodes without using RTK for inference. |
| [host_sliced.py](variants/host_sliced.py) | Localize using uniformly distributed pair-comparison directions with a joint 2D inverse. |
| [host_spd.py](variants/host_spd.py) | Localize using per-anchor complex subcarrier covariance across repeat receptions. |
| [host_spectral.py](variants/host_spectral.py) | One-second full-band Wi-Fi fingerprints on spatial and chronological field splits. |
| [host_spectral_image.py](variants/host_spectral_image.py) | Inpaint the hop-by-subcarrier CSI surface on exclusively disjoint training packets. |
| [host_subcarrier_reliability.py](variants/host_subcarrier_reliability.py) | Learn repeatable RF features from stable position revisits in training captures. |
| [host_success_calibration.py](variants/host_success_calibration.py) | Cross-fit probability of first-meter success using only outer training windows. |
| [host_success_tail.py](variants/host_success_tail.py) | Train soft 1m success subject to median and upper-tail position risk. |
| [host_support_reliability.py](variants/host_support_reliability.py) | Learn comparator support reliability from blocked held-out training neighborhoods. |
| [host_survey_quadrature.py](variants/host_survey_quadrature.py) | Assign measured reference votes by Voronoi area in the surveyed support hull. |
| [host_swa_ordinal.py](variants/host_swa_ordinal.py) | SWA and probabilistic interval training for RF position comparisons. |
| [host_sweep_displacement.py](variants/host_sweep_displacement.py) | Infer XY from the joint likelihood of two full frequency sweeps and their difference. |
| [host_tabicl.py](variants/host_tabicl.py) | Evaluate a frozen tabular foundation model locally on causal field RF histories. |
| [host_tangent.py](variants/host_tangent.py) | Decode 1 s of ordered RF using short-segment packet embeddings and local trajectory tangents. |
| [host_tangent_gru.py](variants/host_tangent_gru.py) | Fit a causal GRU over four successive quarter-second RF embeddings. |
| [host_topology.py](variants/host_topology.py) | Online reference-transition HMM with a free-position off-route alternative. |
| [host_transport.py](variants/host_transport.py) | Survey-site counterfactual RF transport with small, cell-contained displacements. |
| [host_triangle_coordinates.py](variants/host_triangle_coordinates.py) | Estimate signed barycentric coordinates against well-conditioned surveyed RF triangles. |
| [host_tworay.py](variants/host_tworay.py) | Field two-ray power spectrum fits with survey-only calibration. |
| [host_tworay_chronology.py](variants/host_tworay_chronology.py) | Refit the frozen power-fringe recipe on the earlier time blocks. |
| [host_unlabeled_audit.py](variants/host_unlabeled_audit.py) | Inventory fresh RF frames before the chronological cutoff and guard protected frame intervals. |
| [host_unlabeled_chrono.py](variants/host_unlabeled_chrono.py) | Compare coherent, extra unlabeled field RF with time/channel-shuffled extra RF. |
| [host_vector_grad.py](variants/host_vector_grad.py) | Train the local Jacobian of the RF->XY map from synthetic-radio motion contrasts. |
| [host_vicinal.py](variants/host_vicinal.py) | Interpolate train-only latent RF representations using short local track segments. |
| [host_virtual_reflectors.py](variants/host_virtual_reflectors.py) | Fit a shared geometric reflector model to channel-resolved, AGC-normalized RF power. |
| [host_visit_identity.py](variants/host_visit_identity.py) | Training-only matched identifiability audit across witnessed departures and returns. |
| [host_visit_weighting.py](variants/host_visit_weighting.py) | Balance independent returns within a survey cell in continued pairwise training and voting. |
| [host_walk_folds.py](variants/host_walk_folds.py) | Predeclared purged quarter-walk transfer check for both frozen field recipes. |

## Result analyses

| Source | Purpose |
| --- | --- |
| [check_model_disagreement.py](analysis/check_model_disagreement.py) | Evaluate whether five saved model families contain complementary spatial information. |
| [check_motion_groups.py](analysis/check_motion_groups.py) | Display speed-dependent localization error after inference on all measured test fixes. |
| [check_position_errors.py](analysis/check_position_errors.py) | Audit paired errors on the frozen cells, with uncertainty from resampling cells. |
| [check_rf_resolution.py](analysis/check_rf_resolution.py) | Measure how accurately passive RF discriminates separations below and above one meter on the labeled track. |
| [compare.py](analysis/compare.py) | Compare two frozen field fingerprint models and the six whole-capture folds. |
| [compare_spatial_coverage.py](analysis/compare_spatial_coverage.py) | Compare fixed models on the original spatial and chronological evaluations. |
| [host_iteration_report.py](analysis/host_iteration_report.py) | Summarize the preselected estimators and paired within-outing results. |
| [review_errors.py](analysis/review_errors.py) | Inspect paired position errors inside and outside the surveyed anchor polygon. |
| [review_walk.py](analysis/review_walk.py) | Inspect actual field RF, training reference points, and same-channel CSI packets. |
| [standard_validation_audit.py](analysis/standard_validation_audit.py) | Audit frozen field rankings from the archive workspace. No fitting or model search. |
| [verify_host_benchmarks.py](analysis/verify_host_benchmarks.py) | Recompute matched RF-only point errors and training-cell-cluster uncertainty. |
