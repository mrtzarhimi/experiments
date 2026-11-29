# Synthetic Jango force-latent comparison

The reconstruction RNN recovered part of the behavior latent when spikes and force shared generating factors. The independent-force control scored below zero across widths and both days. In the shared control, width 16 gave the strongest recovery, and the MLP gained about 0.025 R² over ridge on Day 0. Both probes had negative R² on PC3 and PC4. The experiment supports partial recoverability in this simulation. Full containment and generalization to real Jango remain open.

## Held-out results

Each value is a mean across five training seeds on the same synthetic recordings. Scores pool three held-out folds within each session, then give all six Day-K sessions equal weight. Day-K scores are zero-shot. Force R² is variance-weighted across current-bin Fx and Fy. Per-seed results, standard deviations, per-component latent R², and per-axis force R² are in [the statistics file](jango-force-latent-synthetic-stats.json).

| Day | Control | Width | Latent R² ridge / MLP | Force R² ridge / MLP |
| --- | --- | ---: | ---: | ---: |
| Day 0 | Shared | 4 | 0.306 / 0.305 | 0.309 / 0.308 |
| Day 0 | Shared | 8 | 0.512 / 0.522 | 0.514 / 0.524 |
| Day 0 | Shared | 16 | 0.664 / 0.689 | 0.665 / 0.690 |
| Day 0 | Independent | 4 | −0.014 / −0.020 | −0.013 / −0.018 |
| Day 0 | Independent | 8 | −0.030 / −0.030 | −0.029 / −0.030 |
| Day 0 | Independent | 16 | −0.041 / −0.049 | −0.040 / −0.049 |
| Day K | Shared | 4 | 0.301 / 0.301 | 0.303 / 0.303 |
| Day K | Shared | 8 | 0.507 / 0.516 | 0.509 / 0.518 |
| Day K | Shared | 16 | 0.650 / 0.673 | 0.651 / 0.674 |
| Day K | Independent | 4 | −0.016 / −0.022 | −0.013 / −0.019 |
| Day K | Independent | 8 | −0.022 / −0.024 | −0.020 / −0.022 |
| Day K | Independent | 16 | −0.031 / −0.038 | −0.029 / −0.035 |

Poisson NLL is in nats per electrode-bin, and expected-count RMSE is in spikes per electrode per 20 ms bin. The two controls share spike counts and reconstruction weights, so their reconstruction scores agree to the displayed precision.

| Width | Day-0 model NLL / RMSE | Day-0 constant NLL / RMSE | Day-K model NLL / RMSE | Day-K constant NLL / RMSE |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.713 / 0.578 | 0.740 / 0.595 | 0.712 / 0.578 | 0.739 / 0.594 |
| 8 | 0.688 / 0.561 | 0.740 / 0.595 | 0.687 / 0.561 | 0.739 / 0.594 |
| 16 | 0.658 / 0.538 | 0.740 / 0.595 | 0.657 / 0.538 | 0.739 / 0.594 |

## Design and scope

- Both controls use the same seven synthetic spike recordings, with 60 trials per session, 85 electrodes and 20 ms bins. The shared control derives force from two spike-driving factors plus noise. The independent control generates force with independent trial phases. Both use the same frozen reconstruction encoder for a given fold, width, and seed.
- The prediction target is four-component PCA of a causal five-bin Fx/Fy window, fitted on the relevant training trials. Inverse PCA using the actual held-out force latent gives a force R² of about 0.999 in both controls. The gap to force predicted from spikes shows that the PCA bottleneck alone accounts for little of the observed error.
- The audit covered 45 Day-0 cells and 270 Day-K cells per control, with identical held-out row IDs across controls. All 45 reconstruction selections reached the 100-epoch budget. The measured results describe that training budget and one data-generating setup.
- The tracked output was recomputed from the full sweep's held-out score files. The Git LFS fixture contains the exact synthetic recordings used in that sweep. The runner regenerates manifests and model outputs for the current checkout paths.
