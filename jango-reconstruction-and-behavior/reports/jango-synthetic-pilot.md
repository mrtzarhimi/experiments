# Jango synthetic pilot · Six-epoch rate-bias fit

The fixed Day‑0 constant-rate baseline beat the reconstruction model on held-out Day‑0 spikes and in all six Day‑K sessions, on both Poisson loss and count error. Even with this weak spike decoder, a linear probe recovered about two-thirds of the behavior latent’s standardized variance from the reconstruction latent. The reverse probe performed similarly. Force decoding showed a larger difference between the two representations.

## Spike reconstruction

Full Poisson negative log likelihood (NLL) includes the log-factorial term and is measured in nats per electrode-bin. RMSE compares the observed spike count with the expected count, obtained by exponentiating the clipped log rate, in spikes per electrode per 20 ms bin. The baseline uses each electrode’s mean count on Day‑0 held-in trials throughout. Within each session, we divided summed NLL and squared error by 16,320 held-out entries (192 bins × 85 electrodes) and took the square root for RMSE. All Day‑K tables weight the six session scores equally. Positive differences below favor the baseline.

| Day | Metric | Model | Constant rate | Model − baseline |
|---|---|---:|---:|---:|
| Day‑0 | NLL | 0.74753 | 0.74212 | +0.00541 |
| Day‑0 | RMSE | 0.60281 | 0.59950 | +0.00331 |
| Day‑K | NLL | 0.74788 | 0.74259 | +0.00529 |
| Day‑K | RMSE | 0.60032 | 0.59707 | +0.00325 |

## Force decoding

Affine ridge readouts used the frozen Day‑0 encoders. Zero-shot scores use the Day‑0 readout directly. Adapted scores use the readout after 30 epochs of calibration on that Day‑K session’s held-in trials. Each R² uses the held-out force bins, with the combined score weighting axes by their target variance.

| Evaluation | Latent source | Axis 0 R² | Axis 1 R² | Variance-weighted R² |
|---|---|---:|---:|---:|
| Day‑0 | Reconstruction | 0.0781 | 0.0980 | 0.0880 |
| Day‑0 | Behavior | 0.3906 | 0.2349 | 0.3132 |
| Day‑K zero-shot | Reconstruction | 0.0518 | 0.0548 | 0.0533 |
| Day‑K zero-shot | Behavior | 0.4097 | 0.1941 | 0.3020 |
| Day‑K adapted | Reconstruction | 0.0663 | 0.0570 | 0.0616 |
| Day‑K adapted | Behavior | 0.4085 | 0.2002 | 0.3044 |

Calibration gained 0.0083 variance-weighted R² for the reconstruction latent and 0.0025 for the behavior latent. The adapted behavior readout retained a 0.2428 R² advantage, with the larger difference on axis 0.

## Linear recovery of the learned latents

Each direction used a linear probe fitted on the session’s held-in bins to predict the other encoder’s whitened latent. The table gives multivariate R² on held-out bins.

| Session set | Reconstruction → behavior | Behavior → reconstruction |
|---|---:|---:|
| Day‑0 | 0.6666 | 0.6724 |
| Day‑K | 0.6761 | 0.6773 |

The generator supplies a reason to expect overlap. Each of 36 trials per session has a sine and cosine with a shared random phase and a second harmonic with an independently drawn phase and amplitude 0.8. All three factors enter each electrode’s log Poisson rate through a single 85 × 3 loading matrix shared across sessions. Force axes 0 and 1 are the sine and cosine plus Gaussian noise (SD 0.1). Session seeds 50–56 redraw trial phases, Poisson counts, and force noise while preserving the loadings and force mapping.

The probes show substantial shared linear structure in these fitted encoders. Their similar scores in both directions give little evidence of preferential recovery in one direction, and the force results show that the behavior-trained latent carries more linearly decodable force information. A probe predicts another learned latent, so its R² cannot identify which generator factors account for the overlap. Both arms selected the sixth and final candidate epoch. With a budget-limited reconstruction fit that lost to the constant-rate baseline, this pilot leaves open whether a better spike encoder would recover more of the behavior latent.

## Scope and verification

The primary run is `runs/phase5-synthetic-cpu/`, identified by its six-epoch Day‑0 manifest and enabled reconstruction rate bias. Both arms used width 4 and seed 42. Epoch selection used the minimum mean loss across two inner validation folds. Only outer fold 0 was evaluated. The six later sessions measure transfer to new draws from the same generator. One seed and one held-out fold give descriptive scores for this fit and split. They cannot estimate training-seed or split variability, establish latent containment, or support conclusions about real Jango recordings.

The Day‑0 and readout manifests identify one paired Day‑0 cell and six Day‑K cells with 12 complete 30-epoch calibration histories. We cross-checked all 72 fold CSV rows against the fold JSON and checked the session scores against the pooled summary. CSV scalar NLL and NLL reconstructed from the JSON totals differ by at most 1.1 × 10⁻⁹ nats per entry. The spike table uses the JSON totals, which also supply the squared errors absent from this CSV. Source hashes, session-level scores, and unrounded table values accompany this report in [the statistics file](jango-synthetic-pilot-stats.json).
