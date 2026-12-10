# StegoShield — Classical Detectors Benchmark Summary

Empirical evaluation of Chi-Square, RS Analysis, and Sample Pair Analysis (SPA) across test split images.

| Algorithm Category | Detector | Accuracy (%) | TPR (Detection Rate %) | FPR (%) | F1 Score | MAE Payload Error |
|---|---|---|---|---|---|---|
| **clean** | `chi_square` | 100.00% | 0.00% | 0.00% | 0.0000 | 0.0000 |
| **clean** | `rs_analysis` | 100.00% | 0.00% | 0.00% | 0.0000 | 0.0000 |
| **clean** | `sample_pair` | 95.90% | 0.00% | 4.10% | 0.0000 | 0.0237 |
| **stego_custom** | `chi_square` | 0.04% | 0.04% | 0.00% | 0.0008 | 0.3998 |
| **stego_custom** | `rs_analysis` | 3.24% | 3.24% | 0.00% | 0.0627 | 0.3917 |
| **stego_custom** | `sample_pair` | 2.16% | 2.16% | 0.00% | 0.0422 | 0.3977 |