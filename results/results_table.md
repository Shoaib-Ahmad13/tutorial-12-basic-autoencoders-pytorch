| Model | Code size | Compression | Parameters | Epochs | Test BCE | PSNR (dB) | SSIM | Classifier on reconstructions | s / epoch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Handout conv AE (7x7x64 feature map, no dense bottleneck) | 3,136 | 0.25x | 74,497 | 50 | 0.0621 | 31.05 | 0.994 | 98.8 % | 33 |
| Simple dense AE: 784 → 32 → 784 | 32 | 24.50x | 50,992 | 30 | 0.0913 | 20.98 | 0.898 | 95.1 % | 1 |
| Deep dense AE: 784-512-256-128 → 32 | 32 | 24.50x | 1,141,296 | 30 | 0.0817 | 22.63 | 0.943 | 97.6 % | 5 |
| Conv AE, dense bottleneck, transposed-conv decoder | 32 | 24.50x | 241,441 | 30 | 0.0717 | 25.12 | 0.971 | 98.5 % | 8 |
| Deeper conv AE + batch norm, dense bottleneck | 32 | 24.50x | 334,433 | 30 | 0.0679 | 26.65 | 0.979 | 98.7 % | 51 |
| Conv bottleneck AE, code 8 | 8 | 98.00x | 90,889 | 30 | 0.1122 | 18.86 | 0.853 | 93.0 % | 7 |
| Conv bottleneck AE, code 16 | 16 | 49.00x | 141,073 | 30 | 0.0846 | 22.16 | 0.939 | 96.9 % | 8 |
| Conv bottleneck AE, code 64 | 64 | 12.25x | 442,177 | 30 | 0.0651 | 28.21 | 0.987 | 98.9 % | 8 |
