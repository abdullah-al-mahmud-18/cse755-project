| run | config | seed | beta | d | epochs | lr | batch | train images | val recon | val KL | val -ELBO | active dims | train time (s) | hardware |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | configs/baseline.json | 1022 | 1 | 16 | 30 | 0.001 | 128 | 55000 | 222.61 | 14.57 | 237.19 | 9 | 52.5 | NVIDIA GeForce RTX 3060 |
| baseline_seed1023 | configs/expF_seed1023.json | 1023 | 1 | 16 | 30 | 0.001 | 128 | 55000 | 223.76 | 14.01 | 237.77 | 8 | 51.5 | NVIDIA GeForce RTX 3060 |
| expA_beta2 | configs/expA_beta2.json | 1022 | 2 | 16 | 30 | 0.001 | 128 | 55000 | 230.01 | 9.85 | 239.87 | 6 | 51.3 | NVIDIA GeForce RTX 3060 |
| expA_beta2_seed1023 | configs/expA_beta2.json | 1023 | 2 | 16 | 30 | 0.001 | 128 | 55000 | 230.13 | 9.88 | 240.01 | 6 | 51.3 | NVIDIA GeForce RTX 3060 |
| expA_beta8 | configs/expA_beta8.json | 1022 | 8 | 16 | 30 | 0.001 | 128 | 55000 | 255.38 | 4.18 | 259.56 | 4 | 51.7 | NVIDIA GeForce RTX 3060 |
| expA_beta8_seed1023 | configs/expA_beta8.json | 1023 | 8 | 16 | 30 | 0.001 | 128 | 55000 | 253.53 | 4.40 | 257.93 | 4 | 51.4 | NVIDIA GeForce RTX 3060 |
| expB_latent2 | configs/expB_latent2.json | 1022 | 1 | 2 | 30 | 0.001 | 128 | 55000 | 251.59 | 6.69 | 258.29 | 2 | 50.9 | NVIDIA GeForce RTX 3060 |
| expB_latent2_seed1023 | configs/expB_latent2.json | 1023 | 1 | 2 | 30 | 0.001 | 128 | 55000 | 251.00 | 6.42 | 257.42 | 2 | 51.6 | NVIDIA GeForce RTX 3060 |
| expD_beta25 | configs/expD_beta25.json | 1022 | 25 | 16 | 30 | 0.001 | 128 | 55000 | 289.48 | 2.05 | 291.53 | 3 | 51.4 | NVIDIA GeForce RTX 3060 |
| expD_beta50 | configs/expD_beta50.json | 1022 | 50 | 16 | 30 | 0.001 | 128 | 55000 | 334.98 | 0.79 | 335.77 | 2 | 51.1 | NVIDIA GeForce RTX 3060 |
| expD_collapse | configs/expD_collapse.json | 1022 | 100 | 16 | 30 | 0.001 | 128 | 55000 | 384.73 | 0.00 | 384.73 | 0 | 52.1 | NVIDIA GeForce RTX 3060 |
| expD_collapse_seed1023 | configs/expD_collapse.json | 1023 | 100 | 16 | 30 | 0.001 | 128 | 55000 | 384.77 | 0.00 | 384.77 | 0 | 50.7 | NVIDIA GeForce RTX 3060 |
| expE_beta0 | configs/expE_beta0.json | 1022 | 0 | 16 | 30 | 0.001 | 128 | 55000 | 210.94 | 284.65 | 495.60 | 16 | 51.5 | NVIDIA GeForce RTX 3060 |
| expE_beta0_seed1023 | configs/expE_beta0.json | 1023 | 0 | 16 | 30 | 0.001 | 128 | 55000 | 210.91 | 284.42 | 495.32 | 16 | 51.4 | NVIDIA GeForce RTX 3060 |
