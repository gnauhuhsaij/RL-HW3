---
title: "Assignment 3 Report: Federated Learning and Differential Privacy"
author: "Jiashu Huang"
date: "November 2026"
geometry: margin=1in
fontsize: 11pt
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
---

# Repository

- **GitHub username:** gnauhuhsaij
- **Repository name:** RL-HW3
- **Link:** <https://github.com/gnauhuhsaij/RL-HW3>

## How to run the code

`fl.py` has the algorithm (model, `local_train`, `aggregate`, `fedavg`, Ray `ClientActor`, `fedavg_ray`, `laplace_perturb`). `hw3_fl.ipynb` runs every experiment, plot and test.

```bash
pip install numpy scipy matplotlib torch "ray[default]" jupyter
unzip Assignment3-data.zip -d data
jupyter notebook hw3_fl.ipynb
```

Choose _Run All_. All figures are written to `figures/`.

Pixels are inverted so ink = 1 and background = 0, then flattened to 784 values. The model is the required 784-128-62 MLP with ReLU. Each client's data is split 80/20 into train/validation with a fixed seed, and every client keeps at least one sample in each split. Local training is minibatch SGD (B = 32, lr = 0.1). The server averages client weights weighted by local training-set size $n_k$. "Aggregated" train/val metrics are the global model evaluated on all clients' train/val data pooled together (equal to the $n_k$-weighted client average). The test set is used only for the final reported numbers.

## Files

| File           | Contents                                                                                                     |
| -------------- | ------------------------------------------------------------------------------------------------------------ |
| `fl.py`        | Data loading, MLP, `local_train`, `aggregate`, `fedavg`, Ray `ClientActor` / `fedavg_ray`, `laplace_perturb` |
| `hw3_fl.ipynb` | All experiments, plots and tests, with saved outputs                                                         |
| `figures/`     | Every figure in this report                                                                                  |
| `report.pdf`   | This report                                                                                                  |

# Part 1.1: FedAvg

## Data distribution

![Class distribution: all clients (top) and clients 0–4.](figures/p1_distribution.png){width=95%}

There are 100 clients with 31,825 training images: 118 to 393 per client, median 331. The test set has 3,621 images. Overall, the classes split into digits 29.9%, uppercase 39.2% and lowercase 30.9%. Each digit has about 900–1,100 images, while several letters have fewer than 100. The majority class covers only 5.8%. Clients are **non-IID**: each holds 37–61 of the 62 classes, and their class proportions differ visibly (clients 0–4 above). Client size also varies by a factor of about 3.

## Training curves (C = 10%, E = 5, 300 rounds)

![Aggregated training/validation loss and accuracy.](figures/p1_fedavg_curves.png){width=95%}

Final train / val / test accuracy: **0.806 / 0.763 / 0.770**. The train–val gap opens after about round 100, a sign of mild overfitting.

## Effect of C and E

![Train (dotted) and validation (solid) accuracy for C = 2%, 5%, 10% and E = 1, 5, 10.](figures/p1_grid.png){width=100%}

| val acc (last 10 rounds) | E = 1 | E = 5 | E = 10 |
| ------------------------ | ----- | ----- | ------ |
| C = 2% (2 clients)       | 0.673 | 0.750 | 0.758  |
| C = 5% (5 clients)       | 0.684 | 0.765 | 0.771  |
| C = 10% (10 clients)     | 0.688 | 0.766 | 0.776  |

More local epochs give the largest gain, because each round does more computation. Going from E = 5 to E = 10 helps less than going from 1 to 5, and it widens the train–val gap: client drift grows with E (right panel of the IID figure below). A larger C mainly smooths the curves: with 2 clients per round the curve is noisy, because each round's update reflects only two users' writing styles.

**Chosen hyperparameters:** C = 10%, E = 10, picked on validation accuracy only. **Test accuracy: 0.784.**

## Non-standard plot: per-client accuracy heatmap

![Global-model accuracy on every client's validation set over rounds (rows sorted by client size). Red marks show when a client was selected.](figures/p1_client_heatmap.png){width=100%}

The heatmap shows what the aggregated curve hides. Some clients stay near 0.25–0.4 after 300 rounds while others reach 0.96 (std 0.11 across clients), and these horizontal bands do not depend on how often a client was selected (19–40 times each). Their accuracy is set by how far a user's handwriting is from the population, not by participation. Accuracy also does not jump right after a client is selected, which shows that a single client cannot dominate the average.

## Edge cases

- **Unequal client sizes (118 to 393).** Aggregation is weighted by $n_k$, so the global step matches the pooled-data objective (Test 1).
- **Tiny clients.** The split keeps at least 1 train and 1 val sample even for a 2-sample client. If $n_k$ < B, the client uses a single batch of size $n_k$.
- **C·K rounding.** $m = \max(1, \text{round}(C K))$, so any C > 0 trains at least one client. Clients are sampled without replacement within a round.
- **Clients missing classes.** Up to 25 of the 62 classes are absent at a client. Local updates then push those logits down, which is why large E drifts (Test 7).
- **Duplicate images across the provided train/test split.** Test 5 found 18 of the 3,621 test images byte-identical to training images (same label: duplicate scans in the LEAF source). Removing them changes test accuracy from 0.7840 to 0.7843, so the reported accuracy is not inflated.

## Tests

1. **FedAvg = gradient descent in the limit.** With all 100 clients, E = 1 and full-batch local steps, FedAvg must reduce exactly to gradient descent on the pooled data. After 3 rounds the weights differ from centralized GD by at most $5 \times 10^{-8}$ (float rounding). This validates the weighting, the selection and the local update together.
2. **Aggregation algebra.** Identical models average to themselves, weights (1, 0) return the first model, the result is invariant to scaling the weights, and (3:1) gives $0.75a + 0.25b$.
3. **lr = 0.** The global model never moves (max change $4 \times 10^{-8}$), and validation accuracy stays at its initial 0.012 (≈ 1/62, chance).
4. **Split and sampling sanity**, including the 2-sample client case.
5. **Duplicate check** (see edge cases).
6. **Baselines.** Predicting the majority class gets 0.061 test accuracy. FedAvg gets 0.784. A centralized model trained on the pooled training data for 30 epochs (an upper bound, not federated) gets 0.817, so federation costs only 3.3 points.
7. **Non-IID vs IID.** Shuffling the pooled data into 100 IID clients of the same sizes should, by FedAvg theory, speed up convergence and reduce client drift $\lVert w_k - w \rVert$. Both hold: 39 vs 46 rounds to reach 65% validation accuracy, and mean drift 1.23 vs 1.30 (figure below). The effect is modest because each client already holds 37–61 classes.

![Left: real (non-IID) vs shuffled (IID) clients. Right: mean client drift per round for E = 1, 5, 10.](figures/p1_iid_drift.png){width=95%}

# Part 1.2: Parallel clients with Ray

Ray is started with 4 CPUs. In each round, 4 clients are sampled and one `ClientActor` (`@ray.remote(num_cpus=1)`) is created **for each selected client only**. Client data are put in the object store once and passed by reference. The global weights are put in the store once per round. Each actor runs `local_train` and returns its weights and $n_k$, and all actors are killed with `ray.kill` after aggregation. Settings: E = 5, B = 32, lr = 0.1, 300 rounds.

![Aggregated training/validation loss and accuracy with 4 Ray actors per round.](figures/p1_ray_curves.png){width=95%}

Final train / val accuracy 0.807 / 0.762. **Test accuracy: 0.771.** This is close to the 10-client run, because E = 5 already dominates the progress per round.

## Non-standard plot: actor timeline

![Gantt chart of the 4 actors' local training in the first 8 rounds (labels are client ids).](figures/p1_ray_gantt.png){width=100%}

The 4 bars of each round overlap. The gaps between rounds are actor creation plus server aggregation and evaluation. That overhead dominates wall-clock time for a model this small (about 3 s per round, 914 s for 300 rounds, versus well under 1 s of local training), which is the cost of creating actors per round as the assignment requires.

## Edge cases

- **Completion order.** Results are matched to clients by the returned client id and $n_k$, so the arrival order of `ray.get` cannot change the weighting.
- **Memory and resource leaks.** Actors are created per round and killed explicitly.
- **More clients than CPUs.** Ray queues the extra actors rather than oversubscribing (Test 4).
- **Thread oversubscription.** Each actor sets `torch.set_num_threads(1)` to respect its 1-CPU budget.

## Tests

1. **Parallel = sequential.** The same seeds through the Ray path and the sequential `fedavg(m=4)` give **identical** weights after 20 rounds (max difference 0.0). Parallelism changes nothing in the algorithm.
2. **Actually parallel.** Each round uses 4 distinct worker processes. Concurrency, defined as (sum of training times) / (round wall span), averages 3.5 out of an ideal 4.
3. **No leaked actors.** After training, all 4 CPUs are free again. Each live actor reserves 1 CPU, so every actor was killed.
4. **Resource cap.** Five 1-second jobs of 1 CPU each take more than 1.9 s on 4 CPUs (measured 3.6 s), so Ray never runs more than 4 at once.

# Part 2: Differential privacy (Laplace input perturbation)

Each client perturbs its local data **once**: $X' = X + \varepsilon$ with $\varepsilon_{ij} \sim \text{Lap}(0, b)$. This covers both train and validation data, since both are private. Perturbing once means the model never sees fresh noise draws of the same image, which would leak more information. Values are not clipped back to [0, 1]. The test set stays clean. FedAvg uses C = 10%, E = 5, B = 32, lr = 0.1 and 300 rounds.

## b = 0.5

![Aggregated training and validation accuracy, b = 0.5.](figures/p2_dp_curves.png){width=60%}

Train / val accuracy 0.786 / 0.197. **Test accuracy: 0.529.** Training accuracy is measured on the noisy training images and stays high. Validation accuracy (on noisy, unseen images) is low. Test accuracy (clean images) falls in between.

## Noise sweep

![Final training accuracy (noisy train data) and test accuracy (clean) vs noise scale b. Top axis: per-pixel ε = 1/b.](figures/p2_noise_sweep.png){width=75%}

| b     | 0    | 0.05 | 0.1  | 0.2  | 0.3  | 0.5  | 0.75 | 1.0  | 1.5  | 2.0  | 3.0  |
| ----- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| train | .807 | .826 | .842 | .815 | .780 | .786 | .830 | .856 | .849 | .790 | .350 |
| test  | .770 | .760 | .734 | .674 | .625 | .529 | .434 | .353 | .098 | .014 | .061 |

**Relationship.** Test accuracy falls steadily as b grows (Spearman ρ = −0.99): slowly up to b ≈ 0.1, roughly linearly to b ≈ 1, then to chance level at b ≥ 1.5. Training accuracy does **not** fall and even rises up to b ≈ 1. Each noisy image is a unique point in 784 dimensions, so the network can memorize the noisy training set. This means training accuracy cannot be used to judge model quality under input noise; the clean test accuracy and the noisy validation accuracy are the meaningful measures.

**Choice: b ≈ 0.1–0.2.** This costs 3.6 (b = 0.1) to 9.6 (b = 0.2) points of test accuracy, and the characters remain readable to a model but are visibly corrupted (figure below). The protection is limited, though. Pixels lie in [0, 1], so a single pixel has sensitivity 1 and gets ε = 1/b = 5–10 per pixel. An entire image has L1 sensitivity 784, so the image-level guarantee is ε = 784/b, which is very weak. Meaningful image-level privacy (ε ≈ 1–10) would need b in the hundreds, which destroys the model. For a real deployment, DP-SGD (clipped and noised gradients) is the better tool.

## Non-standard plot: what clients actually train on

![The same three client-0 characters ('3', 'A', 'a') at increasing b, with the resulting test accuracy.](figures/p2_noisy_samples.png){width=85%}

## Edge cases

- **b = 0.** The perturbation is skipped entirely, and the run reproduces Part 1 bit for bit (Test 2).
- **Out-of-range pixels.** $X'$ is not clipped. Clipping would be valid post-processing, but it would bias the noise mean, and the test would no longer measure the Laplace mechanism as specified.
- **Noise re-sampling.** The noise is fixed per client, not redrawn each epoch, so local epochs cannot average the noise away.
- **Train/test mismatch.** The model is trained on noisy inputs and tested on clean ones (Test 6).

## Tests

All pass.

1. **Noise matches Lap(0, b).** Over 20 million noise values at b = 0.5: mean −0.0000, mean |ε| = 0.4998 (theory b = 0.5), variance 0.4996 (theory 2b² = 0.5), and P(|ε| > b) = 0.3678 (theory $e^{-1}$ = 0.3679).
2. **b = 0 is identical to Part 1** (`torch.equal` on weights).
3. **Reproducible and independent noise.** The same seed gives the same noise, and the correlation between two clients' noise is +0.002.
4. **Monotonicity.** Spearman ρ(b, test accuracy) = −0.99.
5. **Extreme noise.** At b = 50 (pixel SNR ≈ 0.01), test accuracy is 0.028, below the majority-class rate of 0.061: the model learns essentially nothing about the images.
6. **Clean beats noisy at test time.** The b = 0.5 model scores 0.529 on the clean test set and 0.210 on a noisy copy (b = 0.5). The first layer's weighted sums average out zero-mean pixel noise during training, so the learned features transfer to clean inputs.

# With 3 more months

- Implement DP-SGD / DP-FedAvg (per-example clipping plus Gaussian noise) with a privacy accountant, and compare utility at matched (ε, δ) against input perturbation.
- Repeat every configuration over 5–10 seeds and report confidence intervals. Several differences in the C × E table are within about 1 point and may be noise.
- Simulate stragglers and dropped clients in Ray (timeouts, partial aggregation). Also reuse a fixed pool of actors and compare wall-clock time against per-round actor creation.
