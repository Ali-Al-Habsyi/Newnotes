# Part B (learning): numerical experiments for *Super Deep Neural Crystals*

Script `exp_learning.py` (numpy only, fixed seeds); all numbers in `results_learning.json`.

Reproduce: `python3 exp_learning.py`, in this folder

Wall time of this run: **229 s** with 4 worker processes (BLAS single-threaded).

## 0. What exactly is implemented

* **Data.** N = 5, d = 8, z ~ N(0, I_3). Nodes 1-4: x_s = tanh(C_s z + c_s) + 0.05 eps, entries of C_s ~ N(0, 0.6^2), of c_s ~ N(0, 0.3^2). Node 5 (token): class k ~ softmax(G z / 0.5), G entries ~ N(0, 1), observed as one-hot in R^8. 4000 training / 1000 test samples.
* **Model.** x_s = sig_s(M_s tanh((1/n_s) sum_{i->s} M_{is} x_i + b_s)), M_{is}, M_s in R^{8x8}, n_s = number of active incoming links (4 on the complete graph; a node without incoming link uses b_s only). sig_s = tanh for continuous nodes. For the token node the state *is* the read-out, x_5 = softmax(M_5 h_5) (class probabilities); clamped it is the one-hot vector. 1640 parameters.
* **Loss** of a sample with free set U: sum over free continuous nodes of 0.5 ||x_s - d_s||^2, plus cross-entropy -log x_5[k] if the token is free. "MSE" below is always the mean squared error *per coordinate*; "criterion" is this loss averaged over samples and observation patterns.
* **Contraction step** (after every update; "projection-like"). Per node beta_s = L_s ||M_s||_inf max_{i != s} ||M_{is}||_inf (max absolute row sums; L_s = 1 for tanh, 1/2 for the softmax, whose Jacobian diag(p) - p p^T has absolute row sums 2 p_i (1 - p_i) <= 1/2). With mean aggregation max_s beta_s bounds ||A||_inf for every observation mask *and every sub-configuration of links* (CLAIM 2, level 1). If beta_s > kappa: t = sqrt(kappa / beta_s); every row of M_s with l1-norm > t ||M_s||_inf is rescaled to that value, every row of every incoming M_{is} with l1-norm > t max_i ||M_{is}||_inf is rescaled to that value; all other rows, the biases and nodes with beta_s <= kappa are untouched. Afterwards beta_s = kappa. This is a retraction (identity on the feasible set), **not** the Euclidean projection.
* **Solvers.** Equilibrium: x_U <- F_U(x_U, d_O) from x_U = 0 (token: uniform), stop when the sup-norm update is < 1e-10, cap 500 sweeps (converged samples are frozen). Adjoint (CLAIM 3): lambda = P(grad_x l + A^T lambda), solved by the analogous iteration when a certificate kappa < 1 is enforced, by a direct LU solve otherwise; it is written at the pre-activation so the token residual -e_k/p_k never appears explicitly.
* **Update rules.** (i) EXACT: per sample a uniformly random non-empty proper subset of observed nodes (30 patterns), equilibrium of the free nodes, loss on the free nodes, adjoint gradient. (ii) LITERAL: x = d everywhere, r = dl/dxhat on all 5 nodes, g = B^T (I - A^T)^{-1} r with the full 40x40 A at the data. (iii) TEACHER-FORCED: g0 = B^T r. Minibatch 32, eta_t = eta0 / sqrt(1 + t/1000), eta0 = 0.5, initial weights N(0, 0.15^2), b = 0; the three rules of a seed share initialisation and minibatch sequence.

**Reference numbers on the test set** (what the numbers below should be compared with):

| quantity | value |
|---|---|
| MSE of the training-mean predictor (nodes 1-4) | 0.2947 |
| MSE of the class-conditional mean (optimal prediction from the token alone) | 0.1637 |
| MSE of linear least squares from the four other nodes (k = 1) | 0.0095 |
| noise floor 0.05^2 | 0.0025 |
| token accuracy: majority class / Bayes with z known | 0.196 / 0.635 |
| token cross-entropy: class marginal / Bayes with z known | 1.986 / 0.996 |

**Gradient checks** (before any training, at a random parameter point with non-zero biases):

| check | result |
|---|---|
| adjoint gradient of rule (i) vs central finite differences, complete graph (200 random parameters) | relative error 1.1e-08; max abs error 8.6e-10; 5 random directions: max rel. error 1.6e-08 |
| iterative vs direct adjoint solve, complete graph | relative difference 8.2e-12 |
| adjoint gradient of rule (i) vs central finite differences, random configuration (200 random parameters) | relative error 7.1e-09; max abs error 6.5e-10; 5 random directions: max rel. error 1.2e-08 |
| iterative vs direct adjoint solve, random configuration | relative difference 1.8e-12 |
| rule (ii) vs the dense formula B^T (I - A^T)^{-1} r with A (40x40) and B (40x1640) from finite differences of F | relative error 3.7e-10 |
| rule (iii) vs dense B^T r | relative error 3.4e-10 |

## B1. SGD under full interdependence (kappa = 0.9 enforced, 12000 steps, 3 seeds)

Final numbers, mean ± std over 3 seeds. Masked / TF loss on the fixed evaluation batch (2000 training samples, fixed masks); test numbers are masked inference on the 1000 test samples for **all** observation patterns with k missing nodes.

| rule | masked loss (eval) | TF loss (eval) | test criterion | MSE k=1 | MSE k=2 | MSE k=3 | MSE k=4 | token acc k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (i) exact | 2.568 ± 0.004 | 4.225 ± 0.004 | 2.535 ± 0.004 | 0.1632 ± 0.0004 | 0.1823 ± 0.0005 | 0.2079 ± 0.0006 | 0.2443 ± 0.0009 | 0.516 ± 0.025 | 0.501 ± 0.021 | 0.475 ± 0.022 | 0.395 ± 0.037 |
| (ii) literal CROSSDL | 2.551 ± 0.006 | 4.144 ± 0.009 | 2.515 ± 0.003 | 0.1584 ± 0.0003 | 0.1784 ± 0.0003 | 0.2056 ± 0.0005 | 0.2441 ± 0.0007 | 0.517 ± 0.017 | 0.499 ± 0.013 | 0.469 ± 0.014 | 0.385 ± 0.033 |
| (iii) teacher-forced | 2.555 ± 0.004 | 4.105 ± 0.004 | 2.514 ± 0.005 | 0.1554 ± 0.0003 | 0.1770 ± 0.0004 | 0.2057 ± 0.0005 | 0.2446 ± 0.0007 | 0.527 ± 0.020 | 0.498 ± 0.014 | 0.457 ± 0.015 | 0.369 ± 0.027 |

Diagnostics along the trajectories (columns = the model trained by that rule; "first" = t = 0, "last" = mean over the last quarter of the records; slopes are least-squares fits of log y against log t for t >= 1000; "unbiased" = product of the estimates from two independent halves of the evaluation batch):

| quantity | (i) exact | (ii) literal CROSSDL | (iii) teacher-forced |
|---|---|---|---|
| exact masked gradient, raw: norm^2 first -> last | 0.077 -> 0.145 | 0.077 -> 0.155 | 0.077 -> 0.145 |
|   unbiased estimate, last | 0.139 ± 0.001 | 0.149 ± 0.002 | 0.139 ± 0.001 |
|   slope of log norm^2 vs log t | -0.03 ± 0.01 | -0.03 ± 0.01 | -0.01 ± 0.01 |
| exact masked gradient, gradient mapping: norm^2 first -> last | 0.077 -> 0.0251 | 0.077 -> 0.0177 | 0.077 -> 0.0144 |
|   unbiased estimate, last | 0.0188 ± 0.0003 | 0.0110 ± 0.0011 | 0.0080 ± 0.0014 |
|   slope (raw estimate / unbiased, block means) | -0.22 ± 0.05 / -0.28 ± 0.06 | -0.29 ± 0.07 / -0.42 ± 0.11 | -0.20 ± 0.10 / -0.35 ± 0.17 |
| the rule's own direction, raw: norm^2 last | 0.145 | 1.496 | 0.764 |
| the rule's own direction, gradient mapping: norm^2 first -> last | 0.077 -> 0.0251 | 0.585 -> 0.0646 | 0.584 -> 0.0285 |
|   slope (raw / unbiased) | -0.22 ± 0.05 / -0.28 ± 0.06 | -0.37 ± 0.08 / -0.42 ± 0.10 | -0.29 ± 0.06 / -0.37 ± 0.09 |
| parameter movement per 200 steps: first -> last | 6.49 -> 0.30 | 7.10 -> 0.34 | 7.06 -> 0.29 |
|   slope | -0.29 ± 0.01 | -0.26 ± 0.05 | -0.25 ± 0.02 |
| cos(g_lit, g_tf): trajectory mean / min | 0.978 / 0.972 | 0.980 / 0.976 | 0.990 / 0.988 |
| cos(g_lit, exact masked gradient): mean | 0.980 | 0.977 | 0.980 |
| cos(g_tf, exact masked gradient): mean | 0.966 | 0.969 | 0.979 |
| norm ratio g_lit / g_tf: mean | 1.42 | 1.43 | 1.39 |
| nodes with active bound (of 5), final | 5 | 5 | 5 |
| rho(A_UU) on the eval batch: mean / max | 0.170 / 0.433 | 0.168 / 0.418 | 0.152 / 0.364 |
| max norm of A_UU, max over samples (bound: 0.9) | 0.606 | 0.633 | 0.628 |
| rho(A) of the full Jacobian at the data: mean / max | 0.435 / 0.473 | 0.417 / 0.453 | 0.365 / 0.394 |
| forward sweeps to 1e-10 (eval batch) | 25 | 25 | 22 |

**Answers.**

1. *Final models.* Under the certificate the three rules end at practically the same model (test criterion 2.535 / 2.515 / 2.514). Rule (i) is **not** better on its own criterion; it is slightly worse than (ii) and (iii) at k = 1, 2 and only ahead in token accuracy at k = 3, 4 (0.395 vs 0.369 at k = 4).
2. *Does the exact-gradient norm decay for (i)?* **Not the raw gradient**: ||grad||^2 goes from 0.077 (t = 0) to 0.145 (last quarter), slope -0.03 ± 0.01; the unbiased estimate is 0.139, so this is not a sampling floor. The bound is active at all 5 nodes at every record: the iterate lives on the boundary of the feasible set and the gradient is balanced by the rescaling. The stationarity measure of the constrained iteration, the gradient mapping G = (theta - Pi(theta - eta g))/eta (eta = 0.01), **does decay**: ||G||^2 0.077 -> 0.0251 (unbiased 0.0188), slope -0.22 ± 0.05 (unbiased -0.28 ± 0.06), i.e. clearly slower than t^(-1/2). G = 0 characterises the fixed points of the rescaled iteration; these are in general not constrained minimisers (investigation below, F3).
3. *Does (ii) converge?* Yes, here. theta settles like for the other rules (movement per 200 steps 7.10 -> 0.34, slope -0.26 ± 0.05; the step size itself has slope -0.38 on that window). Its own direction does not go to zero in norm (||g||^2 = 1.50, again balanced by the rescaling), but its gradient mapping decays 0.585 -> 0.065 (slope -0.37 ± 0.08). Limit: masked loss 2.551, TF loss 4.144, i.e. between (i) and (iii) in TF loss and as good as (iii) in masked loss. Along all trajectories cos(g, g0) = 0.980 (min 0.976) and |g|/|g0| = 1.43: with rho(A) <= 0.45 at the data, (I - A^T)^{-1} is a mild amplification and the literal rule is teacher forcing with a slightly different metric.
4. *The price of the certificate.* All three models are far from what the data allow: MSE at k = 1 is 0.163 (mean predictor 0.295, linear least squares 0.0095), token accuracy 0.516 (Bayes 0.635). The bound is 0.9 while the actual rho(A_UU) is 0.17 on average (max 0.43): see the kappa sweep and B2.

**Investigation of answer 1** (why is (i) not ahead on its own criterion?). (a) Continuing from each final model (seed 0) with 300 *deterministic* full-batch rule-(i) steps on the evaluation batch (step 0.3, same rescaling):

| start | masked loss (eval) before | after | test criterion before | after | distance moved |
|---|---|---|---|---|---|
| (i) exact | 2.5623 | 2.5579 | 2.5315 | 2.5302 | 0.54 |
| (ii) literal CROSSDL | 2.5453 | 2.5350 | 2.5103 | 2.5068 | 0.76 |
| (iii) teacher-forced | 2.5499 | 2.5544 | 2.5096 | 2.5243 | 1.05 |

Is the rescaled step a descent step? D = (Pi(theta - eps g) - theta)/eps with the full-batch gradient g of the masked loss; "rate" = (change of that loss)/eps. A raw gradient step always has the rate -||g||^2; the rescaled step does not have to go down:

| start | step | masked loss | norm^2 of g | rate of the raw gradient step (eps = 0.003) | <g, D> (eps = 0.003) | rate of the rescaled step, eps = 0.003 | eps = 0.3 | norm^2 of D |
|---|---|---|---|---|---|---|---|---|
| (i) exact | 0 | 2.5623 | 0.134 | -0.134 | -0.0096 | -0.0096 | -0.0069 | 0.012 |
| (i) exact | 100 | 2.5567 | 0.131 | -0.131 | 5.8e-05 | 5.8e-05 | 5.7e-05 | 3.2e-05 |
| (i) exact | 300 | 2.5579 | 0.130 | -0.130 | 2.2e-06 | 2.2e-06 | 2.1e-06 | 5.7e-06 |
| (ii) literal CROSSDL | 0 | 2.5453 | 0.151 | -0.151 | -0.0075 | -0.0075 | -0.0066 | 0.0091 |
| (ii) literal CROSSDL | 100 | 2.5338 | 0.134 | -0.134 | 4.7e-05 | 4.7e-05 | 4.4e-05 | 7e-05 |
| (ii) literal CROSSDL | 300 | 2.5350 | 0.134 | -0.134 | -1.9e-06 | -1.9e-06 | -2.2e-06 | 1.3e-05 |
| (iii) teacher-forced | 0 | 2.5499 | 0.140 | -0.140 | -0.0046 | -0.0046 | -0.0041 | 0.0058 |
| (iii) teacher-forced | 100 | 2.5508 | 0.132 | -0.132 | 0.00029 | 0.00029 | 0.00028 | 0.00018 |
| (iii) teacher-forced | 300 | 2.5544 | 0.131 | -0.131 | -1e-05 | -1e-05 | -1e-05 | 5.1e-05 |

(b) On the straight segment from the (i)-model to the (iii)-model the masked loss first *rises* (seed 0: s=0: 2.562, s=0.05: 2.574, s=0.1: 2.588, s=0.25: 2.627, s=0.5: 2.660, s=0.75: 2.626, s=1: 2.550) and the exact gradient has a positive directional derivative towards the (iii)-model (0.23, 0.26, 0.14 per seed); the two models are 2.8-5.4 apart in parameter norm (||theta|| = 6.5). They are different solutions separated by a barrier, not the same point reached with different accuracy.

## B1 (extension). The same three rules for weaker bounds: kappa sweep (4000 steps, 3 seeds)

Same protocol, bound kappa in the rescaling step (kappa >= 1 is no certificate any more, "none" = no rescaling; adjoint systems then solved directly). Mean ± std over seeds; "collapsed" = seeds whose final test criterion is worse than 2.6 (the kappa = 0.9 level); "patterns n.c." = observation patterns (of 30) for which at least one test sample did not converge in 500 sweeps (max over seeds).

| kappa | rule | test criterion | min ... max | MSE k=1 | MSE k=4 | token acc k=4 | collapsed | max rho(A_UU), final | mean rho(A) at data, final | cos(g_lit, g_tf) | largest minibatch update norm | patterns n.c. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.9 | (i) exact | 2.560 ± 0.016 | 2.545 ... 2.581 | 0.1651 | 0.247 | 0.342 | 0 of 3 | 0.42 | 0.42 | 0.98 | 1.3 | 0 |
| 0.9 | (ii) literal CROSSDL | 2.535 ± 0.010 | 2.524 ... 2.549 | 0.1592 | 0.247 | 0.343 | 0 of 3 | 0.41 | 0.41 | 0.98 | 2.4 | 0 |
| 0.9 | (iii) teacher-forced | 2.538 ± 0.015 | 2.522 ... 2.558 | 0.1573 | 0.247 | 0.345 | 0 of 3 | 0.35 | 0.35 | 0.99 | 1.7 | 0 |
| 2 | (i) exact | 1.655 ± 0.013 | 1.638 ... 1.668 | 0.0733 | 0.163 | 0.496 | 0 of 3 | 0.71 | 0.68 | 0.91 | 2.3 | 0 |
| 2 | (ii) literal CROSSDL | 1.598 ± 0.013 | 1.584 ... 1.616 | 0.0663 | 0.157 | 0.486 | 0 of 3 | 0.71 | 0.68 | 0.91 | 6.9 | 0 |
| 2 | (iii) teacher-forced | 1.587 ± 0.013 | 1.573 ... 1.604 | 0.0626 | 0.157 | 0.496 | 0 of 3 | 0.69 | 0.66 | 0.93 | 1.2 | 0 |
| 4 | (i) exact | 1.029 ± 0.136 | 0.927 ... 1.220 | 0.0265 | 0.103 | 0.585 | 0 of 3 | 0.90 | 0.90 | 0.34 | 55 | 0 |
| 4 | (ii) literal CROSSDL | 3.904 ± 0.838 | 2.723 ... 4.575 | 0.2580 | 0.477 | 0.260 | 3 of 3 | 0.61 | 0.47 | 0.94 | 1.7e+04 | 0 |
| 4 | (iii) teacher-forced | 0.856 ± 0.008 | 0.848 ... 0.867 | 0.0157 | 0.073 | 0.600 | 0 of 3 | 0.94 | 0.96 | 0.03 | 1.2 | 2 |
| 8 | (i) exact | 1.575 ± 0.509 | 0.856 ... 1.935 | 0.0684 | 0.199 | 0.525 | 0 of 3 | 0.89 | 0.91 | 0.24 | 90 | 2 |
| 8 | (ii) literal CROSSDL | 6.140 ± 1.927 | 4.021 ... 8.683 | 0.6453 | 0.694 | 0.335 | 3 of 3 | 0.44 | 0.21 | 0.99 | 6.7e+02 | 0 |
| 8 | (iii) teacher-forced | 1.030 ± 0.038 | 0.979 ... 1.071 | 0.0062 | 0.204 | 0.616 | 0 of 3 | 0.98 | 1.05 | 0.02 | 1.2 | 7 |
| none | (i) exact | 1.299 ± 0.618 | 0.837 ... 2.173 | 0.0556 | 0.153 | 0.548 | 0 of 3 | 0.90 | 0.96 | 0.20 | 99 | 6 |
| none | (ii) literal CROSSDL | 10.659 ± 0.544 | 9.978 ... 11.310 | 1.1736 | 1.214 | 0.265 | 3 of 3 | 0.38 | 0.21 | 0.95 | 7.1e+02 | 0 |
| none | (iii) teacher-forced | 1.028 ± 0.027 | 0.993 ... 1.060 | 0.0052 | 0.201 | 0.613 | 0 of 3 | 0.98 | 1.05 | -0.02 | 1.2 | 6 |

(cos(g_lit, g_tf) is measured on the evaluation batch along the trajectory of the model in that row.)

## B2. Rule (i) without the rescaling (4000 steps, seed 0)

| setting | init std / eta0 | norm of theta: start -> end | CLAIM-2 bound at the end | masked loss (eval): min / final / max in 2nd half | forward sweeps per minibatch: mean (fraction of 200-step windows with a cap hit) | samples not converged (training) | max rho(A_UU) over records / max fraction of eval samples with rho >= 1 | test criterion | MSE k=1 / k=4 | token acc k=1 / k=4 | patterns n.c. (of 30) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) B1 settings, rescaling off | 0.15 / 0.5 | 6.1 -> 22.3 | 40.6 | 0.86 / 0.86 / 3.00 | 153 (1.00) | 0.20 % | 1.00 / 0.000 | 0.888 | 0.0196 / 0.086 | 0.624 / 0.601 | 6 |
| (b) larger init and step | 0.6 / 2 | 24.3 -> 205.6 | 1.16e+04 | 4.53 / 8.08 / 8.53 | 231 (1.00) | 2.18 % | 2.15 / 0.047 | 7.941 | 0.9053 / 0.934 | 0.617 / 0.472 | 6 |
| (c) B1 init, 10x smaller step | 0.15 / 0.05 | 6.1 -> 12.9 | 17.2 | 0.78 / 0.78 / 0.94 | 201 (0.90) | 0.22 % | 0.97 / 0.000 | 0.800 | 0.0117 / 0.069 | 0.626 / 0.620 | 5 |

Trajectories (evaluation batch; rho over 128 samples; "sweeps" = mean forward sweeps per training minibatch in the preceding 200 steps, cap 500):

| t | (a) loss | rho mean / max | sweeps | (b) loss | rho mean / max | sweeps | (c) loss | rho mean / max | sweeps |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 3.84 | 0.04 / 0.09 | n/a | 5.85 | 0.46 / 1.00 | n/a | 3.84 | 0.04 / 0.09 | n/a |
| 400 | 1.01 | 0.38 / 0.93 | 155 | 9.78 | 0.05 / 0.47 | 377 | 2.23 | 0.26 / 0.75 | 27 |
| 800 | 3.33 | 0.32 / 0.88 | 96 | 6.64 | 0.21 / 2.15 | 260 | 1.25 | 0.38 / 0.96 | 219 |
| 1200 | 1.83 | 0.35 / 0.88 | 135 | 7.42 | 0.17 / 1.41 | 418 | 0.99 | 0.39 / 0.95 | 220 |
| 1600 | 0.92 | 0.36 / 0.84 | 139 | 7.28 | 0.19 / 1.17 | 386 | 0.91 | 0.40 / 0.95 | 209 |
| 2000 | 1.49 | 0.35 / 0.93 | 140 | 6.56 | 0.11 / 0.78 | 342 | 0.94 | 0.39 / 0.88 | 224 |
| 2400 | 3.00 | 0.32 / 0.76 | 108 | 8.26 | 0.09 / 0.82 | 289 | 0.85 | 0.40 / 0.95 | 234 |
| 2800 | 1.32 | 0.35 / 0.82 | 139 | 8.16 | 0.10 / 0.77 | 111 | 0.83 | 0.39 / 0.95 | 212 |
| 3200 | 1.34 | 0.33 / 0.95 | 119 | 8.53 | 0.08 / 0.92 | 45 | 0.81 | 0.40 / 0.94 | 218 |
| 3600 | 1.08 | 0.36 / 1.00 | 224 | 7.94 | 0.08 / 0.92 | 159 | 0.80 | 0.39 / 0.97 | 252 |
| 4000 | 0.86 | 0.38 / 0.87 | 316 | 8.08 | 0.09 / 0.71 | 107 | 0.78 | 0.39 / 0.95 | 231 |

Spectral radius of the free-free block at the masked equilibrium by number k of free nodes (200 test samples each; k = 5: full Jacobian at the data), mean / max:

| k | B1 (i), kappa = 0.9 | B2 (a) | B2 (b) | B2 (c) | (k-1)/(N-1) |
|---|---|---|---|---|---|
| 1 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 |
| 2 | 0.12 / 0.17 | 0.27 / 0.56 | 0.03 / 0.52 | 0.27 / 0.54 | 0.25 |
| 3 | 0.23 / 0.31 | 0.52 / 1.02 | 0.11 / 1.04 | 0.52 / 0.92 | 0.50 |
| 4 | 0.35 / 0.44 | 0.75 / 1.00 | 0.25 / 0.97 | 0.76 / 0.97 | 0.75 |
| 5 | 0.44 / 0.48 | 1.02 / 1.45 | 0.20 / 0.83 | 1.00 / 1.31 | 1.00 |

## B3. How many networks are trained under transfiguration?

**(a) Counting.** |C| = 2^20 = 1048576. T = 1000 uniform draws, 200 repetitions: 999.52 ± 0.71 distinct configurations (min 995); formula |C|(1 - (1 - 1/|C|)^T) = 999.52; that is 0.095 % of |C|. Steps until every interlink has been on at least once and off at least once (each on with probability 1/2): mean 6.86, 95 % quantile 10 (200 repetitions; 20000 repetitions: 6.67 / 10; exact from P(tau <= t) = (1 - 2^(1-t))^20: 6.69 / 10). Every interlink matrix is active in T/2 = 500 of the T steps.

**(b) Weight sharing.** Rule (i), 6000 steps, a fresh uniformly random configuration at every step. Test criterion (1000 test samples, fixed random observation masks) on 200 visited configurations and on 200 never-visited ones with the same numbers of active links (random permutations of the visited bit patterns). "DiD" = (visited - never visited) of the per-configuration difference to the complete-graph-only model: it removes the difficulty of the individual configuration.

*certified, kappa = 0.9* (5982 distinct configurations visited = 0.57 % of |C|):

| model | complete graph | visited (mean ± s.e.) | never visited | difference | DiD vs control | worst configuration: samples not converged |
|---|---|---|---|---|---|---|
| transfigured (uniform policy) | 2.587 | 2.690 ± 0.008 | 2.684 ± 0.008 | 0.006 ± 0.011 | 0.0005 ± 0.0007 | 0.0 % |
| complete graph only | 2.587 | 2.695 ± 0.008 | 2.690 ± 0.008 | 0.005 ± 0.011 | (control) | 0.0 % |
| pool of 8 configurations | 2.576 | 2.679 ± 0.008 | 2.673 ± 0.008 | 0.006 ± 0.011 | 0.0006 ± 0.0008 | 0.0 % |
| untrained (initialisation) | 3.787 | 3.792 ± 0.001 | 3.791 ± 0.001 | 0.001 ± 0.002 | -0.0041 ± 0.0116 | 0.0 % |

Pool model on its own 8 configurations: 2.647 ± 0.032; DiD (own pool vs never visited, relative to the control): -0.0121 ± 0.0041.

*relaxed, kappa = 2* (5982 distinct configurations visited = 0.57 % of |C|):

| model | complete graph | visited (mean ± s.e.) | never visited | difference | DiD vs control | worst configuration: samples not converged |
|---|---|---|---|---|---|---|
| transfigured (uniform policy) | 1.736 | 2.005 ± 0.018 | 1.994 ± 0.018 | 0.012 ± 0.025 | 0.0101 ± 0.0069 | 0.0 % |
| complete graph only | 1.660 | 1.999 ± 0.019 | 1.997 ± 0.019 | 0.002 ± 0.027 | (control) | 2.1 % |
| pool of 8 configurations | 1.676 | 1.954 ± 0.019 | 1.945 ± 0.018 | 0.009 ± 0.026 | 0.0077 ± 0.0053 | 24.3 % |
| untrained (initialisation) | 3.802 | 3.810 ± 0.001 | 3.808 ± 0.002 | 0.002 ± 0.002 | 0.0008 ± 0.0274 | 0.0 % |

Pool model on its own 8 configurations: 1.864 ± 0.065; DiD (own pool vs never visited, relative to the control): -0.0411 ± 0.0198.

**(c) A learning configurator.** Bernoulli policy over the 20 links, logits updated by REINFORCE with reward -(minibatch loss) - lambda (number of active links), baseline = exponential moving average (0.95), policy step = ratio x eta_t; rule (i) for the weights, kappa = 0.9, 12000 steps. H in bits; 2^H = effective number of networks.

| t | lambda = 0.01, ratio = 0.1: H / 2^H / mean active links | lambda = 0.01, ratio = 1: H / 2^H / mean active links | lambda = 0.05, ratio = 0.1: H / 2^H / mean active links |
|---|---|---|---|
| 0 | 20.00 / 1.05e+06 / n/a | 20.00 / 1.05e+06 / n/a | 20.00 / 1.05e+06 / n/a |
| 1200 | 19.54 / 7.6e+05 / 10.7 | 10.19 / 1.17e+03 / 9.8 | 19.30 / 6.44e+05 / 9.0 |
| 2400 | 18.79 / 4.52e+05 / 11.2 | 9.19 / 584 / 10.1 | 18.40 / 3.47e+05 / 8.6 |
| 3600 | 18.27 / 3.17e+05 / 11.4 | 7.86 / 233 / 10.2 | 17.83 / 2.34e+05 / 8.2 |
| 4800 | 17.74 / 2.19e+05 / 11.1 | 6.45 / 87.7 / 9.0 | 17.24 / 1.54e+05 / 7.8 |
| 6000 | 17.08 / 1.38e+05 / 11.5 | 6.26 / 76.6 / 9.2 | 16.83 / 1.17e+05 / 8.0 |
| 7200 | 16.60 / 9.95e+04 / 11.6 | 5.89 / 59.3 / 8.9 | 16.20 / 7.52e+04 / 7.9 |
| 8400 | 16.18 / 7.43e+04 / 11.7 | 5.67 / 50.7 / 9.1 | 15.82 / 5.78e+04 / 7.9 |
| 9600 | 15.81 / 5.73e+04 / 11.5 | 5.22 / 37.2 / 8.7 | 15.36 / 4.21e+04 / 7.4 |
| 10800 | 15.49 / 4.6e+04 / 11.6 | 4.76 / 27.2 / 8.7 | 15.00 / 3.28e+04 / 7.7 |
| 12000 | 15.22 / 3.82e+04 / 11.8 | 4.49 / 22.4 / 8.8 | 14.69 / 2.65e+04 / 7.6 |

lambda = 0.01, ratio = 0.1: final keep-probabilities (row = receiving node, column = sending node; node 5 = token): [-- 0.92 0.61 0.68 0.11]; [0.78 -- 0.74 0.86 0.12]; [0.79 0.71 -- 0.75 0.17]; [0.79 0.82 0.63 -- 0.12]; [0.65 0.55 0.29 0.56 --]. Mean keep-probability continuous->continuous 0.76, token->continuous 0.13, continuous->token 0.51; 15 links with p > 1/2. Test criterion: policy average 2.512, most probable configuration 2.460, complete graph 2.569.

lambda = 0.01, ratio = 1: final keep-probabilities (row = receiving node, column = sending node; node 5 = token): [-- 1.00 0.01 0.04 0.01]; [0.06 -- 0.98 1.00 0.00]; [0.99 0.03 -- 0.63 0.01]; [0.99 0.99 0.03 -- 0.01]; [0.84 0.02 0.95 0.29 --]. Mean keep-probability continuous->continuous 0.56, token->continuous 0.01, continuous->token 0.52; 9 links with p > 1/2. Test criterion: policy average 2.459, most probable configuration 2.452, complete graph 2.575.

lambda = 0.05, ratio = 0.1: final keep-probabilities (row = receiving node, column = sending node; node 5 = token): [-- 0.93 0.17 0.27 0.06]; [0.46 -- 0.42 0.87 0.06]; [0.48 0.53 -- 0.45 0.09]; [0.69 0.68 0.24 -- 0.07]; [0.45 0.29 0.16 0.26 --]. Mean keep-probability continuous->continuous 0.52, token->continuous 0.07, continuous->token 0.29; 5 links with p > 1/2. Test criterion: policy average 2.592, most probable configuration 2.612, complete graph 2.572.

## B4. Absorbing inputs / multimodality

Two rule-(i) models: **A** = rule (i), kappa = 0.9 (B1, seed 0); **B** = rule (i), no rescaling, eta0 = 0.05 (B2 c). All numbers on the 1000 test samples, averaged over the subsets of the given size.

| token accuracy inferred from | model A | model B |
|---|---|---|
| 1 continuous node (the others free) | 0.365 (min 0.324, max 0.409) | 0.620 (min 0.614, max 0.627) |
| 2 continuous nodes (the others free) | 0.455 (min 0.433, max 0.474) | 0.624 (min 0.613, max 0.630) |
| 3 continuous nodes (the others free) | 0.482 (min 0.470, max 0.493) | 0.628 (min 0.624, max 0.633) |
| 4 continuous nodes (the others free) | 0.494 (min 0.494, max 0.494) | 0.626 (min 0.626, max 0.626) |
| reference: majority class / Bayes with z known | 0.196 / 0.635 | 0.196 / 0.635 |

| MSE of the free continuous nodes, observed: | model A: with token | without token | model B: with token | without token |
|---|---|---|---|---|
| token alone | 0.2702 | n/a | 0.2087 | n/a |
| token + 1 continuous | 0.2182 | 0.2347 | 0.0268 | 0.0230 |
| token + 2 continuous | 0.1854 | 0.1963 | 0.0151 | 0.0139 |
| token + 3 continuous | 0.1627 | 0.1705 | 0.0117 | 0.0111 |
| reference: class-conditional mean / mean predictor | 0.1637 / 0.2947 |  | 0.1637 / 0.2947 |  |

**A sixth node** (x_6 = tanh(C_6 z) + noise) is attached to the trained crystal; only its own matrices are trained (incoming M_{i6}, outgoing M_{6s}, trunk M_6, bias b_6: 712 parameters; the 1640 old ones frozen), rule (i) on the 6-node crystal (62 observation patterns), 3000 steps. For model A the rescaling acts on the new blocks only (rows of M_{6s} are capped at kappa / (L_s ||M_s||_inf)).

| sixth node | model A | model B |
|---|---|---|
| training loss, first 100 -> last 100 steps | 3.16 -> 3.08 | 1.63 -> 0.84 |
| node 6 from all five old nodes: MSE | 0.2227 | 0.0207 |
| node 6 from the four continuous old nodes: MSE | 0.2300 | 0.0204 |
| node 6 from the token alone: MSE | 0.3685 | 0.3010 |
| reference for node 6: mean predictor / linear least squares from the old nodes | 0.3947 / 0.0162 | 0.3947 / 0.0162 |
| old nodes from node 6 alone: MSE (nodes 1-4) / token accuracy | 0.2329 / 0.397 | 0.0420 / 0.603 |
|   same from one *old* continuous node (5-node model) | 0.2347 / 0.365 | 0.0230 / 0.620 |
| test samples not converged (%), observed: five old / four continuous / token only / node 6 only | 0.0 / 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 7.8 / 0.2 |
| frozen blocks bitwise identical after training | True | True |
| node 6 absent (sub-crystal on nodes 1-5): outputs bitwise identical to the old model, all 30 patterns | True | True |
| node 6 absent by switching off its 10 links inside the 48-dim system: patterns bitwise identical / max abs difference | 30 of 30 / 0 | 30 of 30 / 0 |

Old nodes among themselves, k of the five old nodes missing; node 6 absent / present but unobserved / present and observed (MSE of nodes 1-4, token accuracy):

| k | model A: MSE absent / free / observed | token acc absent / free / observed | model B: MSE absent / free / observed | token acc absent / free / observed |
|---|---|---|---|---|
| 1 | 0.1627 / 0.1748 / 0.1547 | 0.494 / 0.495 / 0.497 | 0.0117 / 0.0138 / 0.0127 | 0.626 / 0.632 / 0.633 |
| 2 | 0.1816 / 0.1934 / 0.1678 | 0.481 / 0.478 / 0.487 | 0.0141 / 0.0168 / 0.0149 | 0.628 / 0.629 / 0.634 |
| 3 | 0.2072 / 0.2177 / 0.1841 | 0.455 / 0.452 / 0.479 | 0.0204 / 0.0245 / 0.0186 | 0.624 / 0.626 / 0.630 |
| 4 | 0.2435 / 0.2508 / 0.2051 | 0.365 / 0.351 / 0.456 | 0.0694 / 0.0785 / 0.0269 | 0.620 / 0.617 / 0.623 |

## Findings, including everything unexpected or negative

**F1. B1 as specified (kappa = 0.9): everything converges, and the three rules are practically the same algorithm.** Forward and adjoint iterations need about 25 sweeps (rho(A_UU) <= 0.43). Test criterion 2.535 ± 0.004 (i), 2.515 ± 0.003 (ii), 2.514 ± 0.005 (iii). cos(g_lit, g_tf) = 0.98 along the trajectories: with rho(A) <= 0.47 at the data the factor (I - A^T)^{-1} is a mild amplification (norm ratio 1.43). The literal rule converges (theta settles, its gradient mapping decays) to essentially the teacher-forced solution.

**F2 (negative). The raw gradient norm of rule (i) does not decay** (0.077 -> 0.145, slope -0.03): the bound is active at all five nodes, so the iterate sits on the boundary of the certified set. Only the gradient mapping of the rescaled iteration decays, and slowly (log-log slope -0.22; unbiased estimate -0.28), not like t^(-1/2).

**F3 (unexpected). Rule (i) is not ahead on its own criterion, and the cause is the rescaling step, not sampling noise or step size.** Deterministic full-batch rule-(i) steps with the same rescaling, applied to the (iii)-model, first lower and then *raise* the masked loss on the very batch whose gradient is used: 2.5499 -> 2.5461 after 50 steps -> 2.5544 after 300 steps; test criterion 2.5096 -> 2.5243. From the (i)-model itself: 2.5623 -> 2.5558 -> 2.5579. The probe shows why: after 100 steps of the continuation from the (iii)-model a raw gradient step changes the loss at the rate -0.132 per unit step (a proper descent step, -||g||^2 = -0.132), whereas the rescaled step D = (Pi(theta - eps g) - theta)/eps has <g, D> = 0.00029 > 0, an ascent direction; the measured rate of change of the loss is 0.00029 for eps = 0.003 and 0.00028 for eps = 0.3, i.e. it does not depend on the step size. "Gradient step, then radial l1-rescaling of rows" is a retraction, not a projection: at its fixed points the gradient is parallel to each rescaled row, whereas a minimiser under an l1-norm cap (as in the max-norm bound) needs the gradient parallel to the *sign pattern* of the row. Toy case: row (1, 0) at its cap, gradient -(2, 1). The point is a constrained minimiser of the linearised loss (no feasible descent direction), but the step gives (1 + 2 eta, eta), the rescaling (1 - eta, eta) to first order, and the loss changes by +eta. So rule (i) + rescaling is not a descent method for the constrained problem; its limit points (where the gradient mapping of B1 vanishes) are not constrained minimisers of the masked loss, and nothing favours rule (i) over (ii) and (iii) on that loss. A Euclidean projection onto the l1-balls would be needed for that (not done: the task prescribes rescaling).

**F4 (negative, the main one). The CLAIM-2 certificate is very expensive on this data.** MSE at k = 1: 0.163 with kappa = 0.9, 0.0117 for rule (i) without rescaling (B2 c), 0.0052 for teacher forcing without rescaling; linear least squares 0.0095, mean predictor 0.295. Token accuracy at k = 1: 0.516 vs 0.626 (Bayes 0.635). Test criterion 2.535 vs 0.800. The bound is loose by a large factor: at kappa = 0.9 the measured rho(A_UU) is 0.17 on average (max 0.43, max-norm of A_UU at most 0.61); for the model of B2 (c) the bound is 17.2 while rho(A_UU) is 0.39 on average (max over the run 0.97). One reason is that the bound charges the Lipschitz constant 1 of tanh although the units work at much smaller slopes; the other is structural (F5).

**F5 (structural, measured). rho(A_UU) is about rho(A) (k-1)/(N-1), and a well-fitted crystal has rho(A) = 1 at the data.** B2 (c): mean rho(A_UU) = 0.27, 0.52, 0.76 for k = 2, 3, 4 free nodes and 1.00 for the full Jacobian at the data (prediction 0.25, 0.50, 0.75, 1.00); the kappa = 0.9 model shows the same proportionality at a lower level (0.12, 0.23, 0.35, 0.44). Reason: if every node is predicted correctly from the others, F(x) = x on the whole data manifold, so A = dF/dx has the eigenvalue 1 along its tangent directions; with mean aggregation each of the N-1 sources carries 1/(N-1) of that gain. Consequences: (a) no bound ||A|| <= kappa < 1 on the full Jacobian (CLAIM 2 as stated) is compatible with a perfect fit: such a crystal has a single free equilibrium instead of a manifold of consistent states, and masked inference is pulled towards it; exactly: ||F(d) - d|| >= (1 - kappa) ||d - x*|| for every data point d, x* the free equilibrium (triangle inequality), so the teacher-forced residual cannot vanish; (b) only the clamped problems contract, the more weakly the fewer nodes are observed (k = N-1: 0.76 on average, up to 0.97 for single samples); (c) (I - A)^{-1} of CLAIM 1 on the full state ceases to exist in that limit, which is what breaks the literal rule (F6).

**F6 (negative). The literal CROSSDL rule works only under the certificate.** kappa = 2: still fine (test criterion 1.598 ± 0.013 vs 1.587 ± 0.013 for teacher forcing, cos(g, g0) = 0.91). kappa = 4, 8 and no rescaling: all 3 seeds collapse (test criterion 3.904 ± 0.838, 6.140 ± 1.927, 10.659 ± 0.544; the untrained model has 3.79), with single minibatch directions of norm up to 1.7e+04 (teacher forcing: about 1.1). As the fit improves, rho(A) at the data approaches 1 (largest values recorded along the literal runs: 0.75 ... 1.31) and (I - A^T)^{-1} r blows up; on the models trained by teacher forcing without rescaling the literal direction is up to 3.4e+04 times longer than g0 and uncorrelated with it (cos = -0.02).

**F7 (B2). Rule (i) without rescaling: it neither blows up to infinity nor is it safe.** (a) With the B1 step it survives but is unstable: the evaluation loss jumps between 0.86 and 3.33, the forward iteration needs 153 sweeps per minibatch on average and hits the cap of 500 in every 200-step window, 0.20 % of the training samples do not converge; final test criterion 0.888 here and 0.837 ... 2.173 over the three seeds of the sweep. (b) With larger initial weights and step it blows up within the first 400 steps (norm of theta 24 -> 206, bound 1.2e+04) into saturated units and then *stalls* there: loss 8.1 (untrained: 3.8), rho(A_UU) up to 2.15 on single samples, up to 4.7 % of the evaluation samples with rho >= 1, 2.2 % of the training samples not converged; no NaN. (c) With a 10x smaller step it survives and gives the best model of all experiments (test criterion 0.800, MSE 0.012 / 0.069 at k = 1 / 4, token accuracy 0.62 ... 0.63 for all k), although the iteration is only marginally contracting (rho up to 0.97, 201 sweeps per minibatch on average, cap hit in 90 % of the windows). Where rho is close to 1 the factor (I - A_UU)^{-1} is large, and where the forward iteration hits the cap the direction is computed from a state that is no equilibrium and need not be a gradient; the norm of the minibatch direction reaches 42 in (a) and 26 in (c), against window means of about 1.8 and 1.6 (0.60 under the certificate in B1). In (c) the maximum is at such a step: over the steps at which every solution was found the largest norm is smaller (exp_test.py, D3).

**F8. Teacher forcing without a certificate is the most stable rule and the best for k <= 3, but it is not trained for the equilibrium.** No rescaling: MSE 0.0052 at k = 1 (noise floor 0.0025) but 0.20 at k = 4, where 5-6 of the 30 observation patterns contain samples that do not converge (rule (i), B2 c: 0.069). A weak, non-certifying bound repairs most of this: teacher forcing with kappa = 4 reaches 0.856 ± 0.008 (MSE at k = 4: 0.073), the best *stable* result at the B1 step size; rule (i) with kappa = 4 gives 1.029 ± 0.136.

**F9 (B3b). Never-visited sub-crystals are exactly as good as visited ones, but transfiguration is not what trains them.** kappa = 0.9: visited 2.690 ± 0.008, never visited 2.684 ± 0.008; relative to the control the difference is 0.0005 ± 0.0007. So the statement holds in the sense that nothing is specific to the 5982 instantiated configurations (0.57 % of 2^20). However, the model trained on the complete graph only is practically as good on the same sub-crystals (2.690 vs 2.684; paired difference -0.0059 ± 0.0005: significant, but 0.2 %), and at kappa = 2 it is equal within noise (1.997 vs 1.994) while transfiguration costs 0.075 on the complete graph (1.736 vs 1.660). With mean aggregation a sub-crystal is the complete crystal with fewer terms in each average; it inherits the shared interlinks and needs no training of its own. Sub-crystals are worse than the complete crystal (2.68 vs 2.59), the more so the fewer links are active (correlation -0.55). The test is able to detect specialisation: a model trained on only 8 configurations is better on its own configurations than on never-visited ones by 0.012 ± 0.004 relative to the control (kappa = 2: 0.041 ± 0.020). Outside the certificate sub-crystals lose contraction: at kappa = 2 up to 24 % of the test samples do not converge in the worst evaluated configuration (0 % at kappa = 0.9, where one bound covers all 2^20 configurations).

**F10 (B3c). The learned configurator concentrates slowly, and what it learns first is to silence the token.** With the prescribed 10x slower policy the entropy falls from 20 to 15.2 bits in 12000 steps (effective number of networks 1.05e6 -> 3.8e+04); with equal time scales to 4.5 bits (22 networks). Unexpected: the links *from the token to the continuous nodes* are switched off (mean keep-probability 0.13 against 0.76 for continuous -> continuous). Under mean aggregation with a per-link norm bound a weakly informative source dilutes the average of the informative ones. With the same weights the most probable configuration is better than the complete graph (test criterion 2.460 vs 2.569 on the same masks; the model trained on the complete graph for 6000 steps in B3b: 2.587). With lambda = 0.05 the mean number of active links falls to 7.6 and the criterion is slightly worse than on the complete graph (2.612 vs 2.572).

**F11 (B4). Modalities are absorbed, with three blemishes.** Token accuracy from 1 / 2 / 3 / 4 continuous nodes: model A 0.365 / 0.455 / 0.482 / 0.494; model B 0.620 / 0.624 / 0.628 / 0.626 (Bayes 0.635; one continuous node already determines z almost completely, so B has nothing left to gain). From the token alone the continuous nodes are predicted with MSE 0.270 (A) and 0.209 (B), far from the optimum 0.164 (class-conditional mean; mean predictor 0.295). (1) *Unexpected:* adding the token to continuous observations helps in A (0.218 vs 0.235 with one continuous node) but slightly **hurts** in B (0.0268 vs 0.0230; 0.0151 vs 0.0139 with two): the sampled one-hot is a noisy function of z, while the free token node carries the model's own consistent class probabilities, and mean aggregation gives that source the weight 1/4 either way. (2) The sixth node is learned with 712 new parameters and all old ones frozen: node 6 from the old nodes 0.223 (A) / 0.0207 (B) against 0.0162 for linear least squares and 0.395 for the mean predictor; old nodes from node 6 alone 0.233 / 0.042, compared with 0.235 / 0.023 from one old continuous node. The old predictions without node 6 are bit-for-bit unchanged (by construction: the absent node is not instantiated and the old blocks are never written; it also holds when its links are merely switched off inside the 48-dimensional system). But a *present, unobserved* node 6 makes the old predictions worse (k = 1: 0.163 -> 0.175 in A, 0.0117 -> 0.0138 in B): it takes 1/5 of every average and rescales the frozen old messages by 4/5. Observed, it helps when few old nodes are observed (k = 4: 0.244 -> 0.205 in A, 0.069 -> 0.027 in B). (3) In B the equilibrium is not reached within 500 sweeps for 7.8 % of the test samples when only the token is observed and for 0.2 % when only node 6 is observed (5 of the 6 nodes free; by F5 rho(A_UU) is then about 0.8 rho(A)), against 0.0 % with at most two free nodes.

**Caveats.** One synthetic data set; B2, B3 and B4 use a single seed; the kappa sweep runs 4000 steps only; the unstable runs (rule (i) for kappa >= 4 at the B1 step) are seed-dependent, as the min ... max column shows. The token node uses its softmax read-out as state (a modelling decision of this script). "Not converged" always means: sup-norm update still >= 1e-10 after 500 sweeps.
