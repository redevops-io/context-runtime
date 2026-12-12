# Selector comparison: results (held-out seeds)

**SYNTHETIC.** Every figure below comes from simulated bandit feedback (`eval/selector_eval.py`); none is from real traffic or real decision logs.

Frozen spec: `eval/selector/SPEC.json`, SHA-256 `3ce6c6038aaba5b593c54a9bf018cd4216e98da90868151b4b5e29af90f4a725`, committed before this run. Selector code: `context_runtime/optimizer/online.py` SHA-256 `047736d67a85c688…` (revision `a42267ab`). 300 fresh sequences per scenario, 2,000 decisions each; every policy sees the same worlds (paired).

Policies: **default** = what the runtime constructs today (ε 0.15, sample average); **candidate** = ε 0.02, constant step 0.1; **tuned** = the development-grid optimum (ε 0.05, constant step 0.5). Regret is per decision against the best eligible plan (lower is better); differences are challenger minus default with a 95% interval.


### Measured prior (untried plans valued at the real planning path's scale), whole sequence

| scenario | default | candidate | candidate − default | tuned | tuned − default |
|---|---:|---:|---|---:|---|
| delayed | 0.1441 | 0.1421 | -0.0020 [-0.0067, +0.0027] | 0.1061 | -0.0380 [-0.0421, -0.0340] |
| drifting | 0.0916 | 0.0434 | -0.0482 [-0.0519, -0.0445] | 0.0318 | -0.0598 [-0.0629, -0.0566] |
| many_plans | 0.1506 | 0.1306 | -0.0199 [-0.0256, -0.0143] | 0.0954 | -0.0552 [-0.0594, -0.0510] |
| noisy | 0.1343 | 0.0742 | -0.0601 [-0.0642, -0.0560] | 0.0888 | -0.0455 [-0.0494, -0.0416] |
| novel | 0.1455 | 0.0578 | -0.0877 [-0.0930, -0.0824] | 0.0313 | -0.1142 [-0.1177, -0.1108] |
| recurring | 0.1318 | 0.0684 | -0.0634 [-0.0679, -0.0589] | 0.0413 | -0.0904 [-0.0938, -0.0871] |
| stationary | 0.0405 | 0.0257 | -0.0148 [-0.0169, -0.0126] | 0.0219 | -0.0186 [-0.0196, -0.0176] |
| subsets | 0.0926 | 0.0372 | -0.0554 [-0.0577, -0.0532] | 0.0295 | -0.0631 [-0.0655, -0.0608] |

### Measured prior, cold start (first 200 decisions)

| scenario | default | candidate | candidate − default | tuned | tuned − default |
|---|---:|---:|---|---:|---|
| delayed | 0.1445 | 0.2059 | +0.0614 [+0.0527, +0.0701] | 0.1694 | +0.0249 [+0.0179, +0.0319] |
| drifting | 0.0630 | 0.1069 | +0.0439 [+0.0358, +0.0520] | 0.0599 | -0.0030 [-0.0073, +0.0012] |
| many_plans | 0.1334 | 0.2041 | +0.0707 [+0.0624, +0.0791] | 0.1493 | +0.0159 [+0.0083, +0.0235] |
| noisy | 0.1029 | 0.1465 | +0.0436 [+0.0353, +0.0520] | 0.1078 | +0.0049 [-0.0016, +0.0113] |
| novel | 0.0571 | 0.1260 | +0.0689 [+0.0609, +0.0769] | 0.0696 | +0.0125 [+0.0070, +0.0181] |
| recurring | 0.0875 | 0.1365 | +0.0490 [+0.0409, +0.0571] | 0.0782 | -0.0093 [-0.0156, -0.0030] |
| stationary | 0.0587 | 0.1253 | +0.0666 [+0.0586, +0.0746] | 0.0736 | +0.0149 [+0.0092, +0.0206] |
| subsets | 0.0607 | 0.0737 | +0.0130 [+0.0083, +0.0176] | 0.0496 | -0.0112 [-0.0149, -0.0074] |

### Optimistic prior (every untried plan valued at 1.0), whole sequence

| scenario | default | candidate | candidate − default | tuned | tuned − default |
|---|---:|---:|---|---:|---|
| delayed | 0.1461 | 0.1024 | -0.0437 [-0.0479, -0.0395] | 0.0953 | -0.0509 [-0.0544, -0.0473] |
| drifting | 0.0916 | 0.0313 | -0.0603 [-0.0635, -0.0572] | 0.0291 | -0.0625 [-0.0657, -0.0593] |
| many_plans | 0.1511 | 0.0510 | -0.1001 [-0.1039, -0.0963] | 0.0759 | -0.0752 [-0.0793, -0.0711] |
| noisy | 0.1344 | 0.0593 | -0.0751 [-0.0791, -0.0710] | 0.0895 | -0.0449 [-0.0488, -0.0410] |
| novel | 0.1445 | 0.0252 | -0.1194 [-0.1228, -0.1159] | 0.0271 | -0.1174 [-0.1207, -0.1141] |
| recurring | 0.1301 | 0.0345 | -0.0955 [-0.0989, -0.0922] | 0.0370 | -0.0931 [-0.0964, -0.0899] |
| stationary | 0.0392 | 0.0113 | -0.0278 [-0.0284, -0.0273] | 0.0169 | -0.0222 [-0.0228, -0.0217] |
| subsets | 0.0924 | 0.0319 | -0.0604 [-0.0626, -0.0583] | 0.0277 | -0.0647 [-0.0670, -0.0624] |

### Optimistic prior, cold start (first 200 decisions)

| scenario | default | candidate | candidate − default | tuned | tuned − default |
|---|---:|---:|---|---:|---|
| delayed | 0.1488 | 0.1863 | +0.0375 [+0.0331, +0.0419] | 0.1538 | +0.0050 [+0.0016, +0.0083] |
| drifting | 0.0602 | 0.0619 | +0.0017 [-0.0007, +0.0042] | 0.0381 | -0.0221 [-0.0243, -0.0199] |
| many_plans | 0.1060 | 0.2038 | +0.0978 [+0.0923, +0.1033] | 0.0947 | -0.0113 [-0.0164, -0.0062] |
| noisy | 0.1016 | 0.1067 | +0.0050 [-0.0011, +0.0112] | 0.1067 | +0.0051 [-0.0020, +0.0122] |
| novel | 0.0456 | 0.0637 | +0.0180 [+0.0168, +0.0193] | 0.0319 | -0.0137 [-0.0149, -0.0126] |
| recurring | 0.0779 | 0.0670 | -0.0108 [-0.0156, -0.0061] | 0.0406 | -0.0373 [-0.0416, -0.0330] |
| stationary | 0.0456 | 0.0634 | +0.0178 [+0.0165, +0.0191] | 0.0316 | -0.0140 [-0.0151, -0.0129] |
| subsets | 0.0575 | 0.0480 | -0.0094 [-0.0123, -0.0066] | 0.0327 | -0.0248 [-0.0275, -0.0221] |

### Frozen criterion (measured prior)

- **candidate**: better than default in stationary, recurring, drifting, novel, many_plans; worse in none; cold-start margin exceeded in stationary, recurring, drifting, novel, many_plans, subsets, delayed, noisy. Meets the criterion: **no**.
- **tuned**: better than default in stationary, recurring, drifting, novel, many_plans; worse in none; cold-start margin exceeded in stationary, novel, many_plans, delayed, noisy. Meets the criterion: **no**.

Compute: this evaluation 117.8 s wall, 850.8 CPU-s on 36 CPUs (arm64); the development tuning before it ran 12,600 sequences in 36 s wall, 592 CPU-s.

