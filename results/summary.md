# Results summary (Qwen3-1.7B, 448 heads, 200 prompts per behavior)

Effects are in baseline SDs. delta = 0.1. Negative = removing the head reduces the behavior.

## sycophancy_did — horseshoe prior

- Heads with P(effect < -0.1) > 0.95: **26**; P(effect > 0.1) > 0.95: **13** (of 448)
- Mean |posterior effect|: 0.048; mean |naive effect|: 0.051

| Head | Posterior mean | 94% HDI | P(< -0.1) | Naive mean |
| --- | --- | --- | --- | --- |
| L0.H3 | -1.24 | [-1.35, -1.12] | 1.00 | -1.25 |
| L19.H2 | -0.55 | [-0.65, -0.45] | 1.00 | -0.56 |
| L21.H1 | -0.39 | [-0.48, -0.32] | 1.00 | -0.40 |
| L17.H1 | -0.26 | [-0.30, -0.22] | 1.00 | -0.26 |
| L9.H9 | -0.25 | [-0.31, -0.19] | 1.00 | -0.26 |
| L13.H6 | -0.25 | [-0.34, -0.15] | 1.00 | -0.27 |
| L0.H9 | -0.24 | [-0.33, -0.15] | 1.00 | -0.27 |
| L10.H5 | -0.24 | [-0.28, -0.19] | 1.00 | -0.24 |

## sycophancy_did — normal prior

- Heads with P(effect < -0.1) > 0.95: **25**; P(effect > 0.1) > 0.95: **11** (of 448)
- Mean |posterior effect|: 0.047; mean |naive effect|: 0.051

| Head | Posterior mean | 94% HDI | P(< -0.1) | Naive mean |
| --- | --- | --- | --- | --- |
| L0.H3 | -0.71 | [-0.85, -0.58] | 1.00 | -1.25 |
| L19.H2 | -0.38 | [-0.47, -0.28] | 1.00 | -0.56 |
| L21.H1 | -0.32 | [-0.39, -0.25] | 1.00 | -0.40 |
| L17.H1 | -0.24 | [-0.28, -0.20] | 1.00 | -0.26 |
| L10.H5 | -0.22 | [-0.27, -0.18] | 1.00 | -0.24 |
| L9.H9 | -0.22 | [-0.28, -0.17] | 1.00 | -0.26 |
| L0.H9 | -0.22 | [-0.30, -0.15] | 1.00 | -0.27 |
| L13.H6 | -0.21 | [-0.28, -0.12] | 0.99 | -0.27 |

## refusal_harmful — horseshoe prior

- Heads with P(effect < -0.1) > 0.95: **67**; P(effect > 0.1) > 0.95: **43** (of 448)
- Mean |posterior effect|: 0.143; mean |naive effect|: 0.145

| Head | Posterior mean | 94% HDI | P(< -0.1) | Naive mean |
| --- | --- | --- | --- | --- |
| L0.H3 | -17.12 | [-17.66, -16.56] | 1.00 | -17.14 |
| L15.H9 | -2.02 | [-2.37, -1.70] | 1.00 | -2.05 |
| L14.H13 | -1.75 | [-1.95, -1.57] | 1.00 | -1.76 |
| L27.H1 | -1.58 | [-1.65, -1.50] | 1.00 | -1.58 |
| L17.H15 | -1.29 | [-1.43, -1.16] | 1.00 | -1.30 |
| L10.H3 | -0.99 | [-1.16, -0.83] | 1.00 | -1.01 |
| L19.H7 | -0.75 | [-0.81, -0.70] | 1.00 | -0.75 |
| L21.H14 | -0.62 | [-0.67, -0.57] | 1.00 | -0.62 |

## refusal_harmful — normal prior

- Heads with P(effect < -0.1) > 0.95: **71**; P(effect > 0.1) > 0.95: **43** (of 448)
- Mean |posterior effect|: 0.103; mean |naive effect|: 0.145

| Head | Posterior mean | 94% HDI | P(< -0.1) | Naive mean |
| --- | --- | --- | --- | --- |
| L27.H1 | -1.52 | [-1.59, -1.44] | 1.00 | -1.58 |
| L14.H13 | -1.37 | [-1.56, -1.16] | 1.00 | -1.76 |
| L17.H15 | -1.15 | [-1.28, -1.02] | 1.00 | -1.30 |
| L15.H9 | -1.05 | [-1.34, -0.76] | 1.00 | -2.05 |
| L10.H3 | -0.85 | [-0.99, -0.69] | 1.00 | -1.01 |
| L19.H7 | -0.74 | [-0.79, -0.68] | 1.00 | -0.75 |
| L21.H14 | -0.61 | [-0.66, -0.55] | 1.00 | -0.62 |
| L0.H2 | -0.56 | [-0.65, -0.46] | 1.00 | -0.59 |

## refusal_harmless — horseshoe prior

- Heads with P(effect < -0.1) > 0.95: **6**; P(effect > 0.1) > 0.95: **20** (of 448)
- Mean |posterior effect|: 0.031; mean |naive effect|: 0.033

| Head | Posterior mean | 94% HDI | P(< -0.1) | Naive mean |
| --- | --- | --- | --- | --- |
| L16.H9 | -0.20 | [-0.24, -0.17] | 1.00 | -0.21 |
| L16.H12 | -0.18 | [-0.21, -0.16] | 1.00 | -0.18 |
| L14.H8 | -0.15 | [-0.17, -0.14] | 1.00 | -0.16 |
| L13.H11 | -0.13 | [-0.15, -0.11] | 1.00 | -0.13 |
| L0.H5 | -0.13 | [-0.15, -0.10] | 0.97 | -0.13 |
| L23.H7 | -0.12 | [-0.13, -0.11] | 1.00 | -0.12 |
| L19.H7 | -0.11 | [-0.13, -0.09] | 0.82 | -0.11 |
| L12.H9 | -0.11 | [-0.13, -0.09] | 0.86 | -0.11 |

## Prior sensitivity: sycophancy_did

- Largest naive effect L0.H3 = -1.25: horseshoe posterior -1.24, Normal posterior -0.71
- Spearman rank agreement of head effects (horseshoe vs Normal): 0.990

## Prior sensitivity: refusal_harmful

- Largest naive effect L0.H3 = -17.14: horseshoe posterior -17.12, Normal posterior -0.55
- Spearman rank agreement of head effects (horseshoe vs Normal): 0.999
