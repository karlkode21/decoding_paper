# Journal decoding study: analysis digest

Strict pre-registered verdicts (thresholds unchanged from the pilot). Welch + Bonferroni is primary; paired t over matched seeds is secondary.

| condition | seeds (D1) | H1 dAcc pp | H1 dFaith pp | H1 | H2 ratio | H2 | H3 front | H3 |
|---|---|---|---|---|---|---|---|---|
| llama31_8b__esnli__post | 5 | +0.55 | -0.12 | rej | 1.000 | rej | 5 | conf |
| llama31_8b__esnli__pre | 5 | +2.03 | +0.01 | rej | 1.000 | rej | 4 | conf |
| llama31_8b__pubhealth__post | 5 | +3.33 | -1.45 | conf | 1.319 | conf | 9 | conf |
| llama31_8b__pubhealth__pre | 5 | +4.47 | -2.08 | conf | 1.181 | rej | 5 | conf |
| llama31_8b__sr_en__post | 5 | +1.38 | +0.53 | rej | 1.075 | rej | 6 | conf |
| llama31_8b__sr_en__pre | 5 | +1.03 | +1.24 | rej | 1.000 | rej | 7 | conf |
| mistral7b__esnli__post | 5 | +0.42 | +0.13 | rej | 1.000 | rej | 5 | conf |
| mistral7b__esnli__pre | 5 | +3.14 | +0.08 | rej | 1.000 | rej | 8 | conf |
| mistral7b__pubhealth__post | 5 | +3.74 | -2.84 | conf | 1.345 | conf | 9 | conf |
| mistral7b__pubhealth__pre | 5 | +3.85 | -2.31 | conf | 1.239 | rej | 8 | conf |
| mistral7b__sr_en__post | 12 | +0.88 | -0.15 | rej | 1.072 | rej | 5 | conf |
| mistral7b__sr_en__pre | 5 | +0.98 | +0.96 | rej | 1.000 | rej | 4 | conf |
| mistral7b__sr_en_imb__post | 5 | +0.73 | +0.43 | rej | 1.313 | conf | 6 | conf |
| qwen25_14b__sr_en__post | 5 | +0.79 | +0.62 | rej | 1.062 | rej | 5 | conf |
| qwen25_7b__esnli__post | 5 | +0.85 | +0.01 | rej | 1.000 | rej | 5 | conf |
| qwen25_7b__esnli__pre | 5 | +2.33 | -0.57 | conf | 1.000 | rej | 5 | conf |
| qwen25_7b__pubhealth__post | 5 | +3.14 | -1.49 | conf | 1.414 | conf | 5 | conf |
| qwen25_7b__pubhealth__pre | 5 | +4.74 | -2.06 | conf | 1.272 | conf | 6 | conf |
| qwen25_7b__sr_en__post | 5 | +0.54 | +0.35 | rej | 1.089 | rej | 5 | conf |
| qwen25_7b__sr_en__pre | 5 | +0.77 | +0.67 | rej | 1.000 | rej | 5 | conf |

## Pooled effects (random effects over the backbone x dataset grid, post-thinking)

DL = registered DerSimonian-Laird (Wald CI). REML-HK = exploratory, not pre-registered: REML tau^2 with a Hartung-Knapp-Sidik-Jonkman CI on t(k-1). The log-ratio row is also shown back-transformed to a ratio.

| effect | k | DL pooled | DL 95% CI | DL tau2 | I2 | REML-HK pooled | REML-HK 95% CI | p (HK) | REML tau2 |
|---|---|---|---|---|---|---|---|---|---|
| h1_acc_gain_pp | 9 | +1.368 | [+0.877, +1.859] | 0.442 | 0.89 | +1.533 | [+0.529, +2.537] | 0.008 | 1.45 |
| h1_faith_change_pp | 9 | -0.335 | [-0.673, +0.002] | 0.189 | 0.86 | -0.486 | [-1.310, +0.339] | 0.211 | 0.959 |
| h2_log_minority_f1_ratio | 9 | +0.002 | [+0.000, +0.004] | 1.98e-06 | 0.97 | +0.092 | [-0.002, +0.186] | 0.053 | 0.00936 |
| (as ratio D8/D1) | | 1.002 | [1.000, 1.004] | | | 1.096 | [0.998, 1.204] | | |
| d8_macro_f1_gain_pp | 9 | +0.102 | [+0.007, +0.197] | 0.00722 | 0.95 | +2.288 | [+0.310, +4.267] | 0.028 | 4.49 |
| d8_acc_gain_pp | 9 | +0.084 | [-0.016, +0.185] | 0.00848 | 0.95 | -2.589 | [-6.607, +1.429] | 0.176 | 24.9 |
| d8_vs_sc20_acc_pp | 9 | -0.031 | [-0.632, +0.569] | 0.564 | 0.96 | -2.356 | [-6.217, +1.505] | 0.197 | 22.7 |

Note: for at least one effect the DL tau2 is <0.1% of the between-condition variance of the effects (near-zero within-condition SEs dominate the DL moment estimator). Read the REML-HK column for those rows.

## Moderators (pre-registered direction: positive rho)

- h1_acc_vs_entropy: rho=0.83, p=0.002, n=11
- h1_faith_drop_vs_entropy: rho=0.48, p=0.133, n=11
- h2_vs_imbalance: rho=0.92, p=0.000, n=11

## Practitioner table

| condition | optimise | best | rel. FLOPs | cheapest within 0.5 pp | rel. FLOPs |
|---|---|---|---|---|---|
| llama31_8b__esnli__post | accuracy | D1 greedy (0.9093) | 1.0x | D1 greedy (0.9093) | 1.0x |
| llama31_8b__esnli__post | macro_f1 | D1 greedy (0.9089) | 1.0x | D1 greedy (0.9089) | 1.0x |
| llama31_8b__esnli__post | minority_f1_sum | D7 constrained (1.8038) | 1.0x | D1 greedy (1.8038) | 1.0x |
| llama31_8b__esnli__post | faithfulness | D3 beam8 (0.4057) | 3.8x | D3 beam8 (0.4057) | 3.8x |
| llama31_8b__esnli__pre | accuracy | D5c sc_n20 (0.9115) | 6.7x | D2 beam4 (0.9065) | 2.1x |
| llama31_8b__esnli__pre | macro_f1 | D5c sc_n20 (0.9111) | 6.7x | D2 beam4 (0.9067) | 2.1x |
| llama31_8b__esnli__pre | minority_f1_sum | D5c sc_n20 (1.8082) | 6.7x | D5b sc_n10 (1.8074) | 3.7x |
| llama31_8b__esnli__pre | faithfulness | D3 beam8 (0.3851) | 3.7x | D3 beam8 (0.3851) | 3.7x |
| llama31_8b__pubhealth__post | accuracy | D1 greedy (0.6744) | 1.0x | D7 constrained (0.6739) | 1.0x |
| llama31_8b__pubhealth__post | macro_f1 | D6 prior_subtract (0.4788) | 1.0x | D6 prior_subtract (0.4788) | 1.0x |
| llama31_8b__pubhealth__post | minority_f1_sum | D6 prior_subtract (1.1170) | 1.0x | D6 prior_subtract (1.1170) | 1.0x |
| llama31_8b__pubhealth__post | faithfulness | D2 beam4 (0.1927) | 2.9x | D2 beam4 (0.1927) | 2.9x |
| llama31_8b__pubhealth__pre | accuracy | D5c sc_n20 (0.6681) | 12.1x | D5c sc_n20 (0.6681) | 12.1x |
| llama31_8b__pubhealth__pre | macro_f1 | D3 beam8 (0.4931) | 4.5x | D3 beam8 (0.4931) | 4.5x |
| llama31_8b__pubhealth__pre | minority_f1_sum | D3 beam8 (1.1734) | 4.5x | D3 beam8 (1.1734) | 4.5x |
| llama31_8b__pubhealth__pre | faithfulness | D6 prior_subtract (0.1683) | 1.0x | D6 prior_subtract (0.1683) | 1.0x |
| llama31_8b__sr_en__post | accuracy | D6 prior_subtract (0.6408) | 1.0x | D6 prior_subtract (0.6408) | 1.0x |
| llama31_8b__sr_en__post | macro_f1 | D6 prior_subtract (0.6381) | 1.0x | D6 prior_subtract (0.6381) | 1.0x |
| llama31_8b__sr_en__post | minority_f1_sum | D6 prior_subtract (1.2693) | 1.0x | D6 prior_subtract (1.2693) | 1.0x |
| llama31_8b__sr_en__post | faithfulness | D3 beam8 (0.8935) | 2.2x | D2 beam4 (0.8919) | 1.5x |
| llama31_8b__sr_en__pre | accuracy | D5a sc_n5 (0.6017) | 2.0x | D5a sc_n5 (0.6017) | 2.0x |
| llama31_8b__sr_en__pre | macro_f1 | D5a sc_n5 (0.5704) | 2.0x | D5a sc_n5 (0.5704) | 2.0x |
| llama31_8b__sr_en__pre | minority_f1_sum | D5a sc_n5 (1.0520) | 2.0x | D5a sc_n5 (1.0520) | 2.0x |
| llama31_8b__sr_en__pre | faithfulness | D3 beam8 (0.8840) | 2.6x | D2 beam4 (0.8826) | 1.7x |
| mistral7b__esnli__post | accuracy | D5b sc_n10 (0.9067) | 3.4x | D7 constrained (0.9052) | 1.0x |
| mistral7b__esnli__post | macro_f1 | D5b sc_n10 (0.9068) | 3.4x | D7 constrained (0.9053) | 1.0x |
| mistral7b__esnli__post | minority_f1_sum | D5b sc_n10 (1.7994) | 3.4x | D7 constrained (1.7965) | 1.0x |
| mistral7b__esnli__post | faithfulness | D3 beam8 (0.3961) | 3.6x | D3 beam8 (0.3961) | 3.6x |
| mistral7b__esnli__pre | accuracy | D5c sc_n20 (0.9033) | 6.6x | D5a sc_n5 (0.8990) | 2.2x |
| mistral7b__esnli__pre | macro_f1 | D5c sc_n20 (0.9031) | 6.6x | D5a sc_n5 (0.8987) | 2.2x |
| mistral7b__esnli__pre | minority_f1_sum | D5c sc_n20 (1.7913) | 6.6x | D5b sc_n10 (1.7902) | 3.6x |
| mistral7b__esnli__pre | faithfulness | D3 beam8 (0.3868) | 3.6x | D3 beam8 (0.3868) | 3.6x |
| mistral7b__pubhealth__post | accuracy | D7 constrained (0.6554) | 1.0x | D7 constrained (0.6554) | 1.0x |
| mistral7b__pubhealth__post | macro_f1 | D6 prior_subtract (0.4403) | 1.0x | D6 prior_subtract (0.4403) | 1.0x |
| mistral7b__pubhealth__post | minority_f1_sum | D6 prior_subtract (0.9775) | 1.0x | D6 prior_subtract (0.9775) | 1.0x |
| mistral7b__pubhealth__post | faithfulness | D2 beam4 (0.2731) | 3.0x | D2 beam4 (0.2731) | 3.0x |
| mistral7b__pubhealth__pre | accuracy | D5c sc_n20 (0.6461) | 11.6x | D5c sc_n20 (0.6461) | 11.6x |
| mistral7b__pubhealth__pre | macro_f1 | D3 beam8 (0.4292) | 4.7x | D6 prior_subtract (0.4247) | 1.0x |
| mistral7b__pubhealth__pre | minority_f1_sum | D3 beam8 (0.9465) | 4.7x | D3 beam8 (0.9465) | 4.7x |
| mistral7b__pubhealth__pre | faithfulness | D8 constrained_prior (0.1984) | 1.0x | D6 prior_subtract (0.1982) | 1.0x |
| mistral7b__sr_en__post | accuracy | D8 constrained_prior (0.6339) | 1.0x | D6 prior_subtract (0.6338) | 1.0x |
| mistral7b__sr_en__post | macro_f1 | D8 constrained_prior (0.6311) | 1.0x | D6 prior_subtract (0.6310) | 1.0x |
| mistral7b__sr_en__post | minority_f1_sum | D8 constrained_prior (1.2634) | 1.0x | D6 prior_subtract (1.2632) | 1.0x |
| mistral7b__sr_en__post | faithfulness | D3 beam8 (0.8522) | 2.3x | D2 beam4 (0.8518) | 1.5x |
| mistral7b__sr_en__pre | accuracy | D5c sc_n20 (0.5984) | 5.5x | D5a sc_n5 (0.5975) | 1.9x |
| mistral7b__sr_en__pre | macro_f1 | D5c sc_n20 (0.5682) | 5.5x | D5a sc_n5 (0.5668) | 1.9x |
| mistral7b__sr_en__pre | minority_f1_sum | D5c sc_n20 (1.0507) | 5.5x | D5a sc_n5 (1.0463) | 1.9x |
| mistral7b__sr_en__pre | faithfulness | D2 beam4 (0.8577) | 1.7x | D2 beam4 (0.8577) | 1.7x |
| mistral7b__sr_en_imb__post | accuracy | D6 prior_subtract (0.6143) | 1.0x | D6 prior_subtract (0.6143) | 1.0x |
| mistral7b__sr_en_imb__post | macro_f1 | D6 prior_subtract (0.6027) | 1.0x | D6 prior_subtract (0.6027) | 1.0x |
| mistral7b__sr_en_imb__post | minority_f1_sum | D6 prior_subtract (1.1889) | 1.0x | D6 prior_subtract (1.1889) | 1.0x |
| mistral7b__sr_en_imb__post | faithfulness | D2 beam4 (0.9095) | 1.5x | D2 beam4 (0.9095) | 1.5x |
| qwen25_14b__sr_en__post | accuracy | D6 prior_subtract (0.6444) | 1.0x | D6 prior_subtract (0.6444) | 1.0x |
| qwen25_14b__sr_en__post | macro_f1 | D6 prior_subtract (0.6412) | 1.0x | D6 prior_subtract (0.6412) | 1.0x |
| qwen25_14b__sr_en__post | minority_f1_sum | D6 prior_subtract (1.2720) | 1.0x | D6 prior_subtract (1.2720) | 1.0x |
| qwen25_14b__sr_en__post | faithfulness | D3 beam8 (0.8719) | 2.2x | D2 beam4 (0.8698) | 1.5x |
| qwen25_7b__esnli__post | accuracy | D7 constrained (0.9196) | 1.0x | D7 constrained (0.9196) | 1.0x |
| qwen25_7b__esnli__post | macro_f1 | D6 prior_subtract (0.9190) | 1.0x | D7 constrained (0.9190) | 1.0x |
| qwen25_7b__esnli__post | minority_f1_sum | D3 beam8 (1.8287) | 3.7x | D7 constrained (1.8249) | 1.0x |
| qwen25_7b__esnli__post | faithfulness | D3 beam8 (0.4281) | 3.7x | D3 beam8 (0.4281) | 3.7x |
| qwen25_7b__esnli__pre | accuracy | D5c sc_n20 (0.9179) | 6.8x | D5a sc_n5 (0.9153) | 2.2x |
| qwen25_7b__esnli__pre | macro_f1 | D5c sc_n20 (0.9176) | 6.8x | D5a sc_n5 (0.9150) | 2.2x |
| qwen25_7b__esnli__pre | minority_f1_sum | D5c sc_n20 (1.8218) | 6.8x | D5b sc_n10 (1.8201) | 3.7x |
| qwen25_7b__esnli__pre | faithfulness | D3 beam8 (0.4494) | 3.7x | D3 beam8 (0.4494) | 3.7x |
| qwen25_7b__pubhealth__post | accuracy | D7 constrained (0.6604) | 1.0x | D7 constrained (0.6604) | 1.0x |
| qwen25_7b__pubhealth__post | macro_f1 | D6 prior_subtract (0.4657) | 1.0x | D6 prior_subtract (0.4657) | 1.0x |
| qwen25_7b__pubhealth__post | minority_f1_sum | D6 prior_subtract (1.0724) | 1.0x | D6 prior_subtract (1.0724) | 1.0x |
| qwen25_7b__pubhealth__post | faithfulness | D2 beam4 (0.2140) | 3.0x | D2 beam4 (0.2140) | 3.0x |
| qwen25_7b__pubhealth__pre | accuracy | D5c sc_n20 (0.6665) | 12.4x | D5c sc_n20 (0.6665) | 12.4x |
| qwen25_7b__pubhealth__pre | macro_f1 | D3 beam8 (0.4646) | 4.6x | D3 beam8 (0.4646) | 4.6x |
| qwen25_7b__pubhealth__pre | minority_f1_sum | D3 beam8 (1.0578) | 4.6x | D3 beam8 (1.0578) | 4.6x |
| qwen25_7b__pubhealth__pre | faithfulness | D8 constrained_prior (0.1703) | 1.0x | D6 prior_subtract (0.1699) | 1.0x |
| qwen25_7b__sr_en__post | accuracy | D6 prior_subtract (0.6344) | 1.0x | D6 prior_subtract (0.6344) | 1.0x |
| qwen25_7b__sr_en__post | macro_f1 | D6 prior_subtract (0.6304) | 1.0x | D6 prior_subtract (0.6304) | 1.0x |
| qwen25_7b__sr_en__post | minority_f1_sum | D6 prior_subtract (1.2451) | 1.0x | D6 prior_subtract (1.2451) | 1.0x |
| qwen25_7b__sr_en__post | faithfulness | D3 beam8 (0.8895) | 2.2x | D2 beam4 (0.8868) | 1.5x |
| qwen25_7b__sr_en__pre | accuracy | D5c sc_n20 (0.6036) | 5.6x | D5a sc_n5 (0.6014) | 2.0x |
| qwen25_7b__sr_en__pre | macro_f1 | D5c sc_n20 (0.5744) | 5.6x | D5a sc_n5 (0.5725) | 2.0x |
| qwen25_7b__sr_en__pre | minority_f1_sum | D5c sc_n20 (1.0663) | 5.6x | D5a sc_n5 (1.0625) | 2.0x |
| qwen25_7b__sr_en__pre | faithfulness | D3 beam8 (0.8770) | 2.7x | D2 beam4 (0.8754) | 1.7x |
