| Check | Result | Criterion | Verdict |
|---|---|---|---|
| tokenizer: chat template / token IDs on all prompts | 0 / 0 mismatches (920 prompts) | 0 mismatches (gated) | pass |
| split-prefill equivalence: max \|dp\| | 4.56e-02 | FP16 rounding only, i.e. vanishes in FP32 (D3) | pass: FP16 rounding (D3: FP32 max 4.1e-05, argmax agreement 1.0) |
| cache consistency in the sampler: max \|dp\| target / draft | 5.54e-03 / 1.12e-02 | no larger than the split-prefill FP16 gap | pass |
| fully accepted rounds (draft = target): acceptance, bonus rounds | 1.0000, 40 | acceptance 1, bonus > 0 | pass |
| one-token rounds (flattened draft): rounds with 0 accepted | 192 of 192 | every round | pass |
| final-token truncation (caps 1, 2, 5, 7, 11; gamma 4) | True | exact length at every cap (gated) | pass |
| EOS handling (20 short-form runs) | True | stop at EOS, no EOS inside (gated) | pass |
| padding: left-padded batch vs single, max \|dp\| | 1.60e-03 | documentation only (samplers run batch 1, never pad) | n/a |
| real model target vs speculative, GSM8K-0000: first token / 3-token joint p | 0.107 / 0.504 | p >= 0.01 for both | pass |
| real model target vs speculative, GSM8K-0001: first token / 3-token joint p | 0.636 / 0.745 | p >= 0.01 for both | pass |
| real model target vs speculative, SHORT-familiar-0000: first token / 3-token joint p | 1.000 / 1.000 | p >= 0.01 for both | pass |
| real model target vs speculative, SHORT-familiar-0001: first token / 3-token joint p | 0.176 / 0.341 | p >= 0.01 for both | pass |
| toy Markov chi-square (T1): correct sampler kept, negative control rejected | True | p >= 0.01 / p < 0.01 (gated) | pass |

Real-model checks run before any timing. dp = absolute difference of next-token probabilities. The real-model consistency rows compare 400 target-only with 400 speculative samples per prompt (chi-square homogeneity; large p = no detectable difference). '(gated)': the check also sets validation.json 'passed', without which the timing steps refuse to run; the other criteria are applied here, from the saved values.
