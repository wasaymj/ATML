| Draft | gamma | Prompts x reps | Accepted / examined [95% CI] | Accepted / proposed | Accepted per verification | Target passes / output token | Draft passes / token | Tok/s spec (median run) | Tok/s target-only (median run) | Speedup, median over prompts [95% CI] | Latency ms spec / target | Peak GiB spec / target | EOS share spec / target |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 2 | 120 x 2 | 0.864 [0.850, 0.877] | 0.797 | 1.56 | 0.394 | 0.80 | 23.0 | 25.0 | 0.974 [0.942, 0.998] | 2326 / 2456 | 4.02 / 4.02 | 0.46 / 0.45 |
| original | 4 | 120 x 2 | 0.866 [0.853, 0.877] | 0.686 | 2.65 | 0.276 | 1.09 | 19.9 | 25.1 | 0.899 [0.842, 0.923] | 2470 / 2452 | 4.02 / 4.02 | 0.47 / 0.45 |
| off-policy s6304 | 2 | 120 x 2 | 0.874 [0.862, 0.886] | 0.813 | 1.59 | 0.389 | 0.79 | 23.6 | 24.7 | 0.986 [0.950, 1.002] | 2305 / 2445 | 4.02 / 4.02 | 0.46 / 0.45 |
| off-policy s6304 | 4 | 120 x 2 | 0.871 [0.860, 0.881] | 0.697 | 2.70 | 0.273 | 1.08 | 20.5 | 25.0 | 0.880 [0.853, 0.916] | 2424 / 2441 | 4.02 / 4.02 | 0.47 / 0.45 |
| off-policy s6305 | 2 | 120 x 2 | 0.868 [0.856, 0.880] | 0.808 | 1.58 | 0.391 | 0.79 | 23.9 | 25.4 | 0.968 [0.941, 0.992] | 2280 / 2400 | 4.02 / 4.02 | 0.46 / 0.45 |
| off-policy s6305 | 4 | 120 x 2 | 0.871 [0.859, 0.883] | 0.700 | 2.70 | 0.272 | 1.08 | 21.0 | 25.5 | 0.890 [0.870, 0.922] | 2394 / 2402 | 4.02 / 4.02 | 0.45 / 0.45 |
| on-policy s6304 | 2 | 120 x 2 | 0.876 [0.863, 0.888] | 0.816 | 1.60 | 0.388 | 0.79 | 24.0 | 25.4 | 0.978 [0.932, 1.007] | 2258 / 2397 | 4.02 / 4.02 | 0.46 / 0.45 |
| on-policy s6304 | 4 | 120 x 2 | 0.874 [0.863, 0.884] | 0.704 | 2.73 | 0.271 | 1.07 | 21.1 | 25.7 | 0.877 [0.828, 0.911] | 2345 / 2391 | 4.02 / 4.02 | 0.46 / 0.45 |
| on-policy s6305 | 2 | 120 x 2 | 0.861 [0.848, 0.873] | 0.795 | 1.56 | 0.394 | 0.80 | 23.3 | 25.4 | 0.966 [0.951, 0.989] | 2298 / 2444 | 4.02 / 4.02 | 0.46 / 0.45 |
| on-policy s6305 | 4 | 120 x 2 | 0.869 [0.858, 0.880] | 0.700 | 2.71 | 0.272 | 1.08 | 21.1 | 25.6 | 0.880 [0.846, 0.910] | 2378 / 2432 | 4.02 / 4.02 | 0.47 / 0.45 |

120 prompts x 2 paired repetitions, EOS-aware 64-token cap, temperature 1. Per-run speedup = adjacent target-only time / speculative time (same prompt, repetition and seed); a prompt's speedup is the mean over its repetitions. 95% CIs: bootstrap over prompts (10,000 resamples; repetitions stay together). Peak GiB: the target and the draft are both loaded in the benchmark process, so the target-only value is not a standalone target footprint. The benchmarks of different drafts ran two at a time (one per T4, sharing the host); speedups are paired with adjacent target-only runs in the same process, so they are comparable, while absolute ms / tok/s carry that shared-host load.
