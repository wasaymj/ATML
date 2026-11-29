| Cache | Context prefill ms | Question scoring ms | Compression ms | Suffix ms | Decode ms / token | Context cache MiB (serialized) | Decode-time cache beyond context MiB | Peak allocated GiB |
|---|---|---|---|---|---|---|---|---|
| FP16 full cache | 2512 | 0 | 0 | 51 | 39.2 | 107.3 | 1.06 | 3.39 |
| Evict: sink+recent | 2512 | 0 | 30 | 40 | 33.7 | 30.7 | 1.06 | 3.09 |
| Evict: question-aware | 2512 | 72 | 41 | 41 | 34.0 | 30.7 | 1.06 | 3.09 |
| INT4 channel-K/token-V | 2512 | 0 | 75 | 50 | 39.2 | 30.7 | 0.37 | 3.29 |
| INT4 token-wise K/V | 2512 | 0 | 74 | 50 | 45.7 | 30.7 | 0.51 | 3.30 |
| Hybrid FP16 + INT2 | 2512 | 72 | 136 | 42 | 39.2 | 29.8 | 1.06 | 3.29 |

Means over prompts. Quantized caches are fake-quantized (dequantized FP16 in GPU memory) before ordinary SDPA, so allocated memory is not reduced; eviction happens after a full prefill, so the prefill peak is unchanged (see prefill_peak_allocated in per_prompt.jsonl.gz). Peak allocated is measured from the start of each cache's run: the FP16 row also holds the still-live prefill cache (~0.10 GiB, one FP16 context), so the comparable FP16 figure is ~3.29 GiB, the same as the INT4 and hybrid caches. Every run also clones its cache for teacher forcing: ~107 MiB for the full-length FP16 / INT4 / hybrid caches, ~31 MiB for the eviction caches, so the eviction caches' lower peak reflects their fewer stored tokens twice. Decode-time cache beyond context = live cache bytes at the end of generation minus the context cache (shared suffix + generated tokens): FP16 for the FP16, eviction and hybrid caches; the two INT4 caches also quantize every completed 64-token block of these appended tokens, so their component is smaller (token-wise INT4 generates more tokens, hence 0.51 vs 0.37 MiB).
