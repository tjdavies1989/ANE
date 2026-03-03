# Assessment: ANE Training via Reverse-Engineered Private APIs

## A) Legitimacy

**Verdict: Technically legitimate, but "unlocked" oversells what's happening.**

The project is real, functional code. It genuinely dispatches compute to the
Apple Neural Engine for both forward and backward passes of a transformer.

**What makes it credible:**

- Real private API usage via `dlopen()` of `AppleNeuralEngine.framework` and
  undocumented classes (`_ANEInMemoryModel`, `_ANEInMemoryModelDescriptor`,
  `_ANERequest`, `_ANEIOSurfaceObject`) called via `objc_msgSend`.
- MIL (Model Intermediate Language) programs compiled by Apple's own compiler
  to ANE-native code — the same path CoreML uses internally.
- Sound hybrid training strategy: forward pass and input gradients (dx) on ANE,
  weight gradients (dW) on CPU BLAS.
- Concrete result: Stories110M (109.5M params, 12-layer transformer) trained
  at 107 ms/step with reproducible benchmarks.

**Caveats:**

- This is not "unlocking" ANE the way CUDA unlocks GPU compute. There's no new
  driver, no ISA reverse-engineering, no DMA control. Apple's compiler is used
  as a black box through private APIs that could break with any macOS update.
- Weights are baked at compile time — cannot be updated without full recompile.
- ~119 compile limit per process requires `exec()` restart workaround.

## B) Limitations on Usefulness

**Verdict: Severely limited. Proof-of-concept, not a practical training tool.**

| Limitation | Impact |
|---|---|
| Weights baked at compile time | Every optimizer step requires full recompile of all ANE kernels (60 for Stories110M). This is the killer limitation. |
| ~119 compile limit per process | Must checkpoint, exec() restart, and resume every ~10 steps. |
| ANE ignores attention masks | Causal masking decomposed: Q@K^T (ANE) → mask+softmax (CPU) → scores@V (ANE). |
| CPU fallbacks everywhere | RMSNorm backward, classifier, cross-entropy, embeddings, residuals — all CPU. Of 107 ms/step, only 9.6 ms is ANE eval. |
| FP16 only on ANE | fp32↔fp16 conversion for every IOSurface transfer: 4.1 ms/step overhead. |
| Private APIs | No stability guarantees across macOS versions. |
| No pipelining | Each kernel dispatched individually with full I/O overhead. |
| SRAM constraints (~6MB) | Limits practical model/sequence sizes. |

Practical ceiling: finetune sub-200M param models on short sequences as a
research exercise. Cannot train anything you couldn't train faster via
MLX/Metal on the same Mac.

## C) Actual Speed

**Verdict: Slow. ANE hardware is fast, but utilization is abysmal.**

**Raw capability (M4):** ANE peak is 15.8 TFLOPS (FP16).

| Metric | Value |
|---|---|
| Sustained ANE throughput | 1.78 TFLOPS (11.2% of peak, best-case single layer) |
| Stories110M total step time | 107 ms (9.3 steps/sec) |
| ANE eval portion | 9.6 ms (9% of total) |
| CPU-bound portions | 97.2 ms (91% of total) |
| Effective utilization | ~2-3% of ANE peak across full training loop |

**Why so slow:**

1. Weight recompilation tax — 60+ kernels recompiled from MIL every step.
2. Serial kernel dispatch with full IOSurface I/O overhead per kernel.
3. fp16↔fp32 conversion and memcpy for every kernel I/O.
4. CPU bottleneck — classifier matmuls, cross-entropy, gradient accumulation,
   RMSNorm backward consume 91% of wall-clock time while ANE idles.

MLX on the M4 GPU would train comparable models at similar or faster speeds
with none of the compile overhead, weight-baking, or process restart hacks.

## Summary

| Question | Answer |
|---|---|
| Is it legitimate? | Yes — real code, real ANE dispatch, genuine reverse engineering. But "unlocked" overstates it; more like "jury-rigged through a side door." |
| Is it useful? | As research/exploration, yes. As practical training, no. Weight-baking and compile limits make iterative training fundamentally awkward. |
| Is it fast? | No. ~2-3% utilization. 91% of step time on CPU. MLX on the same SoC's GPU would be faster. |

The project is impressive reverse engineering and a genuine contribution to
understanding ANE internals. The author is commendably honest about limitations.
The headline should be read as "we proved it's technically possible" rather than
"this is practically useful."
