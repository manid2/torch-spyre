Hi All,

We are glad to share FP32 & Element Arrangement (EA) support enabled in torch-spyre for the upcoming release :rocket:

This enables precision-critical FP32 workloads on Spyre with correct results, on-device conversions, and automatic EA handling.

Before, every conversion in a compiled model graph left the device (D2H → CPU convert → H2D; 1134–3078 fallbacks per graph at 8K–32K context). Now they run on device, in-graph — **0 fallbacks**.

**Granite 3.3 8B, one Spyre card, B=1, spyre-inference (vLLM), 128 output tokens:**

| Context | Prefill (TTFT) | Decode stage | End-to-end latency | Throughput |
|---|---|---|---|---|
| 8K | **3.47× faster** (1.96 → 0.57 s) | **1.35× faster** (33.3 → 24.6 s) | **1.40× faster** (35.3 → 25.2 s) | 3.84 → **5.20 tok/s** |
| 16K | **3.17× faster** (2.78 → 0.88 s) | **1.34× faster** (35.4 → 26.5 s) | **1.40× faster** (38.2 → 27.4 s) | 3.61 → **4.83 tok/s** |
| 32K | **2.27× faster** (3.43 → 1.51 s) | **1.29× faster** (38.2 → 29.6 s) | **1.34× faster** (41.6 → 31.1 s) | 3.35 → **4.32 tok/s** |

- TTFT **2.3–3.5× faster**, TPOT 262–300 → 194–233 ms, end-to-end **1.3–1.4× faster** at every context.
- Decode wins too: with conversions kept in-graph, each decode step skips the fallback round trips entirely.
- Op level, a single 2048×4096 upcast drops from 50.1 ms to 0.57 ms — up to **91× faster** (99% less time).

CC: @Mani Kumar @Albin Joy @pradghos @Gopikrishna Nair @Samir Mishra @Mori Ohara @yohei @michi @avery.blanchard @Christopher Munoz @Caiwu Chen
