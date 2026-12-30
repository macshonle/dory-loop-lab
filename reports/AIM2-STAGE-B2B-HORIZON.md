# Aim 2 · Pilot 1 · B2b · Text retention through 2,048 labels and MLX exports

**O KL 3e-6 kept a small text advantage through the final 1,024 labels.** With BOS it reduced NLL by 0.00639 nats per label versus Frozen there, with a paired 95% interval of [0.00307, 0.01035] for the reduction. Learned S0 started with a text cost and finished with a similar advantage. O and learned S0 each beat Frozen on seven of eight documents in that final band under each input convention. The late paired intervals do not resolve a winner between them.

**The distinction between learned and copied state persists.** In the final band learned S0 reduced NLL relative to the snapshot by 0.02236 bare and 0.02253 with BOS. The snapshot still cost 0.01728 with BOS relative to Frozen. The distilled O → D student retained a smaller text benefit. O beat that student by 0.00472 with BOS in the final band, but the corresponding bare interval includes zero. Hard-label D CE raised NLL on every document in the last band under both boundaries.

Only **8 of the original 32 documents** were long enough. These are paired results for those eight, conditional on the existing checkpoints. The measurements concern text prediction. They do not establish persistence of tool behavior or directly measure the contents of the recurrent state.

| K4 arm | Full Δ bare | Full Δ BOS | Final 1,024 Δ bare | Final 1,024 Δ BOS |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 0 | 0 | 0 | 0 |
| O KL 3e-6 | −0.00497 | −0.00562 | −0.00472 | −0.00639 |
| S0 KL 1e-4 | −0.00163 | −0.00092 | −0.00555 | −0.00524 |
| S0 snapshot | +0.01741 | +0.01831 | +0.01681 | +0.01728 |
| O → D 1e-4 | −0.00206 | −0.00185 | −0.00210 | −0.00167 |
| D CE | +0.07342 | +0.07634 | +0.06631 | +0.06713 |

All deltas subtract the matched Frozen mean, in nats per label. Lower is better. O has the lowest full-window mean in both conditions. The [B1](AIM2-STAGE-B1-CTX-TO-STATE.md) and [B2](AIM2-STAGE-B2-STATE-TO-WEIGHT.md) 512-label screens cover a different document mix. Their +0.05 retention threshold was defined for that screen.

[MLX exports](#mlx-serving-exports) · [CUDA reference](#cuda-reference) · [Panel](#which-documents-qualified) · [NLL and intervals](#nll-by-label-position) · [Contrasts](#late-paired-contrasts) · [Decay](#change-from-early-to-late-text) · [Runtime](#runtime-and-reproduction)

## MLX serving exports

The three local files in `runs/exports/` contain only the shared GDP matrices. Every file has 11 finite FP32 arrays of shape `(96, 32, 64)` in head, value, key order. The keys are `p15`, `p17`, `p19`, `p22`, `p24`, `p26`, `p29`, `p31`, `p33`, `p36` and `p38`. Each payload is 2,162,688 values or 8.25 MiB. Including its header each file is 8,651,568 bytes.

Each exported tensor matched the evaluated PyTorch checkpoint byte for byte, with **max_abs_diff = 0.0** for all three adapters. Each JSON sidecar binds the SHA-256 below to the exact file bytes and records the arm, relative checkpoint path, checkpoint digest and B1 commit `07256c1f618e9408bd4292330d41d11c9736b3b6`. The NumPy loaders from `origin/mac/dory-serve` at `f38fbc6` accepted the files using `load_s_offset` for O and `load_s0(..., require_original_fit=False)` for the two states. Use the serving loader because the original pointer benchmark requires its own fit signature.

| Adapter | Filename | SHA-256 of file bytes |
| --- | ---: | ---: |
| O KL 3e-6 | `o_kl_3e-6.safetensors` | `50000cf95d0018a9c3084a95a9e9b194ea146c6c445a9637e4a58abd0bf6123b` |
| S0 KL 1e-4 | `s0_kl_1e-4.safetensors` | `92774c7ddfd82d64657848a0a76204c41f596904527a1abc822a58ec3a227157` |
| S0_snapshot | `s0_snapshot.safetensors` | `74427916903db1d458819dc267d8fc330ee55ea10394de38c1e032ee671d2710` |

## CUDA reference

The 5,446-byte local file `runs/exports/o_kl_3e-6_cuda_parity.json` has SHA-256 `40203a2e131253de77765a6cd823174a77552e9122c795366134bf212958b075`. It contains the prompt strings, exact input IDs, model and tokenizer identities and eight traces. Each trace includes ten token IDs with next-token logits and the first 16 greedy IDs. K2 and K4 use independent loop budgets with fresh caches. The tool case includes exactly one explicit BOS before ChatML. Ties use the lowest token ID. None of the traces encountered EOS in 16 steps.

**All four exported O traces matched the original O checkpoint exactly**, including both top-ten lists, scores and greedy IDs. Cached prefill matched the uncached native next-token vector on every run. The table compares **Frozen with O on CUDA**. Peak is the largest logit and margin is the gap to the runner-up. Shared counts describe the intersection of the two top-ten sets. Prefix counts are consecutive matching generated IDs from the start. At K4 the same 16 choices conceal small logit changes. At K2 generation diverged at tokens 5 and 10 respectively.

For comparison with MLX, `top10` stores the native BF16 head outputs promoted to FP32. The additional `fp32_head_top10` projects the final BF16 hidden vector using FP32 weights and arithmetic. Greedy decoding uses the native head. Raw traces stay local.

| Prompt | Input IDs | Depth | Frozen peak / margin | O peak / margin | Top-10 shared | Common prefix /16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bare | 5 | K4 | 15.8750 / 3.0625 | 15.8125 / 2.9375 | 10 | 16 |
| Bare | 5 | K2 | 16.2500 / 3.0000 | 16.1250 / 2.9375 | 10 | 4 |
| BOS + ChatML tool | 45 | K4 | 24.5000 / 1.5000 | 25.0000 / 1.6250 | 10 | 16 |
| BOS + ChatML tool | 45 | K2 | 24.3750 / 1.8750 | 24.6250 / 1.8750 | 8 | 9 |

### Checking on Apple Silicon

Use the [serving checkout](https://github.com/macshonle/dory-loop-lab/tree/f38fbc669e5a3ec6a48026b25cc66a2d55460f72) with its pinned BF16 Dory files. Copy each adapter together with its same-stem JSON, plus `o_kl_3e-6_cuda_parity.json`, to `runs/exports/` there. The following is a Mac-side check for the serving environment. Run it from that repository root with the server stopped so the Metal lock is available. It bypasses chat rendering to preserve the exact inputs, including the explicit BOS on the tool case. No Apple Silicon inference ran on the Razer.

<details>
<summary>Compare native next-token logits and the first 16 greedy IDs in MLX</summary>

```python
from pathlib import Path
import json
import mlx.core as mx
import numpy as np
from looplab import serve_dory
from looplab.fetch import SPEC, digest
from looplab.mac_offset import readout_offsets
from looplab.ptc import confirm, greedy

folder = Path("runs/exports")
ref = json.loads((folder / "o_kl_3e-6_cuda_parity.json").read_bytes())
path = folder / "o_kl_3e-6.safetensors"
assert digest(path) == ref["adapter_sha256"]
assert ref["revision"] == SPEC["revision"]
assert ref["tokenizer_sha256"] == SPEC["files"]["tokenizer.json"]["sha256"]

with greedy.exclusive(serve_dory.ROOT / confirm.LOCK):
    backend = serve_dory.Dory(s_offset_path=path)
    engine = backend.engine
    for prompt, entry in ref["prompts"].items():
        ids = entry["input_ids"]
        assert [1] * entry["bos"] + engine.encode(entry["text"]) == ids
        for depth, arms in entry["runs"].items():
            engine.net.set_loops(int(depth[1:]))
            for arm, offset in (("frozen", None), ("o", backend.default[1])):
                expected = arms[arm]
                inputs = mx.array([ids])
                cache = engine.net.make_cache()
                got = []
                with readout_offsets(engine.net, offset):
                    for step in range(ref["steps"]):
                        h = engine.net(inputs, cache=cache)
                        z = engine.head(h[:, -1]).astype(mx.float32)
                        if not step:
                            scores = np.asarray(z[0])
                            assert np.isfinite(scores).all()
                            top = expected["top10"]
                            gap = np.max(np.abs(scores[top["ids"]] - top["logits"]))
                            rank = np.argsort(-scores, kind="stable")[:10]
                            shared = len(set(rank) & set(top["ids"]))
                        token = int(mx.argmax(z[0]).item())
                        got.append(token)
                        inputs = mx.array([[token]])
                pairs = zip(got, expected["greedy_ids"], strict=True)
                prefix = next((i for i, (a, b) in enumerate(pairs) if a != b), len(got))
                print(prompt, depth, arm, "max abs", gap, "top-10 shared", shared,
                      "greedy prefix", prefix)
```

A matching greedy prefix has length 16. The logit check compares MLX with CUDA on the ten CUDA token IDs, even if the ordering changes. Inspect close margins when a prefix diverges. The CUDA round trip establishes no tolerance for MLX.

</details>

For named adapters in the serving checkout, the corresponding arguments are

```sh
python -B -m looplab.serve_dory \
  --adapters o_kl=s_offset:runs/exports/o_kl_3e-6.safetensors \
  --adapters s0_kl=s0:runs/exports/s0_kl_1e-4.safetensors \
  --adapters snapshot=s0:runs/exports/s0_snapshot.safetensors
```

The unsuffixed model stays frozen. Each named request selects one adapter, for example `dory-k4:o_kl` or `dory-k2:o_kl`.

## Which documents qualified

The pinned FineWeb-Edu source cache contains the full texts as token IDs. We verified the cache digest, the Stage A manifest, each document’s URL hash and each original 513-ID window before applying the length screen. Of 32 sources, 24 had fewer than 2,048 IDs, none had exactly 2,048 and eight supplied the 2,049 IDs needed for 2,048 adjacent predictions. Each arm and input condition used the same eight rows and 16,384 labels in the same order. The 12 combinations therefore scored 196,608 labels including repeated evaluations.

* We kept the original start whenever possible. For three documents we followed the existing [decay selection rule](../looplab/decay_data.py), moving the start left by 26, 1,160 and 1,455 IDs respectively to end exactly at the source boundary. Every original window is intact inside its extension. No concatenation, padding or replacement documents were needed. Position one refers to the first prediction in the extended window.
* The full windows shared **zero eight-token spans** with the full uncut B4 training or validation transcripts, including masked text, tool receipts and the B1 prefixed versions. The corresponding checks against the 125 paper training windows at eight tokens and QA prompts at 13 tokens also found zero matches. The separate curve-v1 training windows shared five eight-token spans across three of the eight documents. No evaluated adapter was trained on that curve stream. We report a separate restriction below.
* The input SHA-256 is `f7faf9e1314dd8242e0526a864f61714620915847599e7ba841ac25df555f733`. The SHA-256 of the 2,048 labels per document is `cc6080921cbe90fc0927df7a92b7a5dee7a5e777c6f2f86b728cf54e2bda6dbb`. Both use row-major little-endian int32 values.

### Full-context scoring and checks

We verified the pinned BF16 weights, each checkpoint against its graded endpoint, and the original text receipts. O adds the readout offset at every visit without writing it into the carried GDP state. Learned S0 and the visit-four snapshot initialize the recurrent GDP slots. The two rank-eight D models use their saved weight adapters alone. No optimizer ran.

Each document has a fresh cache for each arm and boundary. The existing [CUDA inference path](../looplab/ptc_decode.py) processes a complete 2,048- or 2,049-token prefill at K4, batch one, with causal attention, convolution history and distinct per-visit recurrent slots. This avoids the 1,024-input limit of the training wrapper. There is no truncation, intermediate reset or context handoff between scoring bands. For source IDs 0 through 2,048 the predictors consume IDs 0 through 2,047. BOS adds token 1 on the left, then drops that first logit. Both modes score exactly source IDs 1 through 2,048 with [Stage A cross-entropy](../looplab/paper_controls.py) in FP32. Aggregation uses FP64.

**All 96 short replays** (six arms × two boundaries × eight original starts) exactly matched every archived 512-label band mean. We also compared each unchanged start’s first 512 losses in the longer forward with its independent short replay. The largest absolute difference in a document mean was 0.005730 nats per label. BF16 results can vary with prefill shape. Every contrast below therefore uses the same full length and boundary on both sides. No short results enter the long estimates.

## NLL by label position

Each estimate averages nats per label over 8 paired documents. Positions count original prediction targets from one for both inputs. The full 1–2048 row includes the first four labels. Δ subtracts Frozen within each document. Brackets give 95% percentile intervals from 20,000 document resamples with replacement using NumPy `default_rng(421)`. The same draws apply across all arms, inputs and bands.

### Bare

| Labels | Arm | NLL [95%] | Δ vs Frozen [95%] |
| --- | ---: | ---: | ---: |
| 5–64 | Frozen | 3.262397 [2.892140, 3.660476] | +0.000000 [+0.000000, +0.000000] |
| 5–64 | O KL 3e-6 | 3.258462 [2.888938, 3.655708] | -0.003934 [-0.007631, +0.001073] |
| 5–64 | S0 KL 1e-4 | 3.278220 [2.921170, 3.665841] | +0.015824 [-0.001711, +0.033752] |
| 5–64 | S0 snapshot | 3.308393 [2.956168, 3.716140] | +0.045996 [-0.001648, +0.097631] |
| 5–64 | O → D 1e-4 | 3.257628 [2.886030, 3.657843] | -0.004768 [-0.007704, -0.001661] |
| 5–64 | D CE | 3.339104 [2.958316, 3.746831] | +0.076708 [+0.050486, +0.101013] |
| 65–128 | Frozen | 2.986869 [2.778411, 3.233141] | +0.000000 [+0.000000, +0.000000] |
| 65–128 | O KL 3e-6 | 2.988865 [2.775039, 3.241058] | +0.001996 [-0.004148, +0.008458] |
| 65–128 | S0 KL 1e-4 | 2.993746 [2.772412, 3.256029] | +0.006878 [-0.008861, +0.023326] |
| 65–128 | S0 snapshot | 3.018425 [2.802546, 3.275107] | +0.031556 [+0.004531, +0.059597] |
| 65–128 | O → D 1e-4 | 2.986040 [2.775589, 3.233083] | -0.000829 [-0.004273, +0.002463] |
| 65–128 | D CE | 3.062981 [2.843254, 3.310570] | +0.076112 [+0.035056, +0.121846] |
| 129–256 | Frozen | 2.710167 [2.466892, 2.959570] | +0.000000 [+0.000000, +0.000000] |
| 129–256 | O KL 3e-6 | 2.706327 [2.464981, 2.955071] | -0.003839 [-0.006425, -0.001388] |
| 129–256 | S0 KL 1e-4 | 2.706955 [2.466234, 2.957240] | -0.003211 [-0.010178, +0.003434] |
| 129–256 | S0 snapshot | 2.729894 [2.503721, 2.966440] | +0.019728 [+0.002771, +0.043988] |
| 129–256 | O → D 1e-4 | 2.708209 [2.465639, 2.958119] | -0.001958 [-0.002759, -0.001038] |
| 129–256 | D CE | 2.813694 [2.568738, 3.082609] | +0.103527 [+0.053673, +0.158353] |
| 257–512 | Frozen | 2.658416 [2.422036, 2.949368] | +0.000000 [+0.000000, +0.000000] |
| 257–512 | O KL 3e-6 | 2.646476 [2.412975, 2.934507] | -0.011940 [-0.015647, -0.007674] |
| 257–512 | S0 KL 1e-4 | 2.657303 [2.421360, 2.948383] | -0.001113 [-0.005262, +0.002981] |
| 257–512 | S0 snapshot | 2.674105 [2.449320, 2.958779] | +0.015689 [+0.004610, +0.033372] |
| 257–512 | O → D 1e-4 | 2.655362 [2.419769, 2.945962] | -0.003054 [-0.004802, -0.001497] |
| 257–512 | D CE | 2.743106 [2.501500, 3.060878] | +0.084690 [+0.046787, +0.124977] |
| 513–1024 | Frozen | 2.588934 [2.209260, 2.908230] | +0.000000 [+0.000000, +0.000000] |
| 513–1024 | O KL 3e-6 | 2.585497 [2.206755, 2.903893] | -0.003436 [-0.006092, -0.000867] |
| 513–1024 | S0 KL 1e-4 | 2.586376 [2.207405, 2.906244] | -0.002557 [-0.006445, +0.001468] |
| 513–1024 | S0 snapshot | 2.601259 [2.227694, 2.915504] | +0.012325 [+0.002381, +0.028214] |
| 513–1024 | O → D 1e-4 | 2.587509 [2.208192, 2.906083] | -0.001425 [-0.002558, -0.000379] |
| 513–1024 | D CE | 2.663074 [2.277038, 2.985892] | +0.074140 [+0.038296, +0.110057] |
| 1025–2048 | Frozen | 2.406384 [2.136003, 2.672123] | +0.000000 [+0.000000, +0.000000] |
| 1025–2048 | O KL 3e-6 | 2.401666 [2.132706, 2.665841] | -0.004718 [-0.006849, -0.001946] |
| 1025–2048 | S0 KL 1e-4 | 2.400835 [2.133343, 2.664536] | -0.005549 [-0.008811, -0.002090] |
| 1025–2048 | S0 snapshot | 2.423192 [2.153208, 2.684203] | +0.016809 [+0.006203, +0.033802] |
| 1025–2048 | O → D 1e-4 | 2.404280 [2.134338, 2.669852] | -0.002104 [-0.002836, -0.001277] |
| 1025–2048 | D CE | 2.472698 [2.194623, 2.744680] | +0.066314 [+0.037611, +0.097418] |
| 1–2048 | Frozen | 2.554109 [2.288909, 2.819624] | +0.000000 [+0.000000, +0.000000] |
| 1–2048 | O KL 3e-6 | 2.549140 [2.284729, 2.813586] | -0.004968 [-0.006946, -0.002689] |
| 1–2048 | S0 KL 1e-4 | 2.552474 [2.287721, 2.817030] | -0.001635 [-0.005252, +0.002431] |
| 1–2048 | S0 snapshot | 2.571520 [2.309943, 2.832637] | +0.017411 [+0.007122, +0.034698] |
| 1–2048 | O → D 1e-4 | 2.552051 [2.287412, 2.817441] | -0.002058 [-0.002595, -0.001492] |
| 1–2048 | D CE | 2.627527 [2.354229, 2.902279] | +0.073419 [+0.042021, +0.105928] |

### BOS-prefixed

| Labels | Arm | NLL [95%] | Δ vs Frozen [95%] |
| --- | ---: | ---: | ---: |
| 5–64 | Frozen | 3.272891 [2.910713, 3.682057] | +0.000000 [+0.000000, +0.000000] |
| 5–64 | O KL 3e-6 | 3.272521 [2.909805, 3.681041] | -0.000370 [-0.005606, +0.005701] |
| 5–64 | S0 KL 1e-4 | 3.313376 [2.965409, 3.718431] | +0.040484 [+0.013087, +0.066335] |
| 5–64 | S0 snapshot | 3.313204 [2.961738, 3.733127] | +0.040312 [+0.004540, +0.077972] |
| 5–64 | O → D 1e-4 | 3.270780 [2.908918, 3.680749] | -0.002112 [-0.004520, +0.000040] |
| 5–64 | D CE | 3.374257 [3.005434, 3.792209] | +0.101366 [+0.067199, +0.133733] |
| 65–128 | Frozen | 2.994379 [2.775604, 3.252354] | +0.000000 [+0.000000, +0.000000] |
| 65–128 | O KL 3e-6 | 2.998672 [2.775167, 3.260869] | +0.004293 [-0.001675, +0.010671] |
| 65–128 | S0 KL 1e-4 | 3.003896 [2.768200, 3.280843] | +0.009517 [-0.008890, +0.030466] |
| 65–128 | S0 snapshot | 3.032622 [2.806238, 3.297198] | +0.038244 [+0.010966, +0.065433] |
| 65–128 | O → D 1e-4 | 2.994307 [2.774719, 3.253255] | -0.000072 [-0.002577, +0.002817] |
| 65–128 | D CE | 3.081106 [2.849295, 3.335613] | +0.086728 [+0.036310, +0.146025] |
| 129–256 | Frozen | 2.713641 [2.481392, 2.957056] | +0.000000 [+0.000000, +0.000000] |
| 129–256 | O KL 3e-6 | 2.710010 [2.476564, 2.953607] | -0.003632 [-0.007083, +0.000165] |
| 129–256 | S0 KL 1e-4 | 2.712359 [2.481881, 2.955018] | -0.001283 [-0.010733, +0.007739] |
| 129–256 | S0 snapshot | 2.737867 [2.515755, 2.969855] | +0.024225 [+0.006844, +0.044665] |
| 129–256 | O → D 1e-4 | 2.710997 [2.478646, 2.954106] | -0.002644 [-0.005131, -0.000072] |
| 129–256 | D CE | 2.827313 [2.591859, 3.086200] | +0.113672 [+0.057259, +0.174851] |
| 257–512 | Frozen | 2.661799 [2.431545, 2.949646] | +0.000000 [+0.000000, +0.000000] |
| 257–512 | O KL 3e-6 | 2.651491 [2.423983, 2.938530] | -0.010308 [-0.015412, -0.005192] |
| 257–512 | S0 KL 1e-4 | 2.660239 [2.432123, 2.947941] | -0.001561 [-0.007013, +0.003504] |
| 257–512 | S0 snapshot | 2.680232 [2.463283, 2.960248] | +0.018433 [+0.006708, +0.035303] |
| 257–512 | O → D 1e-4 | 2.658663 [2.429590, 2.945940] | -0.003136 [-0.004661, -0.002118] |
| 257–512 | D CE | 2.751141 [2.516892, 3.064314] | +0.089342 [+0.049444, +0.131941] |
| 513–1024 | Frozen | 2.593451 [2.215290, 2.909127] | +0.000000 [+0.000000, +0.000000] |
| 513–1024 | O KL 3e-6 | 2.589345 [2.211597, 2.904806] | -0.004106 [-0.006226, -0.001742] |
| 513–1024 | S0 KL 1e-4 | 2.590672 [2.213901, 2.906414] | -0.002779 [-0.007144, +0.001774] |
| 513–1024 | S0 snapshot | 2.606543 [2.236297, 2.918550] | +0.013092 [+0.004492, +0.026217] |
| 513–1024 | O → D 1e-4 | 2.591949 [2.214081, 2.906841] | -0.001502 [-0.002864, -0.000180] |
| 513–1024 | D CE | 2.668604 [2.282999, 2.989867] | +0.075153 [+0.039035, +0.111831] |
| 1025–2048 | Frozen | 2.412911 [2.144637, 2.675001] | +0.000000 [+0.000000, +0.000000] |
| 1025–2048 | O KL 3e-6 | 2.406519 [2.139734, 2.666991] | -0.006392 [-0.010351, -0.003072] |
| 1025–2048 | S0 KL 1e-4 | 2.407667 [2.140123, 2.668619] | -0.005244 [-0.007705, -0.002538] |
| 1025–2048 | S0 snapshot | 2.430194 [2.161826, 2.690042] | +0.017283 [+0.009593, +0.030052] |
| 1025–2048 | O → D 1e-4 | 2.411239 [2.142823, 2.673326] | -0.001673 [-0.001978, -0.001289] |
| 1025–2048 | D CE | 2.480045 [2.202440, 2.750531] | +0.067134 [+0.036999, +0.100201] |
| 1–2048 | Frozen | 2.557146 [2.294746, 2.819546] | +0.000000 [+0.000000, +0.000000] |
| 1–2048 | O KL 3e-6 | 2.551521 [2.291170, 2.812374] | -0.005625 [-0.008227, -0.003045] |
| 1–2048 | S0 KL 1e-4 | 2.556222 [2.295077, 2.818587] | -0.000924 [-0.003714, +0.002087] |
| 1–2048 | S0 snapshot | 2.575451 [2.315341, 2.833542] | +0.018305 [+0.010758, +0.031903] |
| 1–2048 | O → D 1e-4 | 2.555300 [2.293204, 2.817396] | -0.001846 [-0.002179, -0.001374] |
| 1–2048 | D CE | 2.633488 [2.362702, 2.902272] | +0.076342 [+0.042686, +0.112357] |

## Late paired contrasts

Each difference subtracts the second arm from the first. Negative favors the first.

| Contrast | Labels | Δ bare [95%] | Δ BOS [95%] |
| --- | ---: | ---: | ---: |
| O KL 3e-6 vs S0 KL 1e-4 | 513–1024 | -0.000879 [-0.004756, +0.002710] | -0.001326 [-0.004541, +0.001988] |
| O KL 3e-6 vs S0 KL 1e-4 | 1025–2048 | +0.000831 [-0.001599, +0.002960] | -0.001148 [-0.003429, +0.000896] |
| O KL 3e-6 vs O → D 1e-4 | 513–1024 | -0.002012 [-0.003965, +0.000026] | -0.002604 [-0.005318, +0.000284] |
| O KL 3e-6 vs O → D 1e-4 | 1025–2048 | -0.002614 [-0.004624, +0.000154] | -0.004719 [-0.008659, -0.001375] |
| S0 KL 1e-4 vs S0 snapshot | 513–1024 | -0.014882 [-0.028130, -0.006569] | -0.015871 [-0.025598, -0.008830] |
| S0 KL 1e-4 vs S0 snapshot | 1025–2048 | -0.022358 [-0.037221, -0.012139] | -0.022527 [-0.033560, -0.015030] |

## Change from early to late text

This additional paired check uses the final band’s Δ versus Frozen minus the 5–64 band’s Δ, calculated within each document before applying the same bootstrap. A negative change means the adapter’s relative cost fell. It does not establish a monotone trend.

Learned S0 went from +0.04048 with BOS at 5–64 to −0.00524 at 1,025–2,048. Its early penalty dissipated under both boundaries. D CE also improved relative to its opening on BOS text, yet remained worse than Frozen through the last band. The O → D student’s change intervals include zero.

| Arm | Bare change [95%] | BOS change [95%] |
| --- | ---: | ---: |
| O KL 3e-6 | -0.000783 [-0.006764, +0.003747] | -0.006022 [-0.012467, -0.000286] |
| S0 KL 1e-4 | -0.021373 [-0.039012, -0.004607] | -0.045728 [-0.071041, -0.019662] |
| S0 snapshot | -0.029188 [-0.070498, +0.011241] | -0.023030 [-0.057471, +0.008205] |
| O → D 1e-4 | +0.002665 [-0.000371, +0.005974] | +0.000439 [-0.001689, +0.002712] |
| D CE | -0.010393 [-0.033485, +0.016755] | -0.034232 [-0.053486, -0.013868] |

### Sensitivity to document selection

These are descriptive point estimates of Δ versus Frozen. Full covers 1–2,048 and late covers 1,025–2,048. The two five-document restrictions are different. **Same start** keeps the original Stage A offset. **No curve match** removes the three documents with any shared eight-token span in the separate curve-v1 training windows. Each restriction applies identically to every arm and input. The final-band signs hold under both restrictions. The D CE effect is noticeably smaller on unchanged starts, so its size depends on the panel.

| Arm | Input | Full, all | Full, same start | Full, no curve match | Late, all | Late, same start | Late, no curve match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O KL 3e-6 | bare | -0.004968 | -0.006244 | -0.004311 | -0.004718 | -0.005874 | -0.004033 |
| O KL 3e-6 | BOS | -0.005625 | -0.007104 | -0.004364 | -0.006392 | -0.008044 | -0.004411 |
| S0 KL 1e-4 | bare | -0.001635 | -0.001315 | -0.002038 | -0.005549 | -0.006338 | -0.004661 |
| S0 KL 1e-4 | BOS | -0.000924 | -0.000410 | -0.001554 | -0.005244 | -0.005972 | -0.004358 |
| S0 snapshot | bare | +0.017411 | +0.010332 | +0.020282 | +0.016809 | +0.009127 | +0.019635 |
| S0 snapshot | BOS | +0.018305 | +0.012227 | +0.021653 | +0.017283 | +0.011171 | +0.020080 |
| O → D 1e-4 | bare | -0.002058 | -0.002033 | -0.002100 | -0.002104 | -0.001637 | -0.002626 |
| O → D 1e-4 | BOS | -0.001846 | -0.001758 | -0.001720 | -0.001673 | -0.001501 | -0.001881 |
| D CE | bare | +0.073419 | +0.045325 | +0.078998 | +0.066314 | +0.038129 | +0.074861 |
| D CE | BOS | +0.076342 | +0.045820 | +0.083504 | +0.067134 | +0.037497 | +0.076188 |

## Runtime and reproduction

One GeForce RTX 4090 Laptop GPU (16,376 MiB, driver 621.47) ran the jobs serially on AC. The environment used Python 3.11.8, PyTorch 2.14.1+cu130, CUDA 13.0, tokenizers 0.21.4 and NumPy 2.4.6. PyTorch deterministic algorithms were enabled with an allocator limit of 84%. Neither CUDA kernel changed.

* **Horizon job** took 149.21 s wall time. Peak device memory was 12,664 MiB. The six arm timings sum to 134.45 s, including adapter loading, original-window checks and full scoring for both boundaries. The total also covers startup, source checks, shared model loading, analysis and output. PyTorch peaks are reset by arm. Reserved memory can include blocks retained from a preceding arm.
* **Parity job** took 36.04 s wall time, including setup and the duplicate O runs. Peak device memory was 9,788 MiB, with 9,425.4 MiB allocated and 9,512 MiB reserved by PyTorch. Whole-device readings for both jobs use `nvidia-smi` at 500 ms intervals and can miss short spikes.

| K4 arm | Wall s | Peak allocated MiB | Peak reserved MiB |
| --- | ---: | ---: | ---: |
| Frozen | 21.96 | 10,597.8 | 12,354.0 |
| O KL 3e-6 | 21.93 | 10,606.1 | 12,364.0 |
| S0 KL 1e-4 | 22.02 | 10,606.1 | 12,364.0 |
| S0 snapshot | 21.57 | 10,606.1 | 12,364.0 |
| O → D 1e-4 | 23.53 | 10,642.8 | 12,400.0 |
| D CE | 23.44 | 10,642.8 | 12,400.0 |

The full suite with `--capture=sys` finished with **480 passed and six optional Mac Metal tests skipped**. The 12 new tests cover adapter validation and exact reload, document alignment and exclusion checks, the full-context scoring inputs, stable top-ten ties, band endpoints and paired bootstrap calculations. No fixture contributes model scores.

Branch `razer/aim2-horizon-and-export` starts at `d7edcf3e0b1915a5bb84c61a2e2926a57fc5ebaa`. Use the original [B2 environment and artifacts](AIM2-STAGE-B2-STATE-TO-WEIGHT.md#reproduction), the verified Dory revision `af684721c4ab7e71eb63fb60b70146f2faae8aa5`, curve-v1, paper-b-v1, the QA prompts and the pinned `data/decay-inputs/ids.json` cache. The scoring command expects a fresh `runs/aim2/b2b/` location. For completed results use only the `--analyze` form to recheck the receipts and regenerate the primary tables without running the model. The export command rechecks existing files. The parity command compares existing reference bytes if present.

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONHASHSEED='37'
$env:CUDA_VISIBLE_DEVICES='0'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PATH=(Resolve-Path runs/ptc04/node).Path+';'+(Resolve-Path .venv/Scripts).Path+';'+$env:PATH
python -B -m looplab.b2b_export
python -B -m looplab.b2b_parity
python -B -m looplab.b2b_horizon
python -B -m looplab.b2b_horizon --analyze
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -B -c "import sys;sys.path.append(sys.base_prefix+'/Lib/site-packages');import pytest;sys.exit(pytest.main(['-q','--capture=sys','-rs','tests']))"
```

An independent check using the repository’s `pointers.paired_deltas` reproduced all 180 primary estimates and intervals from the local per-label losses. The intervals describe document variation at fixed weights. They exclude training uncertainty and have no adjustment for multiple comparisons. Eight long documents cannot establish the same behavior for the 24 shorter sources or for longer generations.
