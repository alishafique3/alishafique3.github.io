# Interview — Concepts & Tradeoffs

Short conceptual questions and the compact, honest answers an
interviewer is listening for. These are the "do you actually know what
you're doing?" filter — one or two paragraphs each, with a pointer
back to the handbook for the long version.

<p>
<span class="research-tag">#concepts</span>
<span class="research-tag">#tradeoffs</span>
<span class="research-tag">#definitions</span>
</p>

---

## 1. Why is decode memory-bound and prefill compute-bound?

**Answer.** Prefill forwards a long sequence of input tokens through
the model once — the matmuls have large inner dimensions, the
arithmetic intensity is high, and the GPU's compute throughput is the
bottleneck. Decode forwards one token at a time against the full KV
cache — each step reads the entire weight matrix from HBM to compute
a tiny matmul, so memory bandwidth dominates. This is why **batching
decode gives near-linear throughput wins** (one weight read serves N
users) while batching prefill mostly just saturates compute faster.

**Handbook ref.** [Prefill and decode](?module=m1&chapter=prefill-and-decode) ·
[Performance bottlenecks](?module=m2&chapter=performance-bottlenecks)

---

## 2. What is the KV cache, and why can't it be shared across arbitrary requests?

**Answer.** The KV cache stores the key and value tensors for every
token the model has already processed, so that each decode step only
needs to compute K/V for the new token and attend against the stored
ones. It can only be shared across requests when their prefixes are
**token-for-token identical** — because K/V at position i was computed
by the attention layers using all prior tokens as input. A one-token
divergence changes every downstream K/V. This is why prefix caching
works for repeated chat system prompts (shared prefix) but not for
"similar" prompts.

**Handbook ref.** [KV cache & paged attention](?module=m6&chapter=kv-cache-paged)

---

## 3. What does PagedAttention actually do?

**Answer.** It solves KV-cache fragmentation. Classical serving
engines pre-allocate one contiguous KV buffer per request sized to
`max_tokens`; anything less is wasted VRAM. PagedAttention breaks KV
into fixed-size blocks (typically 16 tokens), stores them in a shared
pool, and lets each sequence hold a *block table* pointing into
whatever physical blocks are free. The attention kernel then reads
through the block table in one CUDA call instead of a contiguous
tensor. **Result:** 2–4× more concurrent requests on the same GPU
because no KV memory is held in reserve.

**Handbook ref.** [KV cache & paged attention](?module=m6&chapter=kv-cache-paged)

---

## 4. Continuous vs static batching — what breaks static?

**Answer.** Static batches hold every request in the batch slot until
the slowest finishes. A chat where one user asks for 2k tokens and
seven ask for 50 means the seven short requests sit idle for 95% of
the batch's lifetime. Continuous batching admits new requests at every
decode step and retires finished ones immediately, so the GPU is never
spinning on stopped sequences. **The teaching headline:** static wins
on peak throughput if all requests finish together; continuous wins
on everything a real workload looks like.

**Handbook ref.** [Batching & scheduling](?module=m6&chapter=batching-scheduling)

---

## 5. When does tensor parallelism (TP) beat pipeline parallelism (PP)?

**Answer.** TP splits each matmul across GPUs with an AllReduce per
transformer block, so it pays NVLink/NVSwitch bandwidth every layer.
PP splits the model into stages run on different GPUs with a single
send between stages. **Rules of thumb:** TP is faster for inference
when the GPUs are NVLink-connected (H100 NVLink is ~900 GB/s) because
the AllReduce is cheap. PP is better when you are stuck on PCIe
(~64 GB/s) or spanning nodes without a fast interconnect, but it
introduces **pipeline bubbles** at prefill. For >1 node, use TP within
a node and PP across nodes.

**Handbook ref.** [Multi-GPU fundamentals](?module=m2&chapter=multi-gpu-fundamentals) ·
[Distributed parallelism](?module=m6&chapter=distributed-parallelism)

---

## 6. Explain INT8, INT4, FP8, and W4A16 — when do you reach for each?

**Answer.**

- **INT8** — safe 2× memory win over FP16, almost no quality loss on
  models >7B. First thing to try.
- **INT4** (naive RTN) — 4× memory win but often 5–15% PPL loss on
  smaller models. Rarely used in production as-is.
- **GPTQ / AWQ W4A16** — 4-bit weights, 16-bit activations, chosen
  via calibration data. Close to FP16 quality; vLLM has fused
  Marlin kernels. Current production default for 7B–70B models.
- **FP8** — native format on H100+, simpler than INT8 (no calibration),
  used for both weights and activations. Common on newer hardware.

**Handbook ref.** [Quantization methods](?module=m4&chapter=quantization-methods)

---

## 7. What is TTFT vs TPOT, and which one does your product care about?

**Answer.** TTFT is time-to-first-token — how long before the user
sees anything. TPOT is time-per-output-token — how fast the stream
progresses after that. **Chat products are TTFT-sensitive** (users
abandon above ~500 ms). **Agents and summarisation are TPOT-sensitive**
(they wait for the full response anyway, so what matters is total
wall time, which is dominated by TPOT × output length). These are
different SLOs with different tuning knobs: TTFT fights prefill
latency and queueing; TPOT fights decode batching and KV pressure.

**Handbook ref.** [Performance metrics](?module=m1&chapter=performance-metrics) ·
[Load testing & SLO](?module=m8&chapter=load-testing-slo)

---

## 8. Why can "greedy" decoding give different outputs on two implementations?

**Answer.** "Greedy" sounds deterministic but is sensitive to the
logit pipeline. HF `.generate()` applies logit processors from
`generation_config` — `repetition_penalty`, `no_repeat_ngram_size`,
`min_length` — even when `do_sample=False`. A simple
`argmax(model(...).logits)` does not. If a model's generation_config
has `repetition_penalty=1.1`, every token that has appeared before
has its logit divided by 1.1 before argmax; a from-scratch engine
that skips this picks a different token the first time a repeat
becomes the top candidate. Both are valid "greedy" implementations
under different definitions.

**Handbook ref.** [Inference parameters](?module=m1&chapter=inference-parameters)

---

## 9. What is goodput and why does raw throughput mislead?

**Answer.** Throughput counts every token your engine emits. Goodput
counts only tokens that landed within the SLO (TTFT < budget AND
TPOT < budget). A server that answers 10k requests per second but
misses the TTFT SLO on 30% of them has **7k requests/s of goodput,
not 10k**. Capacity planning that uses throughput overbooks the
fleet because the pile of SLO-missed requests either gets retried
(doubles the load) or loses the customer. Always report both.

**Handbook ref.** [Load testing & SLO](?module=m8&chapter=load-testing-slo)
