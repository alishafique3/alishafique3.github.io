# Interview — System Design

Open-ended design questions you are likely to hit in an LLM-infra
interview. Each entry is a question, a short practitioner-grade sketch
of what a good answer touches, and pointers to the handbook chapters
where the underlying ideas live.

<p>
<span class="research-tag">#design</span>
<span class="research-tag">#tradeoffs</span>
<span class="research-tag">#capacity</span>
<span class="research-tag">#slo</span>
</p>

---

## 1. Design a chat API that serves 10k concurrent users on a 70B model

**What a good answer touches.** Pick the model size + precision first
(70B at INT4 fits on a single H100; FP16 does not). Pick the serving
engine (vLLM, SGLang, TensorRT-LLM) and justify by batched-decode
kernel + PagedAttention. Capacity-plan: compute TTFT and TPOT budgets,
derive concurrency per GPU from TPOT and batch size, derive GPU count
from throughput and target RPS. Talk about load balancing and session
affinity for KV reuse. Mention preemption under KV pressure.

**Follow-up probes.** What if the P99 TTFT budget is 400 ms? What if
average output is 500 tokens? What does the fleet look like at 100k
concurrent?

**Handbook refs.** [GPU selection](?module=m3&chapter=gpu-selection-memory) ·
[Capacity planning](?module=m3&chapter=capacity-planning) ·
[Batching & scheduling](?module=m6&chapter=batching-scheduling) ·
[Load testing & SLO](?module=m8&chapter=load-testing-slo)

---

## 2. A customer reports P99 TTFT spiking to 2 s under load. How do you debug?

**What a good answer touches.** Separate TTFT (prefill) from TPOT
(decode). Check queueing: is the engine admitting new requests late?
Check prefill length: is there a long-prompt request stuck at the
front? Check KV pressure: are decodes being preempted into chunked
prefill? Look at the per-step batch size histogram: is the decode
batch collapsing under load? Check hardware: GPU utilisation, SM
occupancy, HBM bandwidth. Only after exhausting those do you reach
for the sampler or the tokenizer.

**Handbook refs.** [Performance metrics](?module=m1&chapter=performance-metrics) ·
[Observability](?module=m8&chapter=observability) ·
[KV cache & paged attention](?module=m6&chapter=kv-cache-paged)

---

## 3. Design a multi-region inference service with a regional outage SLO

**What a good answer touches.** Replicate per region (both model
weights and KV cache if session-affine). Decide active/active vs
active/passive. Decide how long a region's warm KV cache lives
before decay. Discuss cost of cold-start when failover fires:
weight download, engine warm-up, CUDA Graph capture. Discuss
routing: DNS failover is minutes; anycast is seconds. Discuss
customer-visible behaviour during failover (session loss, retry
semantics).

**Handbook refs.** [Deployment architectures](?module=m3&chapter=deployment-architectures) ·
[Multi-model multi-cloud](?module=m8&chapter=multi-model-multi-cloud) ·
[Production infrastructure](?module=m8&chapter=production-infra)

---

## 4. A product wants to run a 7B model on CPU for an on-prem demo. Walk through it.

**What a good answer touches.** The honest first answer: do not. Then
the realistic one: INT4 or INT8 weight-only quantization, CPU-friendly
engine (llama.cpp, ONNX Runtime), expect <10 tok/s on a workstation.
Discuss what workloads can tolerate that (summarisation yes, chat no).
Discuss BF16 vs AVX-512 vs AMX. Discuss memory bandwidth as the
dominant factor at decode time.

**Handbook refs.** [Where inference runs](?module=m2&chapter=where-inference-runs) ·
[Quantization methods](?module=m4&chapter=quantization-methods) ·
[Inference framework](?module=m3&chapter=inference-framework)

---

## 5. Design the batching strategy for a service with 90% chat + 10% long-document summarisation

**What a good answer touches.** Separate queues or a priority
scheduler — chat requests should not sit behind a 32k-token prefill.
Chunked prefill so the long request's decode can interleave with
other requests' decodes. Separate TTFT/TPOT budgets per class. Maybe
a dedicated pool of GPUs for long-context jobs. Mention that prefix
caching helps far more on repeated chat system prompts than on
summarisation.

**Handbook refs.** [Batching & scheduling](?module=m6&chapter=batching-scheduling) ·
[KV cache optimization](?module=m6&chapter=kv-cache-optimization) ·
[Load balancing & autoscaling](?module=m8&chapter=load-balancing-autoscaling)

---

## 6. Design a system to continuously evaluate a production LLM against a reference model

**What a good answer touches.** Mirror a small fraction of traffic to
a reference model (sampled, PII-scrubbed). Store (prompt, prod_output,
ref_output) tuples. Pick evaluators: embedding similarity, LLM-as-judge
with a third model, task-specific scoring. Budget: how much reference
traffic do you pay for? Alerting: distribution shift, quality
regression after a model update.

**Handbook refs.** [Evaluating optimized models](?module=m4&chapter=evaluating-optimized) ·
[Observability](?module=m8&chapter=observability) ·
[Inference ops](?module=m8&chapter=inference-ops)
