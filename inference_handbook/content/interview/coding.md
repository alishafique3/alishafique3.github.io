# Interview — Coding

Live-coding problems that come up in LLM-infra interviews. Each is a
problem statement, the signals an interviewer is probing for, and a
reference sketch of the shape a good answer takes.

<p>
<span class="research-tag">#kv-cache</span>
<span class="research-tag">#sampling</span>
<span class="research-tag">#scheduling</span>
<span class="research-tag">#from-scratch</span>
</p>

---

## 1. Implement greedy decoding with a KV cache

**Problem.** Given an HF model and tokenizer, write a function
`generate(prompt, max_new_tokens)` that uses `use_cache=True` and
returns the generated text.

**Signals.** Do you forward the full prompt once and then one token
at a time? Do you reuse `past_key_values`? Do you stop on EOS?
Do you include the argmax inside the timing region when asked for
TTFT/TPOT?

**Reference sketch.**

```python
def generate(prompt, max_new_tokens=64):
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    past    = out.past_key_values
    outputs = [next_tok.item()]
    for _ in range(max_new_tokens - 1):
        with torch.no_grad():
            out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        past    = out.past_key_values
        outputs.append(next_tok.item())
        if next_tok.item() == tokenizer.eos_token_id:
            break
    return tokenizer.decode(outputs, skip_special_tokens=True)
```

**Handbook ref.** [Prefill and decode](?module=m1&chapter=prefill-and-decode)

---

## 2. Implement nucleus (top-p) sampling correctly

**Problem.** Given a 1-D logits tensor, apply temperature, then keep
the smallest set of tokens whose cumulative probability is ≥ `top_p`,
renormalise, sample one.

**Signals.** Do you include the token that *crosses* the threshold
(correct) or exclude it (off-by-one)? Do you handle `top_p == 0` and
`top_p == 1` edge cases? Do you handle the degenerate case where the
top token alone exceeds `top_p`?

**Reference sketch.**

```python
def sample_one(logits_1d, temperature, top_p):
    if temperature <= 0:
        return int(logits_1d.argmax().item())
    probs = torch.softmax(logits_1d / temperature, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_p, dim=-1)
        # keep tokens whose PRE-sum (cum - current) is still below top_p —
        # includes the token that crosses the threshold.
        keep = (cum - sorted_p) < top_p
        keep[0] = True
        kept  = sorted_p * keep.float()
        kept /= kept.sum()
        picked = torch.multinomial(kept, 1).item()
        return int(sorted_idx[picked].item())
    return int(torch.multinomial(probs, 1).item())
```

**Handbook ref.** [Inference parameters](?module=m1&chapter=inference-parameters)

---

## 3. Implement a block manager for a paged KV cache

**Problem.** Fixed pool of blocks. Support `allocate(n)`, `free(ids)`,
`bump_ref(id)`, and a hash lookup for prefix-cache reuse.

**Signals.** Do you reference-count (not just allocate/free)? Do you
handle "free when ref hits zero" correctly? Do you avoid returning a
block to the free pool while it is still shared?

**Reference sketch.**

```python
class BlockManager:
    def __init__(self, num_blocks):
        self.free = list(range(num_blocks))
        self.ref  = [0] * num_blocks

    def allocate(self, n):
        assert len(self.free) >= n
        out = [self.free.pop() for _ in range(n)]
        for b in out: self.ref[b] = 1
        return out

    def bump_ref(self, b):
        self.ref[b] += 1

    def free_blocks(self, ids):
        for b in ids:
            self.ref[b] -= 1
            if self.ref[b] == 0:
                self.free.append(b)
```

**Handbook ref.** [KV cache & paged attention](?module=m6&chapter=kv-cache-paged)

---

## 4. Implement a continuous-batching scheduler

**Problem.** Given a queue of pending requests, a running set, and a
`block_manager`, pick who prefills and who decodes this iteration.
Return `(prefill_seqs, decode_seqs)`.

**Signals.** Do you admit based on both prompt size AND projected
growth (`reserve_blocks_for_growth`)? Do you bump KV for running
sequences that crossed a block boundary? Do you handle the case where
a running seq cannot get a new block (skip, don't crash)?

**Handbook ref.** [Batching & scheduling](?module=m6&chapter=batching-scheduling)

---

## 5. Compute TTFT, TPOT, and goodput given a stream of per-request timings

**Problem.** Given a list of `{ttft_ms, tpot_ms, output_tokens, wall_ms}`
records and an SLO `{ttft_ms_p99, tpot_ms_p99}`, return the goodput
(requests/second that met SLO) and the three percentile numbers.

**Signals.** Do you compute P50/P99 with sorting (not with mean ±
stddev)? Do you count only requests whose BOTH TTFT and TPOT met SLO
as goodput contributors? Do you divide by wall-time window, not
request count?

**Handbook refs.** [Performance metrics](?module=m1&chapter=performance-metrics) ·
[Load testing & SLO](?module=m8&chapter=load-testing-slo)

---

## 6. Implement speculative decoding on top of a draft + target model

**Problem.** Given `draft_model` (small) and `target_model` (big),
propose K tokens from the draft, verify in one target forward, accept
the longest matching prefix, bonus-sample the first rejected position.

**Signals.** Do you align the KV caches after acceptance (both draft
and target)? Do you handle the edge where all K tokens are accepted
(the bonus token starts a new K-draft)? Do you account for the EOS
case where fewer than K tokens are proposed?

**Handbook refs.** [Decoding optimization](?module=m6&chapter=decoding-optimization)
