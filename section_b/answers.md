# Section B: Answers

Model: hidden size 2048, 28 layers, 16 query heads, 8 key/value heads, head size 128, MLP size 6,144.
LoRA r = 16, alpha = 32, on q, k, v, o, gate, up and down projections, no biases.

## Q1. Trainable LoRA parameters

For a linear layer with input size d_in and output size d_out, LoRA adds A (r × d_in) and
B (d_out × r). The number of trainable parameters is r × (d_in + d_out).

Projection sizes follow from the head counts. The query output is 16 × 128 = 2048. The key and value
outputs are 8 × 128 = 1024 each, because of grouped-query attention. The output projection maps the
2048-wide attention output back to the 2048 hidden size.

| Module | d_in | d_out | r × (d_in + d_out) |
|---|---|---|---|
| q_proj | 2048 | 2048 | 16 × 4096 = 65,536 |
| k_proj | 2048 | 1024 | 16 × 3072 = 49,152 |
| v_proj | 2048 | 1024 | 16 × 3072 = 49,152 |
| o_proj | 2048 | 2048 | 16 × 4096 = 65,536 |
| gate_proj | 2048 | 6144 | 16 × 8192 = 131,072 |
| up_proj | 2048 | 6144 | 16 × 8192 = 131,072 |
| down_proj | 6144 | 2048 | 16 × 8192 = 131,072 |

Attention adds 229,376 and the MLP adds 393,216, so one layer has **622,592** trainable parameters.
Over 28 layers the total is 622,592 × 28 = **17,432,576** (about 17.4 M). These sizes match
Qwen3-1.7B, so this is roughly 1% of its 1.7 B weights. The same count was checked in Python.

## Q2. Scaling factors

Standard LoRA scales the update by alpha / r = 32 / 16 = **2**.

rsLoRA scales by alpha / √r = 32 / √16 = 32 / 4 = **8**.

The update is applied as W x + scale × B A x. With the standard factor, raising r shrinks the update
per rank, so a larger rank learns slowly unless alpha is raised too. rsLoRA divides by √r, which keeps
the size of the update stable as r grows, so larger ranks remain useful.

## Q3. Why divide attention scores by √d_k

Take q and k with d_k independent entries, each with mean 0 and variance 1. Each product q_i k_i has
variance 1, and the dot product is the sum of d_k such terms, so its variance is d_k and its standard
deviation is √d_k.

For head size 128 the standard deviation of q·k is **√128 ≈ 11.31**. A simulation with 200,000 random
pairs gave 11.29, and 1.00 after dividing by √128.

Scores of size ±11 or more push the softmax towards a one-hot output. The largest score takes almost all
the weight and the gradient through the softmax becomes close to zero for every other key, so training
slows or stalls. Dividing by √d_k brings the scores back to unit variance whatever the head size, which
keeps the softmax in a range where its gradients are useful.

## Q4. Why B starts at zero, and what merge_and_unload() does

The adapted layer computes W x + (alpha / r) B A x. A is initialised randomly (Kaiming-uniform in PEFT)
and B is set to zero. The product B A is then exactly zero, so at step 0 the model gives the same outputs
as the pretrained model and fine-tuning starts from its known behaviour instead of from added noise.
Training still starts at once: the gradient for B is proportional to A x, which is not zero because A is
random. If both matrices started at zero, both gradients would be zero and nothing would train. If both
were random, the model would be perturbed before the first step.

`merge_and_unload()` (PEFT) adds the learned update into the base weights, W' = W + (alpha / r) B A, for
every adapted layer, then removes the LoRA modules and returns a plain transformers model. The result
has the same architecture and parameter count as the base model, adds no extra latency at inference,
and can be saved and served without PEFT. After unloading, the adapter cannot be separated again, and
merging into 4-bit quantised weights adds rounding error, so merging is normally done on fp16 or fp32
weights.
