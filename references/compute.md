# Compute and recovery

## Remote preflight

For Colab, list sessions from the authenticated controller with `colab sessions`. Select an explicitly registered name and check `colab status -s NAME`. A notebook URL does not identify the running VM. An unnamed assignment needs independent verification. Avoid automatic allocation and forced SSH takeover. Check the [Colab FAQ](https://research.google.com/colaboratory/faq.html) and [CLI documentation](https://github.com/googlecolab/google-colab-cli) before relying on remote access.

Run this inside the selected runtime for a T4 experiment.

```python
import torch
if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")
gpu = torch.cuda.get_device_properties(0)
print(gpu.name, gpu.total_memory / 2**30, torch.__version__, torch.version.cuda)
if "T4" not in gpu.name:
    raise RuntimeError("Check the requested GPU before training")
```

Use FP16 with gradient scaling for suitable T4 mixed-precision training. Check kernel compatibility. Start with one sequence and a short context. Measure peak allocated and reserved memory after an optimizer step. Watch for nonfinite gradients. A quantized checkpoint alone says little about training fit.

## Budget

Dense decoder training costs approximately 6 × parameters × training tokens FLOPs. Divide by effective FLOPs per second. Never apply utilization twice. For a 50M model and 1B tokens at 20 effective TFLOP/s, this gives 300 quadrillion FLOPs and 15,000 seconds. Attention, evaluation and I/O can change actual time. Use measured tokens per second after warmup to forecast a real run.

A conventional mixed-precision AdamW estimate is 18 bytes per trainable parameter before activations. A 1.5B full update would need about 25.15 GiB for those states alone. For QLoRA, budget frozen base, quantization metadata, adapters, gradients, optimizer, activations and workspace separately. See [training memory](https://huggingface.co/docs/transformers/v4.57.1/model_memory_anatomy).

On OOM, lower microbatch, shorten context, enable activation checkpointing or use adapters. Recalculate effective batch as microbatch × accumulation × data-parallel replicas. For multi-GPU workloads, profile communication before choosing DDP, FSDP, tensor or pipeline parallelism. Check global loss scaling and per-rank data partitioning.

## Recovery drill

Write versioned checkpoints to authorized persistent remote storage outside the disposable VM. Include model or adapters, optimizer, scheduler, scaler, RNG states, sampler cursor, global step, data revision and config. Keep the prior checkpoint until the new one reloads. Simulate interruption on a small run, resume in a fresh process and compare next batch IDs, learning rate and loss against a continuous control within a declared tolerance. Record recovery time.
