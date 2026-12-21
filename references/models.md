# Model development

## Foundations and debugging

Trace a sample from raw input through tensors, logits, loss and parameter updates. Annotate shape, dtype and device at each step. Check the sign and magnitude of a small gradient against a central finite difference in double precision. For classification, pass raw logits to cross entropy. Compare against majority class and logistic regression before increasing capacity.

For a decoder, shift labels once, exclude padding from the loss and test causality by changing future tokens and comparing earlier logits in evaluation mode. Check tokenizer round trips, special tokens, position limits and document boundaries. Report token-weighted validation loss. Compare perplexities only under compatible tokenization and data.

## Choose a training method

| Evidence | Experiment | Check |
|---|---|---|
| Incorrect answers about changing documents | Retrieval plus citations | Recall at k and answer support |
| Inconsistent task format | Prompt baseline, then SFT | Schema validity and task correctness |
| Limited VRAM | LoRA, then a quantized base with QLoRA | Adapter coverage, peak memory and quality |
| Reliable preference pairs | DPO against a frozen reference | Length bias and blind preference |
| Automatically verifiable tasks | Small GRPO or other RL pilot | Independent verifier, reward exploitation and cost |
| Repeated domain vocabulary failures | Continued pretraining with replay | General-domain regression |

For SFT, inspect the rendered chat template and decoded supervised tokens. Mask prompts when training only on responses. For LoRA, log target modules, rank, alpha, dropout and the fraction of trainable parameters. Verify that adapters change predictions and can be disabled. Save the adapter with its exact base revision. Evaluate any merged or quantized export separately.

For a model built from scratch, choose a tokenizer and corpus with clear rights. Compare a small dense decoder against a simpler baseline. Vary one of depth, width, context or data mix at a time. Treat scaling laws as empirical estimates. For distillation, verify teacher-output permissions and test on independent examples.

## Modalities

- Vision and video — split by subject or source clip. Check augmentations, label mappings, temporal order and scene leakage. Use mAP for detection and IoU for segmentation.
- Diffusion — record prompt, seed, resolution, scheduler, steps and guidance. Compare a fixed prompt suite with multiple seeds and blinded human review.
- Speech — hold out speakers, stratify noise and accent, report word error rate and inspect omissions. Use authorized voices.
- Multimodal assistants — verify supported input and output modalities from the model card. Ablate each input to detect shortcuts. Compare grounded answers with text-only guesses.
- Embeddings — evaluate retrieval against lexical search using held-out queries, hard negatives and recall at k.

Pin model, dataset and code revisions. Inspect custom code before enabling it. Consult the [TRL training guides](https://huggingface.co/docs/trl/) and [PEFT documentation](https://huggingface.co/docs/peft/) for version-specific options.
