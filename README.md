# AI Research Engineer

**By Daniel Rodrigues**

A Codex skill for reproducible AI model development, GPU budgeting, fine-tuning, evaluation and product release decisions. By Daniel Rodrigues.

## Use in Codex

Copy the extracted `ai-research-engineer` directory into the project's `.agents/skills/` folder. Ensure `.agents/skills/ai-research-engineer/SKILL.md` exists. Open the project in Codex and invoke `$ai-research-engineer`. The skill does not provision cloud resources.

## Try a task

> $ai-research-engineer Plan a QLoRA pilot for a Portuguese support model on a single remote T4. Keep all compute remote. Include a baseline, a checkpoint recovery test and a release decision rule.

> $ai-research-engineer Audit a transformer training loop for leakage, incorrect causal masks, unstable gradients and misleading GPU estimates. Cite each affected line.

## Check a budget

Run with Python 3 from the repository root. Arguments are parameter count, training tokens and effective TFLOP/s.

```sh
python scripts/budget.py 50000000 1000000000 20
```

Expected estimate — 3e17 FLOPs, 15,000 seconds and 0.838 GiB of full training state before activations. This is an analytical example. Benchmark the actual hardware separately.

## Field guides

- [Model development](references/models.md)
- [Compute and recovery](references/compute.md)
- [Evaluation and release](references/evaluation.md)
- [Experiment record](references/experiment.md)

Inspired by Daniel Rodrigues' *Treinamento de IA*. The examples use synthetic values.

#agent-skills #codex #ai-research #machine-learning #pytorch #llm #fine-tuning #qlora #google-colab #model-evaluation #multimodal #ai-safety
