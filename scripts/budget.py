"""Estimate dense pretraining compute and full AdamW state. Daniel Rodrigues."""
import argparse
import math


def estimate(parameters, tokens, effective_tflops, state_bytes=18):
    if not all(math.isfinite(x) and x > 0 for x in
               (parameters, tokens, effective_tflops, state_bytes)):
        raise ValueError("All inputs must be positive and finite")
    flops = 6 * parameters * tokens
    return flops, flops / (effective_tflops * 1e12), parameters * state_bytes / 2**30


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parameters", type=int)
    parser.add_argument("tokens", type=int)
    parser.add_argument("effective_tflops", type=float)
    parser.add_argument("--state-bytes", type=float, default=18)
    args = parser.parse_args()
    try:
        work, seconds, gib = estimate(**vars(args))
    except (ValueError, OverflowError) as error:
        parser.error(str(error))
    print(f"Training FLOPs {work:.4g} | seconds {seconds:.2f} | hours {seconds/3600:.3f}")
    print(f"Full training state {gib:.3f} GiB excluding activations and workspace")
