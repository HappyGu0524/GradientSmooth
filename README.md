# GradientSmooth
**Gradient-Guided Smoothing for LLM Safety Defense**. NeurIPS 2026

<p align="center">
  <img src="fig.png" alt="GradientSmooth Framework" width="850">
</p>

## Overview

The main workflow in `main.py` is:

1. Generate a response to the original prompt.
2. Identify prompt-token positions to perturb using gradient magnitudes.
3. Iteratively update the selected embeddings with gradient-guided noise.
4. Generate responses from the perturbed embeddings and record the results.

The repository includes adversarial-prompt tests, over-refusal tests, and general instruction-following evaluations.

## Repository layout

```text
GradientSmooth/
├── main.py                      # Main smoothing and generation pipeline
├── run.sh                       # Batch experiment commands
├── environment.yml              # Conda environment specification
├── llama_guard_eval.py          # Safety evaluation
├── llm_eval.py                  # Alpaca / MT-Bench evaluation
├── promptindex.py               # Prompt extraction module
├── instruction_following_eval/  # IFEval scoring tools
└── testset/                     # Bundled evaluation datasets
```

## Citation

```text
@inproceedings{
  gu2026gradientguided,
  title={Gradient-Guided Smoothing for {LLM} Safety Defense},
  author={Yuxuan Gu and Xiaocheng Feng and kun Zhu and Lunjun Liu and Zhihao Yao and Lei Huang and Weihong Zhong and Bing Qin},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026},
  url={https://openreview.net/forum?id=1LhCQwinaY}
}
```
