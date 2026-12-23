# LLM Cognitive Bias in Clinical Reasoning — Scripts Archive

This repository is a display-only archive of the Python evaluation scripts and Slurm job submission files developed to evaluate cognitive biases in large language models (including `Qwen3-8B` and `Qwen3.6-35B-A3B`) across diagnostic and treatment reasoning tasks.

> **Note:** These scripts are provided for reference and inspection only and are **not intended to be executed as-is**. Hardcoded file paths and Slurm directives reflect the original Ohio Supercomputer Center (OSC) environment used during experimentation, which is no longer active.

## Overview
- Evaluates model behavior across **diagnosis** and **treatment** cognitive bias categories (e.g., commitment bias, etc.).
- Compares reasoning/thinking and instruct/non-thinking configurations where applicable.
- Organized by model and bias category, with paired Python evaluation scripts (`.py`) and Slurm batch scripts (`.sh`).

## Environment & Security Notes
- **Credentials:** API/Hugging Face tokens were never hardcoded in these scripts; they were passed via environment variables at runtime.
- **Data:** Clinical/medical datasets used for evaluation are not included in this repository.
