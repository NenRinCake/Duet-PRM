# Duet-PRM: Factorizing Plan Reliability and Step Correctness in Process Reward Models

🧭 Plan Reliability | 🔎 Step Correctness | ⚙️ Automated Supervision

> A fully automated pipeline for training process reward models that assess plan reliability and step correctness separately.

[![Data/Eval: Python 3.10](https://img.shields.io/badge/data%20%26%20eval-python%203.10-blue.svg)](https://www.python.org/downloads/)
[![Training: Python 3.11](https://img.shields.io/badge/training-python%203.11-purple.svg)](https://www.python.org/downloads/)
[![arXiv](https://img.shields.io/badge/arXiv-preprint-b31b1b.svg)](https://arxiv.org/abs/2612.02167)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
<!--
[![arXiv](https://img.shields.io/badge/arXiv-preprint-b31b1b.svg)](ARXIV_URL)
-->

---

## 🧭 Overview

**Duet-PRM** factorizes process supervision into two complementary signals:

- **Plan score** evaluates whether a proposed solution strategy is likely to lead to a correct and complete answer.
- **Step score** evaluates whether the current execution step is faithful to the plan and supported by its computation.

The repository covers the complete experimental workflow: sampling multiple independent executions for each plan, constructing plan- and step-level supervision without human annotation or auxiliary LLMs, assembling supervised fine-tuning data, training a generative PRM with LLaMA-Factory, and evaluating the complementary signals through chain discrimination, inference-time selection, and online intervention.

<div align="center">
  <img src="assets/motivation.png" alt="Motivation for factorizing plan and step rewards" width="92%">
</div>

---

## 🧩 Framework

| Stage | Script | Description |
|---|---|---|
| 1. Candidate Generation | `sample_minimal.py` | Samples multiple plans and multiple executions for every problem |
| 2. Plan Adherence | `label_minimal.py` | Labels whether each execution follows its claimed plan stage |
| 3. Execution Verification | `verify_rules.py` | Assigns rule-based correctness evidence and provenance |
| 4. Dataset Assembly | `assemble_dataset.py` | Converts plan and step signals into generative PRM SFT examples |
| 5. PRM Training | `run_prm_sft.sh` | Registers the dataset and launches full-parameter training with LLaMA-Factory |
| 6. Evaluation | `eval_bon.py` | Evaluates majority voting, PRM selection, and multi-GPU Best-of-N |
| 7. Online Intervention | `online_intervention/` | Compares frozen original trajectories with Plan-only, Step-only, and Plan+Step branches |

The trained model outputs two discrete scores:

```text
<plan_score>0.0|0.5|1.0</plan_score>
<step_score>0.0|0.5|1.0</step_score>
```

<div align="center">
  <img src="assets/pipeline.png" alt="Automated pipeline for constructing plan-step factorized supervision" width="98%">
</div>

---

## 📦 Repository Structure

```text
.
├── sample_minimal.py              # Training trajectory generation
├── sample_minimal_ref.py          # Evaluation candidate-chain generation
├── label_minimal.py               # Plan-adherence labeling
├── verify_rules.py                # Execution verification and provenance
├── assemble_dataset.py            # SFT dataset assembly
├── verifier.py                    # Mathematical answer verification
├── problem_inputs.py              # Original-question loading and reference validation
├── prm_sft.yaml                   # Active full-parameter SFT configuration
├── run_prm_sft.sh                 # Dataset registration and training launcher
├── register_dataset.json          # Manual LLaMA-Factory registration example
├── eval_bon.py                    # Best-of-N evaluation
├── run_eval_parallel.sh           # Multi-GPU data-parallel evaluation
├── bon_vote.py                    # Answer-group PRM-weighted voting
├── run_bon_vote.sh                # Multi-GPU weighted-voting launcher
├── eval_separation.py             # Separation, Cohen's d, and AUC analysis
├── run_bench_separation.py        # End-to-end benchmark separation evaluation
├── online_intervention/           # Paired online replanning and step-repair example
├── data_env/requirements.txt      # Construction and evaluation environment
├── trainer_env/requirements.txt   # Training environment
├── LLaMA-Factory/                 # Training framework
└── skywork-o1-prm-inference-main/ # Skywork baseline inference utilities
```

Generated data, checkpoints, logs, and evaluation outputs are written under `runs/` or a user-specified output directory and are not included in the repository.

---

## 🚀 Quick Start

### Installation

The construction/evaluation and training environments are kept separate because they use different dependency versions. Use Python 3.10 for construction and evaluation, and Python 3.11 for training because the vendored LLaMA-Factory requires Python 3.11 or newer. Linux with CUDA-capable GPUs is recommended.

For data construction and evaluation:

```bash
conda create -n duet-data python=3.10 -y
conda activate duet-data
pip install -r data_env/requirements.txt
```

For training:

```bash
conda create -n duet-train python=3.11 -y
conda activate duet-train
pip install -r trainer_env/requirements.txt
pip install -e ./LLaMA-Factory
```

### Input Format

The canonical problem file is JSONL with one problem per line:

```json
{"problem": "Solve ...", "answer": "42"}
```

The **answer** field is needed to compute trajectory correctness and plan-quality labels. `sample_minimal_ref.py` additionally normalizes common benchmark fields such as **question**, **prompt**, **final_answer**, and **gt_answer**, as well as GSM8K-style answers.

---

## 🏗️ Data Construction

### 1. Generate Plan-Conditioned Trajectories

```bash
conda activate duet-data

python sample_minimal.py \
  --model /path/to/Qwen3-8B \
  --problems /path/to/train.jsonl \
  --out runs/train \
  --M 2 \
  --N 4 \
  --tp 8
```

This produces `runs/train/trajectories.jsonl`. Here, **M** is the number of plans per problem and **N** is the number of executions sampled for each plan.

Both samplers process the full input dataset when `--n_problems` is omitted. To select a subset, pass a positive count such as `--n_problems 100`; this selects the first records in the input file.

### 2. Label Plan Adherence

```bash
python label_minimal.py \
  --traj runs/train/trajectories.jsonl \
  --out runs/train/step_labels.jsonl
```

### 3. Verify Execution Steps

```bash
python verify_rules.py \
  --traj runs/train/trajectories.jsonl \
  --labels runs/train/step_labels.jsonl \
  --out runs/train/c2_labels.jsonl
```

### 4. Assemble the SFT Dataset

```bash
python assemble_dataset.py \
  --traj runs/train/trajectories.jsonl \
  --labels runs/train/step_labels.jsonl \
  --c2 runs/train/c2_labels.jsonl \
  --problems /path/to/train.jsonl \
  --out runs/train/sft_dataset.jsonl
```

The assembled file follows the Alpaca schema with three primary fields: **instruction**, **input**, and **output**. It also preserves traceability metadata for the originating problem, plan, execution, and step.

---

## 🏋️ Training

The active configuration in `prm_sft.yaml` performs full-parameter SFT with DeepSpeed ZeRO-3 on eight GPUs. Training starts from the base model and never resumes from an old checkpoint automatically.

The training configuration leaves `max_samples` unset, so dataset loading uses all records. Set this option explicitly only when a subset is intended; the validation split is controlled separately by `val_size`.

Set the three required paths and launch training:

```bash
conda activate duet-train

export SFT_DATA=/absolute/path/to/runs/train/sft_dataset.jsonl
export MODEL=/absolute/path/to/Qwen2.5-Math-7B-Instruct
export OUTPUT_DIR=/absolute/path/to/duet-prm-checkpoints

bash run_prm_sft.sh /absolute/path/to/Duet-PRM/LLaMA-Factory
```

`OUTPUT_DIR` must be new or empty. The launcher stops before training if the directory already contains files, preventing accidental checkpoint reuse.

---

## 📊 Evaluation

### Generate Evaluation Candidates

Use `sample_minimal_ref.py` for benchmark datasets. It keeps a fixed candidate structure and supports several common problem/answer schemas.

```bash
conda activate duet-data

python sample_minimal_ref.py \
  --model /path/to/Qwen3-8B \
  --problems /path/to/test.jsonl \
  --out runs/eval \
  --M 2 \
  --N 4 \
  --tp 8
```

Omitting `--n_problems` during candidate generation uses every problem in the supplied file. The online reference recorder follows the same rule for its optional `--n` argument.

### Majority-Vote Baseline

```bash
python eval_bon.py \
  --mode majority \
  --traj runs/eval/trajectories.jsonl \
  --problems /path/to/test.jsonl \
  --out runs/eval/bon_majority.json
```

### Duet-PRM Best-of-N

```bash
EXTRA_ARGS="--dual_score --score_scheme v6" \
bash run_eval_parallel.sh \
  ours \
  /path/to/trained-duet-prm \
  runs/eval/trajectories.jsonl \
  /path/to/test.jsonl \
  runs/eval/bon_duet_prm.json \
  8
```

`--score_scheme` must match the checkpoint's training targets:

| Scheme | Plan Target | Step Target |
|---|---|---|
| `v6` | Three classes: 0.0 / 0.5 / 1.0 | Three classes: 0.0 / 0.5 / 1.0 |
| `step01` | Three classes | Binary: 0.0 / 1.0 |
| `full01` | Binary: 0.0 / 1.0 | Binary: 0.0 / 1.0 |

The same evaluator also supports the **scalar** and **skywork** modes for external PRM baselines.

### PRM-Weighted Answer Voting

```bash
bash run_bon_vote.sh \
  ours \
  /path/to/trained-duet-prm \
  runs/eval/trajectories.jsonl \
  /path/to/test.jsonl \
  v6 \
  runs/eval/weighted_vote \
  8
```

### Chain-Level Separation

To measure how well scores distinguish correct from incorrect reasoning chains:

```bash
python run_bench_separation.py \
  --traj runs/eval/trajectories.jsonl \
  --problems /path/to/test.jsonl \
  --mode ours \
  --prm /path/to/trained-duet-prm \
  --dual_score \
  --score_scheme v6 \
  --how mean,min \
  --out runs/eval/separation_report.json
```

The report includes raw separation, Cohen's d, AUC, and problem-level cluster-bootstrap confidence intervals.

### Online Plan Revision and Step Repair

The [online intervention example](online_intervention/README.md) compares four conditions: no intervention, Plan-only, Step-only, and Plan+Step. It records the original policy generations once, reuses their prefixes and tool outputs across matching branches, and requests additional generations only when a branch changes.

A zero plan score permits one new plan proposal per problem. The first zero step score permits one repair attempt per execution. A valid proposal is selected only when its corresponding score increases. The example reports overall mean final-answer accuracy, accepted-replacement coverage, and paired accuracy on the affected trajectories. Eight executions are averaged rather than selected with Best-of-N voting.

The PRM service and policy sampler run in separate processes. Model identifiers, input data, and output locations are command-line arguments; the example includes no machine-specific configuration or archived experimental results. See the module documentation for commands, prompts, and the small synthetic input file.

---

## 📝 Reproducibility Notes

- Keep **M**, **N**, decoding temperatures, and random seeds fixed when comparing PRMs.
- Reuse the same candidate trajectories across selection methods for a fair Best-of-N comparison.
- `--problems` is required for dataset assembly and PRM scoring. It must contain the original questions in the same row order used to generate the trajectories (`prob_idx` is a zero-based row index). Missing questions, empty question text, and invalid indices are rejected before model loading. Majority voting and shard merging do not require this file.
- Match `--score_scheme` to the training target format used by the evaluated checkpoint.
- Use a fresh `OUTPUT_DIR` for every training run.

<!--
## 📄 Paper

Paper link: ARXIV_URL

## 📖 Citation

The BibTeX entry will be added after the paper is publicly available.
-->

---

## ⭐ Acknowledgements

This repository builds on [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory), [vLLM](https://github.com/vllm-project/vllm), the Qwen model family, and the Skywork process-reward-model inference utilities included for baseline evaluation.
