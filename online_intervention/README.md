# Online Plan and Step Intervention

This example evaluates four paired conditions: `baseline`, `plan_only`,
`step_only`, and `plan_and_step`. It reuses the repository's reference sampler,
DUET scoring instruction, execution format, and answer verifier.

## Protocol

- Retain one original plan per problem and sample eight executions by default.
- Freeze the original policy responses and observed tool outputs. Reuse them
  whenever a branch has an identical prompt.
- A predicted plan score of `0` allows one replan per problem. Plan-only and
  Plan+Step share the proposal and selected plan across their executions.
- The first predicted step score of `0` allows one repair per trajectory. This
  opportunity is consumed even if the proposal is rejected.
- Accept only a parsable proposal with a strictly higher corresponding score.
  A new score of either `0.5` or `1` can replace `0`; ties or missing scores retain
  the original candidate.
- Score a step after executing its code and before committing it. Subsequent
  steps replay only the selected code history.
- Continue for at most 15 normal generation rounds, including the final-answer
  round. Replan and repair proposals are additional model calls.

Planning/replanning uses temperature `0.8`, top-p `0.95`, and at most 600 output
tokens. Execution/repair uses temperature `0.6`, top-p `0.95`, and at most 900
tokens. The PRM uses greedy decoding with at most 80 tokens. Both model context
limits are 16,384 tokens; code execution has a 15-second timeout.

The public parser explicitly rejects empty or non-object plan proposals before
scoring. This adds a malformed-proposal guard to the archived controller while
keeping its score thresholds and retry budgets.

## Requirements

Use the repository's construction/evaluation environment and run commands from
the repository root. The example requires a CUDA/vLLM environment and a trained
**generative DUET-PRM** checkpoint producing the two score tags. Set `PRM_MODEL`
to that checkpoint's identifier or local location before starting the service.

Input is JSONL with one object per line, without blank lines. The canonical
fields are `problem` and `answer`; the reference sampler also supports its
existing benchmark field aliases. The bundled two-problem input is a synthetic
usage example, not a benchmark result.

```bash
export VLLM_USE_V1=0
export POLICY_MODEL=Qwen/Qwen3-4B
: "${PRM_MODEL:?Set PRM_MODEL to your trained DUET-PRM checkpoint}"
```

## 1. Generate the Frozen Reference

This process finishes before branch generation, releasing the policy GPU.

```bash
CUDA_VISIBLE_DEVICES=0 python -m online_intervention.record_reference \
  --policy "$POLICY_MODEL" \
  --data online_intervention/example_problems.jsonl \
  --out runs/online_demo \
  --executions 8 --tp 1
```

`--n` optionally selects the first records. Omitting it selects all input records.
The original sampler's plan-format retries are shared by all four conditions.
The recorder requires the project verifier; it does not use fallback grading.

## 2. Start the PRM Service

Run this foreground command in a separate terminal on a different GPU:

```bash
CUDA_VISIBLE_DEVICES=1 python -m online_intervention.prm_server \
  --model "$PRM_MODEL" \
  --config runs/online_demo/prm_connection.json
```

Wait for `PRM_READY`. The service listens on loopback only, generates a local
authentication token, and writes a connection file with restrictive permissions.
The connection file is runtime state and must not be committed or shared.

## 3. Generate the Paired Branches

In another terminal, use the same policy identifier and tensor-parallel size as
the frozen reference:

```bash
CUDA_VISIBLE_DEVICES=0 python -m online_intervention.branches \
  --policy "$POLICY_MODEL" --tp 1 \
  --out runs/online_demo \
  --rpc-config runs/online_demo/prm_connection.json
```

All active conditions advance together. Identical additional requests and seeds
are cached. Additional policy seeds are derived from seed `42`, the problem and
execution indices, and generation stage. The controller verifies that unchanged
branches exactly match their original reference trajectories.

To stop the PRM service after completion:

```bash
python -m online_intervention.prm_server \
  --config runs/online_demo/prm_connection.json --stop
```

## Outputs and Metrics

- `reference_states.json` and `reference_calls.jsonl`: frozen original paths and
  model calls.
- `branch_calls.jsonl` and `decisions.jsonl`: additional requests, scores, and
  acceptance decisions.
- `results.jsonl`: one record per problem, execution, and condition.
- `integrity.json`: pairing and unchanged-prefix checks.
- `summary.json`: overall accuracy and paired gains, rescued/degraded chains,
  intervention counts, and accepted-subset metrics.

Overall accuracy uses every sampled execution, including failed or missing
answers as incorrect. It is mean single-execution accuracy; no Best-of-N answer
selection is performed. Confidence intervals for overall paired gains resample
problems together with all their executions and conditions.

Each `accepted_subset` reports coverage among all trajectories, original and
intervened accuracy on those same paired trajectories, and gain in percentage
points. Plan+Step uses the union of accepted plan and step replacements and
counts each trajectory once. Each intervention condition defines its own subset.

Summaries can be regenerated without loading models:

```bash
python -m online_intervention.branches --out runs/online_demo --summarize
```

## Resume and Reproduction

An interrupted branch run can resume with the same command. Configuration,
dataset, source, frozen-reference, and PRM-service checks prevent reusing cached
calls under a different setup. An interrupted **reference** run requires a fresh
output directory so the original random draws are preserved.

Model checks use the supplied model identifiers. Replacing weights at the same
location or changing the revision behind the same model identifier is not
detected: use a fresh output directory after any checkpoint change. Reproducing
a particular experiment also requires its original checkpoints, input data,
inference engine version, and complete configuration. Generated run files and
private model files belong outside the committed example.
