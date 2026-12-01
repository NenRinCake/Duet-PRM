"""Run an unchanged ref main(), recording its original calls without resampling."""
import os
os.environ.setdefault('VLLM_USE_V1', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import argparse
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path
from .common import append, check_config, digest, source_fingerprints, write_json

ACTOR = None


def validate_input(path, limit):
    """Check supported reference fields before loading the policy model."""
    rows = []
    with Path(path).open(encoding='utf-8') as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                raise ValueError(f'Blank JSONL line {line_number}; remove blank lines before generation')
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'JSONL record {line_number} must be an object')
            rows.append(row)
    if limit < 1 or limit > len(rows):
        raise ValueError('--n must select at least one and at most the available records')
    for index, row in enumerate(rows[:limit], 1):
        problem = row.get('problem')
        if 'problem' not in row:
            problem = next((row[key] for key in ('question', 'query', 'prompt', 'input')
                            if row.get(key) is not None), None)
        if not isinstance(problem, str) or not problem.strip():
            raise ValueError(f'Record {index} needs a nonempty problem or question field')
        if 'answer' in row:
            answer = row['answer']
        else:
            keys = ('final_answer', 'gt_answer', 'gt', 'target', 'answer_text', 'solution', 'label')
            present = [key for key in keys if row.get(key) is not None]
            if not present:
                raise ValueError(f'Record {index} needs a reference answer field')
            answer = row[present[0]]
        if isinstance(answer, list):
            if not answer:
                raise ValueError(f'Record {index} has an empty answer list')
            answer = answer[0]
        if isinstance(answer, (list, dict)):
            raise ValueError(f'Record {index} needs a scalar reference answer')


def run_reference(args):
    global ACTOR
    import vllm
    import sample_minimal_ref as ref
    validate_input(args.data, args.n)
    if not ref.HAVE_VERIFIER:
        raise RuntimeError('The project verifier and its dependencies are required; no fallback grading is used')
    real_llm = vllm.LLM
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = {'policy': args.policy, 'n_questions': args.n, 'executions': args.executions,
              'tensor_parallel_size': args.tp, 'seed': 42,
              'dataset_sha256': hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
              'source_sha256': source_fingerprints(['sample_minimal_ref.py', 'verifier.py',
                  'online_intervention/record_reference.py', 'online_intervention/common.py'])}
    check_config(out / 'reference_run_config.json', config)
    if (out / 'REFERENCE_COMPLETE.json').exists():
        return json.loads((out / 'reference_states.json').read_text(encoding='utf-8'))
    if (out / 'reference_calls.jsonl').exists():
        raise RuntimeError('Incomplete original reference run: rerun in a fresh directory; do not skip original RNG draws')

    class RecordingLLM:
        def __init__(self, *a, **kw):
            global ACTOR
            ACTOR = self
            self.llm = real_llm(*a, **kw)
            self.frame = None
        def generate(self, prompts, sampling_params, *a, **kw):
            caller = inspect.currentframe().f_back
            assert caller.f_code.co_name == 'main'
            self.frame = caller
            state = caller.f_locals
            plan_call = sampling_params.max_tokens == 600 and not sampling_params.stop
            if plan_call:
                identities = [{'qid': q, 'plan_idx': p, 'kind': 'initial_plan',
                               'attempt': state['attempt']} for q, p in state['need']]
            else:
                identities = [{'qid': t['prob_idx'], 'plan_idx': t['plan_idx'],
                               'exec_idx': t['exec_idx'], 'kind': 'normal_step',
                               'round': state['rnd']} for t in state['active']]
            assert len(identities) == len(prompts)
            generated = self.llm.generate(prompts, sampling_params, *a, **kw)
            for identity, prompt, result in zip(identities, prompts, generated):
                append(out / 'reference_calls.jsonl', dict(identity, prompt_hash=digest(prompt),
                       prompt_tokens=len(result.prompt_token_ids), text=result.outputs[0].text,
                       generated_tokens=len(result.outputs[0].token_ids),
                       finish_reason=result.outputs[0].finish_reason,
                       sampling_repr=repr(sampling_params)))
            write_json(out / 'reference_progress.json', {'kind': 'plan' if plan_call else 'execution',
                       'round': state.get('rnd'), 'n_requests': len(prompts), 'time': time.time()})
            return generated

    vllm.LLM = RecordingLLM
    previous_argv = sys.argv
    try:
        sys.argv = ['sample_minimal_ref.py', '--model', args.policy, '--problems', args.data,
                    '--out', str(out / 'original_ref'), '--n_problems', str(args.n),
                    '--M', '1', '--N', str(args.executions), '--max_steps', '15', '--tp', str(args.tp),
                    '--max_model_len', '16384', '--plan_temp', '0.8', '--exec_temp', '0.6',
                    '--top_p', '0.95', '--seed', '42', '--workers', '32']
        write_json(out / 'reference_argv.json', sys.argv)
        ref.main()
        frame = ACTOR.frame.f_locals
        captured = {'trajs': frame['trajs'], 'problems': frame['problems'],
                    'plans': [{'qid': q, 'plan_idx': p, 'plan': plan}
                              for (q, p), plan in frame['plans'].items()]}
        assert len(captured['trajs']) == args.n * args.executions
        write_json(out / 'reference_states.json', captured)
        write_json(out / 'REFERENCE_COMPLETE.json', {'n_questions': args.n,
                   'n_chains': len(captured['trajs']),
                   'correct': sum(bool(t['correct']) for t in captured['trajs']), 'time': time.time()})
        return captured
    finally:
        vllm.LLM = real_llm
        sys.argv = previous_argv

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--policy', default='Qwen/Qwen3-4B', help='Policy model identifier or local checkpoint')
    ap.add_argument('--n', type=int, help='Number of input records; defaults to all nonempty JSONL lines')
    ap.add_argument('--executions', type=int, default=8)
    ap.add_argument('--tp', type=int, default=1)
    args = ap.parse_args()
    if args.n is None:
        with Path(args.data).open(encoding='utf-8') as source:
            args.n = sum(bool(line.strip()) for line in source)
    if args.n < 1 or args.executions < 1 or args.tp < 1:
        ap.error('--n, --executions, and --tp must be positive')
    run_reference(args)

if __name__ == '__main__':
    main()
