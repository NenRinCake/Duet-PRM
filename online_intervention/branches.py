"""Paired PRM branches from original ref trajectories; control calls are immutable."""
import os
os.environ.setdefault('VLLM_USE_V1', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import argparse
import copy
import hashlib
import json
import multiprocessing as mp
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from .common import append, check_config, digest, read_rows, rpc, source_fingerprints, write_json, write_rows

ARMS = ['baseline', 'plan_only', 'step_only', 'plan_and_step']
PLAN_ARMS = {'plan_only', 'plan_and_step'}
STEP_ARMS = {'step_only', 'plan_and_step'}

def parse_plan(text):
    try:
        plan = json.loads(re.search(r'\[.*\]', text, re.S).group())
        assert isinstance(plan, list) and plan and all(isinstance(s, dict)
            and 'id' in s and 'desc' in s and 'action' in s for s in plan)
        return plan
    except Exception:
        return None

def scores(text):
    out = []
    for name in ['plan_score', 'step_score']:
        match = re.search(r'<' + name + r'>\s*(0(?:\.0)?|0\.5|1(?:\.0)?)\s*</' + name + '>', text)
        out.append(float(match[1]) if match else None)
    return out

def verify_pair(pair):
    from verifier import is_correct
    return bool(is_correct(*pair))

def execute_pair(pair):
    import sample_minimal_ref as ref
    return ref.run_code(*pair)

class Policy:
    def __init__(self, model, tp):
        from transformers import AutoTokenizer
        from vllm import LLM
        self.tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        self.llm = LLM(model=model, tensor_parallel_size=tp, max_model_len=16384,
                       gpu_memory_utilization=0.90, trust_remote_code=True, seed=42)
    def render(self, messages, suffix=''):
        if len(messages) == 1 and messages[0]['role'] == 'user':
            return self.render_user(messages[0]['content']) + suffix
        return self.tok.apply_chat_template(messages, tokenize=False,
                 add_generation_prompt=True, enable_thinking=False) + suffix
    @lru_cache(maxsize=2048)
    def render_user(self, user):
        return self.tok.apply_chat_template([{'role': 'user', 'content': user}], tokenize=False,
                 add_generation_prompt=True, enable_thinking=False)
    @lru_cache(maxsize=2048)
    def count(self, prompt):
        return len(self.tok.encode(prompt, add_special_tokens=False))
    def generate(self, requests):
        from vllm import SamplingParams
        results = [None] * len(requests)
        safe, indices = [], []
        for i, request in enumerate(requests):
            count = self.count(request['prompt'])
            if count > 16384 - request['max_tokens'] - 64:
                results[i] = {'text': '', 'generated_tokens': 0, 'prompt_tokens': count,
                              'error': 'branch_context_limit'}
            else:
                safe.append(request)
                indices.append(i)
        params = [SamplingParams(temperature=r['temperature'], top_p=0.95,
                  max_tokens=r['max_tokens'], seed=r['seed'], stop=r['stop'],
                  include_stop_str_in_output=bool(r['stop'])) for r in safe]
        outputs = self.llm.generate([r['prompt'] for r in safe], params, use_tqdm=False) if safe else []
        for i, o in zip(indices, outputs):
            results[i] = {'text': o.outputs[0].text, 'generated_tokens': len(o.outputs[0].token_ids),
                 'prompt_tokens': len(o.prompt_token_ids), 'finish_reason': o.outputs[0].finish_reason}
        return results

class Runner:
    def __init__(self, root, policy, rpc_config):
        import sample_minimal_ref as ref
        from eval_bon import INSTRUCTION_DUAL_VARIANTS, build_input_dual
        self.ref, self.instruction, self.build_input = ref, INSTRUCTION_DUAL_VARIANTS['v6'], build_input_dual
        self.root, self.policy, self.rpc_config = Path(root), policy, rpc_config
        self.original = json.loads((self.root / 'reference_states.json').read_text(encoding='utf-8'))
        self.problems = self.original['problems']
        self.traces = {(t['prob_idx'], t['exec_idx']): t for t in self.original['trajs']}
        self.original_plans = {p['qid']: p['plan'] for p in self.original['plans']}
        self.ref_calls = read_rows(self.root / 'reference_calls.jsonl')
        self.control = {}
        self.plan_calls = {q: [] for q in range(len(self.problems))}
        self.costs = {}
        for i, call in enumerate(self.ref_calls):
            call = dict(call, id='ref_' + str(i), role='policy')
            self.costs[call['id']] = call
            if call['kind'] == 'normal_step':
                self.control[call['qid'], call['exec_idx'], call['round']] = call
            else:
                self.plan_calls[call['qid']].append(call['id'])
        self.cache = {c['id']: c for c in read_rows(self.root / 'branch_calls.jsonl')}
        self.costs.update(self.cache)
        self.events = {e['id']: e for e in read_rows(self.root / 'decisions.jsonl')}
        self.pool = ThreadPoolExecutor(max_workers=32)
        self.replan_template = (Path(__file__).parent / 'replan_prompt.txt').read_text(encoding='utf-8')

    def record(self, event):
        event['id'] = digest(event)
        if event['id'] not in self.events:
            self.events[event['id']] = event
            append(self.root / 'decisions.jsonl', event)

    def request(self, role, requests):
        identities = [digest([role, r]) for r in requests]
        missing = {i: r for i, r in zip(identities, requests) if i not in self.cache}
        if missing:
            values = list(missing.values())
            if role == 'policy':
                outputs = self.policy.generate(values)
            elif role == 'prm':
                outputs = rpc(self.rpc_config, 'score', values)['results']
            else:
                result = list(self.pool.map(execute_pair, [(r['previous'], r['code']) for r in values]))
                outputs = [{'text': text, 'generated_tokens': 0} for text in result]
            assert len(outputs) == len(missing)
            for identity, request, output in zip(missing, values, outputs):
                row = {'id': identity, 'role': role, 'request': request, **output}
                self.cache[identity] = self.costs[identity] = row
                append(self.root / 'branch_calls.jsonl', row)
        return [self.cache[i] for i in identities]

    def policy_request(self, qid, eid, stage, messages, max_tokens, suffix='', plan=False):
        prompt = self.policy.render(messages, suffix)
        return {'qid': qid, 'exec_idx': eid, 'stage': stage, 'prompt': prompt,
                'temperature': 0.8 if plan else 0.6, 'max_tokens': max_tokens,
                'seed': int(digest([42, qid, eid, stage])[:8], 16) % 2147483647,
                'stop': None if plan else ['</step>', '</answer>']}

    def score_request(self, problem, plan, previous=None, current=None):
        if current is None:
            planstr = '\n'.join(f"  {s['id']} ({s.get('action','?')}): {s['desc']}" for s in plan)
            body = (f'Problem:\n{problem}\n\n=== PLAN ===\n{planstr}\n\n=== EXECUTION HISTORY ===\n'
                    '(none; execution has not started)\n=== CURRENT STEP ===\n'
                    '(none; execution has not started)\nAssess plan reliability before execution. '
                    'Step correctness is not yet observable.\nOutput plan_score and step_score for the above.')
        else:
            body = self.build_input(problem, plan, previous, current)
        return {'user': self.instruction + '\n\n' + body}

    def initial(self):
        valid = [q for q, p in self.original_plans.items() if p is not None]
        checked = self.request('prm', [self.score_request(self.problems[q]['problem'], self.original_plans[q]) for q in valid])
        plan_costs = {q: [call['id']] for q, call in zip(valid, checked)}
        old_scores = {q: scores(call['text'])[0] for q, call in zip(valid, checked)}
        zero = [q for q in valid if old_scores[q] == 0]
        generated = self.request('policy', [self.policy_request(q, -1, 'replan', [{'role': 'user',
                    'content': self.replan_template.format(problem=self.problems[q]['problem'],
                    old_plan=json.dumps(self.original_plans[q], ensure_ascii=False))}], 600, plan=True) for q in zero])
        candidates = {q: parse_plan(c['text']) for q, c in zip(zero, generated)}
        for q, c in zip(zero, generated):
            plan_costs[q].append(c['id'])
        newvalid = [q for q in zero if candidates[q] is not None]
        newchecks = self.request('prm', [self.score_request(self.problems[q]['problem'], candidates[q]) for q in newvalid])
        new_scores = {q: scores(c['text'])[0] for q, c in zip(newvalid, newchecks)}
        for q, c in zip(newvalid, newchecks):
            plan_costs[q].append(c['id'])
        selected = dict(self.original_plans)
        for q in zero:
            if new_scores.get(q) is not None and new_scores[q] > old_scores[q]:
                selected[q] = candidates[q]
        for q, old in self.original_plans.items():
            self.record({'type': 'plan', 'qid': q, 'triggered': q in zero,
                'old_score': old_scores.get(q), 'new_score': new_scores.get(q),
                'candidate_valid': candidates.get(q) is not None, 'candidate': candidates.get(q),
                'replaced': selected[q] != old, 'old_plan': old, 'selected_plan': selected[q]})
        states = []
        for t in self.original['trajs']:
            q, e = t['prob_idx'], t['exec_idx']
            for arm in ARMS:
                plan = selected[q] if arm in PLAN_ARMS else self.original_plans[q]
                states.append({'qid': q, 'exec_idx': e, 'arm': arm, 'plan': plan,
                    'history': '', 'steps': [], 'round': 0, 'answer': None,
                    'done': plan is None, 'termination': 'invalid_initial_plan' if plan is None else None,
                    'step_used': False, 'step_replaced': False,
                    'plan_replaced': arm in PLAN_ARMS and selected[q] != self.original_plans[q],
                    'cost_ids': self.plan_calls[q] + (plan_costs.get(q, []) if arm in PLAN_ARMS else [])})
        return states

    def normal_request(self, state):
        q, e, r = state['qid'], state['exec_idx'], state['round']
        user = self.ref.P2_SYSTEM.format(problem=self.problems[q]['problem'],
                                        plan_json=json.dumps(state['plan'], ensure_ascii=False))
        return self.policy_request(q, e, 'normal_' + str(r), [{'role': 'user', 'content': user}],
                                   900, state['history'])

    def candidates(self, states, calls, original=False):
        parsed, pending, requests = [], [], []
        for i, (state, call) in enumerate(zip(states, calls)):
            raw = call['text']
            match = self.ref.ANS_RE.search(raw)
            step = None if match else self.ref.parse_step(raw)
            item = {'raw': raw, 'answer': match[1].strip() if match else None,
                    'step': step, 'call': call['id'], 'generated_tokens': call['generated_tokens']}
            parsed.append(item)
            if step is not None:
                if call['id'].startswith('ref_'):
                    observed = self.traces[state['qid'], state['exec_idx']]['steps'][state['round']]
                    assert step['code'] == observed['code'] and step['raw'] == observed['raw']
                    item['step'] = copy.deepcopy(observed)
                else:
                    pending.append(i)
                    requests.append({'qid': state['qid'], 'exec_idx': state['exec_idx'],
                                     'previous': [s['code'] for s in state['steps']], 'code': step['code']})
        outputs = self.request('execution', requests)
        for i, call in zip(pending, outputs):
            parsed[i]['step']['exec'] = call['text']
            parsed[i]['execution_call'] = call['id']
        return parsed

    @staticmethod
    def commit(state, candidate):
        state['round'] += 1
        if candidate['answer'] is not None:
            state['answer'] = candidate['answer']
            state['done'], state['termination'] = True, 'answer'
            state['history'] += candidate['raw']
        elif candidate['step'] is not None:
            step = copy.deepcopy(candidate['step'])
            state['steps'].append(step)
            state['history'] += step['raw'] + f"\n<output>\n{step['exec']}\n</output>\n"
        else:
            state['history'] += candidate['raw']
            state['done'], state['termination'] = True, 'format_error'

    def run(self):
        ckpt = self.root / 'branch_checkpoint.json'
        states = json.loads(ckpt.read_text(encoding='utf-8')) if ckpt.exists() else self.initial()
        write_json(ckpt, states)
        while True:
            active, reqs = [], []
            for state in states:
                if state['done']:
                    continue
                if state['round'] >= 15:
                    state.update(done=True, termination='step_budget')
                    continue
                request = self.normal_request(state)
                if self.policy.count(request['prompt']) > 16384 - 900 - 64:
                    state.update(done=True, termination='context_limit')
                    continue
                active.append(state)
                reqs.append(request)
            if not active:
                break
            calls, fresh, fresh_indices = [None] * len(active), [], []
            for i, (state, req) in enumerate(zip(active, reqs)):
                old = self.control.get((state['qid'], state['exec_idx'], state['round']))
                if old and old['prompt_hash'] == digest(req['prompt']):
                    calls[i] = old
                else:
                    assert state['arm'] != 'baseline', 'Original baseline prompt diverged'
                    fresh.append(req)
                    fresh_indices.append(i)
            for i, call in zip(fresh_indices, self.request('policy', fresh)):
                calls[i] = call
            for state, call in zip(active, calls):
                state['cost_ids'].append(call['id'])
            old = self.candidates(active, calls)
            eligible = [i for i, state in enumerate(active) if state['arm'] in STEP_ARMS
                        and not state['step_used'] and old[i]['step'] is not None]
            checked = self.request('prm', [self.score_request(self.problems[active[i]['qid']]['problem'],
                      active[i]['plan'], active[i]['steps'], old[i]['step']) for i in eligible])
            triggered = []
            for i, call in zip(eligible, checked):
                state = active[i]
                val = scores(call['text'])[1]
                state['cost_ids'].append(call['id'])
                self.record({'type': 'step_score', 'qid': state['qid'], 'exec_idx': state['exec_idx'],
                             'arm': state['arm'], 'round': state['round'], 'score': val, 'call': call['id']})
                if val == 0:
                    state['step_used'] = True
                    triggered.append(i)
            retries = []
            for i in triggered:
                state = active[i]
                user = self.ref.P2_SYSTEM.format(problem=self.problems[state['qid']]['problem'],
                               plan_json=json.dumps(state['plan'], ensure_ascii=False))
                feedback = ('PRM returned step_score=0. Independently check the mathematics and plan alignment.\n'
                            'Rejected candidate (not committed):\n' + old[i]['raw'] +
                            '\nObserved candidate output:\n' + old[i]['step']['exec'] +
                            '\nRegenerate only this step once, in the required <step> format. Fix the actual cause; '
                            'do not just paraphrase the thought or repeat the same code. Preserve existing variable '
                            'meanings and types so later plan stages can use them. Check calculations and print the '
                            'relevant result. Follow the plan; explicitly declare any necessary deviation.')
                messages = [{'role': 'user', 'content': user}]
                if state['history']:
                    messages.append({'role': 'assistant', 'content': state['history']})
                messages.append({'role': 'user', 'content': feedback})
                retries.append(self.policy_request(state['qid'], state['exec_idx'],
                               'repair_' + str(state['round']), messages, 900))
            retrycalls = self.request('policy', retries)
            new = self.candidates([active[i] for i in triggered], retrycalls)
            valid = [j for j, c in enumerate(new) if c['step'] is not None]
            checks = self.request('prm', [self.score_request(self.problems[active[triggered[j]]['qid']]['problem'],
                     active[triggered[j]]['plan'], active[triggered[j]]['steps'], new[j]['step']) for j in valid])
            newscore = {j: scores(c['text'])[1] for j, c in zip(valid, checks)}
            newids = {j: c['id'] for j, c in zip(valid, checks)}
            chosen = list(old)
            for j, i in enumerate(triggered):
                state = active[i]
                state['cost_ids'].append(retrycalls[j]['id'])
                if j in newids:
                    state['cost_ids'].append(newids[j])
                accepted = newscore.get(j) is not None and newscore[j] > 0
                if accepted:
                    chosen[i] = new[j]
                    state['step_replaced'] = True
                self.record({'type': 'step_retry', 'qid': state['qid'], 'exec_idx': state['exec_idx'],
                             'arm': state['arm'], 'round': state['round'], 'old_score': 0,
                             'new_score': newscore.get(j), 'accepted': accepted,
                             'old_call': old[i]['call'], 'new_call': new[j]['call'],
                             'selected_call': chosen[i]['call']})
            for state, candidate in zip(active, chosen):
                self.commit(state, candidate)
            write_json(ckpt, states)
            progress = {'time': time.time(), 'done': sum(s['done'] for s in states), 'n': len(states),
                        'round': max(s['round'] for s in states), 'calls': dict(Counter(c['role'] for c in self.cache.values()))}
            write_json(self.root / 'branch_progress.json', progress)
            print('BRANCH_PROGRESS', json.dumps(progress), flush=True)
        write_json(ckpt, states)
        self.pool.shutdown()
        self.audit(states)
        return self.materialize(states)

    def audit(self, states):
        index = {(s['qid'], s['exec_idx'], s['arm']): s for s in states}
        assert len(index) == len(states) == 4 * len(self.traces)
        for (q, e), original in self.traces.items():
            base = index[q, e, 'baseline']
            assert base['history'] == original['assistant'], (q, e, 'history mismatch')
            assert base['steps'] == original['steps'] and base['answer'] == original['answer']
            assert not base['step_used'] and not base['plan_replaced']
            for arm in ARMS:
                state = index[q, e, arm]
                if not state['plan_replaced'] and not state['step_replaced']:
                    assert state['history'] == base['history'] and state['answer'] == base['answer']
            plan = index[q, e, 'plan_only']
            both = index[q, e, 'plan_and_step']
            assert both['plan'] == plan['plan']
            if not both['step_replaced']:
                assert both['history'] == plan['history']
        counts = Counter((v['qid'], v['exec_idx'], v['arm']) for v in self.events.values() if v['type'] == 'step_retry')
        assert all(n == 1 for n in counts.values())
        assert all(arm in STEP_ARMS for _, _, arm in counts)
        write_json(self.root / 'integrity.json', {'passed': True, 'baseline_exactly_matches_original_ref': True,
                   'baseline_chains': len(self.traces), 'four_arm_results': len(states),
                   'unchanged_branches_exactly_match_control': True, 'max_step_retries_per_chain': 1})

    def materialize(self, states):
        gold = {q: p['answer'] for q, p in enumerate(self.problems)}
        known = {}
        for trajectory in self.traces.values():
            if trajectory['answer'] is None:
                continue
            key = (trajectory['answer'], gold[trajectory['prob_idx']])
            value = bool(trajectory['correct'])
            if key in known and known[key] != value:
                raise RuntimeError('Frozen reference has conflicting verdicts for the same answer pair')
            known[key] = value
        new = list({(s['answer'], gold[s['qid']]) for s in states if s['answer'] is not None} - set(known))
        with ProcessPoolExecutor(max_workers=32, mp_context=mp.get_context('spawn')) as pool:
            known.update(zip(new, pool.map(verify_pair, new)))
        result = []
        for state in states:
            row = dict(state, correct=known.get((state['answer'], gold[state['qid']]), False))
            original = self.traces[state['qid'], state['exec_idx']]
            if state['history'] == original['assistant'] and state['answer'] == original['answer']:
                row['correct'] = bool(original['correct'])
            if state['arm'] == 'baseline':
                assert row['correct'] == bool(original['correct'])
            calls = [self.costs[i] for i in state['cost_ids']]
            row['policy_tokens'] = sum(c['generated_tokens'] for c in calls if c['role'] == 'policy')
            row['prm_tokens'] = sum(c['generated_tokens'] for c in calls if c['role'] == 'prm')
            row['prm_calls'] = sum(c['role'] == 'prm' for c in calls)
            result.append(row)
        write_rows(self.root / 'results.jsonl', result)
        write_json(self.root / 'BRANCH_COMPLETE.json', {'time': time.time(), 'n_results': len(result)})
        return result

def summarize(root):
    import numpy as np
    root = Path(root)
    if not (root / 'BRANCH_COMPLETE.json').exists():
        raise RuntimeError('Complete branch generation before summarizing the run')
    data, events = read_rows(root / 'results.jsonl'), read_rows(root / 'decisions.jsonl')
    keys = {(r['qid'], r['exec_idx'], r['arm']) for r in data}
    pairs = {(q, e) for q, e, arm in keys if arm == 'baseline'}
    expected = {(q, e, arm) for q, e in pairs for arm in ARMS}
    if not pairs or len(keys) != len(data) or keys != expected:
        raise RuntimeError('Results must contain exactly one paired record for every condition')
    ids = sorted({r['qid'] for r in data})
    report, arrays = {}, {}
    for arm in ARMS:
        rows = [r for r in data if r['arm'] == arm]
        arrays[arm] = np.array([np.mean([r['correct'] for r in rows if r['qid'] == q]) for q in ids])
        report[arm] = {'n_chains': len(rows), 'correct': sum(r['correct'] for r in rows),
            'accuracy_pct': float(arrays[arm].mean() * 100),
            'plan_replaced_chains': sum(r['plan_replaced'] for r in rows),
            'step_triggered': sum(r['step_used'] for r in rows), 'step_replaced': sum(r['step_replaced'] for r in rows),
            'mean_policy_tokens': float(np.mean([r['policy_tokens'] for r in rows])),
            'mean_prm_tokens': float(np.mean([r['prm_tokens'] for r in rows])),
            'mean_prm_calls': float(np.mean([r['prm_calls'] for r in rows])),
            'termination': dict(Counter(r['termination'] for r in rows))}
    rng = np.random.default_rng(42)
    bootstrap = {arm: [] for arm in ARMS}
    for _ in range(10):
        samples = rng.integers(0, len(ids), (1000, len(ids)))
        for arm in ARMS:
            delta = arrays[arm] - arrays['baseline']
            bootstrap[arm].extend((delta[samples].mean(axis=1) * 100).tolist())
    index = {(r['qid'], r['exec_idx'], r['arm']): r for r in data}
    for arm in ARMS:
        delta = arrays[arm] - arrays['baseline']
        report[arm]['delta_pp'] = float(delta.mean() * 100)
        report[arm]['clustered_delta_ci_pp'] = np.quantile(bootstrap[arm], [.025, .975]).tolist()
        pairs = [(index[q, e, 'baseline']['correct'], r['correct']) for (q, e, a), r in index.items() if a == arm]
        report[arm]['rescued_chains'] = sum(not a and b for a, b in pairs)
        report[arm]['degraded_chains'] = sum(a and not b for a, b in pairs)
        accepted = [r for r in data if r['arm'] == arm and (r['plan_replaced'] or r['step_replaced'])]
        count = len(accepted)
        before = sum(index[r['qid'], r['exec_idx'], 'baseline']['correct'] for r in accepted)
        after = sum(r['correct'] for r in accepted)
        report[arm]['accepted_subset'] = {
            'accepted_chains': count, 'coverage_pct': 100 * count / report[arm]['n_chains'],
            'original_correct': before, 'intervened_correct': after,
            'original_accuracy_pct': 100 * before / count if count else None,
            'intervened_accuracy_pct': 100 * after / count if count else None,
            'gain_pp': 100 * (after - before) / count if count else None,
        }
    plans = [e for e in events if e['type'] == 'plan']
    plan_stats = {'n_questions': len(plans), 'initial_score_counts': dict(Counter(str(e['old_score']) for e in plans)),
                  'triggered': sum(e['triggered'] for e in plans), 'replaced': sum(e['replaced'] for e in plans),
                  'retry_score_counts': dict(Counter(str(e['new_score']) for e in plans if e['triggered']))}
    output = {'groups': report, 'plan_stats': plan_stats,
              'integrity': json.loads((root / 'integrity.json').read_text()),
              'statistics': 'Question-clustered paired bootstrap, 10000 resamples; executions of a problem share a plan.',
              'conditional_metrics': 'Each accepted subset uses its own paired baseline trajectories; Plan+Step counts the union once.'}
    write_json(root / 'summary.json', output)
    print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)
    return output

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--rpc-config', help='Local PRM connection file created by prm_server')
    ap.add_argument('--policy', default='Qwen/Qwen3-4B', help='Policy model identifier or local checkpoint')
    ap.add_argument('--tp', type=int, default=1)
    ap.add_argument('--summarize', action='store_true')
    args = ap.parse_args()
    if args.summarize:
        summarize(args.out)
        return
    if not args.rpc_config:
        ap.error('--rpc-config is required for branch generation')
    if args.tp < 1:
        ap.error('--tp must be positive')
    root = Path(args.out)
    if not (root / 'REFERENCE_COMPLETE.json').exists():
        ap.error('Generate and complete the reference first, using record_reference')
    rpc_config = json.loads(Path(args.rpc_config).read_text(encoding='utf-8'))
    if rpc_config.get('host') != '127.0.0.1':
        ap.error('This example supports a local loopback PRM service only')
    reference_config = json.loads((root / 'reference_run_config.json').read_text(encoding='utf-8'))
    if reference_config['policy'] != args.policy or reference_config['tensor_parallel_size'] != args.tp:
        ap.error('Policy model and tensor-parallel size must match the frozen reference')
    config = {'policy': args.policy, 'tp': args.tp, 'policy_context': 16384,
              'prm_model': rpc_config['model'],
              'reference_sha256': hashlib.sha256((root / 'reference_states.json').read_bytes()).hexdigest(),
              'reference_calls_sha256': hashlib.sha256((root / 'reference_calls.jsonl').read_bytes()).hexdigest(),
              'source_sha256': source_fingerprints(['online_intervention/branches.py',
                  'online_intervention/common.py', 'sample_minimal_ref.py', 'verifier.py',
                  'eval_bon.py', 'online_intervention/replan_prompt.txt',
                  'online_intervention/prm_server.py'])}
    check_config(root / 'branch_run_config.json', config)
    if not (root / 'BRANCH_COMPLETE.json').exists():
        status = rpc(rpc_config, 'ping')
        expected_server = source_fingerprints(['online_intervention/prm_server.py', 'online_intervention/common.py'])
        if (not status.get('ready') or status.get('model') != rpc_config['model']
                or status.get('server_source_sha256') != expected_server):
            ap.error('PRM service identity or source changed; restart it with the current code and connection file')
        policy = Policy(args.policy, args.tp)
        runner = Runner(root, policy, rpc_config)
        runner.run()
    summarize(root)

if __name__ == '__main__':
    main()
