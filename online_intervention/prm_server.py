"""Serve a frozen PRM to the local paired-branch controller."""
import os

os.environ.setdefault('VLLM_USE_V1', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import argparse
import hmac
import json
import secrets
import socket
import traceback
from pathlib import Path

from .common import receive, rpc, send, source_fingerprints


def save_connection(path, config):
    """Keep the generated local connection secret out of normal log output."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.chmod(temporary, 0o600)
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            json.dump(config, stream, indent=2)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='Generated local connection file; never commit it')
    parser.add_argument('--model', help='DUET-PRM checkpoint identifier or local checkpoint')
    parser.add_argument('--gpu', help='Optional CUDA_VISIBLE_DEVICES selection for this process')
    parser.add_argument('--port', type=int, default=28941)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--ping', action='store_true', help='Check the service without loading a model')
    actions.add_argument('--stop', action='store_true', help='Stop the service without loading another model')
    args = parser.parse_args()
    if args.ping or args.stop:
        config = json.loads(Path(args.config).read_text(encoding='utf-8'))
        if config.get('host') != '127.0.0.1':
            parser.error('This example supports local loopback connections only')
        response = rpc(config, 'ping' if args.ping else 'stop')
        print(json.dumps(response))
        return
    if not args.model:
        parser.error('--model is required when starting the PRM service')
    if not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535')
    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    # Bind before allocating GPU memory, so an occupied port fails immediately.
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(('127.0.0.1', args.port))
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        model = LLM(model=args.model, tensor_parallel_size=1, max_model_len=16384,
                    gpu_memory_utilization=0.88, trust_remote_code=True, seed=42,
                    disable_log_stats=True)
        config = {'host': '127.0.0.1', 'port': args.port,
                  'auth': secrets.token_hex(32), 'model': args.model,
                  'server_source_sha256': source_fingerprints([
                      'online_intervention/prm_server.py', 'online_intervention/common.py'])}
        listener.listen(4)
        save_connection(args.config, config)
        print('PRM_READY', flush=True)
        stopping = False
        while not stopping:
            connection, _ = listener.accept()
            with connection:
                connection.settimeout(1800)
                try:
                    request = receive(connection)
                    supplied = request.get('auth')
                    if not isinstance(supplied, str) or not hmac.compare_digest(supplied, config['auth']):
                        raise ValueError('Authentication failed')
                    operation = request.get('op')
                    if operation == 'ping':
                        send(connection, {'ready': True, 'model': config['model'],
                                          'server_source_sha256': config['server_source_sha256']})
                        continue
                    if operation == 'stop':
                        send(connection, {'stopped': True})
                        stopping = True
                        continue
                    if operation != 'score':
                        raise ValueError('Unknown RPC operation')
                    items = request['requests']
                    results = [None] * len(items)
                    prompts, parameters, indices = [], [], []
                    for index, item in enumerate(items):
                        prompt = tokenizer.apply_chat_template(
                            [{'role': 'user', 'content': item['user']}],
                            tokenize=False, add_generation_prompt=True, enable_thinking=False)
                        count = len(tokenizer.encode(prompt, add_special_tokens=False))
                        if count > 16384 - 80 - 64:
                            results[index] = {'text': '', 'error': 'prm_context_limit',
                                              'generated_tokens': 0, 'prompt_tokens': count}
                            continue
                        indices.append(index)
                        prompts.append(prompt)
                        parameters.append(SamplingParams(temperature=0, top_p=1, max_tokens=80, seed=42))
                    if prompts:
                        outputs = model.generate(prompts, parameters, use_tqdm=False)
                        for index, output in zip(indices, outputs):
                            results[index] = {'text': output.outputs[0].text,
                                              'generated_tokens': len(output.outputs[0].token_ids),
                                              'prompt_tokens': len(output.prompt_token_ids)}
                    send(connection, {'results': results})
                except Exception:
                    # A failing batch is not converted to a zero reward.
                    send(connection, {'error': traceback.format_exc()})


if __name__ == '__main__':
    main()
