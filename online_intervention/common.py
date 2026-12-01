import hashlib
import json
import socket
import struct
from pathlib import Path

def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)

def read_rows(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]

def write_rows(path, values):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(''.join(json.dumps(v, ensure_ascii=False) + '\n' for v in values), encoding='utf-8')
    tmp.replace(path)

def append(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + '\n')
        stream.flush()

def send(sock, value):
    data = json.dumps(value, ensure_ascii=False).encode()
    sock.sendall(struct.pack('!Q', len(data)) + data)

def receive(sock):
    def exact(n):
        chunks = []
        while n:
            chunk = sock.recv(min(n, 1048576))
            if not chunk:
                raise EOFError('RPC peer closed')
            chunks.append(chunk)
            n -= len(chunk)
        return b''.join(chunks)
    size = struct.unpack('!Q', exact(8))[0]
    if size > 512 * 1024 * 1024:
        raise ValueError('RPC payload too large')
    return json.loads(exact(size))

def rpc(config, operation, requests=None):
    with socket.create_connection((config['host'], config['port']), timeout=30) as sock:
        sock.settimeout(1800)
        send(sock, {'auth': config['auth'], 'op': operation, 'requests': requests})
        result = receive(sock)
    if 'error' in result:
        raise RuntimeError(result['error'])
    return result


def source_fingerprints(names):
    """Hash source inputs using repository-relative names in the manifest."""
    repository = Path(__file__).resolve().parents[1]
    return {name: hashlib.sha256((repository / name).read_bytes()).hexdigest()
            for name in names}


def check_config(path, value):
    """Refuse to reuse cached generations under a different configuration."""
    path = Path(path)
    if path.exists():
        previous = json.loads(path.read_text(encoding='utf-8'))
        if previous != value:
            raise RuntimeError('Resume configuration or source changed; use a fresh output directory')
    else:
        write_json(path, value)
