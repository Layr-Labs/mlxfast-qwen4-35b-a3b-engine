#!/usr/bin/env python3
"""Check two fresh sandboxed resident boots against the installed Python reference."""
import argparse
import fcntl
import json
from pathlib import Path
import socket
import subprocess
import time


class Wire:
    def __init__(self, path):
        self.socket = socket.socket(socket.AF_UNIX)
        self.socket.settimeout(300)
        self.socket.connect(path)
        self.file = self.socket.makefile('rwb', buffering=0)
        self.hello = json.loads(self.file.readline())
        self.counter = 0

    def call(self, kind, **kwargs):
        self.counter += 1
        request = dict(id=self.counter, kind=kind, **kwargs)
        self.file.write((json.dumps(request)+'\n').encode())
        line = self.file.readline()
        if not line:
            raise RuntimeError('resident closed the socket')
        reply = json.loads(line)
        if reply.get('ok') is not True or reply.get('id') != self.counter:
            raise RuntimeError(reply)
        return reply

    def close(self):
        self.file.close()
        self.socket.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine-root', required=True)
    parser.add_argument('--parity-dir', required=True)
    parser.add_argument('--boots', type=int, default=2)
    args = parser.parse_args()
    root = Path(args.engine_root)
    out = Path(args.parity_dir)
    run = root / 'tools/resident-up.sh'
    with open('/tmp/mtplx-gpu-exclusive.lock', 'rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for boot in range(1, args.boots+1):
            socket_file = out / f'boot-{boot}.socket-path'
            subprocess.run([str(run), '--boot', '--spec', 'serial', '--draft-len', '0',
                            '--socket-out', str(socket_file)], cwd=root, check=True)
            path = socket_file.read_text().splitlines()[0]
            wire = None
            try:
                wire = Wire(path)
                for i in range(1, 7):
                    ref = json.loads((out/f'pool-{i}.python.json').read_text())
                    prompt = ref['prompt_tokens']
                    tokens, tops = [], []
                    start = time.perf_counter()
                    response = wire.call('correctness_begin', prompt_tokens=prompt)
                    prefill = time.perf_counter()-start
                    decode_start = time.perf_counter()
                    for j in range(129):
                        tokens.append(response['token'])
                        if j < 65:
                            tops.append(response['top_logits'])
                        if j < 128:
                            response = wire.call('correctness_step', token=response['token'])
                    decode = time.perf_counter()-decode_start
                    wire.call('phase_diagnostics')
                    free = wire.call('correctness', prompt_tokens=prompt, steps=129)['tokens']
                    wire.call('phase_diagnostics')
                    doc = dict(prompt_tokens=prompt, tokens=tokens, top_logits=tops,
                               free_run_tokens=free, hello=wire.hello,
                               prefill_seconds=prefill, decode_seconds=decode,
                               python_token_matches=sum(a == b for a, b in zip(tokens, ref['tokens'])))
                    (out/f'pool-{i}.swift-boot-{boot}.json').write_text(json.dumps(doc, indent=2)+'\n')
                    print(f'boot {boot} pool-{i}: Python {doc["python_token_matches"]}/129; free-run {free == tokens}', flush=True)
            finally:
                if wire:
                    wire.close()
                subprocess.run([str(run), '--stop', '--socket', path], cwd=root, check=True)


if __name__ == '__main__':
    main()
