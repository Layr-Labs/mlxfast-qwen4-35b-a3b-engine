#!/usr/bin/env python3
"""Compare stored native/reference tensors; import MLX only in the reference venv."""
import argparse
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('python_directory')
p.add_argument('swift_directory')
a=p.parse_args()
import mlx.core as mx
for name in ['embed']+[f'visit-{i}' for i in range(48)]+['loop-message','loop-q-input','loop-k-input','loop-v-input','loop-attention','loop-residual','loop-mlp','loop-projected-q','loop-projected-k','loop-projected-v','loop-rel','loop-gate','loop-sink','loop-raw-k','loop-raw-v','logits']:
 ref=mx.load(str(Path(a.python_directory)/(name+'.safetensors')))['value'].astype(mx.float32)
 swift=mx.load(str(Path(a.swift_directory)/(name+'.safetensors')))['value'].astype(mx.float32)
 finite=mx.isfinite(ref) & mx.isfinite(swift)
 delta=mx.where(finite,mx.abs(ref-swift),mx.array(0))
 print(name,'max',float(mx.max(delta).item()),'mean',float(mx.mean(delta).item()),
       'mismatch',int(mx.sum(ref != swift).item()),flush=True)
