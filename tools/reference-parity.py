#!/usr/bin/env python3
"""Capture the installed oMLX reference on the staged checkpoint. No downloads."""
import argparse
import json
from pathlib import Path
import time

PROMPTS = [
    'Write a Python function that returns the sum of all even integers in a list. Include a short example.\n\ndef sum_even(values):\n',
    'Explain why the sky looks blue in three short sentences.\n\nThe sky looks blue because',
    'Write a Python function to merge two sorted lists without changing the inputs.\n\ndef merge_sorted(left, right):\n',
    'Give a short explanation of a binary search tree, with one example.\n\nA binary search tree',
    'Write a Python function that counts words in a string.\n\ndef count_words(text):\n',
    'Explain the difference between a list and a dictionary in Python.\n\nA list',
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    import mlx.core as mx
    from omlx.utils.model_loading import load_text_model
    model, tokenizer = load_text_model(args.weights)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    corpus = tokenizer.encode('This is reference context for a text generation test. Preserve the meaning of the final request. ', add_special_tokens=False)
    for i, text in enumerate(PROMPTS, 1):
        tail = tokenizer.encode(text, add_special_tokens=False)
        ids = (corpus * (512 // len(corpus) + 1))[:512-len(tail)] + tail
        assert len(ids) == 512
        cache = model.make_cache()
        tokens, tops = [], []
        t0 = time.perf_counter()
        logits = model(mx.array([ids]), cache=cache)[:, -1, :]
        mx.eval(logits)
        prefill = time.perf_counter() - t0
        decode_start = time.perf_counter()
        for j in range(129):
            row = logits[0].astype(mx.float32)
            token = int(mx.argmax(row).item())
            tokens.append(token)
            if j < 65:
                top = mx.argsort(-row)[:8].tolist()
                tops.append([{'token': int(t), 'logit': float(row[t].item())} for t in top])
            if j < 128:
                logits = model(mx.array([[token]]), cache=cache)[:, -1, :]
                mx.eval([logits] + [s for c in cache for s in c.state])
        doc = {'prompt_tokens': ids, 'tokens': tokens, 'top_logits': tops,
               'prefill_seconds': prefill, 'decode_seconds': time.perf_counter()-decode_start,
               'text': tokenizer.decode(tokens), 'runtime': 'installed oMLX', 'prompt_text': text}
        (out / f'pool-{i}.python.json').write_text(json.dumps(doc, indent=2)+'\n')
        print(f'pool-{i}: captured {len(tokens)} tokens', flush=True)
        del cache
        mx.clear_cache()


if __name__ == '__main__':
    main()
