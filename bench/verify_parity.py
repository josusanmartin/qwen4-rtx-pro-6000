#!/usr/bin/env python3
"""
Deterministic Greedy Parity Verification for Qwen4-35B-A3B.
Captures or compares exact token/text output on a fixed set of coding prompts
with temperature=0.0, top_p=1.0, seed=42 so every optimization is verified 100% lossless.
"""

import argparse
import json
import sys
import urllib.request

PROMPTS = [
    {
        "id": "parity_quicksort",
        "max_tokens": 256,
        "messages": [
            {"role": "system", "content": "You are a concise coding assistant."},
            {"role": "user", "content": "Write an in-place Hoare-partition quicksort in C++20 for std::vector<int>."},
        ],
    },
    {
        "id": "parity_bitmask_dp",
        "max_tokens": 256,
        "messages": [
            {"role": "system", "content": "You are a concise coding assistant."},
            {"role": "user", "content": "Write a Python function solving Held-Karp TSP for an NxN distance matrix."},
        ],
    },
    {
        "id": "parity_cuda_reduce",
        "max_tokens": 256,
        "messages": [
            {"role": "system", "content": "You are a concise coding assistant."},
            {"role": "user", "content": "Write a warp-level fp32 sum reduction using __shfl_down_sync in CUDA."},
        ],
    },
]


def query(url: str, model: str, prompt: dict, no_thinking: bool) -> dict:
    payload = {
        "model": model,
        "messages": prompt["messages"],
        "max_tokens": prompt["max_tokens"],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "stream": False,
    }
    if no_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    return {
        "id": prompt["id"],
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "usage": data.get("usage") or {},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--save", default=None, help="Save reference outputs to JSON")
    ap.add_argument("--compare", default=None, help="Compare against reference JSON")
    ap.add_argument("--no-thinking", action="store_true")
    args = ap.parse_args()

    out = [query(args.url, args.model, p, args.no_thinking) for p in PROMPTS]
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"Saved {len(out)} greedy reference outputs to {args.save}")

    if args.compare:
        with open(args.compare, "r", encoding="utf-8") as f:
            ref = json.load(f)
        exact = 0
        for r, c in zip(ref, out):
            same = (r["content"] == c["content"] and r["reasoning"] == c["reasoning"])
            if same:
                exact += 1
                print(f"[PASS] {c['id']}: 100% exact match ({len(c['content'])} chars)")
            else:
                # Find first mismatch index
                a = r["reasoning"] + "\n---\n" + r["content"]
                b = c["reasoning"] + "\n---\n" + c["content"]
                idx = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
                print(f"[DIFF] {c['id']}: first diff at char {idx}/{min(len(a), len(b))}")
                print(f"  REF: {a[max(0,idx-30):idx+60]!r}")
                print(f"  GOT: {b[max(0,idx-30):idx+60]!r}")
        print(f"Parity score: {exact}/{len(out)} exact matches")
        sys.exit(0 if exact == len(out) else 1)


if __name__ == "__main__":
    main()
