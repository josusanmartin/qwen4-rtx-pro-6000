#!/usr/bin/env python3
"""Separate IDE coding & verbatim file-edit throughput benchmark (enable_thinking=False).
Does NOT modify the frozen bench/bench_coding.py harness; reported separately to measure
non-thinking code-gen and Cursor/IDE-style file-edit burst throughput honestly.
"""
import argparse
import json
import os
import time
import urllib.request


def run_one(url, model, messages, max_tokens, temp, top_p=0.95, top_k=20):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if temp > 0:
        body["top_p"] = top_p
        body["top_k"] = top_k
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        d = json.loads(resp.read().decode())
    dt = time.perf_counter() - t0
    toks = d["usage"]["completion_tokens"]
    txt = d["choices"][0]["message"].get("content") or ""
    return toks, dt, toks / dt, txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--repo-dir", default="/content/qwen4-g4")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    src_path = os.path.join(args.repo_dir, "bench", "bench_coding.py")
    src_code = open(src_path).read()[:5500]
    fence = "```"

    # Warmup
    run_one(args.url, args.model, [{"role": "user", "content": "Write Python mergesort."}], 64, 0.0)

    cases = [
        (
            "ide_novel_algo_t1",
            [{"role": "user", "content": "Implement a complete Red-Black Tree in Python with insert, delete, search, and invariant verification. Output Python code only."}],
            900,
            1.0,
        ),
        (
            "ide_file_edit_t1",
            [{"role": "user", "content": f"Add a --timeout CLI flag (default 180) and pass it into the HTTP client in this Python file. Output the complete updated file verbatim with no commentary:\n\n{fence}python\n{src_code}\n{fence}"}],
            1200,
            1.0,
        ),
        (
            "ide_novel_algo_t0",
            [{"role": "user", "content": "Implement a complete Red-Black Tree in Python with insert, delete, search, and invariant verification. Output Python code only."}],
            900,
            0.0,
        ),
        (
            "ide_file_edit_t0",
            [{"role": "user", "content": f"Add a --timeout CLI flag (default 180) and pass it into the HTTP client in this Python file. Output the complete updated file verbatim with no commentary:\n\n{fence}python\n{src_code}\n{fence}"}],
            1200,
            0.0,
        ),
    ]

    results = []
    print("=== NON-THINKING IDE CODING & FILE-EDIT CONC 1 (separate from frozen harness) ===")
    for name, msgs, mt, temp in cases:
        toks, dt, tps, txt = run_one(args.url, args.model, msgs, mt, temp)
        head = txt[:72].replace("\n", " ")
        print(f"  {name:20s} | {toks:4d} tok in {dt:5.2f}s = {tps:6.1f} tok/s | \"{head}\"")
        results.append({"name": name, "temp": temp, "tokens": toks, "elapsed_s": round(dt, 4), "tok_s": round(tps, 2), "preview": head})

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
