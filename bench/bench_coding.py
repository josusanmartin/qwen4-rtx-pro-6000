#!/usr/bin/env python3
"""
Fixed, unmodified Programming Exercises Benchmark Harness for Qwen4-35B-A3B on Colab G4.

Measures:
  - CONC 1, CONC 4, CONC 8, CONC 16 concurrent agent throughput
  - Per-category breakdown:
      * novel_algo:    novel algorithm / systems code generation (low verbatim overlap)
      * file_edit:     full-file C++/Python bugfix & feature edit (high verbatim overlap -> LZ77 + DFlash2)
      * repo_debug:    shared-prefix long-context (~16K tok) repo debugging & optimization
      * multi_tool:    concise agentic patch + unit test generation
  - Metrics:
      * wall_agg_tok_s:    total generated tokens / total wall time across concurrent batch
      * per_agent_tok_s:   mean decode speed per agent (tokens / decode_time)
      * e2e_agent_tok_s:   mean end-to-end speed per agent (tokens / total_req_time)
      * ttft_ms:           time to first token (p50 / p95)
      * avg_gen_tokens:    mean completion tokens per request
  - Sampling: exact Qwen4 lossless coding sampling (temp=1.0, top_p=0.95, top_k=20)
    or deterministic greedy (--greedy) for exact token parity verification.

FROZEN HARNESS RULE: Do not modify prompts or scoring to inflate numbers.
"""

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
import urllib.request
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional

# ---------------------------------------------------------------------------
# Realistic existing source code embedded for file_edit exercises
# ---------------------------------------------------------------------------
CPP_CACHE_SOURCE = r'''
#include <cstdint>
#include <cstring>
#include <list>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace kvstore {

struct CacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t bytes_used = 0;
};

class ShardedLRUCache {
public:
    struct Entry {
        std::string key;
        std::vector<uint8_t> value;
        uint64_t expires_at_ms;
    };

    explicit ShardedLRUCache(size_t max_bytes, size_t num_shards = 16)
        : max_bytes_per_shard_(std::max<size_t>(1, max_bytes / std::max<size_t>(1, num_shards))),
          shards_(std::max<size_t>(1, num_shards)) {}

    void put(const std::string& key, const std::vector<uint8_t>& value, uint64_t ttl_ms, uint64_t now_ms) {
        auto& shard = shards_[hash_key(key) % shards_.size()];
        std::lock_guard<std::mutex> lock(shard.mu);
        auto it = shard.index.find(key);
        const size_t new_size = key.size() + value.size();
        if (it != shard.index.end()) {
            shard.bytes_used -= (it->second->key.size() + it->second->value.size());
            it->second->value = value;
            it->second->expires_at_ms = ttl_ms ? (now_ms + ttl_ms) : 0;
            shard.bytes_used += new_size;
            shard.lru.splice(shard.lru.begin(), shard.lru, it->second);
        } else {
            shard.lru.push_front(Entry{key, value, ttl_ms ? (now_ms + ttl_ms) : 0});
            shard.index[key] = shard.lru.begin();
            shard.bytes_used += new_size;
        }
        evict_if_needed(shard, now_ms);
    }

    std::optional<std::vector<uint8_t>> get(const std::string& key, uint64_t now_ms) {
        auto& shard = shards_[hash_key(key) % shards_.size()];
        std::lock_guard<std::mutex> lock(shard.mu);
        auto it = shard.index.find(key);
        if (it == shard.index.end()) {
            shard.misses++;
            return std::nullopt;
        }
        if (it->second->expires_at_ms != 0 && now_ms >= it->second->expires_at_ms) {
            shard.bytes_used -= (it->second->key.size() + it->second->value.size());
            shard.lru.erase(it->second);
            shard.index.erase(it);
            shard.misses++;
            return std::nullopt;
        }
        shard.lru.splice(shard.lru.begin(), shard.lru, it->second);
        shard.hits++;
        return it->second->value;
    }

    bool erase(const std::string& key) {
        auto& shard = shards_[hash_key(key) % shards_.size()];
        std::lock_guard<std::mutex> lock(shard.mu);
        auto it = shard.index.find(key);
        if (it == shard.index.end()) return false;
        shard.bytes_used -= (it->second->key.size() + it->second->value.size());
        shard.lru.erase(it->second);
        shard.index.erase(it);
        return true;
    }

    CacheStats stats() const {
        CacheStats total;
        for (const auto& shard : shards_) {
            std::lock_guard<std::mutex> lock(shard.mu);
            total.hits += shard.hits;
            total.misses += shard.misses;
            total.evictions += shard.evictions;
            total.bytes_used += shard.bytes_used;
        }
        return total;
    }

private:
    struct Shard {
        mutable std::mutex mu;
        std::list<Entry> lru;
        std::unordered_map<std::string, std::list<Entry>::iterator> index;
        size_t bytes_used = 0;
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t evictions = 0;
    };

    static size_t hash_key(const std::string& key) {
        size_t h = 1469598103934665603ULL;
        for (unsigned char c : key) {
            h ^= c;
            h *= 1099511628211ULL;
        }
        return h;
    }

    void evict_if_needed(Shard& shard, uint64_t now_ms) {
        while (shard.bytes_used > max_bytes_per_shard_ && !shard.lru.empty()) {
            auto last = std::prev(shard.lru.end());
            shard.bytes_used -= (last->key.size() + last->value.size());
            shard.index.erase(last->key);
            shard.lru.erase(last);
            shard.evictions++;
        }
    }

    size_t max_bytes_per_shard_;
    std::vector<Shard> shards_;
};

} // namespace kvstore
'''

PY_SCHEDULER_SOURCE = r'''
import heapq
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple


@dataclass(order=True)
class ScheduledTask:
    priority: int
    seq: int
    task_id: str = field(compare=False)
    deps: Set[str] = field(default_factory=set, compare=False)
    fn: Callable[[], object] = field(default=lambda: None, compare=False)
    retries: int = field(default=0, compare=False)
    max_retries: int = field(default=2, compare=False)
    timeout_s: float = field(default=30.0, compare=False)


class DAGTaskScheduler:
    def __init__(self, max_workers: int = 4):
        self.max_workers = max_workers
        self._tasks: Dict[str, ScheduledTask] = {}
        self._dependents: Dict[str, Set[str]] = {}
        self._ready: List[ScheduledTask] = []
        self._completed: Set[str] = set()
        self._failed: Dict[str, str] = {}
        self._seq = 0

    def add_task(
        self,
        task_id: str,
        fn: Callable[[], object],
        deps: Optional[List[str]] = None,
        priority: int = 10,
        max_retries: int = 2,
        timeout_s: float = 30.0,
    ) -> None:
        if task_id in self._tasks:
            raise ValueError(f"Duplicate task_id: {task_id}")
        dep_set = set(deps or [])
        task = ScheduledTask(
            priority=priority,
            seq=self._seq,
            task_id=task_id,
            deps=dep_set,
            fn=fn,
            max_retries=max_retries,
            timeout_s=timeout_s,
        )
        self._seq += 1
        self._tasks[task_id] = task
        for d in dep_set:
            self._dependents.setdefault(d, set()).add(task_id)
        if not dep_set:
            heapq.heappush(self._ready, task)

    def _detect_cycle(self) -> Optional[List[str]]:
        state: Dict[str, int] = {}
        parent: Dict[str, str] = {}

        def dfs(u: str) -> Optional[List[str]]:
            state[u] = 1
            for v in self._dependents.get(u, ()):
                if state.get(v, 0) == 1:
                    cycle = [v, u]
                    cur = u
                    while cur != v and cur in parent:
                        cur = parent[cur]
                        cycle.append(cur)
                    cycle.reverse()
                    return cycle
                if state.get(v, 0) == 0:
                    parent[v] = u
                    res = dfs(v)
                    if res:
                        return res
            state[u] = 2
            return None

        for tid in self._tasks:
            if state.get(tid, 0) == 0:
                res = dfs(tid)
                if res:
                    return res
        return None

    def run_all(self) -> Tuple[Dict[str, object], Dict[str, str]]:
        cycle = self._detect_cycle()
        if cycle:
            raise RuntimeError(f"Cycle detected: {' -> '.join(cycle)}")
        results: Dict[str, object] = {}
        while self._ready:
            task = heapq.heappop(self._ready)
            try:
                results[task.task_id] = task.fn()
                self._completed.add(task.task_id)
                for dep_id in self._dependents.get(task.task_id, ()):
                    child = self._tasks[dep_id]
                    child.deps.discard(task.task_id)
                    if not child.deps:
                        heapq.heappush(self._ready, child)
            except Exception as exc:
                if task.retries < task.max_retries:
                    task.retries += 1
                    heapq.heappush(self._ready, task)
                else:
                    self._failed[task.task_id] = str(exc)
        return results, self._failed
'''


def build_shared_repo_context(repo_dir: Optional[str] = None, target_chars: int = 48000) -> str:
    """Build a deterministic ~12K-16K token shared repository context from real C++/CUDA files."""
    chunks = []
    total = 0
    if repo_dir and os.path.isdir(repo_dir):
        candidates = [
            "rtx3090/serve_qwen4.sh",
            "rtx3090/merge_qwen4.py",
            "ggml/src/ggml-cuda/dsv4-hc.cu",
            "ggml/src/ggml-cuda/tree-verify.cu",
            "ggml/src/ggml-cuda/fattn-gqaq.cu",
        ]
        for rel in candidates:
            p = os.path.join(repo_dir, rel)
            if os.path.isfile(p):
                with open(p, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
                header = f"\n=== FILE: {rel} ===\n"
                if total + len(header) + len(text) > target_chars:
                    remain = max(0, target_chars - total - len(header))
                    if remain > 1000:
                        chunks.append(header + text[:remain])
                        total += len(header) + remain
                    break
                chunks.append(header + text)
                total += len(header) + len(text)
    if not chunks:
        # Fallback deterministic context if repo_dir not passed
        base = CPP_CACHE_SOURCE + "\n" + PY_SCHEDULER_SOURCE
        while total < target_chars:
            chunks.append(f"\n// === MODULE COPY {len(chunks)} ===\n" + base)
            total += len(chunks[-1])
    return "".join(chunks)


def get_exercises(repo_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    shared_ctx = build_shared_repo_context(repo_dir)
    exercises = [
        # --- Category 1: novel_algo (4 distinct prompts) ---
        {
            "id": "novel_lockfree_deque",
            "category": "novel_algo",
            "max_tokens": 900,
            "messages": [
                {"role": "system", "content": "You are an expert systems and algorithms engineer. Write complete, production-quality code with brief technical reasoning."},
                {"role": "user", "content": "Implement a Chase-Lev lock-free work-stealing deque in modern C++20 with proper C++ memory orderings (acquire/release/seq_cst), dynamic circular buffer resizing, and a brief correctness proof of the steal vs pop race on the last element."}
            ],
        },
        {
            "id": "novel_bplustree_rust",
            "category": "novel_algo",
            "max_tokens": 900,
            "messages": [
                {"role": "system", "content": "You are an expert systems and algorithms engineer. Write complete, production-quality code with brief technical reasoning."},
                {"role": "user", "content": "Write a complete, self-contained in-memory B+ tree in Python supporting insert, point lookup, range_scan(low, high), and delete with node redistribution/merging, plus unit tests verifying sorted invariants across 2,000 random operations."}
            ],
        },
        {
            "id": "novel_dp_simd_matcher",
            "category": "novel_algo",
            "max_tokens": 900,
            "messages": [
                {"role": "system", "content": "You are an expert systems and algorithms engineer. Write complete, production-quality code with brief technical reasoning."},
                {"role": "user", "content": "Implement Myers' O(ND) diff algorithm in Python with linear-space Hirschberg divide-and-conquer reconstruction (middle snake) so it handles 50,000-line files without O(N^2) memory, and include a unified-diff formatter."}
            ],
        },
        {
            "id": "novel_cuda_radix_topk",
            "category": "novel_algo",
            "max_tokens": 900,
            "messages": [
                {"role": "system", "content": "You are an expert CUDA and GPU performance engineer. Write complete, production-quality code with brief technical reasoning."},
                {"role": "user", "content": "Write a single-block CUDA kernel in C++ that selects the exact top-K (K=2048) largest fp32 values and their indices from an array of N=131072 elements using a multi-pass 11-bit radix histogram in shared memory and warp ballot compaction. Avoid global atomics."}
            ],
        },
        # --- Category 2: file_edit (4 distinct prompts — full file rewrites with targeted edits) ---
        {
            "id": "edit_cpp_lru_ttl_batch",
            "category": "file_edit",
            "max_tokens": 1100,
            "messages": [
                {"role": "system", "content": "You are an expert C++ engineer. Return the complete updated file cleanly with all requested changes."},
                {"role": "user", "content": f"Refactor this ShardedLRUCache C++ file to:\n1. Fix the bug where `evict_if_needed` does not prioritize purging expired entries before evicting live LRU entries.\n2. Reject single entries larger than `max_bytes_per_shard_` cleanly (return bool from `put`).\n3. Add `get_batch` and `put_batch` methods that group keys by shard to minimize mutex acquisitions.\n4. Add `purge_expired(uint64_t now_ms)` returning number of entries removed.\n\nReturn the COMPLETE updated C++ file:\n```cpp\n{CPP_CACHE_SOURCE}\n```"}
            ],
        },
        {
            "id": "edit_py_dag_async_cancel",
            "category": "file_edit",
            "max_tokens": 1100,
            "messages": [
                {"role": "system", "content": "You are an expert Python engineer. Return the complete updated file cleanly with all requested changes."},
                {"role": "user", "content": f"Upgrade this `DAGTaskScheduler` Python file to:\n1. Execute ready tasks concurrently up to `max_workers` using `concurrent.futures.ThreadPoolExecutor` while preserving priority ordering.\n2. Enforce per-task `timeout_s` and exponential backoff (`0.05 * 2**(retries-1)`) on retries.\n3. Propagate upstream failures by marking all transitive downstream dependents as skipped in a `skipped: Dict[str, str]` map instead of deadlocking.\n4. Validate missing dependency IDs before running.\n\nReturn the COMPLETE updated Python file:\n```python\n{PY_SCHEDULER_SOURCE}\n```"}
            ],
        },
        {
            "id": "edit_cpp_lru_metrics_json",
            "category": "file_edit",
            "max_tokens": 1100,
            "messages": [
                {"role": "system", "content": "You are an expert C++ engineer. Return the complete updated file cleanly with all requested changes."},
                {"role": "user", "content": f"Update this ShardedLRUCache C++ file to add:\n1. `get_or_compute(key, ttl_ms, now_ms, loader_fn)` without holding the shard lock while invoking `loader_fn`.\n2. `hit_rate()` and `to_json()` on `CacheStats`.\n3. `resize_max_bytes(size_t new_max_bytes, uint64_t now_ms)` that immediately enforces the new budget across shards.\n4. Fix `std::vector<Shard>` compilation issue since `std::mutex` is non-movable (use `std::deque<Shard>` or `std::unique_ptr<Shard>`).\n\nReturn the COMPLETE updated C++ file:\n```cpp\n{CPP_CACHE_SOURCE}\n```"}
            ],
        },
        {
            "id": "edit_py_dag_checkpoint",
            "category": "file_edit",
            "max_tokens": 1100,
            "messages": [
                {"role": "system", "content": "You are an expert Python engineer. Return the complete updated file cleanly with all requested changes."},
                {"role": "user", "content": f"Update this `DAGTaskScheduler` Python file to:\n1. Support `to_dot()` exporting a Graphviz DOT graph colored by task state (pending/completed/failed).\n2. Support `topological_order()` using Kahn's algorithm.\n3. Record per-task execution duration in `durations_ms: Dict[str, float]` and compute the critical path `(total_ms, [task_ids])` after `run_all()`.\n4. Fix missing dependency validation in `run_all()`.\n\nReturn the COMPLETE updated Python file:\n```python\n{PY_SCHEDULER_SOURCE}\n```"}
            ],
        },
        # --- Category 3: repo_debug (4 prompts sharing the exact ~12K-16K token repo prefix) ---
        {
            "id": "repo_blackwell_fattn_audit",
            "category": "repo_debug",
            "max_tokens": 700,
            "messages": [
                {"role": "system", "content": f"You are a senior CUDA/llama.cpp optimization engineer analyzing this codebase.\n\n{shared_ctx}"},
                {"role": "user", "content": "Inspect `fattn-gqaq.cu` in the codebase above. Identify every assumption hardcoded for RTX 3090 (SM86, 82 SMs, 99 KiB shared memory) and write the exact C++ patch to generalize split-K wave sizing and shared-memory dispatch for Blackwell SM120 (RTX PRO 6000, 188 SMs, 96 GB VRAM)."}
            ],
        },
        {
            "id": "repo_engram_vram_patch",
            "category": "repo_debug",
            "max_tokens": 700,
            "messages": [
                {"role": "system", "content": f"You are a senior CUDA/llama.cpp optimization engineer analyzing this codebase.\n\n{shared_ctx}"},
                {"role": "user", "content": "Inspect `serve_qwen4.sh` and `dsv4-hc.cu` in the codebase above. Explain what happens when `-ot per_layer_token_embd=CPU` is removed on a 96 GB GPU, what memory budget is needed for CONC 1, 4, 8, and 16 slots at 64K ctx each, and write a clean G4 launcher preset table."}
            ],
        },
        {
            "id": "repo_tree_verify_batching",
            "category": "repo_debug",
            "max_tokens": 700,
            "messages": [
                {"role": "system", "content": f"You are a senior CUDA/llama.cpp optimization engineer analyzing this codebase.\n\n{shared_ctx}"},
                {"role": "user", "content": "Inspect `tree-verify.cu` in the codebase above. Analyze how speculative tree verification interacts with multi-sequence continuous batching (`-np 4` / `-np 8`), identify potential bottlenecks or graph-split risks, and propose concrete CUDA optimizations."}
            ],
        },
        {
            "id": "repo_merge_qwen4_verify",
            "category": "repo_debug",
            "max_tokens": 700,
            "messages": [
                {"role": "system", "content": f"You are a senior CUDA/llama.cpp optimization engineer analyzing this codebase.\n\n{shared_ctx}"},
                {"role": "user", "content": "Inspect `merge_qwen4.py` in the codebase above. Explain how tensor fusion affects memory alignment and block layout for IQ4_XS vs Q4_K_M vs Q8_0 GGUF shards, and check whether there are any edge cases when merging higher-precision shards."}
            ],
        },
        # --- Category 4: multi_tool (4 concise agentic coding + test prompts) ---
        {
            "id": "tool_sql_parser_fix",
            "category": "multi_tool",
            "max_tokens": 500,
            "messages": [
                {"role": "system", "content": "You are a concise coding agent. Provide the bug diagnosis, minimal unified diff, and 3 pytest test cases."},
                {"role": "user", "content": "A Python SQL tokenizer mishandles escaped single quotes inside string literals (`'it''s ok'`) and `--` comments inside strings (`'a--b'`). Write the fixed tokenizer function and 3 pytest tests covering both edge cases plus unterminated string errors."}
            ],
        },
        {
            "id": "tool_rate_limiter_gcra",
            "category": "multi_tool",
            "max_tokens": 500,
            "messages": [
                {"role": "system", "content": "You are a concise coding agent. Provide clean, well-typed code and unit tests."},
                {"role": "user", "content": "Implement a thread-safe Generic Cell Rate Algorithm (GCRA) rate limiter in Python with `allow(key, now_s) -> Tuple[bool, float]` returning `(allowed, retry_after_s)` and O(1) memory per key, plus 4 unit tests."}
            ],
        },
        {
            "id": "tool_ringbuf_c_fix",
            "category": "multi_tool",
            "max_tokens": 500,
            "messages": [
                {"role": "system", "content": "You are a concise coding agent. Provide clean, bug-free C11 code and tests."},
                {"role": "user", "content": "Implement a byte-oriented power-of-two ring buffer in C11 supporting `rb_write`, `rb_read`, `rb_peek`, and `rb_available` using wrap-around uint32_t head/tail indices without wasting a sentinel slot, plus a `main()` test harness."}
            ],
        },
        {
            "id": "tool_json_patch_rfc6902",
            "category": "multi_tool",
            "max_tokens": 500,
            "messages": [
                {"role": "system", "content": "You are a concise coding agent. Provide clean, well-typed code and unit tests."},
                {"role": "user", "content": "Implement RFC 6902 JSON Patch `apply_patch(doc, ops)` in Python supporting `add`, `remove`, `replace`, `move`, `copy`, and `test` with proper JSON Pointer escaping (`~0`, `~1`) and atomic rollback on `test` failure."}
            ],
        },
    ]
    return exercises


@dataclass
class ReqResult:
    exercise_id: str
    category: str
    status: int
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    total_ms: float
    decode_ms: float
    decode_tok_s: float
    e2e_tok_s: float
    server_gen_tok_s: Optional[float]
    finish_reason: str
    error: Optional[str] = None
    output_head: str = ""


async def run_one_stream(
    url: str,
    model: str,
    exercise: Dict[str, Any],
    greedy: bool,
    disable_thinking: bool,
    max_tokens_override: Optional[int],
    timeout_s: float = 300.0,
) -> ReqResult:
    import aiohttp

    payload: Dict[str, Any] = {
        "model": model,
        "messages": exercise["messages"],
        "max_tokens": max_tokens_override or exercise["max_tokens"],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if greedy:
        payload["temperature"] = 0.0
        payload["top_p"] = 1.0
        payload["seed"] = 42
    else:
        payload["temperature"] = 1.0
        payload["top_p"] = 0.95
        payload["top_k"] = 20

    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    t0 = time.perf_counter()
    t_first: Optional[float] = None
    chunks_seen = 0
    prompt_tokens = 0
    completion_tokens = 0
    server_gen_tok_s: Optional[float] = None
    finish_reason = ""
    out_buf: List[str] = []

    try:
        timeout = aiohttp.ClientTimeout(total=timeout_s)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(f"{url.rstrip('/')}/v1/chat/completions", json=payload) as resp:
                status = resp.status
                if status != 200:
                    err_txt = await resp.text()
                    return ReqResult(
                        exercise_id=exercise["id"],
                        category=exercise["category"],
                        status=status,
                        prompt_tokens=0,
                        completion_tokens=0,
                        ttft_ms=0.0,
                        total_ms=(time.perf_counter() - t0) * 1000.0,
                        decode_ms=0.0,
                        decode_tok_s=0.0,
                        e2e_tok_s=0.0,
                        server_gen_tok_s=None,
                        finish_reason="error",
                        error=err_txt[:300],
                    )
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = obj.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        txt = delta.get("content") or delta.get("reasoning_content") or ""
                        if txt:
                            if t_first is None:
                                t_first = time.perf_counter()
                            chunks_seen += 1
                            if len(out_buf) < 60:
                                out_buf.append(txt)
                        fr = choices[0].get("finish_reason")
                        if fr:
                            finish_reason = fr
                    usage = obj.get("usage")
                    if usage:
                        prompt_tokens = usage.get("prompt_tokens", prompt_tokens) or prompt_tokens
                        completion_tokens = usage.get("completion_tokens", completion_tokens) or completion_tokens
                    timings = obj.get("timings")
                    if timings:
                        if timings.get("predicted_n"):
                            completion_tokens = timings["predicted_n"]
                        if timings.get("prompt_n"):
                            prompt_tokens = timings["prompt_n"]
                        if timings.get("predicted_per_second"):
                            server_gen_tok_s = float(timings["predicted_per_second"])
    except Exception as exc:
        return ReqResult(
            exercise_id=exercise["id"],
            category=exercise["category"],
            status=0,
            prompt_tokens=0,
            completion_tokens=0,
            ttft_ms=0.0,
            total_ms=(time.perf_counter() - t0) * 1000.0,
            decode_ms=0.0,
            decode_tok_s=0.0,
            e2e_tok_s=0.0,
            server_gen_tok_s=None,
            finish_reason="exception",
            error=repr(exc),
        )

    t1 = time.perf_counter()
    if completion_tokens == 0:
        completion_tokens = chunks_seen
    total_ms = (t1 - t0) * 1000.0
    ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else total_ms
    decode_s = max(1e-6, (t1 - t_first) if t_first is not None else (t1 - t0))
    decode_ms = decode_s * 1000.0
    decode_tok_s = (max(0, completion_tokens - 1) / decode_s) if completion_tokens > 1 else (completion_tokens / decode_s)
    e2e_tok_s = completion_tokens / max(1e-6, t1 - t0)

    return ReqResult(
        exercise_id=exercise["id"],
        category=exercise["category"],
        status=200,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        ttft_ms=ttft_ms,
        total_ms=total_ms,
        decode_ms=decode_ms,
        decode_tok_s=decode_tok_s,
        e2e_tok_s=e2e_tok_s,
        server_gen_tok_s=server_gen_tok_s,
        finish_reason=finish_reason,
        output_head="".join(out_buf)[:240],
    )


async def run_conc_level(
    url: str,
    model: str,
    exercises: List[Dict[str, Any]],
    conc: int,
    greedy: bool,
    disable_thinking: bool,
    max_tokens_override: Optional[int],
    categories: Optional[List[str]] = None,
) -> Dict[str, Any]:
    pool = [e for e in exercises if (not categories or e["category"] in categories)]
    if conc == 1:
        # Run 1 representative from each category sequentially (or all if small)
        selected = []
        seen_cats = set()
        for e in pool:
            if e["category"] not in seen_cats:
                selected.append(e)
                seen_cats.add(e["category"])
        # For thorough CONC 1, run 2 per category = 8 exercises sequentially
        selected = []
        cat_counts: Dict[str, int] = {}
        for e in pool:
            c = e["category"]
            if cat_counts.get(c, 0) < 2:
                selected.append(e)
                cat_counts[c] = cat_counts.get(c, 0) + 1

        results: List[ReqResult] = []
        t0 = time.perf_counter()
        for ex in selected:
            r = await run_one_stream(url, model, ex, greedy, disable_thinking, max_tokens_override)
            results.append(r)
        wall_s = time.perf_counter() - t0
    else:
        # Launch exactly `conc` concurrent requests spanning all categories evenly
        selected = [pool[i % len(pool)] for i in range(conc)]
        t0 = time.perf_counter()
        results = await asyncio.gather(*[
            run_one_stream(url, model, ex, greedy, disable_thinking, max_tokens_override)
            for ex in selected
        ])
        wall_s = time.perf_counter() - t0

    ok = [r for r in results if r.status == 200 and r.completion_tokens > 0]
    total_gen = sum(r.completion_tokens for r in ok)
    total_prompt = sum(r.prompt_tokens for r in ok)
    total_decode_s = sum(r.decode_ms for r in ok) / 1000.0
    by_cat: Dict[str, Dict[str, float]] = {}
    for cat in sorted(set(r.category for r in ok)):
        cr = [r for r in ok if r.category == cat]
        by_cat[cat] = {
            "count": len(cr),
            "mean_decode_tok_s": round(statistics.mean(r.decode_tok_s for r in cr), 2),
            "max_decode_tok_s": round(max(r.decode_tok_s for r in cr), 2),
            "mean_e2e_tok_s": round(statistics.mean(r.e2e_tok_s for r in cr), 2),
            "mean_ttft_ms": round(statistics.mean(r.ttft_ms for r in cr), 1),
            "total_gen_tokens": sum(r.completion_tokens for r in cr),
        }

    summary = {
        "conc": conc,
        "requests_total": len(results),
        "requests_ok": len(ok),
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": total_prompt,
        "total_gen_tokens": total_gen,
        "wall_agg_tok_s": round(total_gen / max(1e-6, wall_s), 2),
        "decode_agg_tok_s": round((total_gen / max(1e-6, total_decode_s)) * (conc if conc > 1 else 1), 2) if ok else 0.0,
        "mean_per_agent_decode_tok_s": round(statistics.mean(r.decode_tok_s for r in ok), 2) if ok else 0.0,
        "max_per_agent_decode_tok_s": round(max(r.decode_tok_s for r in ok), 2) if ok else 0.0,
        "mean_per_agent_e2e_tok_s": round(statistics.mean(r.e2e_tok_s for r in ok), 2) if ok else 0.0,
        "p50_ttft_ms": round(statistics.median(r.ttft_ms for r in ok), 1) if ok else 0.0,
        "p95_ttft_ms": round(sorted(r.ttft_ms for r in ok)[int(0.95 * (len(ok) - 1))], 1) if ok else 0.0,
        "by_category": by_cat,
        "requests": [asdict(r) for r in results],
    }
    return summary


async def main_async(args: argparse.Namespace) -> None:
    exercises = get_exercises(args.repo_dir)
    # Warmup (1 tiny request to compile CUDA graphs / warm caches)
    if not args.no_warmup:
        warm_ex = {
            "id": "warmup",
            "category": "warmup",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "Write a one-line Python function to add two integers."}],
        }
        await run_one_stream(args.url, args.model, warm_ex, args.greedy, args.no_thinking, 32)

    all_results: Dict[str, Any] = {
        "label": args.label,
        "url": args.url,
        "model": args.model,
        "greedy": args.greedy,
        "no_thinking": args.no_thinking,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "levels": [],
    }
    cats = args.categories.split(",") if args.categories else None
    for c in args.concs:
        res = await run_conc_level(
            args.url, args.model, exercises, c, args.greedy, args.no_thinking, args.max_tokens, cats
        )
        all_results["levels"].append(res)
        print(
            f"[{args.label}] CONC={c:2d} | ok={res['requests_ok']}/{res['requests_total']} | "
            f"wall_agg={res['wall_agg_tok_s']:7.1f} tok/s | "
            f"per_agent_dec={res['mean_per_agent_decode_tok_s']:6.1f} (peak {res['max_per_agent_decode_tok_s']:6.1f}) tok/s | "
            f"ttft_p50={res['p50_ttft_ms']:6.0f} ms | gen={res['total_gen_tokens']} tok in {res['wall_s']:.2f}s",
            flush=True,
        )
        for cat, stats in res["by_category"].items():
            print(
                f"    cat={cat:10s} n={stats['count']:2d} | mean_dec={stats['mean_decode_tok_s']:6.1f} "
                f"max_dec={stats['max_decode_tok_s']:6.1f} tok/s | ttft={stats['mean_ttft_ms']:6.0f} ms",
                flush=True,
            )

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        print(f"Saved results to {args.out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fixed Programming Exercises Benchmark Harness")
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--label", default="run")
    ap.add_argument("--concs", nargs="+", type=int, default=[1, 4, 8, 16])
    ap.add_argument("--repo-dir", default=None)
    ap.add_argument("--categories", default=None, help="Comma-separated subset of categories")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
