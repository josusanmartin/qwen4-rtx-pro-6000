#!/usr/bin/env python3
"""
Losslessly fuse weights in Qwen4-35B-A3B-UD-IQ4_XS shard 1:
  1. 40x blk.{il}.ffn_gate_exps + ffn_up_exps   -> blk.{il}.ffn_gate_up_exps   (3D per-expert [gate_e; up_e])
  2. 40x blk.{il}.ffn_gate_shexp + ffn_up_shexp -> blk.{il}.ffn_gate_up_shexp  (2D [gate; up])
  3. 10x blk.{il}.attn_q + attn_k + attn_v      -> blk.{il}.attn_qkv           (2D [q; k; v])
Copies all GGUF KV metadata verbatim and patches split.tensors.count automatically.
"""
import os
import struct
import sys
from pathlib import Path

# ggml_type -> (block_size, type_size_bytes)
GGML_TYPES = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
}


def tensor_nbytes(dims, ttype):
    qk, bs = GGML_TYPES[ttype]
    ne0 = dims[0]
    assert ne0 % qk == 0, f"ne0={ne0} not divisible by qk={qk}"
    n_rows = 1
    for d in dims[1:]:
        n_rows *= d
    return (ne0 // qk) * bs * n_rows


def align_up(x, a):
    return (x + a - 1) // a * a


def main():
    if len(sys.argv) != 3 or sys.argv[1] in ("-h", "--help"):
        print(
            "Usage: python3 rtx3090/merge_qwen4.py "
            "<Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf> "
            "<Qwen4-35B-A3B-UD-IQ4_XS-merged-00001-of-00002.gguf>"
        )
        sys.exit(0 if len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help") else 1)
    inp = Path(sys.argv[1])
    out = Path(sys.argv[2])
    tmp = out.with_suffix(".gguf.tmp")

    with open(inp, "rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and ver == 3, (magic, ver)

        kv_start = f.tell()
        alignment = 32
        n_block = 41
        n_nextn = 1
        split_tc_val_off = None
        split_tc_type = None
        split_tc_old = None

        def rd_str():
            l = struct.unpack("<Q", f.read(8))[0]
            return f.read(l).decode("utf-8", "replace")

        def rd_val(t):
            fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
            if t in fmts:
                return struct.unpack(fmts[t], f.read(struct.calcsize(fmts[t])))[0]
            if t == 8:
                return rd_str()
            if t == 9:
                at, al = struct.unpack("<IQ", f.read(12))
                if at in fmts:
                    f.seek(al * struct.calcsize(fmts[at]), 1)
                    return None
                for _ in range(al):
                    rd_val(at)
                return None
            raise ValueError(f"Unknown GGUF val type {t}")

        for _ in range(n_kv):
            k = rd_str()
            t = struct.unpack("<I", f.read(4))[0]
            val_pos = f.tell()
            v = rd_val(t)
            if k == "general.alignment":
                alignment = int(v)
            elif k.endswith(".block_count"):
                n_block = int(v)
            elif k.endswith(".nextn_predict_layers"):
                n_nextn = int(v)
            elif k == "split.tensors.count":
                split_tc_val_off = val_pos - kv_start
                split_tc_type = t
                split_tc_old = int(v)

        kv_end = f.tell()
        f.seek(kv_start)
        raw_kv = bytearray(f.read(kv_end - kv_start))

        tensors = []
        by_name = {}
        for _ in range(n_tensors):
            name = rd_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            ttype, off = struct.unpack("<IQ", f.read(12))
            nb = tensor_nbytes(dims, ttype)
            info = {"name": name, "dims": dims, "ttype": ttype, "off": off, "nbytes": nb}
            tensors.append(info)
            by_name[name] = info

        data_start = align_up(f.tell(), alignment)
        n_trunk = n_block - n_nextn

        merge_3d = {}      # g -> (u, m)
        merge_2d = {}      # first -> ([all_names], m)
        consumed = set()
        n_moe = n_sh = n_qkv = 0

        for il in range(n_trunk):
            # 1. MoE 3D gate_exps + up_exps
            g = f"blk.{il}.ffn_gate_exps.weight"
            u = f"blk.{il}.ffn_up_exps.weight"
            if g in by_name and u in by_name:
                tg, tu = by_name[g], by_name[u]
                if tg["ttype"] == tu["ttype"] and tg["dims"] == tu["dims"] and len(tg["dims"]) == 3:
                    merge_3d[g] = (u, f"blk.{il}.ffn_gate_up_exps.weight")
                    consumed.add(u)
                    n_moe += 1

            # 2. Shared-expert 2D gate_shexp + up_shexp
            gs = f"blk.{il}.ffn_gate_shexp.weight"
            us = f"blk.{il}.ffn_up_shexp.weight"
            if gs in by_name and us in by_name:
                tgs, tus = by_name[gs], by_name[us]
                if tgs["ttype"] == tus["ttype"] and len(tgs["dims"]) == 2 and len(tus["dims"]) == 2 and tgs["dims"][0] == tus["dims"][0]:
                    merge_2d[gs] = ([gs, us], f"blk.{il}.ffn_gate_up_shexp.weight")
                    consumed.add(us)
                    n_sh += 1

            # 3. Full-attention (QSA) 2D attn_q + attn_k + attn_v -> attn_qkv
            aq = f"blk.{il}.attn_q.weight"
            ak = f"blk.{il}.attn_k.weight"
            av = f"blk.{il}.attn_v.weight"
            if aq in by_name and ak in by_name and av in by_name:
                tq, tk, tv = by_name[aq], by_name[ak], by_name[av]
                if (tq["ttype"] == tk["ttype"] == tv["ttype"] and
                        len(tq["dims"]) == 2 and len(tk["dims"]) == 2 and len(tv["dims"]) == 2 and
                        tq["dims"][0] == tk["dims"][0] == tv["dims"][0]):
                    merge_2d[aq] = ([aq, ak, av], f"blk.{il}.attn_qkv.weight")
                    consumed.add(ak)
                    consumed.add(av)
                    n_qkv += 1

        print(f"Found {len(tensors)} tensors, trunk={n_trunk}: merging {n_moe} MoE gate_up_exps, {n_sh} shexp gate_up, {n_qkv} QSA attn_qkv", flush=True)

        # Build new tensor table
        out_tensors = []
        cur_off = 0
        for t in tensors:
            if t["name"] in consumed:
                continue
            if t["name"] in merge_3d:
                u_name, m_name = merge_3d[t["name"]]
                tu = by_name[u_name]
                dims = [t["dims"][0], t["dims"][1] * 2, t["dims"][2]]
                nb = t["nbytes"] + tu["nbytes"]
                assert nb == tensor_nbytes(dims, t["ttype"])
                out_tensors.append({
                    "name": m_name, "dims": dims, "ttype": t["ttype"],
                    "out_off": cur_off, "nbytes": nb, "merge3d": (t, tu),
                })
                cur_off = align_up(cur_off + nb, alignment)
            elif t["name"] in merge_2d:
                src_names, m_name = merge_2d[t["name"]]
                srcs = [by_name[sn] for sn in src_names]
                dims = [srcs[0]["dims"][0], sum(s["dims"][1] for s in srcs)]
                nb = sum(s["nbytes"] for s in srcs)
                assert nb == tensor_nbytes(dims, srcs[0]["ttype"])
                out_tensors.append({
                    "name": m_name, "dims": dims, "ttype": srcs[0]["ttype"],
                    "out_off": cur_off, "nbytes": nb, "merge2d": srcs,
                })
                cur_off = align_up(cur_off + nb, alignment)
            else:
                out_tensors.append({
                    "name": t["name"], "dims": t["dims"], "ttype": t["ttype"],
                    "out_off": cur_off, "nbytes": t["nbytes"], "src": t,
                })
                cur_off = align_up(cur_off + t["nbytes"], alignment)

        removed = len(tensors) - len(out_tensors)
        if split_tc_val_off is not None and removed > 0:
            new_tc = split_tc_old - removed
            fmts = {4: "<I", 5: "<i", 10: "<Q", 11: "<q"}
            fmt = fmts[split_tc_type]
            packed = struct.pack(fmt, new_tc)
            raw_kv[split_tc_val_off : split_tc_val_off + len(packed)] = packed
            print(f"Patched split.tensors.count: {split_tc_old} -> {new_tc}", flush=True)

        # Write output file
        with open(tmp, "wb") as wf:
            wf.write(struct.pack("<4sIQQ", b"GGUF", 3, len(out_tensors), n_kv))
            wf.write(raw_kv)
            for ot in out_tensors:
                nb_name = ot["name"].encode("utf-8")
                wf.write(struct.pack("<Q", len(nb_name)))
                wf.write(nb_name)
                wf.write(struct.pack("<I", len(ot["dims"])))
                for d in ot["dims"]:
                    wf.write(struct.pack("<Q", d))
                wf.write(struct.pack("<IQ", ot["ttype"], ot["out_off"]))
            pad = align_up(wf.tell(), alignment) - wf.tell()
            if pad:
                wf.write(b"\x00" * pad)
            out_data_start = wf.tell()

            BUF = 16 * 1024 * 1024
            def copy_tensor_bytes(src):
                f.seek(data_start + src["off"])
                rem = src["nbytes"]
                while rem > 0:
                    chunk = f.read(min(BUF, rem))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF reading {src['name']}")
                    wf.write(chunk)
                    rem -= len(chunk)

            for idx, ot in enumerate(out_tensors):
                target_pos = out_data_start + ot["out_off"]
                if wf.tell() < target_pos:
                    wf.write(b"\x00" * (target_pos - wf.tell()))
                assert wf.tell() == target_pos
                if "src" in ot:
                    copy_tensor_bytes(ot["src"])
                elif "merge2d" in ot:
                    for s in ot["merge2d"]:
                        copy_tensor_bytes(s)
                else:
                    tg, tu = ot["merge3d"]
                    n_exp = tg["dims"][2]
                    exp_bytes = tg["nbytes"] // n_exp
                    assert exp_bytes * n_exp == tg["nbytes"] == tu["nbytes"]
                    f.seek(data_start + tg["off"])
                    g_all = f.read(tg["nbytes"])
                    f.seek(data_start + tu["off"])
                    u_all = f.read(tu["nbytes"])
                    mv_g = memoryview(g_all)
                    mv_u = memoryview(u_all)
                    for e in range(n_exp):
                        s = e * exp_bytes
                        wf.write(mv_g[s : s + exp_bytes])
                        wf.write(mv_u[s : s + exp_bytes])
                if (idx + 1) % 200 == 0:
                    print(f"  wrote {idx + 1}/{len(out_tensors)} tensors...", flush=True)

    os.replace(tmp, out)
    print(f"Done! Wrote {out} ({out.stat().st_size / (1024**3):.2f} GiB)", flush=True)


if __name__ == "__main__":
    main()
