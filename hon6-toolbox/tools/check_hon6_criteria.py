#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""20261211-03 · 对任意 GGUF（单文件或分片）跑 hon6t 挂载判据的元数据级判定，不加载权重、不建 GPU 上下文。
用法：python check_hon6_criteria.py <第一片或单文件.gguf> [更多片...]"""
import json
import os
import re
import struct
import sys
from collections import Counter

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

TY = {0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 4: "q5_0", 5: "q5_1", 8: "q8_0", 10: "q2_k",
      11: "q3_k", 12: "q4_k", 13: "q5_k", 14: "q6_k", 20: "iq4_nl", 23: "iq4_xs", 30: "bf16", 42: "q2_0"}
SC = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4),
      6: ("<f", 4), 7: ("<B", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}
KQ = {8, 12, 13, 14, 23}                                              # hon6t.cpp:337
CHECKED = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_down_shexp", "hc_attn_up", "hc_ffn_up"]
NE, HC, LOS, NFF = 2048, 4, 260, 512                                  # hon6-fused.cuh:7-8, hon6-t.cuh:18


def rs(f):
    n = struct.unpack("<Q", f.read(8))[0]
    if n > 200000:
        raise ValueError("bad string length")
    return f.read(n).decode("utf-8", "replace")


def rv(f, t):
    if t == 8:
        return rs(f)
    if t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if et == 8:
            return [rs(f) for _ in range(n)]
        fmt, sz = SC[et]
        f.read(sz * n)
        return None
    fmt, sz = SC[t]
    return struct.unpack(fmt, f.read(sz))[0]


def head(path):
    meta, tens = {}, []
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("不是 GGUF：%s" % path)
        f.read(4)
        nten = struct.unpack("<Q", f.read(8))[0]
        nkv = struct.unpack("<Q", f.read(8))[0]
        for _ in range(nkv):
            k = rs(f)
            t = struct.unpack("<I", f.read(4))[0]
            meta[k] = rv(f, t)
        for _ in range(nten):
            nm = rs(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            ty = struct.unpack("<I", f.read(4))[0]
            struct.unpack("<Q", f.read(8))[0]
            tens.append((nm, dims, ty))
    return meta, tens


def check(paths):
    meta, tens = {}, []
    for p in paths:
        m, t = head(p)
        meta.update(m)
        tens += t
    arch = meta.get("general.architecture")
    mk = lambda k: meta.get(arch + "." + k)
    n_all = int(mk("block_count"))
    n_nextn = int(mk("nextn_predict_layers") or 0)
    n_layer = n_all - n_nextn
    out = {"file": paths, "arch": arch, "tensors": len(tens), "bytes": sum(os.path.getsize(p) for p in paths),
           "type_histogram": dict(Counter(TY.get(t, str(t)) for _n, _d, t in tens)),
           "n_layer_checked": n_layer}
    dims_ok = (mk("embedding_length") == NE and mk("hyper_connection.count") == HC
               and (int(mk("hyper_connection.low_rank") or 0) + HC == LOS)
               and mk("expert_feed_forward_length") == NFF
               and mk("expert_shared_feed_forward_length") == NFF)
    out["criterion_A_dims"] = {"pass": dims_ok,
                               "values": {"embedding_length": mk("embedding_length"),
                                          "hyper_connection.count": mk("hyper_connection.count"),
                                          "hyper_connection.low_rank": mk("hyper_connection.low_rank"),
                                          "expert_feed_forward_length": mk("expert_feed_forward_length"),
                                          "expert_shared_feed_forward_length": mk("expert_shared_feed_forward_length")}}
    bad = {}
    for nm, d, t in tens:
        m = re.match(r"blk\.(\d+)\.(.+?)\.weight$", nm)
        if not m:
            continue
        il, g = int(m.group(1)), m.group(2)
        if g in CHECKED and il < n_layer and t not in KQ:
            bad.setdefault(g, []).append((nm, TY.get(t, str(t))))
    out["criterion_B_layer_types"] = {"pass": not bad, "offending": {k: len(v) for k, v in bad.items()},
                                      "examples": [x for v in bad.values() for x in v[:2]]}
    gt, ut = {}, {}
    for nm, d, t in tens:
        m = re.match(r"blk\.(\d+)\.(ffn_gate_exps|ffn_up_exps)\.weight$", nm)
        if m and int(m.group(1)) < n_layer:
            (gt if "gate" in m.group(2) else ut)[int(m.group(1))] = TY.get(t, str(t))
    diff = [il for il in gt if ut.get(il) != gt[il]]
    out["criterion_C_gate_up_same_type"] = {"pass": not diff, "mismatch_layers": diff[:5]}
    tok = [TY.get(t, str(t)) for nm, d, t in tens if nm == "token_embd.weight"]
    out["criterion_D_token_embd"] = {"pass": bool(tok) and tok[0] in ("q4_k", "iq4_nl", "q8_0"), "type": tok}
    nx = sorted(nm for nm, _d, _t in tens if "nextn" in nm)
    out["nextn_tensors"] = {"count": len(nx), "names": nx}
    dense4 = all(TY.get(t, "") == want for nm, d, t in tens
                 for want, pat in (("q5_k", "ffn_gate_exps"), ("q6_k", "ffn_down_exps"), ("q4_k", "ffn_down_shexp"))
                 if nm.endswith("." + pat + ".weight"))
    out["dense4_pattern"] = dense4                       # 不是门槛，只决定 HON6_GU8/HON6_DS
    out["would_mount"] = bool(dims_ok and not bad and not diff and out["criterion_D_token_embd"]["pass"])
    return out


def main():
    groups = []
    for a in sys.argv[1:]:
        groups.append(a)
    if not groups:
        groups = [r"C:\Users\FFX\.lmstudio\models\unsloth\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf",
                  r"C:\Users\FFX\.lmstudio\models\unsloth\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf"]
    r = check(groups)
    print(json.dumps(r, ensure_ascii=False, indent=1))
    here = os.path.dirname(os.path.abspath(__file__))
    tag = "new" if "hon6q8" in groups[0] else "src"
    open(os.path.join(here, "criteria-%s.json" % tag), "w", encoding="utf-8").write(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
