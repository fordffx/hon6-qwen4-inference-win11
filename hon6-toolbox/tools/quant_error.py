#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""20261211-07 · 离线逐张量量化误差（不加载模型、不建 GPU 上下文）
对每个「类型被改过」的张量：把 源 与 产物 各自反量化成 f32，算相对 RMSE = ||a-b|| / ||a||，按名字组汇总。
解码式子逐条抄自 12 号源码树 ggml/src/ggml-quants.c 的 dequantize_row_q4_K / q5_K / q6_K
与 ggml-quants.c:889 的 get_scale_min_k4（不是我自己推的）。
用法：python quant_error.py <源第一片.gguf> <产物.gguf> <输出前缀>
"""
import json
import math
import os
import re
import struct
import sys
from collections import defaultdict

import numpy as np

SC = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4),
      6: ("<f", 4), 7: ("<B", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}
TY = {0: "f32", 1: "f16", 8: "q8_0", 12: "q4_k", 13: "q5_k", 14: "q6_k", 23: "iq4_xs", 30: "bf16"}
BS = {0: (1, 4), 1: (1, 2), 30: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 23: (256, 132)}
SAMPLE_PER_GROUP = 3
MAX_TENSOR_BYTES = 600 * 1024 * 1024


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


def scan(path):
    """返回 (meta, {张量名: (dims, type, offset)}, data_start)"""
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        f.read(4)
        nten = struct.unpack("<Q", f.read(8))[0]
        nkv = struct.unpack("<Q", f.read(8))[0]
        meta = {}
        for _ in range(nkv):
            k = rs(f)
            t = struct.unpack("<I", f.read(4))[0]
            meta[k] = rv(f, t)
        tens = {}
        for _ in range(nten):
            nm = rs(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            ty = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            tens[nm] = (dims, ty, off)
        end = f.tell()
    align = int(meta.get("general.alignment", 32 * 1024 * 1024))
    return meta, tens, (end + align - 1) // align * align


def sm_arr(S):
    """S: (nb,12) uint8 → 8 组 (sc, m)，全向量化。抄 ggml-quants.c:889 的 get_scale_min_k4。"""
    S = S.astype(np.uint16)
    sc = np.empty((S.shape[0], 8), dtype=np.float32)
    mn = np.empty((S.shape[0], 8), dtype=np.float32)
    for j in range(4):
        sc[:, j] = S[:, j] & 63
        mn[:, j] = S[:, j + 4] & 63
    for j in range(4, 8):
        sc[:, j] = (S[:, j + 4] & 0xF) | ((S[:, j - 4] >> 6) << 4)
        mn[:, j] = (S[:, j + 4] >> 4) | ((S[:, j] >> 6) << 4)
    return sc, mn


def deq(b, ty, ne):
    """把一段量化数据反量化成 f32（一维，元素数 = ne）。布局抄 dequantize_row_q4_K/q5_K/q6_K。"""
    if ty in (0, 1, 30):
        dt = np.float32 if ty == 0 else np.float16
        return np.frombuffer(b, dtype=dt).astype(np.float32)
    if ty == 8:                                   # q8_0: d(f16) + int8[32]
        x = np.frombuffer(b, dtype=np.uint8).reshape(-1, 34)
        d = x[:, 0:2].copy().view(np.float16).astype(np.float32)
        qs = x[:, 2:].astype(np.int8).astype(np.float32)
        return (qs * d[:, None]).ravel()
    if ty in (12, 13):                            # q4_K / q5_K
        w = 144 if ty == 12 else 176
        x = np.frombuffer(b, dtype=np.uint8).reshape(-1, w)
        d = x[:, 0:2].copy().view(np.float16).astype(np.float32)[:, None]
        dm = x[:, 2:4].copy().view(np.float16).astype(np.float32)[:, None]
        sc, mn = sm_arr(x[:, 4:16])
        out = np.empty((x.shape[0], 256), dtype=np.float32)
        if ty == 12:                              # q4_K: qs[128] @16
            q = x[:, 16:144]
            for g in range(4):
                qg = q[:, 32 * g:32 * (g + 1)]
                out[:, 64 * g:64 * g + 32] = d * sc[:, 2 * g][:, None] * (qg & 0xF).astype(np.float32) \
                    - dm * mn[:, 2 * g][:, None]
                out[:, 64 * g + 32:64 * (g + 1)] = d * sc[:, 2 * g + 1][:, None] * (qg >> 4).astype(np.float32) \
                    - dm * mn[:, 2 * g + 1][:, None]
        else:                                     # q5_K: qh[32] @16, qs[128] @48
            qh, qs = x[:, 16:48], x[:, 48:176]
            for g in range(4):
                ql = qs[:, 32 * g:32 * (g + 1)]
                u1 = np.uint8(1 << (2 * g))
                u2 = np.uint8(2 << (2 * g))
                lo = (ql & 0xF).astype(np.float32) + np.where((qh & u1) != 0, 16.0, 0.0)
                hi = (ql >> 4).astype(np.float32) + np.where((qh & u2) != 0, 16.0, 0.0)
                out[:, 64 * g:64 * g + 32] = d * sc[:, 2 * g][:, None] * lo - dm * mn[:, 2 * g][:, None]
                out[:, 64 * g + 32:64 * (g + 1)] = d * sc[:, 2 * g + 1][:, None] * hi - dm * mn[:, 2 * g + 1][:, None]
        return out.ravel()
    if ty == 14:                                  # q6_K: ql[128] qh[64] scales[8]f16 d f16
        x = np.frombuffer(b, dtype=np.uint8).reshape(-1, 210)
        d = x[:, 208:210].copy().view(np.float16).astype(np.float32)[:, None]
        scl = x[:, 192:208].copy().view(np.float16).astype(np.float32)
        ql, qh = x[:, 0:128], x[:, 128:192]
        out = np.empty((x.shape[0], 256), dtype=np.float32)
        for n in range(2):
            qln, qhn = ql[:, 64 * n:64 * n + 64], qh[:, 32 * n:32 * n + 32]
            for l in range(32):
                is_ = 0 if l < 16 else 1
                q1 = ((qln[:, l] & 0xF) | (((qhn[:, l] >> 0) & 3) << 4)).astype(np.float32) - 32.0
                q2 = ((qln[:, l + 32] & 0xF) | (((qhn[:, l] >> 2) & 3) << 4)).astype(np.float32) - 32.0
                q3 = ((qln[:, l] >> 4) | (((qhn[:, l] >> 4) & 3) << 4)).astype(np.float32) - 32.0
                q4 = ((qln[:, l + 32] >> 4) | (((qhn[:, l] >> 6) & 3) << 4)).astype(np.float32) - 32.0
                out[:, l] = d[:, 0] * scl[:, is_ + 0] * q1
                out[:, l + 32] = d[:, 0] * scl[:, is_ + 2] * q2
                out[:, l + 64] = d[:, 0] * scl[:, is_ + 4] * q3
                out[:, l + 96] = d[:, 0] * scl[:, is_ + 6] * q4
        return out.ravel()
    raise ValueError("没实现的类型：%s" % TY.get(ty, ty))


def read_tensor(path, data_start, dims, ty, off, nmax):
    bs, tsz = BS[ty]
    ne = 1
    for dd in dims:
        ne *= dd
    if ne > nmax:
        ne = nmax - (nmax % bs)
    raw_len = (ne // bs) * tsz
    with open(path, "rb") as f:
        f.seek(data_start + off)
        b = f.read(raw_len)
    return deq(b, ty, ne)[:ne]


def group(nm):
    m = re.match(r"blk\.\d+\.(.+?)\.weight$", nm)
    return m.group(1) if m else re.sub(r"\.weight$", "", nm)


def main():
    src_p, out_p, tag = sys.argv[1], sys.argv[2], sys.argv[3]
    here = os.path.dirname(os.path.abspath(__file__))
    _m, src_t, src_ds = scan(src_p)
    _m2, out_t, out_ds = scan(out_p)
    changed = [(nm, src_t[nm][1], out_t[nm][1]) for nm in out_t
               if nm in src_t and src_t[nm][1] != out_t[nm][1]]
    per_group = defaultdict(list)
    for nm, t0, t1 in changed:
        per_group[group(nm)].append((nm, t0, t1))
    rows = []
    for gname, lst in sorted(per_group.items()):
        lst.sort(key=lambda x: x[0])
        for nm, t0, t1 in lst[:SAMPLE_PER_GROUP]:
            dims = out_t[nm][0]
            try:
                a = read_tensor(src_p, src_ds, dims, t0, src_t[nm][2], MAX_TENSOR_BYTES)
                b = read_tensor(out_p, out_ds, dims, t1, out_t[nm][2], MAX_TENSOR_BYTES)
                k = min(a.size, b.size)
                a, b = a[:k], b[:k]
                num = float(np.sqrt(np.mean((a - b) ** 2)))
                den = float(np.sqrt(np.mean(a ** 2))) or 1e-12
                corr = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
                rows.append({"group": gname, "tensor": nm, "src_type": TY.get(t0, t0), "new_type": TY.get(t1, t1),
                             "elems": k, "rel_rmse": round(num / den, 5), "corr": round(corr, 6),
                             "max_abs": round(float(np.max(np.abs(a - b))), 4), "src_std": round(den, 5)})
            except Exception as e:
                rows.append({"group": gname, "tensor": nm, "error": "%s: %s" % (type(e).__name__, e)})
    agg = defaultdict(list)
    for r in rows:
        if "rel_rmse" in r:
            agg[r["group"]].append(r["rel_rmse"])
    corrs = [r["corr"] for r in rows if "corr" in r]
    summary = [{"group": gname, "changed_total": len(per_group[gname]), "sampled": len(v),
                "rel_rmse_mean": round(float(np.mean(v)), 5), "rel_rmse_max": round(float(np.max(v)), 5)}
               for gname, v in sorted(agg.items(), key=lambda x: -np.mean(x[1]))]
    with open(os.path.join(here, "error-%s.json" % tag), "w", encoding="utf-8") as f:
        json.dump({"src": src_p, "out": out_p, "changed_tensors_total": len(changed),
                   "by_group": {g: len(v) for g, v in per_group.items()},
                   "summary": summary, "detail": rows}, f, ensure_ascii=False, indent=1)
    with open(os.path.join(here, "error-%s.csv" % tag), "w", encoding="utf-8", newline="") as f:
        f.write("组,改动张量数,取样数,相对RMSE均值,相对RMSE最大\n")
        for s in summary:
            f.write("%s,%d,%d,%.5f,%.5f\n" % (s["group"], s["changed_total"], s["sampled"], s["rel_rmse_mean"], s["rel_rmse_max"]))
    if corrs:
        print("解码自检：与源张量的相关性 min=%.5f（布局解错会接近 0）" % min(corrs))
    print("改动张量总数 = %d" % len(changed))
    for s in summary:
        print("  %-24s 改动 %3d 取样 %d  相对RMSE 均 %.5f 最大 %.5f"
              % (s["group"], s["changed_total"], s["sampled"], s["rel_rmse_mean"], s["rel_rmse_max"]))


if __name__ == "__main__":
    main()
