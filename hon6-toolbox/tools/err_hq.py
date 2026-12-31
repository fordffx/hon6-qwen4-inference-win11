#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""20261213-05 · hq-v34 相对其源（本机 UD-Q8_K_XL）的逐张量量化误差

不加载模型、不建 GPU 上下文、不写大文件；只读 + 抽样计算。

做法沿用 20261211-07/quant_error.py（反量化式子抄自 12 号源码树 ggml-quants.c，
不是自己推的），在它之上加三件事：
  1) 源是**两片** GGUF（split.count=2），张量表要合并、偏移按所在片解析；
  2) 按「族 × (源类型→产物类型)」汇总，而不是只按族 —— 因为同一个族里既有
     一跳张量（源=bf16/f32，等于真值）也有二跳张量（源=q8_0，已在公网档里损失过一次）；
  3) 同一族里两种都有时，直接给出「二跳 − 一跳」的差值 = 二次量化额外付的代价。

用法：python err_hq.py            （路径写死在本机，只读）
输出：err-hq.json / err-hq.csv（同目录）
"""
import json
import os
import re
import struct
import sys
from collections import Counter, defaultdict

import numpy as np

# toolbox 版：quant_error.py 的读数函数（TY/BS/sm_arr/rs/rv）已复制进本目录
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quant_error import TY, BS, sm_arr, rs, rv  # noqa: E402

# 两个坑（都会让误差表全是垃圾，且**不报错**）：
#  坑 A：20261111-07/quant_error.py 的 deq() 广播写错 —— d 已经是 (n,1)，又写 d[:, None]
#        变成 (n,1,1)，qs*d[:,None] 变 (n,n,32)；K-quant 分支同样错。本文件重写 deq，
#        公式仍抄自 ggml-quants.c，只修广播。另外 bf16 不是 f16：它是 f32 的高 16 位。
#  坑 B：同一个文件把 data_start 按 `general.alignment` 缺省 32 MiB 对齐，实测这两个文件的
#        数据段其实从 align_up(header_end, 4096) = 11,010,048 开始（用 f32 张量探针验证：
#        32 MiB 口径下 std=inf / 值域离谱，4096 口径下 std≈0.028、与 dense4 里同一个未改动
#        张量逐位一致）。下面 gscan() 自己算，并做一次 f32 自检。


def gscan(path):
    import struct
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
    # 对齐值：这两个文件都没有 general.alignment。用「张量偏移连续 + 文件总大小」反推校核：
    #   产物：header end 11,006,533 → align 32 → 11,006,560；11,006,560 + 张量总长 48,322,375,680
    #         = 48,333,382,240 = 文件大小（正好）；align 4096 会多出 3,488 B（放不下）。
    #   源片1：header end 11,006,556 → align 32 → 11,006,560 + 40,519,163,392 = 40,530,169,952
    #         = 片1 大小（正好）。
    align = int(meta.get("general.alignment", 32))
    data_start = (end + align - 1) // align * align
    # f32 自检：拿一个未量化的 f32 张量，值必须正常
    probe = next((nm for nm, (d, ty, o) in tens.items() if ty == 0 and int(np.prod(d)) > 64), None)
    if probe:
        d, ty, o = tens[probe]
        with open(path, "rb") as f:
            f.seek(data_start + o)
            a = np.frombuffer(f.read(4 * 64), dtype=np.float32)
        if not (np.isfinite(a).all() and np.abs(a).max() < 10):
            raise SystemExit("data_start 自检失败：%s 在 %d 处读出来不是正常 f32（%s）"
                             % (probe, data_start, a[:4]))
    return meta, tens, data_start


def deq(b, ty):
    if ty == 0:
        return np.frombuffer(b, dtype=np.float32)
    if ty == 1:
        return np.frombuffer(b, dtype=np.float16).astype(np.float32)
    if ty == 30:                                      # bf16 = f32 的高 16 位
        return (np.frombuffer(b, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    if ty == 8:                                       # q8_0: d(f16)+int8[32]
        x = np.frombuffer(b, dtype=np.uint8).reshape(-1, 34)
        d = x[:, 0:2].copy().view(np.float16).astype(np.float32)
        qs = x[:, 2:].astype(np.int8).astype(np.float32)
        return (qs * d).ravel()
    if ty in (12, 13):                                # q4_K / q5_K
        w = 144 if ty == 12 else 176
        x = np.frombuffer(b, dtype=np.uint8).reshape(-1, w)
        d = x[:, 0:2].copy().view(np.float16).astype(np.float32)
        dm = x[:, 2:4].copy().view(np.float16).astype(np.float32)
        sc, mn = sm_arr(x[:, 4:16])
        out = np.empty((x.shape[0], 256), dtype=np.float32)
        # d/dm/sc/mn 都是「每块一个标量」，先按行相乘成 (n,)，再用 [:, None] 广播到 (n,64)
        dd, mm = d[:, 0], dm[:, 0]
        if ty == 12:
            q = x[:, 16:144]
            for g in range(4):
                qg = q[:, 32 * g:32 * (g + 1)]
                out[:, 64 * g:64 * g + 32] = (dd * sc[:, 2 * g])[:, None] * (qg & 0xF).astype(np.float32) \
                    - (mm * mn[:, 2 * g])[:, None]
                out[:, 64 * g + 32:64 * (g + 1)] = (dd * sc[:, 2 * g + 1])[:, None] * (qg >> 4).astype(np.float32) \
                    - (mm * mn[:, 2 * g + 1])[:, None]
        else:
            # q5_K：qh 只有 32 字节，但服务 4 个组 —— 同一个 qh[l] 在不同组用不同 bit 对
            # （ggml-quants.c:1754-1763：u1=1,2 起步，每轮 <<=2）。ql 每组 32 字节，与 qh 一一对应。
            qh, qs = x[:, 16:48], x[:, 48:176]
            for g in range(4):
                ql = qs[:, 32 * g:32 * (g + 1)]
                u1, u2 = np.uint8(1 << (2 * g)), np.uint8(2 << (2 * g))
                lo = (ql & 0xF).astype(np.float32) + np.where((qh & u1) != 0, 16.0, 0.0)
                hi = (ql >> 4).astype(np.float32) + np.where((qh & u2) != 0, 16.0, 0.0)
                out[:, 64 * g:64 * g + 32] = (dd * sc[:, 2 * g])[:, None] * lo - (mm * mn[:, 2 * g])[:, None]
                out[:, 64 * g + 32:64 * (g + 1)] = (dd * sc[:, 2 * g + 1])[:, None] * hi - (mm * mn[:, 2 * g + 1])[:, None]
        return out.ravel()
    if ty == 14:                                      # q6_K: ql[128] qh[64] scales=int8[16] d f16
        # ggml-common.h:362-368 → scales 是 **int8[16]**（不是 8 个 f16！20261211-07 那份按 f16 读，
        # 解出来的 scale 是乱码，所以那轮的 q6_K 数全是假的）。式子抄 ggml-quants.c:1949-1978。
        x = np.frombuffer(b, dtype=np.uint8).reshape(-1, 210)
        d = x[:, 208:210].copy().view(np.float16).astype(np.float32)[:, 0]
        scl = x[:, 192:208].astype(np.int8).astype(np.float32)
        ql, qh = x[:, 0:128], x[:, 128:192]
        out = np.empty((x.shape[0], 256), dtype=np.float32)
        for n in range(2):
            qln, qhn = ql[:, 64 * n:64 * n + 64], qh[:, 32 * n:32 * n + 32]
            base = 8 * n
            for l in range(32):
                is_ = 0 if l < 16 else 1
                q1 = ((qln[:, l] & 0xF) | (((qhn[:, l] >> 0) & 3) << 4)).astype(np.float32) - 32.0
                q2 = ((qln[:, l + 32] & 0xF) | (((qhn[:, l] >> 2) & 3) << 4)).astype(np.float32) - 32.0
                q3 = ((qln[:, l] >> 4) | (((qhn[:, l] >> 4) & 3) << 4)).astype(np.float32) - 32.0
                q4 = ((qln[:, l + 32] >> 4) | (((qhn[:, l] >> 6) & 3) << 4)).astype(np.float32) - 32.0
                # 注意列偏移 128*n：C 里 y 每半个 super-block 前进 128（ggml-quants.c:1972）
                out[:, 128 * n + l] = d * scl[:, base + is_ + 0] * q1
                out[:, 128 * n + l + 32] = d * scl[:, base + is_ + 2] * q2
                out[:, 128 * n + l + 64] = d * scl[:, base + is_ + 4] * q3
                out[:, 128 * n + l + 96] = d * scl[:, base + is_ + 6] * q4
        return out.ravel()
    raise ValueError("没实现的类型：%s" % ty)


def deq_scalar(b, ty):
    """逐块逐元素的「笨版」反量化，完全照 C 的循环写。只用来给向量版做自检。"""
    if ty == 0:
        return np.frombuffer(b, dtype=np.float32)
    if ty == 1:
        return np.frombuffer(b, dtype=np.float16).astype(np.float32)
    if ty == 30:
        out = np.empty(len(b) // 2, dtype=np.float32)
        u = np.frombuffer(b, dtype="<u2")
        for i in range(u.size):
            out[i] = struct.unpack("<f", struct.pack("<I", int(u[i]) << 16))[0]
        return out
    if ty == 8:
        nb = len(b) // 34
        x = np.frombuffer(b, dtype=np.uint8).reshape(nb, 34)
        y = np.zeros((nb, 32), dtype=np.float32)
        for i in range(nb):
            d = float(x[i, 0:2].copy().view(np.float16)[0])
            for j in range(32):
                y[i, j] = d * np.int8(x[i, 2 + j])
        return y.ravel()
    if ty == 14:
        nb = len(b) // 210
        x = np.frombuffer(b, dtype=np.uint8).reshape(nb, 210)
        y = np.zeros((nb, 256), dtype=np.float32)
        for i in range(nb):
            d = float(x[i, 208:210].copy().view(np.float16)[0])
            ql, qh, sc = x[i, 0:128], x[i, 128:192], x[i, 192:208].astype(np.int8)
            p = 0
            for n in range(2):
                for l in range(32):
                    i2 = l // 16
                    q1 = np.int8((ql[l + 64 * n] & 0xF) | (((qh[l + 32 * n] >> 0) & 3) << 4)) - 32
                    q2 = np.int8((ql[l + 32 + 64 * n] & 0xF) | (((qh[l + 32 * n] >> 2) & 3) << 4)) - 32
                    q3 = np.int8((ql[l + 64 * n] >> 4) | (((qh[l + 32 * n] >> 4) & 3) << 4)) - 32
                    q4 = np.int8((ql[l + 32 + 64 * n] >> 4) | (((qh[l + 32 * n] >> 6) & 3) << 4)) - 32
                    y[i, p + l] = d * sc[8 * n + i2 + 0] * q1
                    y[i, p + l + 32] = d * sc[8 * n + i2 + 2] * q2
                    y[i, p + l + 64] = d * sc[8 * n + i2 + 4] * q3
                    y[i, p + l + 96] = d * sc[8 * n + i2 + 6] * q4
                p += 128
        return y.ravel()
    if ty in (12, 13):
        w = 144 if ty == 12 else 176
        nb = len(b) // w
        x = np.frombuffer(b, dtype=np.uint8).reshape(nb, w)
        y = np.zeros((nb, 256), dtype=np.float32)
        for i in range(nb):
            d = float(x[i, 0:2].copy().view(np.float16)[0])
            dm = float(x[i, 2:4].copy().view(np.float16)[0])
            S = x[i, 4:16]
            sc, mn = [0.0] * 8, [0.0] * 8
            for j in range(4):
                sc[j] = S[j] & 63
                mn[j] = S[j + 4] & 63
            for j in range(4, 8):
                sc[j] = (S[j + 4] & 0xF) | ((S[j - 4] >> 6) << 4)
                mn[j] = (S[j + 4] >> 4) | ((S[j] >> 6) << 4)
            qh = x[i, 16:48] if ty == 13 else None
            qs = x[i, 16:144] if ty == 12 else x[i, 48:176]
            for g in range(4):
                for j in range(32):
                    lo = (qs[32 * g + j] & 0xF)
                    hi = (qs[32 * g + j] >> 4)
                    if ty == 13:
                        lo += 16 if (qh[j] & (1 << (2 * g))) else 0
                        hi += 16 if (qh[j] & (2 << (2 * g))) else 0
                    y[i, 64 * g + j] = d * sc[2 * g] * lo - dm * mn[2 * g]
                    y[i, 64 * g + 32 + j] = d * sc[2 * g + 1] * hi - dm * mn[2 * g + 1]
        return y.ravel()
    raise ValueError("selfcheck 不支持 %s" % ty)


def selfcheck(path, data_start, tens):
    """对每种量化类型，取 4 个真实块，比较向量版与笨版；不一致就中止（不产出假表）。"""
    seen = {}
    for nm, (d, ty, off) in sorted(tens.items(), key=lambda kv: kv[1][2]):
        if ty in seen:
            continue
        bs, tsz = BS[ty]
        with open(path, "rb") as f:
            f.seek(data_start + off)
            b = f.read(4 * tsz)
        a = deq(b, ty); c = deq_scalar(b, ty)
        mx = float(np.abs(a - c).max())
        seen[ty] = {"tensor": nm, "max_abs_diff": round(mx, 8), "identical": mx == 0.0}
        if mx != 0.0:
            raise SystemExit("自检失败：%s 向量版与逐块版最大差 %.6g（张量 %s）" % (TY.get(ty, ty), mx, nm))
    return seen


def read_tensor(path, data_start, dims, ty, off, nmax):
    bs, tsz = BS[ty]
    ne = 1
    for dd in dims:
        ne *= dd
    if ne > nmax:
        ne = nmax - (nmax % bs)
    with open(path, "rb") as f:
        f.seek(data_start + off)
        b = f.read((ne // bs) * tsz)
    return deq(b, ty)[:ne]

SRC_PARTS = [
    r"C:/Users/FFX/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf",
    r"C:/Users/FFX/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf",
]
HQ = r"C:/Users/FFX/Documents/openbot/hon6-Qwen4-35B-A3B-bf16/04-hq/out/Qwen4-35B-A3B-hq-v34.gguf"
HERE = os.path.dirname(os.path.abspath(__file__))

# 每族取样数：专家族张量极大，只取 2 个就够看出量级；小族取 3 个。
SAMPLE = {"default": 3, "ffn_down_exps": 2, "ffn_gate_exps": 2, "ffn_up_exps": 2,
          "ffn_down_shexp": 2, "ffn_gate_shexp": 2, "ffn_up_shexp": 2,
          "hc_attn_up": 2, "hc_ffn_up": 2, "hc_attn_down_inject": 2, "hc_ffn_down_inject": 2,
          "attn_qkv_gate": 2, "per_layer_token_embd": 1}
# 单个张量最多取多少个元素（控制内存：元素数 × 4 B 就是 f32 副本大小）
ELEM_CAP = 200 * 1024 * 1024


def _size_bytes(dims, ty):
    bs, tsz = BS[ty]
    ne = 1
    for d in dims:
        ne *= d
    return (ne // bs) * tsz


def fam(nm):
    m = re.match(r"blk\.\d+\.(.+?)\.weight$", nm)
    return m.group(1) if m else re.sub(r"\.(weight|bias)$", "", nm)


def main(src_parts=None, out_path=None, tag=None):
    global SRC_PARTS, HQ
    SRC_PARTS = src_parts or SRC_PARTS
    HQ = out_path or HQ
    tag = tag or "err-hq"
    src, src_of, part_of = {}, {}, {}
    src_meta, src_t_p1, src_ds_p1 = None, None, None
    for i, p in enumerate(SRC_PARTS):
        _m, t, ds = gscan(p)
        if i == 0:
            src_meta, src_t_p1, src_ds_p1 = _m, t, ds
        for nm, v in t.items():          # v = (dims, type, offset)
            src[nm] = (v[0], v[1])
            src_of[nm] = (ds, v[2])
            part_of[nm] = i + 1
    _m2, hq_t, hq_ds = gscan(HQ)
    # 解码器自检：向量版必须与「逐块逐元素」笨版完全一致，否则直接中止
    checks = {}
    for lab, path, ds, tt in (("src", SRC_PARTS[0], src_ds_p1, src_t_p1), ("prod", HQ, hq_ds, hq_t)):
        for k, v in selfcheck(path, ds, tt).items():
            checks["%s:%s" % (lab, TY.get(k, k))] = v

    changed, same = [], 0
    for nm, (dims, t1, _off) in hq_t.items():
        if nm not in src:
            changed.append((nm, "MISSING", t1))
            continue
        t0 = src[nm][1]
        if t0 == t1:
            same += 1
        else:
            changed.append((nm, t0, t1))

    per = defaultdict(list)
    for nm, t0, t1 in changed:
        per[(fam(nm), TY.get(t0, t0), TY.get(t1, t1))].append(nm)

    rows = []
    for (g, s0, s1), names in sorted(per.items()):
        names.sort()
        for nm in names[:SAMPLE.get(g, SAMPLE["default"])]:
            dims, t0 = src[nm]
            t1 = hq_t[nm][1]
            ds, off = src_of[nm]
            try:
                a = read_tensor(SRC_PARTS[part_of[nm] - 1], ds, dims, t0, off, ELEM_CAP)
                b = read_tensor(HQ, hq_ds, dims, t1, hq_t[nm][2], ELEM_CAP)
                k = min(a.size, b.size)
                a, b = a[:k], b[:k]
                num = float(np.sqrt(np.mean((a - b) ** 2)))
                den = float(np.sqrt(np.mean(a ** 2))) or 1e-12
                corr = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
                rows.append({"family": g, "src_type": s0, "new_type": s1, "tensor": nm,
                             "src_part": part_of[nm], "elems": int(k),
                             "rel_rmse": round(num / den, 5), "corr": round(corr, 6),
                             "rmse_abs": round(num, 6), "src_rms": round(den, 6),
                             "hop": "one" if s0 in ("bf16", "f32", "f16") else "two"})
            except Exception as e:
                rows.append({"family": g, "src_type": s0, "new_type": s1, "tensor": nm,
                             "error": "%s: %s" % (type(e).__name__, e)})

    agg = defaultdict(list)
    for r in rows:
        if "rel_rmse" in r:
            agg[(r["family"], r["src_type"], r["new_type"], r["hop"])].append(r)
    summary = []
    for (g, s0, s1, hop), rs in sorted(agg.items(), key=lambda x: -np.mean([r["rel_rmse"] for r in x[1]])):
        v = [r["rel_rmse"] for r in rs]
        summary.append({"family": g, "src_type": s0, "new_type": s1, "hop": hop,
                        "changed_tensors": len(per[(g, s0, s1)]), "sampled": len(rs),
                        "rel_rmse_mean": round(float(np.mean(v)), 5),
                        "rel_rmse_min": round(float(np.min(v)), 5),
                        "rel_rmse_max": round(float(np.max(v)), 5),
                        "corr_min": round(min(r["corr"] for r in rs), 6),
                        "weight_GiB_in_prod": round(sum(
                            _size_bytes(hq_t[nm][0], hq_t[nm][1]) for nm in per[(g, s0, s1)]) / (1024 ** 3), 3)})

    # 同族一跳 vs 二跳 直接对照（这就是「二次量化多付了多少」，实测非推断）
    hops = defaultdict(dict)
    for s in summary:
        hops[s["family"]][s["hop"]] = s
    both = []
    for g, d in sorted(hops.items()):
        if "one" in d and "two" in d:
            e1, e2 = d["one"]["rel_rmse_mean"], d["two"]["rel_rmse_mean"]
            both.append({"family": g, "new_type": d["one"]["new_type"],
                         "one_hop(bf16->q)": e1, "two_hop(q8_0->q)": e2,
                         "delta": round(e2 - e1, 5),
                         "implied_q8_0_loss": round(float(np.sqrt(max(e2 ** 2 - e1 ** 2, 0.0))), 5),
                         "n_one_hop_tensors": d["one"]["changed_tensors"],
                         "n_two_hop_tensors": d["two"]["changed_tensors"]})

    # 按族合并（验收①要的「族→误差」）
    byfam = defaultdict(list)
    for s in summary:
        byfam[s["family"]].append(s)
    fam_rows = []
    for g, lst in sorted(byfam.items(), key=lambda x: -max(s["rel_rmse_mean"] for s in x[1])):
        w = [s["changed_tensors"] for s in lst]
        mean = float(np.average([s["rel_rmse_mean"] for s in lst], weights=w))
        fam_rows.append({"family": g, "mapping": " / ".join("%s->%s" % (s["src_type"], s["new_type"]) for s in lst),
                         "changed_tensors": sum(w), "sampled": sum(s["sampled"] for s in lst),
                         "rel_rmse_weighted": round(mean, 5),
                         "rel_rmse_worst": round(max(s["rel_rmse_mean"] for s in lst), 5),
                         "weight_GiB": round(sum(s["weight_GiB_in_prod"] for s in lst), 3)})

    # 总体判定：按「产物里实际字节数」加权，不按张量个数（专家族一个张量就几百 MiB）
    tot_bytes = 0
    wsum = 0.0
    wsum_onehop = 0.0
    hop_one = {}
    for s in summary:
        if s["hop"] == "one":
            hop_one[(s["family"], s["new_type"])] = s["rel_rmse_mean"]
    for s in summary:
        e = s["changed_tensors"] and s["weight_GiB_in_prod"] * (1024 ** 3) or 0
        tot_bytes += e
        wsum += e * s["rel_rmse_mean"]
        # 「若从 bf16 直产同配方」：同族若有实测一跳值就用它，否则沿用本族值（标 same）
        wsum_onehop += e * hop_one.get((s["family"], s["new_type"]), s["rel_rmse_mean"])
    overall = wsum / tot_bytes if tot_bytes else 0.0
    overall_onehop = wsum_onehop / tot_bytes if tot_bytes else 0.0
    verdict = {"changed_weight_GiB": round(tot_bytes / (1024 ** 3), 3),
               "rel_rmse_byte_weighted": round(overall, 5),
               "rel_rmse_byte_weighted_if_direct_from_bf16": round(overall_onehop, 5),
               "extra_from_second_hop": round(overall - overall_onehop, 5),
               "note": "「直产」列只在同族同时存在一跳与二跳张量时才是实测替换；"
                       "没有一跳样本的族沿用同族同目标类型的值，等价于假设一跳误差与该族相同"}

    out = {"task": "20261213-05", "src": SRC_PARTS, "out": HQ, "decoder_selfcheck": checks,
           "overall": verdict,
           "elems_cap_per_tensor": ELEM_CAP,
           "tensors_in_prod": len(hq_t), "tensors_in_src": len(src),
           "tensors_unchanged": same, "tensors_changed": len(changed),
           "missing_in_src": [nm for nm, t0, _ in changed if t0 == "MISSING"],
           "by_family": fam_rows, "by_family_type_hop": summary,
           "one_vs_two_hop": both, "detail": rows}
    with open(os.path.join(HERE, "%s.json" % tag), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(HERE, "%s.csv" % tag), "w", encoding="utf-8", newline="") as f:
        f.write("族,映射(源->产物),跳数,改动张量数,取样数,相对RMSE均值,相对RMSE最小,相对RMSE最大,相关性最小,产物内权重GiB\n")
        for s in summary:
            f.write("%s,%s->%s,%s,%d,%d,%.5f,%.5f,%.5f,%.6f,%.3f\n" % (
                s["family"], s["src_type"], s["new_type"], s["hop"], s["changed_tensors"],
                s["sampled"], s["rel_rmse_mean"], s["rel_rmse_min"], s["rel_rmse_max"],
                s["corr_min"], s["weight_GiB_in_prod"]))

    cr = [r["corr"] for r in rows if "corr" in r]
    print("解码器自检（向量版 vs 逐块笨版，必须完全一致）：%s"
          % ", ".join("%s=%s" % (k, "OK" if v["identical"] else "FAIL") for k, v in sorted(checks.items())))
    print("解码自检：与源张量相关性 min=%.5f（布局解错会接近 0）" % min(cr))
    print("产物张量 %d ｜ 源张量 %d ｜ 类型未变 %d ｜ 改动 %d ｜ 取样 %d 格"
          % (len(hq_t), len(src), same, len(changed), len(rows)))
    print("\n族 -> 产物 误差（按族合并）")
    for r in fam_rows:
        print("  %-24s %-26s 改动 %3d 取样 %2d  相对RMSE 加权 %.5f 最差 %.5f  权重 %.3f GiB"
              % (r["family"], r["mapping"], r["changed_tensors"], r["sampled"],
                 r["rel_rmse_weighted"], r["rel_rmse_worst"], r["weight_GiB"]))
    print("\n总体（按产物字节加权）：改动权重 %.3f GiB ｜ 相对RMSE %.5f ｜ 若 bf16 直产 %.5f ｜ 二次量化多付 %+0.5f"
          % (verdict["changed_weight_GiB"], verdict["rel_rmse_byte_weighted"],
             verdict["rel_rmse_byte_weighted_if_direct_from_bf16"], verdict["extra_from_second_hop"]))
    print("\n同族 一跳(bf16->q) vs 二跳(q8_0->q)")
    for b in both:
        print("  %-22s %-6s 一跳 %.5f  二跳 %.5f  差 %+0.5f  隐含 q8_0 损失 %.5f  (n=%d/%d)"
              % (b["family"], b["new_type"], b["one_hop(bf16->q)"], b["two_hop(q8_0->q)"],
                 b["delta"], b["implied_q8_0_loss"], b["n_one_hop_tensors"], b["n_two_hop_tensors"]))
    print("\nEXIT=0")


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        # err_hq.py <产物.gguf> <tag> [源片1 [源片2 ...]]
        main(sys.argv[3:] or SRC_PARTS, sys.argv[1], sys.argv[2])
    else:
        main()
