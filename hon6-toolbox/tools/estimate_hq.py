#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""20261213-04 · 离线估算新配方的体积与 hon6 条件（不加载模型、不建 GPU 上下文）

算法抄 20261211-23/estimate_recipes.py（按族聚合元素数 × 该类型 bits/weight 重算），
差别：本次的输入是公网 UD-Q8_K_XL 两片（读第一片的张量表），要对齐的是「实际产出的 gguf」。
先对已知产物自检（dense4 / P1 的偏差），再用同一套 bpw 估新配方。

用法：python estimate_hq.py
"""
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
# toolbox 版：所有输入路径可用环境变量覆盖（H6_CRIT / H6_SRC / H6_DENSE4 / H6_P1 / H6_RECIPE）
CRIT = os.environ.get("H6_CRIT", os.path.join(HERE, "check_hon6_criteria.py"))
SRC = os.environ.get("H6_SRC", r"C:\Users\FFX\.lmstudio\models\unsloth\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf")
DENSE4 = os.environ.get("H6_DENSE4", r"C:\Users\FFX\Documents\openbot\qwen4-hon6-windows\20261211-07\out\Qwen4-35B-A3B-dense4.gguf")
P1 = os.environ.get("H6_P1", r"C:\Users\FFX\Documents\openbot\qwen4-hon6-windows\20261211-03\out\Qwen4-35B-A3B-hon6q8.gguf")
RECIPE = os.environ.get("H6_RECIPE", os.path.join(HERE, "recipe-v34-pinned.txt"))

spec = importlib.util.spec_from_file_location("ck", CRIT)
ck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ck)

BPW = {"f32": 32.0, "f16": 16.0, "bf16": 16.0, "q4_0": 4.5, "q4_1": 6.0, "q5_0": 5.5, "q5_1": 5.5,
       "q8_0": 8.5, "q2_k": 2.5625, "q3_k": 3.4375, "q4_k": 4.5, "q5_k": 5.5, "q6_k": 6.5625,
       "iq4_nl": 4.5, "iq4_xs": 4.25}
NAME = dict(ck.TY)          # 类型编号 -> 名字（check_hon6_criteria.py 里的 TY）
KQ = {"q8_0", "q4_k", "q5_k", "q6_k", "iq4_xs"}
SIX = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_down_shexp", "hc_attn_up", "hc_ffn_up")
UNLOCK = {"ffn_gate_exps": "q5_k", "ffn_down_exps": "q6_k", "ffn_down_shexp": "q4_k"}
G = 1024 ** 3


def families(path):
    out = {}
    for p in ck.__dict__ and [path]:
        _, tl = ck.head(p)
        for nm, dims, ty in tl:
            base = nm.split(".")
            if base and base[0] == "blk":
                base = base[2:]
            fam = ".".join(x for x in base if x not in ("weight", "bias"))
            n = 1
            for d in dims:
                n *= d
            e = out.setdefault(fam, {"elems": 0, "types": set(), "bytes": 0.0})
            e["elems"] += n
            e["types"].add(NAME.get(ty, str(ty)))
            e["bytes"] += n * BPW.get(NAME.get(ty, "bf16"), 16.0) / 8.0
    return out


def load_recipe(path):
    """族名 → 类型；带 ^...$ 的正则行（按单张量钉类型）不改变族级体积，另存。"""
    fam, pin = {}, []
    for ln in open(path, encoding="utf-8-sig"):
        s = ln.split("#", 1)[0].strip()
        if not s or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k, v = k.strip().lower(), v.strip().lower()
        if k.startswith("^"):
            pin.append((k, v))
        else:
            fam[k] = v
    return fam, pin


def price(fam, ov, pins):
    tot = 0.0
    for f, e in fam.items():
        if f in ov:
            tot += e["elems"] * BPW.get(ov[f], 16.0) / 8.0
        elif len(e["types"]) == 1:
            tot += e["elems"] * BPW.get(sorted(e["types"])[0], 16.0) / 8.0
        else:
            tot += e["bytes"]
    return tot


def main():
    # 1) 自检：同一套 bpw 对已知产物重算，偏差要在 1% 内
    for tag, path, actual in (("dense4", DENSE4, 47655784544), ("P1", P1, 62094049376)):
        fam = families(path)
        est = price(fam, {}, [])
        print("自检 %-7s 族 %d 个 ｜ 重算 %.2f GiB ｜ 实际 %.2f GiB ｜ 偏差 %+.2f%%"
              % (tag, len(fam), est / G, actual / G, 100.0 * (est - actual) / actual))

    # 2) 新配方：输入 = 公网 UD-Q8_K_XL 片1（PLE 表在片2，所以族级体积要补片2）
    fam = families(SRC)
    ple2 = 0
    for nm, dims, ty in ck.head(r"C:\Users\FFX\.lmstudio\models\unsloth\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf")[1]:
        ne = 1
        for d in dims:
            ne *= d
        ple2 += ne * BPW.get(NAME.get(ty, "bf16"), 16.0) / 8.0
    ov, pins = load_recipe(RECIPE)
    est = price(fam, ov, pins) + ple2
    # PLE 大表整张在片2（不在片1 的张量表里），所以「上卡」口径直接减 ple2
    on_gpu = (est - ple2) / G
    problems = []
    for f, want in UNLOCK.items():
        if ov.get(f) != want:
            problems.append("GU8/DS 失去：%s 要 %s，配方给 %s" % (f, want, ov.get(f)))
    for f in SIX:
        if ov.get(f) and ov[f] not in KQ:
            problems.append("白名单拒绝 %s=%s" % (f, ov[f]))
    if ov.get("token_embd") not in {"q4_k", "iq4_nl", "q8_0"}:
        problems.append("词嵌入 %s 不支持" % ov.get("token_embd"))
    print("\n新配方（%s）" % os.path.basename(RECIPE))
    for f in sorted(ov):
        e = fam.get(f)
        print("   %-26s %-8s -> %-8s %s" % (f, "/".join(sorted(e["types"])) if e else "(片2)", ov[f],
                                            "%.1f M 元素" % (e["elems"] / 1e6) if e else ""))
    print("预计合计 %.2f GiB ｜ 上卡（PLE=CPU 口径）%.2f GiB ｜ + KV 0.78 + 余量 13.00 = %.2f GiB ｜ 预算 64.00 → %s"
          % (est / G, on_gpu, on_gpu + 0.78 + 13.0, "装得下" if on_gpu + 13.78 <= 64.0 else "装不下"))
    print("hon6 条件：%s" % ("全部满足（GU8/DS 解锁 + 白名单 + 词嵌入）" if not problems else "；".join(problems)))
    print("非 q4_K 的六族成员：%s" % [f for f in SIX if ov.get(f) and ov[f] != "q4_k"])
    json.dump({"est_GiB": round(est / G, 3), "on_gpu_GiB": round(on_gpu, 3), "recipe_overrides": ov},
              open(os.path.join(HERE, "estimate-hq.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写出 estimate-hq.json（验收② 的对照基准）")


if __name__ == "__main__":
    main()
