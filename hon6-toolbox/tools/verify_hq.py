#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""20261213-04 · 验收离线自检：新 gguf 过 hon6 判据 + 体积与估算偏差

用法：python verify_hq.py [产物路径]
不加载模型、不建 GPU 上下文（只读 GGUF 头 + 文件字节数）。
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# toolbox 版：路径可用环境变量覆盖（H6_CRIT / H6_OUT / H6_DENSE4）
CRIT = os.environ.get("H6_CRIT", os.path.join(HERE, "check_hon6_criteria.py"))
OUT = os.environ.get("H6_OUT", r"C:\Users\FFX\Documents\openbot\hon6-Qwen4-35B-A3B-bf16\04-hq\out\Qwen4-35B-A3B-hq-v34.gguf")
EST = os.path.join(HERE, "estimate-hq.json")
DENSE4 = os.environ.get("H6_DENSE4", r"C:\Users\FFX\Documents\openbot\qwen4-hon6-windows\20261211-07\out\Qwen4-35B-A3B-dense4.gguf")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

spec = importlib.util.spec_from_file_location("ck", CRIT)
ck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ck)

G = 1024 ** 3
path = sys.argv[1] if len(sys.argv) > 1 else OUT
if not os.path.isfile(path):
    print("产物不存在：%s" % path)
    sys.exit(2)

r = ck.check([path])
est = json.load(open(EST, encoding="utf-8")) if os.path.isfile(EST) else {}
actual = os.path.getsize(path) / G
dev = 100.0 * (actual - est.get("est_GiB", actual)) / est.get("est_GiB", actual) if est else None

print("产物：%s ｜ %.3f GiB (%d B)" % (os.path.basename(path), actual, os.path.getsize(path)))
print("would_mount      = %s" % r["would_mount"])
print("dense4_pattern   = %s   ← GU8/DS 融合内核解锁条件（hon6t.cpp:346-348）" % r["dense4_pattern"])
print("A 维度           = %s %s" % (r["criterion_A_dims"]["pass"], r["criterion_A_dims"]["values"]))
print("B 六族类型       = %s %s" % (r["criterion_B_layer_types"]["pass"], r["criterion_B_layer_types"]["offending"]))
print("C gate/up 同型   = %s" % r["criterion_C_gate_up_same_type"]["pass"])
print("D 词嵌入         = %s %s" % (r["criterion_D_token_embd"]["pass"], r["criterion_D_token_embd"]["type"]))
print("MTP/nextn 张量   = %d 个" % r["nextn_tensors"]["count"])
print("类型直方图       = %s" % r["type_histogram"])
if est:
    print("体积：估算 %.2f GiB ｜ 实际 %.2f GiB ｜ 偏差 %+.2f%%（判据 <2%%）" % (est["est_GiB"], actual, dev))
d4 = os.path.getsize(DENSE4) / G
print("对照 dense4：%.2f GiB ｜ 本产物 %.2f GiB ｜ 涨 %+.2f GiB（%+.2f%%）" % (d4, actual, actual - d4, 100.0 * (actual - d4) / d4))
acct = ck.check([path])
on_gpu = actual - 20.27
print("上卡口径（PLE=CPU）：权重 %.2f GiB ｜ + KV 0.78 + 余量 13.00 = %.2f GiB ｜ 预算 64.00 → %s"
      % (on_gpu, on_gpu + 13.78, "装得下" if on_gpu + 13.78 <= 64.0 else "装不下"))
json.dump({"file": path, "bytes": os.path.getsize(path), "est_GiB": est.get("est_GiB"),
           "actual_GiB": round(actual, 3), "dev_pct": round(dev, 3) if dev is not None else None,
           "criteria": r}, open(os.path.join(HERE, "verify-hq.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
ok = r["would_mount"] and r["dense4_pattern"] and (dev is None or abs(dev) < 2.0)
print("结论：%s" % ("三条判据齐（可挂 + dense4_pattern=true + 体积偏差<2%%）" if ok else "有判据不过，见上面"))
sys.exit(0 if ok else 3)
