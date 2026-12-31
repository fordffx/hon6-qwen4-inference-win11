#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""20261211-12 · Qwen4 上卡的「第二次窗口测量版」（05 号 run_q4m.py 的 -ot 修正版）

一次窗口榨干：
  预检（按实测余量）→ carve-out 防呆 → 依次跑 2×2 组合
      cpu-rt    PLE_ON=CPU + 挂 hon6rt
      cpu-nort  PLE_ON=CPU + 不挂（纯上游 llama.cpp）
      gpu-rt    PLE_ON=GPU + 挂 hon6rt
      gpu-nort  PLE_ON=GPU + 不挂
  每组合：起服务 → 等 /health → 读数 T1 → prefill 三点（1k/4k/16k，用 /tokenize + /detokenize 精确切）
          → decode（默认 128 token）→ 读数 T2 → 按 pid 收尾 → 独立 log + JSON
  任何异常/超时/预检不过：先写 JSON（含错误首行）再走下一步，不整体崩。

红线：不按进程名 kill；不改 carve-out / 驱动 / 页面文件 / 注册表；不下载。
--dry-run 不碰 GPU。--selftest 不把权重上卡（--device none + -ngl 0 + -fit off），
但它不能证明「零 GPU 上下文」：实测本 pid 仍有约 0.0977 GiB 的 WDDM 读数，原因未定。

12 号相对 05 的改动（只做这一件小事 + 两条取证补丁）：
  ① PLE_ON=GPU 不再拼成 `=GPU`（那不是 llama.cpp 认的 buffer type），映射成 `ROCm0`；
     判据：common/arg.cpp:243-256 只认 ggml_backend_buft_name；窗口日志原样
     `error while handling argument "--override-tensor": unknown buffer type`。
  ② 预检里加「-ot 合法性」：等号右边的类型不在可用集合（默认 CPU / ROCm0，可用 OT_TYPES 覆盖）
     → 直接拒绝这格并打印可用类型，不再等服务退出码 1。
  ③ 自检措辞降级（见上面红线那段）。
  ④ 取证：服务的 stderr 单独收一个文件（stdout 到文件是全缓冲，进程崩时尾部会被吞）；
     JSON 里补记服务进程退出码的十六进制（判 0xC0000005 / 0xC0000094 这类死法）。
"""
import argparse
import ctypes
import ctypes.wintypes as wt
import json
import math
import os
import re
import socket
import struct
import subprocess
import sys
import time
import urllib.request

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"C:\Users\FFX\Documents\openbot\qwen4-hon6-windows"   # 20261213-03：交付目录独立，二进制仍指回原仓库（只读引用）
G = 1024 ** 3
BIN = os.path.join(ROOT, "20261210-12", "build-hon6", "bin")
SERVER = os.path.join(BIN, "llama-server.exe")
HON6RT = os.path.join(BIN, "hon6rt.dll")
VROOT = os.path.join(ROOT, "20261210-09", "venv")
SDK_DEVEL = os.path.join(VROOT, r"lib\site-packages\_rocm_sdk_devel")
CFG_LOCAL = os.path.join(HERE, "config-measure.txt")
CORPUS = os.path.join(HERE, "corpus.txt")
PROMPT_SMALL = os.path.join(HERE, "prompt.txt")

# 余量口径（20261211-22 按第四次窗口实测重算；旧口径 0 + 0.055×权重 是错的，见下）
#   证据：logs/result-q4m-*-20261212-112901.json（config-f16kv，四格，KV=f16，ctx 20000）
#     cpu-nort 权重 24.12 KV 0.78 T1=24.243 T2=36.853 → 权重外(减 KV) 11.95
#     cpu-rt   权重 24.12 KV 0.78 T1=24.824 T2=38.805 → 权重外(减 KV) 13.91
#     gpu-nort 权重 44.38 KV 0.78 T1=44.496 T2=57.828 → 权重外(减 KV) 12.67
#     gpu-rt   崩在 16k 预填后（0xC0000005，基线 dll 无帧），没有 T2
#   三格均值 12.84、极差 1.95，且与权重大小基本无关（24.12 与 44.38 权重下都是 ~12-14）
#   → 固定 13.0 + 比率 0：预测总占用 vs T2 实测最大偏差 1.05 GiB（≤1.5 判据）
#     对比：旧口径 0+0.055×权重 低估 10.2~12.6 GiB；纯比率 0.45 最差偏 7.3 GiB（比率型做不到）
#   注意：13.0 是在 dense4（权重 24.12 / 44.38）、ctx 20000、f16 KV 下标定的；
#         对 P1（权重 37.56）是外推，且没测过 ctx 对这一块的影响 —— 预检会照这个数拒/放，日志里留了口径。
MARGIN_FIXED_DEF = 13.0
MARGIN_RATIO_DEF = 0.0

COMBOS = {"cpu-rt": ("CPU", True), "cpu-nort": ("CPU", False),
          "gpu-rt": ("GPU", True), "gpu-nort": ("GPU", False)}

# ---------- -ot / --override-tensor 的合法 buffer type（12 号新增）----------
# 等号右边必须是 ggml 的 buffer type 名（common/arg.cpp:243-256），不是「GPU」这种口语。
# 本机 llama.cpp(HIP) 实测只有 CPU 与 ROCm0 两个名字；真集合以服务端自己打印的
# "Available buffer types:" 为准，需要时用 config 里 OT_TYPES=CPU,ROCm0,... 覆盖。
OT_ALLOWED_DEFAULT = ("CPU", "ROCm0")
PLE_BUFT_MAP = {"CPU": "CPU", "GPU": "ROCm0"}   # PLE_ON 的口语值 → 真名


def ple_buft():
    """PLE_ON 的口语值换成 llama.cpp 认的 buffer type；config 里 PLE_BUFT 可硬指定。"""
    raw = g("PLE_BUFT") or PLE_BUFT_MAP.get(g("PLE_ON", "").strip().upper(), g("PLE_ON", "").strip().upper())
    return raw


def ot_allowed():
    return [x.strip() for x in g("OT_TYPES", ",".join(OT_ALLOWED_DEFAULT)).split(",") if x.strip()]


def ot_scan(argv):
    """把命令行里每个 --override-tensor 的值拆开检查，返回 (可用类型, 坏项列表)。"""
    allowed, bad = ot_allowed(), []
    for i, a in enumerate(argv):
        if a not in ("--override-tensor", "-ot") or i + 1 >= len(argv):
            continue
        for pair in argv[i + 1].split(","):
            if "=" not in pair:
                bad.append((pair, "没有等号"))
                continue
            ty = pair.split("=", 1)[1].strip()
            if ty not in allowed:
                bad.append((pair, ty))
    return allowed, bad

RUN = {"ts": time.strftime("%Y%m%d-%H%M%S"), "lf": None, "log": None, "json": None, "p": None, "pid": None,
       "combo": None, "res": {}}


# ---------------- 输出 ----------------
def w(s=""):
    print(s, flush=True)
    if RUN["lf"]:
        try:
            RUN["lf"].write(s + "\n")
            RUN["lf"].flush()
        except Exception:
            pass


def openlog(tag):
    RUN["combo"] = tag
    p = os.path.join(HERE, "logs", "run-q4m-%s-%s.log" % (tag, RUN["ts"]))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    RUN["log"] = p.replace("/", "\\")
    RUN["lf"] = open(p, "w", encoding="utf-8", errors="replace")


def writejson(code, err=None):
    res = RUN["res"]
    res["exit_code"] = code
    res["error_first_line"] = (err.splitlines()[0] if err else None)
    if err:
        res["error"] = err
    res["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    p = os.path.join(HERE, "logs", "result-q4m-%s-%s.json" % (RUN["combo"], RUN["ts"]))
    with open(p, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    RUN["json"] = p.replace("/", "\\")
    return RUN["json"]


def closelog(paths):
    w("日志 LOG : %s" % RUN["log"])
    for p in paths:
        w("结果 JSON: %s" % p)


# ---------------- 运行时目录（20261211-18 热修）----------------
# 第三次窗口五格空手而过的直接原因：state/ 不存在 → 写 pid 抛异常 → 把刚起的服务杀掉。
# 所以：日志目录与 pid 目录必须在起服务前就建好并确认可写；不可写直接拒，不能起完服务再炸。
RUNTIME_DIRS = ("logs", "state")


def ensure_runtime_dirs(tag=True):
    out = {"ok": True, "lines": []}
    for d in RUNTIME_DIRS:
        p = os.path.join(HERE, d)
        try:
            os.makedirs(p, exist_ok=True)
            probe = os.path.join(p, ".q4m_probe")
            with open(probe, "w") as f:
                f.write("ok")
            os.remove(probe)
            out["lines"].append("运行时目录 %s → 可写" % p)
        except Exception as e:
            out["ok"] = False
            out["lines"].append("运行时目录 %s → 不可写：%s" % (p, e))
    if tag:
        for ln in out["lines"]:
            w("目录 ｜ " + ln)
        w("目录结论：%s" % ("OK" if out["ok"] else "不可写 → 不起服务"))
    RUN["res"]["runtime_dirs"] = out
    return out


def write_pid(pid):
    """写 pid（先建目录），然后读回比对。失败返回 None 并由调用方当场拒。"""
    pth = os.path.join(HERE, "state", "q4m.pid")
    os.makedirs(os.path.dirname(pth), exist_ok=True)
    with open(pth, "w") as f:
        f.write("%d\n" % pid)
    back = open(pth).read().strip()
    if back != str(pid):
        raise RuntimeError("pid 文件读回不一致：写 %s 读到 %s" % (pid, back))
    return pth, back


# ---------------- 读数（与 13/17/19 同一口径） ----------------
def commit_mem():
    class M(ctypes.Structure):
        _fields_ = [("dwLength", wt.DWORD), ("dwMemoryLoad", wt.DWORD)] + \
                   [("ull" + v, ctypes.c_ulonglong) for v in
                    ("TotalPhys", "AvailPhys", "TotalPageFile", "AvailPageFile",
                     "TotalVirtual", "AvailVirtual", "AvailExtendedVirtual")]
    m = M()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return {"phys_avail_GiB": round(m.ullAvailPhys / G, 2), "commit_free_GiB": round(m.ullAvailPageFile / G, 2),
            "commit_total_GiB": round(m.ullTotalPageFile / G, 2)}


def registry_budget():
    base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    out = {"ok": False, "carveout_GiB": None}
    try:
        k = winreg_open(base)
        for i in range(winreg_count(k)):
            sub = winreg_enum(k, i)
            if not re.fullmatch(r"\d{4}", sub):
                continue
                pass
            sk = winreg_open(base + "\\" + sub)
            try:
                v = winreg_q(sk, "HardwareInformation.qwMemorySize")
                if isinstance(v, bytes):
                    v = int.from_bytes(v, "little")
                if v and v / G > 4:
                    out["carveout_GiB"] = round(v / G, 2)
                    out["ok"] = True
            except Exception:
                pass
    except Exception as e:
        out["note"] = str(e)
    return out


import winreg  # noqa: E402


def winreg_open(p):
    return winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, p)


def winreg_count(k):
    return winreg.QueryInfoKey(k)[0]


def winreg_enum(k, i):
    return winreg.EnumKey(k, i)


def winreg_q(k, n):
    return winreg.QueryValueEx(k, n)[0]


def wddm():
    script = ("$ErrorActionPreference='SilentlyContinue'; "
              "$p=Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage'; "
              "$a=Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage'; "
              "foreach($s in $a.CounterSamples){Write-Output ('ADAPTER|'+$s.InstanceName+'|'+$s.CookedValue)}; "
              "foreach($s in $p.CounterSamples){Write-Output ('PROC|'+$s.InstanceName+'|'+$s.CookedValue)}")
    try:
        out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", script], capture_output=True,
                             text=True, timeout=90, encoding="utf-8", errors="replace").stdout
    except Exception as e:
        return {"ok": False, "note": str(e), "total_GiB": None, "raw": {}}
    tot, procs = 0, {}
    for ln in (out or "").splitlines():
        q = ln.strip().split("|")
        if len(q) != 3:
            continue
        try:
            v = int(float(q[2]))
        except ValueError:
            continue
        if q[0] == "ADAPTER":
            tot = max(tot, v)
        else:
            m = re.search(r"pid_(\d+)_", q[1])
            if m:
                procs[int(m.group(1))] = procs.get(int(m.group(1)), 0) + v
    return {"ok": bool(procs), "total_GiB": round(tot / G, 2), "raw": procs,
            "top_GiB": {p: round(b / G, 3) for p, b in sorted(procs.items(), key=lambda x: -x[1])[:6]}}


def procs_named(pat):
    try:
        out = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                              "Get-Process | Where-Object {$_.ProcessName -like '%s'} | "
                              "ForEach-Object { Write-Output ($_.Id.ToString()+'|'+$_.ProcessName) }" % pat],
                             capture_output=True, text=True, timeout=60,
                             encoding="utf-8", errors="replace").stdout
        return {int(x.split("|")[0]): x.split("|")[1] for x in out.splitlines() if "|" in x}
    except Exception:
        return {}


def sample(tag, t0):
    m, r, wd = commit_mem(), registry_budget(), wddm()
    me = round(wd["raw"].get(RUN["pid"], 0) / G, 3) if RUN["pid"] else None
    s = {"tag": tag, "t_s": round(time.time() - t0, 1), "budget_registry_GiB": r.get("carveout_GiB"),
         "wddm_total_GiB": wd.get("total_GiB"), "our_pid_GiB": me, "commit": m,
         "top_procs_GiB": wd.get("top_GiB"), "note": wd.get("note")}
    RUN["res"].setdefault("samples", []).append(s)
    w("[读数 %s] 预算=%s ｜ 整卡 WDDM=%s ｜ 本 pid=%s ｜ 提交余=%s ｜ 物理可用=%s GiB"
      % (tag, s["budget_registry_GiB"], s["wddm_total_GiB"], s["our_pid_GiB"], m["commit_free_GiB"],
         m["phys_avail_GiB"]))
    return s


# ---------------- 配置与 GGUF 账 ----------------
def read_cfg(path):
    c = {}
    for ln in open(path, encoding="utf-8-sig"):
        ln = ln.split("#", 1)[0].strip()
        if ln and "=" in ln:
            k, v = ln.split("=", 1)
            c[k.strip()] = v.strip()
    return c


CFG = read_cfg(CFG_LOCAL)
CFG_BASE = {}             # 20261211-21：每格开头从这份快照还原，防格子之间串状态
SET_OVERRIDES = {}          # 20261211-17：--set 传进来的覆盖（只对本次进程生效）


def g(k, d=""):
    return CFG.get(k, d)


GGML_BLOCK = {0: (1, 4), 1: (1, 2), 30: (1, 2), 2: (32, 18), 3: (32, 20), 4: (32, 22), 5: (32, 24),
              8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 20: (32, 17), 23: (256, 132)}
KV_BPE = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32, "q4_1": 20 / 32,
          "iq4_nl": 17 / 32}
_SC = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4),
       6: ("<f", 4), 7: ("<B", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}
_H = {}


def gguf_head(path):
    if path in _H:
        return _H[path]

    def rs(f):
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 200000:
            raise ValueError("bad GGUF string length")
        return f.read(n).decode("utf-8", "replace")

    def rv(f, t):
        if t == 8:
            return rs(f)
        if t == 9:
            et = struct.unpack("<I", f.read(4))[0]
            n = struct.unpack("<Q", f.read(8))[0]
            if et == 8:
                return [rs(f) for _ in range(n)]
            fmt, sz = _SC[et]
            f.read(sz * n)
            return None
        fmt, sz = _SC[t]
        return struct.unpack(fmt, f.read(sz))[0]

    meta, tens = {}, []
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("不是 GGUF")
        f.read(4)
        nten = struct.unpack("<Q", f.read(8))[0]
        nkv = struct.unpack("<Q", f.read(8))[0]
        for _ in range(nkv):
            k = rs(f)
            t = struct.unpack("<I", f.read(4))[0]
            meta[k] = rv(f, t)
        for _ in range(min(nten, 4000)):
            nm = rs(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            ty = struct.unpack("<I", f.read(4))[0]
            struct.unpack("<Q", f.read(8))[0]
            tens.append((nm, dims, ty))
    r = (meta, tens, int(meta.get("split.count", 1) or 1), int(meta.get("split.no", 0) or 0))
    _H[path] = r
    return r


def splits_of(path, n):
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m or n <= 1:
        return [path]
    return [path[:m.start()] + "-%05d-of-%05d.gguf" % (i, n) + path[m.end():] for i in range(1, n + 1)]


def model_account():
    p = g("MODEL")
    a = {"model": p, "exists": bool(p and os.path.isfile(p)), "total_GiB": 0.0, "ple_GiB": 0.0,
         "on_gpu_GiB": 0.0, "splits": 1, "arch": None, "note": ""}
    if not a["exists"]:
        a["note"] = "MODEL 读不到 → 账按 0，预检不可信"
        return a
    meta, tens, n, sno = gguf_head(p)
    a["splits"] = n
    a["arch"] = meta.get("general.architecture")
    tot = sum(os.path.getsize(q) for q in splits_of(p, n) if os.path.isfile(q))
    want = g("PLE_TENSOR", "per_layer_token_embd.weight")
    ple = 0
    for q in splits_of(p, n):
        try:
            for nm, dims, ty in gguf_head(q)[1]:
                if nm == want:
                    ne = 1
                    for d in dims:
                        ne *= d
                    bs, tsz = GGML_BLOCK.get(ty, (1, 2))
                    ple = max(ple, math.ceil(ne / bs) * tsz)
        except Exception:
            pass
    a["total_GiB"] = round(tot / G, 2)
    a["ple_GiB"] = round(ple / G, 2)
    a["on_gpu_GiB"] = round((tot - (ple if g("PLE_ON", "").upper() == "CPU" else 0)) / G, 2)
    arch = a["arch"] or ""
    a["arch_params"] = {"block_count": meta.get(arch + ".block_count"),
                        "attention.head_count_kv": meta.get(arch + ".attention.head_count_kv"),
                        "attention.head_count": meta.get(arch + ".attention.head_count"),
                        "embedding_length": meta.get(arch + ".embedding_length"),
                        "nextn_predict_layers": meta.get(arch + ".nextn_predict_layers")}
    return a


def kv_account(acct):
    ap = acct.get("arch_params") or {}
    nl, nkv = int(ap.get("block_count") or 0), int(ap.get("attention.head_count_kv") or 0)
    nh = int(ap.get("attention.head_count") or 0) or 1
    emb = int(ap.get("embedding_length") or 0)
    hd = emb // nh if emb else 0
    ctx = int(g("CTX", "4096") or 4096)
    out = {"ctx": ctx, "n_layer": nl, "n_head_kv": nkv, "head_dim": hd, "GiB": 0.0, "note": ""}
    if not (nl and nkv and hd):
        out["note"] = "GGUF 缺结构参数 → KV 按 0"
        return out
    out["GiB"] = round(ctx * nl * nkv * hd * (KV_BPE.get(g("KV_TYPE_K", "f16").lower(), 2.0) +
                                              KV_BPE.get(g("KV_TYPE_V", "f16").lower(), 2.0)) / G, 2)
    return out


def preflight(t0):
    # 先验参数合法性：-ot 写错的话服务连加载都进不去，没必要先算显存
    allowed, bad = ot_scan(build_argv(0))
    if bad:
        RUN["res"]["ot_bad"] = bad
        RUN["res"]["ot_available"] = allowed
        w("预检 ｜ -ot 写法不对：" + " ｜ ".join("%s（等号右边 %s）" % (p, t) for p, t in bad))
        w("预检 ｜ 可用 buffer type：%s（照抄服务端 'Available buffer types:' 的打印；PLE_ON=GPU 要写 ROCm0）"
          % " / ".join(allowed))
        w("预检结论：不够（参数不合法，直接拒绝，不等服务退出码 1）")
        return {"ok": False, "ot_bad": bad, "lines": ["-ot 类型不合法"]}
    acct = model_account()
    kv = kv_account(acct)
    m, r, wd = commit_mem(), registry_budget(), wddm()
    carve, used = r.get("carveout_GiB"), wd.get("total_GiB")
    free = round(carve - used, 2) if (carve is not None and used is not None) else None
    cpu_only = (g("DEVICE", "").strip().lower() == "none") or (int(g("NGL", "0") or 0) == 0)
    if cpu_only:
        acct["on_gpu_GiB"] = 0.0
    mfix = float(g("MARGIN_FIXED_GB", str(MARGIN_FIXED_DEF)) or MARGIN_FIXED_DEF)
    mratio = float(g("MARGIN_RATIO", str(MARGIN_RATIO_DEF)) or MARGIN_RATIO_DEF)
    margin = round(mfix + mratio * acct["on_gpu_GiB"], 2)
    mbasis = ("实测口径（20261212-112901 四格回算）：MARGIN_FIXED_GB %.2f + MARGIN_RATIO %.4f × 权重 %.2f；"
              "那轮 T2 实测比 权重+KV 多占 11.95~13.91 GiB（与权重无关），旧口径 0+0.055 低估 10.2~12.6"
              % (mfix, mratio, acct["on_gpu_GiB"]))
    if g("MARGIN_GB"):
        margin = float(g("MARGIN_GB"))
        mbasis = "config 里手写 MARGIN_GB=%s（覆盖实测口径）" % g("MARGIN_GB")
    commit_min = float(g("COMMIT_MIN_GB", "4") or 4)
    ple_host = acct["ple_GiB"] if g("PLE_ON", "").upper() == "CPU" else 0.0
    need_gpu = round(acct["on_gpu_GiB"] + kv["GiB"] + margin, 2)
    need_commit = round(ple_host + commit_min, 2)
    ok, lines = True, []
    lines.append("预算（注册表 VGM）= %s GiB ｜ 整卡 WDDM 按进程求和 = %s GiB ｜ 真实可用 = %s GiB" % (carve, used, free))
    lines.append("需要上卡 = 权重 %.2f（模型合计 %.2f，PLE 表 %.2f，PLE_ON=%s）+ KV %.2f（ctx %d, -ctk/%s -ctv/%s）+ 余量 %.2f = %.2f GiB"
                 % (acct["on_gpu_GiB"], acct["total_GiB"], acct["ple_GiB"], g("PLE_ON", "-"), kv["GiB"], kv["ctx"],
                    g("KV_TYPE_K", "-"), g("KV_TYPE_V", "-"), margin, need_gpu))
    lines.append("余量算法：%s" % mbasis)
    if cpu_only:
        lines.append("CPU 档（-ngl %s / --device %s）→ 显存门槛不适用" % (g("NGL", "0"), g("DEVICE", "") or "(auto)"))
    elif free is None:
        lines.append("占用读数失败 → 不敢放行")
        ok = False
    elif need_gpu > free:
        lines.append("显存不够：差 %.2f GiB（建议：腾显存 / 降 ctx / 换档；本脚本不改 carve-out）" % (need_gpu - free))
        ok = False
    else:
        lines.append("显存够：可用 %.2f − 需要 %.2f = 余 %.2f GiB" % (free, need_gpu, free - need_gpu))
    lines.append("提交内存：现在余 %.2f ｜ 要求 ≥ %.2f（PLE 放主机 %s + 下限 %.2f）｜ 物理可用 %.2f GiB"
                 % (m["commit_free_GiB"], need_commit, ("要 %.2f" % ple_host) if ple_host else "不要", commit_min,
                    m["phys_avail_GiB"]))
    if m["commit_free_GiB"] < need_commit:
        lines.append("提交内存不够：差 %.2f GiB" % (need_commit - m["commit_free_GiB"]))
        ok = False
    pf = {"ok": ok, "cpu_only": cpu_only, "budget_registry_GiB": carve, "wddm_total_used_GiB": used,
          "device_free_GiB": free, "commit_free_GiB": m["commit_free_GiB"], "phys_avail_GiB": m["phys_avail_GiB"],
          "model_GiB": acct["total_GiB"], "ple_GiB": acct["ple_GiB"], "weights_on_gpu_GiB": acct["on_gpu_GiB"],
          "kv_GiB": kv["GiB"], "margin_GB": margin, "margin_basis": mbasis, "need_gpu_GiB": need_gpu,
          "need_commit_GiB": need_commit, "model": acct, "kv": kv, "lines": lines}
    RUN["res"]["preflight"] = pf
    for ln in lines:
        w("预检 ｜ " + ln)
    w("预检结论：%s" % ("够" if ok else "不够"))
    return pf


# ---------------- carve-out 防呆（保留 19 的设计） ----------------
def parse_num(t):
    m = re.search(r"\d+(?:\.\d+)?", str(t or ""))
    return float(m.group(0)) if m else None


def carveout_gate(a):
    r = registry_budget()
    meas = r.get("carveout_GiB")
    tol = float(g("CARVEOUT_TOL_GB", "4") or 4)
    w("")
    w("防呆：本轮会建 HIP 上下文并加载 %.1f GiB 权重，正在服务的 Strata 会被逐出。"
      % (os.path.getsize(g("MODEL")) / G if os.path.isfile(g("MODEL")) else 0))
    w("  注册表实测预算 = %s GiB ｜ 容差 ±%.0f GiB ｜ 请输入你自己设置的 carve-out 数值（GiB）：" % (meas, tol))
    val = a.carveout
    try:
        if val is None:
            val = input("  carve-out (GiB) > ")
    except EOFError:
        w("  非交互且没有 --carveout → 拒绝")
        return {"ok": False, "why": "non-interactive", "measured_GiB": meas}
    got = parse_num(val)
    if got is None:
        w("  输入为空或没有数字（收到 %r）→ 拒绝 ｜ 实测 = %s GiB" % ((val or "").strip()[:40], meas))
        return {"ok": False, "why": "empty-input", "measured_GiB": meas, "typed": (val or "").strip()[:40]}
    if meas is None:
        w("  读不到实测预算 → 拒绝")
        return {"ok": False, "why": "no-reading", "typed": got}
    d = round(abs(got - meas), 2)
    if d > tol:
        w("  对不上：你填的 = %g ｜ 实测 = %.2f ｜ 差 %.2f > 容差 %.0f → 拒绝" % (got, meas, d, tol))
        return {"ok": False, "why": "mismatch", "measured_GiB": meas, "typed": got, "delta_GiB": d, "tol_GiB": tol}
    w("  对得上：%g vs %.2f（差 %.2f）→ 放行" % (got, meas, d))
    return {"ok": True, "measured_GiB": meas, "typed": got, "delta_GiB": d, "tol_GiB": tol}


# ---------------- 起服务 / 测量 / 收尾 ----------------
def clip_text(t, n=2000):
    """20261211-23：生成文本存全文（上限 2000 字），下一轮做质量并排读要用。"""
    t = t or ""
    return {"chars": len(t), "full": t[:n], "truncated": len(t) > n}


def record_ot_ple(res, argv):
    """20261211-23：本格实际用的 --override-tensor 串与 PLE 口径写进 JSON，不靠事后猜。"""
    ot = None
    for i, a in enumerate(argv):
        if a in ("--override-tensor", "-ot") and i + 1 < len(argv):
            ot = argv[i + 1]
            break
    res["ot_effective"] = ot
    res["ot_buft"] = ple_buft()
    res["ple_on_requested"] = g("PLE_ON", "")
    return res


def build_argv(port):
    argv = [SERVER, "--model", g("MODEL"), "--host", "127.0.0.1", "--port", str(port)]
    for key, flag in (("NGL", "-ngl"), ("CTX", "-c"), ("BATCH", "-b"), ("UBATCH", "-ub"),
                      ("PARALLEL", "--parallel"), ("FLASH_ATTN", "-fa"), ("KV_TYPE_K", "-ctk"),
                      ("KV_TYPE_V", "-ctv"), ("THREADS", "-t"), ("DEVICE", "--device"),
                      ("LOAD_MODE", "-lm")):
        if g(key):
            argv += [flag, g(key)]
    if g("PLE_ON") and g("PLE_TENSOR"):
        argv += ["--override-tensor", "%s=%s" % (g("PLE_TENSOR"), ple_buft())]
    argv += ["--no-webui", "-lv", "4"]        # v4 才会打印 slot 级 hon6rt 接管/接受行
    if g("NO_FIT"):                            # 自检用：别让 -fit 去查设备显存（那一步会碰 HIP）
        argv += ["-fit", "off"]      # 这棵 hon6 的写法是 -fit [on|off]（common/arg.cpp:2876），没有 --no-fit
    return argv


# ---------- 子进程环境补丁（20261211-20）----------
# 根因（Lead 定案；我用配对 map 独立解帧得到同一结论）：hon6t.cpp:505 用
#   static const std::string def = std::string(getenv("HOME")) + "/hon6/vocab/mix.txt.ids";
# Windows 登录环境没有 HOME（注册表 HKCU/HKLM 都没有）→ std::string(const char*) 里 strlen(NULL)
# → 0xC0000005 读地址 0，死在 Hon6T 构造函数里（还没到生成）。
# 陷阱：那一行是函数内 static，控制流第一次经过就初始化 → 只设 HON6_MTP_VOCAB 绕不过去，必须补 HOME。
def launcher_env():
    """返回 (要补的变量字典, 来历说明)。dry-run 也用同一处，保证日志里的值就是真跑时用的值。"""
    if os.environ.get("HOME"):
        home, src = os.environ["HOME"], "继承已有 HOME"
    elif os.environ.get("USERPROFILE"):
        home, src = os.environ["USERPROFILE"], "没有 HOME，用 USERPROFILE 补"
    else:
        home, src = HERE, "没有 HOME 也没有 USERPROFILE，用脚本目录补"
    vocab = g("HON6_MTP_VOCAB", "0")          # 默认显式关闭 MTP 草稿子词表；配置/--set 可覆盖
    return {"HOME": home, "HON6_MTP_VOCAB": vocab}, src


def report_launcher_env():
    ex, src = launcher_env()
    RUN["res"]["launcher_env"] = {"HOME": ex["HOME"], "HOME_source": src,
                                  "HON6_MTP_VOCAB": ex["HON6_MTP_VOCAB"],
                                  "parent_has_HOME": bool(os.environ.get("HOME")),
                                  "parent_has_USERPROFILE": bool(os.environ.get("USERPROFILE"))}
    w("环境 ｜ 子进程 HOME=%s（%s）｜ HON6_MTP_VOCAB=%s" % (ex["HOME"], src, ex["HON6_MTP_VOCAB"]))
    return ex


def child_env(with_rt):
    e = dict(os.environ)
    ex, _ = launcher_env()      # 20261211-20：先补 HOME / HON6_MTP_VOCAB，再叠 ROCm 环境
    e.update(ex)
    e["HIP_PATH"] = SDK_DEVEL
    e["HIP_PATH_70"] = SDK_DEVEL
    e["LLVM_PATH"] = os.path.join(SDK_DEVEL, "lib", "llvm")
    e["HIP_PLATFORM"] = "amd"
    e["PATH"] = ";".join([BIN, os.path.join(SDK_DEVEL, "bin"),
                          os.path.join(VROOT, r"lib\site-packages\_rocm_sdk_libraries\bin"),
                          os.path.join(VROOT, r"lib\site-packages\_rocm_sdk_core\bin"), e.get("PATH", "")])
    # 20261211-12b（Lead 退回点 1）：配置里凡是 HON6_ 开头的键一律转发给子进程，不再维护手写白名单。
    # （手写名单会漏新开关：HON6_VERBOSE / HON6_NOCRASH / HON6_KPOOL 都不在里面 → 整格空转）
    # 特例只两个：HON6_RT 只给「挂 rt」的格子；HON6_RT_CTX 由 HON6_CTX 换算（见下）。
    for k, v in CFG.items():
        if k.startswith("HON6_") and k != "HON6_RT":
            e[k] = v
    if with_rt and g("HON6_RT"):
        e["HON6_RT"] = g("HON6_RT")
        # 20261211-12（Lead 批的 0b）：不再把 HON6_RT_CTX 塑成 CTX。
        # server-context.cpp:2295/2308 用的是 max(slot.n_ctx, HON6_RT_CTX)，
        # 之前 HON6_CTX=32768 > slot 实际 20224 → hon6t 白建 62% 的 KV/索引缓冲。
        # 现在：配置里显式写 HON6_RT_CTX 就用它；否则只有显式写 HON6_CTX 才换算，两都没写就不设。
        if not g("HON6_RT_CTX") and g("HON6_CTX"):
            e["HON6_RT_CTX"] = g("HON6_CTX")
    return e


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def http_json(url, payload=None, timeout=90):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return f.status, json.loads(f.read().decode("utf-8", "replace"))


def wait_health(port, deadline):
    while time.time() < deadline:
        if RUN["p"] and RUN["p"].poll() is not None:
            return None, "服务进程提前退出 exit=%s" % RUN["p"].returncode
        try:
            st, b = http_json("http://127.0.0.1:%d/health" % port, timeout=10)
            if st == 200 and b.get("status") == "ok":
                return st, None
        except Exception:
            pass
        time.sleep(5)
    return None, "等 /health 超时"


def corpus_tokens(port, want_max):
    """用 /tokenize 把语料切成 token，再用 /detokenize 取回「前 N 个 token」的文本。
    这样 prefill 长度是服务端真实的 token 数，不用按字符猜。"""
    txt = open(CORPUS, encoding="utf-8").read()
    st, r = http_json("http://127.0.0.1:%d/tokenize" % port, {"content": txt}, timeout=120)
    toks = r.get("tokens") or []
    out = {}
    for n in want_max:
        if n > len(toks):
            out[n] = None
            continue
        st2, r2 = http_json("http://127.0.0.1:%d/detokenize" % port, {"tokens": toks[:n]}, timeout=120)
        out[n] = r2.get("content") or ""
    RUN["res"]["corpus"] = {"corpus_file": CORPUS, "corpus_tokens": len(toks)}
    return out


def ppl_probe(port, prompt, n_gen, req_timeout):
    """固定语料上的困惑度代理（20261211-07 ③）。
    这棵 hon6 的服务端没有 teacher-forcing 的 prompt logprob（grep prompt_tokens_detail 无命中），
    所以口径写清楚：temp=0、n_probs=1，对「实际生成的那段」取平均 logprob → ppl = exp(-均值)。
    同一语料、同一 seed，跨组合格子可比；不是经典 ppl，别混用。
    失败只记字段，不带走这一格。"""
    try:
        st, r = http_json("http://127.0.0.1:%d/completion" % port,
                          {"prompt": prompt, "n_predict": n_gen, "temperature": 0.0, "seed": 42,
                           "cache_prompt": True, "n_probs": 1}, timeout=req_timeout)
        det = r.get("completion_details") or {}
        pr = det.get("probs") or []
        lps = []
        for e in pr:
            lp = e.get("logprob")
            if lp is None and e.get("top_logprobs"):
                lp = e["top_logprobs"][0].get("logprob")
            if lp is not None:
                lps.append(float(lp))
        if not lps:
            return {"ok": False, "http": st, "note": "响应里没有 logprob 字段（这版服务端没回传）"}
        mean_lp = sum(lps) / len(lps)
        import hashlib
        return {"ok": True, "http": st, "n_tokens_scored": len(lps), "mean_logprob": round(mean_lp, 5),
                "ppl_gen": round(math.exp(-mean_lp), 4), "prompt_tokens": det.get("prompt_n"),
                "sha1_of_generated": hashlib.sha1((r.get("content") or "").encode("utf-8")).hexdigest()[:16],
                "content_head": (r.get("content") or "")[:120],
                "content_full": clip_text(r.get("content"))["full"],
                "caveat": "生成段自评 ppl（temp 0、seed 42、同一固定语料），不是 teacher-forcing 的经典 ppl"}
    except Exception as e:
        return {"ok": False, "note": "%s: %s" % (type(e).__name__, e)}


def measure(port, prompts, gen_tokens, req_timeout):
    pts = []
    for n in sorted(prompts):
        if not prompts[n]:
            pts.append({"target_tokens": n, "skipped": "语料不够长"})
            continue
        st, r = http_json("http://127.0.0.1:%d/completion" % port,
                          {"prompt": prompts[n], "n_predict": 1, "cache_prompt": False,
                           "temperature": 0.0, "seed": 42}, timeout=req_timeout)
        tm = r.get("timings") or {}
        pn, pms = tm.get("prompt_n") or 0, tm.get("prompt_ms") or 0
        pts.append({"target_tokens": n, "http": st, "prompt_n": pn, "prompt_ms": round(pms, 1),
                    "pp_tok_s": round(pn / (pms / 1000), 2) if pms else None})
        w("[prefill %5d] 实得 prompt_n=%s ｜ pp=%s tok/s" % (n, pn, pts[-1]["pp_tok_s"]))
    big = max([n for n in prompts if prompts[n]] or [0])
    tg = None
    if big:
        st, r = http_json("http://127.0.0.1:%d/completion" % port,
                          {"prompt": prompts[big], "n_predict": gen_tokens, "cache_prompt": True,
                           "temperature": 0.0, "seed": 42}, timeout=req_timeout)
        tm = r.get("timings") or {}
        gn, gms = tm.get("predicted_n") or 0, tm.get("predicted_ms") or 0
        tg = {"http": st, "at_prompt_tokens": big, "gen_n": gn, "gen_ms": round(gms, 1),
              "tg_tok_s": round(gn / (gms / 1000), 2) if gms else None, "finish": r.get("stop_type"),
              "content_head": (r.get("content") or "")[:160],
              "content_full": clip_text(r.get("content"))["full"],
              "content_chars": clip_text(r.get("content"))["chars"],
              "content_truncated": clip_text(r.get("content"))["truncated"]}
        w("[decode %5d] predicted_n=%s ｜ tg=%s tok/s ｜ finish=%s" % (big, gn, tg["tg_tok_s"], tg["finish"]))
    ppl = None
    try:
        small = prompts.get(min([n for n in prompts if prompts[n]] or [0])) if prompts else None
        ppl = ppl_probe(port, small, min(128, int(g("GEN_TOKENS", "128") or 128)), req_timeout)
        w("[ppl] ok=%s ｜ n=%s ｜ mean_logprob=%s ｜ ppl_gen=%s" %
          (ppl.get("ok"), ppl.get("n_tokens_scored"), ppl.get("mean_logprob"), ppl.get("ppl_gen")))
    except Exception as e:
        ppl = {"ok": False, "note": str(e)}
        w("[ppl] 失败但不带走这一格：%s" % e)
    return {"pp_points": pts, "decode_at_max": tg, "ppl": ppl,
            "pp_tok_s_max": (max([p.get("pp_tok_s") or 0 for p in pts] or [0]) or None),
            "tg_tok_s": tg["tg_tok_s"] if tg else None}


LOG_PAT = {
    "hon6rt_loaded": r"hon6rt: 已加载",
    "hon6rt_dlopen_fail": r"hon6rt: (dlopen|符号缺失)",
    "hon6rt_create_fail": r"hon6rt：创建失败",
    "hon6rt_fallback": r"当前模型不支持，生成退回 llama\.cpp",
    "hon6rt_not_takeover": r"hon6rt: 不接管",
    "mtp_line": r"hon6t：\d+ 层 \+ MTP (有|无)，上下文 \d+",
    "accept_line": r"hon6rt:\s+这一路 (\d+) 个，(\d+) 步，接受 (\d+)",
    "fa_disabled": r"Flash Attention[^:]* not supported, set to disabled",
    "graphs_reused": r"graphs reused =\s+(\d+)",
    "load_error": r"(load failed|failed to load|out of memory|GGML_ASSERT|HIP error|wrong shape)",
    # 20261211-21：三个计数补上（本轮最大的坑：KV 不是 f16 时 hon6t 直接拒，hon6 注意力整条不跑）
    "kv_not_f16": r"hon6t：KV 不是 f16",
    "idx_cache_type_reject": r"hon6t：索引器缓存类型 .* 暂不支持",
    "v_transposed": r"hon6t：V 是转置存的",
    "mtp_fill": r"mtp_fill",
}


def analyze_log(path, path_err=None):
    """20261211-21：两个日志都扫。llama-server 的 stdout 重定向到文件是全缓冲，崩溃/退出时会被吞
    （本轮四份 stdout 日志都是 0 字），真正的信息在无缓冲的 -err.log 里。只扫 stdout 会得
    到 hon6rt_mounted=false 这种与日志直接矛盾的结论。"""
    out, txt, scanned = {}, "", []
    for p in (path, path_err):
        if not p:
            continue
        try:
            t = open(p, encoding="utf-8", errors="replace").read()
            scanned.append({"file": os.path.basename(p), "bytes": len(t.encode("utf-8", "replace"))})
            txt += t
        except Exception as e:
            scanned.append({"file": os.path.basename(p), "bytes": None, "note": str(e)})
    out["scanned"] = scanned
    if not txt:
        return {"note": "两份服务日志都读不到或为空", "scanned": scanned}
    for k, pat in LOG_PAT.items():
        first = None
        for ln in txt.splitlines():
            if re.search(pat, ln):
                first = ln.strip()[:220]
                break
        out[k] = {"count": len(re.findall(pat, txt)), "first_line": first}
    out["hon6rt_mounted"] = bool(out["hon6rt_loaded"]["count"]) and not out["hon6rt_dlopen_fail"]["count"] \
        and not out["hon6rt_fallback"]["count"]
    out["fell_back_to_llama_cpp"] = bool(out["hon6rt_fallback"]["count"])
    m = re.search(LOG_PAT["mtp_line"], txt)
    out["mtp_present"] = (m.group(1) if m else None)
    accs = re.findall(LOG_PAT["accept_line"], txt)
    if accs:
        toks = sum(int(a[0]) for a in accs)
        steps = sum(int(a[1]) for a in accs)
        acc = sum(int(a[2]) for a in accs)
        out["mtp_acceptance"] = {"lines": len(accs), "tokens": toks, "steps": steps, "accepted": acc,
                                 "tokens_per_step": round(toks / steps, 3) if steps else None,
                                 "accept_rate": round(acc / steps, 3) if steps else None}
    gr = [int(x) for x in re.findall(LOG_PAT["graphs_reused"], txt)]
    out["graphs_reused_max"] = max(gr) if gr else None
    out["flash_attn_effective"] = "disabled" if out["fa_disabled"]["count"] else ("requested=%s" % g("FLASH_ATTN"))
    out["tail"] = [l for l in txt.splitlines() if l.strip()][-14:]
    return out


def stop_by_pid(t0):
    p, info = RUN["pid"], {"pid": RUN["pid"], "method": None, "exit_code": None, "pid_gone": None,
                           "tasklist_line": None}
    if not p:
        info["note"] = "没起进程"
        return info
    try:
        pr = RUN.get("p")
        if pr is not None and pr.poll() is None:
            pr.terminate()
            info["method"] = "Popen.terminate(pid)"
            for _ in range(90):
                if pr.poll() is not None:
                    break
                time.sleep(1)
            if pr.poll() is None:
                subprocess.run(["taskkill.exe", "/PID", str(p)], capture_output=True, timeout=30)
                info["method"] = "taskkill /PID（仍按 pid）"
                time.sleep(3)
        info["exit_code"] = pr.returncode if pr is not None else None
    except Exception as e:
        info["note"] = str(e)
    # 死法看十六进制：0xC0000005=访问越界，0xC0000094=整数除零，0xC0000374=堆损坏
    if isinstance(info["exit_code"], int):
        info["exit_hex"] = "0x%08X" % (info["exit_code"] & 0xFFFFFFFF)
        info["exit_meaning"] = {"0xC0000005": "访问越界", "0xC0000094": "整数除零",
                                "0xC0000374": "堆损坏", "0x00000001": "正常退出码 1（参数错等）"}.get(info["exit_hex"], "")
    out = subprocess.run(["tasklist.exe", "/FI", "PID eq %d" % p, "/FO", "CSV", "/NH"], capture_output=True,
                         text=True, timeout=30, encoding="utf-8", errors="replace").stdout.strip()
    info["tasklist_line"] = out[:200]
    info["pid_gone"] = str(p) not in out
    # 等显存真的还回去，下一组合才不会被上一组合的残留污染
    for _ in range(24):
        if (wddm().get("raw", {}) or {}).get(p) is None:
            break
        time.sleep(2.5)
    info["wddm_after_GiB"] = (wddm().get("raw", {}) or {}).get(p, 0)
    w("[收尾] pid=%s %s exit=%s (%s) 已消失=%s ｜ 残留显存=%.2f GiB ｜ %s"
      % (p, info["method"], info["exit_code"], info.get("exit_hex"), info["pid_gone"],
         (info["wddm_after_GiB"] or 0) / G, info["tasklist_line"]))
    return info


def cleanup_stale():
    pth = os.path.join(HERE, "state", "q4m.pid")
    if not os.path.isfile(pth):
        return
    try:
        pid = int(open(pth).read().strip())
    except Exception:
        return
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process -Filter \"ProcessId=%d\" | ForEach-Object { $_.CommandLine }" % pid],
                         capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace").stdout.strip()
    if not out:
        w("[孤儿检查] 记录的 pid=%d 已不在" % pid)
        os.remove(pth)
        return
    if os.path.basename(SERVER).lower() in out.lower():
        w("[孤儿检查] 上轮残留 pid=%d 是我们的 llama-server → 按 pid 收尾" % pid)
        subprocess.run(["taskkill.exe", "/PID", str(pid)], capture_output=True, timeout=60)
        time.sleep(4)
    else:
        w("[孤儿检查] pid=%d 不是我们起的，不动" % pid)
    os.remove(pth)


def run_combo(tag, ple, with_rt, a, t0all):
    # 20261211-21 修状态泄漏：之前 nort 格 CFG.pop("HON6_RT") 后不还原，
    # 矩阵顺序 cpu-rt→cpu-nort→gpu-rt→gpu-nort 让 gpu-rt 实际没挂引擎（它的日志里 hon6 行 0 条）。
    # 现在每格开头从快照还原，本格临时改，下格再还原。
    CFG.clear()
    CFG.update(CFG_BASE)
    CFG["PLE_ON"] = ple
    if not with_rt:
        CFG.pop("HON6_RT", None)
    elif "HON6_RT" not in CFG and g("HON6_RT_PATH"):
        CFG["HON6_RT"] = g("HON6_RT_PATH")
    rt_now = g("HON6_RT") if with_rt else None
    openlog(tag)
    res = {"task": "20261211-12", "combo": tag, "ple_on": ple, "hon6_rt_requested": bool(with_rt and g("HON6_RT")),
           "set_overrides": dict(SET_OVERRIDES),
           "hon6_rt_in_use": rt_now,
           "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "config": {"file": CFG_LOCAL, "model": g("MODEL"), "ngl": g("NGL"), "ctx": g("CTX"),
                      "flash_attn": g("FLASH_ATTN"), "kv_k": g("KV_TYPE_K"), "kv_v": g("KV_TYPE_V"),
                      "parallel": g("PARALLEL"), "ple_tensor": g("PLE_TENSOR"), "hon6_rt": g("HON6_RT"),
                      "threads": g("THREADS"), "device": g("DEVICE") or "(auto)",
                      "margin_fixed_GB": g("MARGIN_FIXED_GB"), "margin_ratio": g("MARGIN_RATIO"),
                      "pp_points": g("PP_POINTS"), "gen_tokens": g("GEN_TOKENS")}}
    RUN["res"] = res
    record_ot_ple(res, build_argv(0))
    report_launcher_env()          # 20261211-20：本格 JSON 里也留一份实际值
    RUN["p"], RUN["pid"] = None, None
    w("# 组合 %s ｜ PLE_ON=%s ｜ HON6_RT=%s ｜ %s" % (tag, ple, "挂" if with_rt else "不挂", time.strftime("%H:%M:%S")))
    w("# 本格 HON6_RT=%s" % (rt_now or "无"))     # 20261211-21：挂没挂引擎要一眼看见
    if SET_OVERRIDES:
        w("# 本格开关覆盖（--set）：%s" % " ｜ ".join("%s=%s" % (k, v) for k, v in SET_OVERRIDES.items()))
    w("# 模型：%s ｜ ctx=%s ｜ ngl=%s ｜ fa=%s ｜ kv=%s/%s"
      % (g("MODEL"), g("CTX"), g("NGL"), g("FLASH_ATTN"), g("KV_TYPE_K"), g("KV_TYPE_V")))
    paths = []
    if a.dry_run:
        pf = preflight(t0all)
        w("\n--dry-run：不起服务（组合 %s 结论 = %s）" % (tag, "够" if pf["ok"] else "不够"))
        paths.append(writejson(0 if pf["ok"] else 3))
        closelog(paths)
        return pf["ok"]
    pf = preflight(t0all)
    if not pf["ok"]:
        w("预检不过 → 这组合跳过，继续下一组合")
        res["skipped_reason"] = "preflight"
        paths.append(writejson(3))
        closelog(paths)
        return False
    port = a.port or free_port()
    argv = build_argv(port)
    w("\n命令行：%s" % subprocess.list2cmdline(argv))
    slog = os.path.join(HERE, "logs", "server-q4m-%s-%s.log" % (tag, RUN["ts"]))
    slog_e = os.path.join(HERE, "logs", "server-q4m-%s-%s-err.log" % (tag, RUN["ts"]))
    res["paths_server_log"] = slog.replace("/", "\\")
    res["paths_server_log_err"] = slog_e.replace("/", "\\")
    sfp = open(slog, "w", encoding="utf-8", errors="replace")
    # stderr 单独收：stdout 重定向到文件是全缓冲，进程异常退出会吞掉尾部（05 那次就是这么丢证据的）
    sfe = open(slog_e, "w", encoding="utf-8", errors="replace")
    RUN["p"] = subprocess.Popen(argv, stdout=sfp, stderr=sfe, env=child_env(with_rt), cwd=BIN)
    RUN["pid"] = RUN["p"].pid
    pth, back = write_pid(RUN["pid"])
    res["pid"] = RUN["pid"]
    res["pid_file"] = pth.replace("/", "\\")
    res["pid_readback"] = back
    w("[起服务] pid=%s 端口=%d 服务日志=%s" % (RUN["pid"], port, slog))
    try:
        t0 = time.time()
        st, err = wait_health(port, t0 + a.load_timeout)
        res["load_ok"] = st == 200
        res["load_seconds"] = round(time.time() - t0, 1)
        res["load_error"] = err
        if st != 200:
            raise RuntimeError("加载失败：%s" % err)
        w("[加载完成] /health 200，用时 %.1f s" % res["load_seconds"])
        sample("T1-加载后", t0)
        pts = [int(x.strip()) for x in g("PP_POINTS", "1024,4096,16384").split(",") if x.strip()]
        prompts = corpus_tokens(port, pts)
        res["measure"] = measure(port, prompts, int(g("GEN_TOKENS", "128") or 128), a.req_timeout)
        res["pp_tok_s"] = res["measure"]["pp_tok_s_max"]
        res["tg_tok_s"] = res["measure"]["tg_tok_s"]
        sample("T2-生成后", t0)
        res["gen_ok"] = True
    except Exception as e:
        res["gen_ok"] = False
        w("[失败] %s" % e)
        sfp.close()
        res["cleanup"] = stop_by_pid(t0)
        res["server_log_scan"] = analyze_log(slog, slog_e)
        paths.append(writejson(4, "%s: %s" % (type(e).__name__, e)))
        closelog(paths)
        return False
    sfp.close()
    res["cleanup"] = stop_by_pid(time.time())
    scan = analyze_log(slog, slog_e)
    res["server_log_scan"] = scan
    res["hon6rt_mounted"] = scan["hon6rt_mounted"]
    res["fell_back_to_llama_cpp"] = scan["fell_back_to_llama_cpp"]
    res["mtp_present"] = scan.get("mtp_present")
    res["mtp_acceptance"] = scan.get("mtp_acceptance")
    res["graphs_reused_max"] = scan.get("graphs_reused_max")
    res["flash_attn_effective"] = scan["flash_attn_effective"]
    late = next((s for s in reversed(res.get("samples", [])) if s["tag"].startswith("T2")), None)
    if late and pf.get("weights_on_gpu_GiB"):
        resid = (late.get("our_pid_GiB") or 0) - pf["weights_on_gpu_GiB"]
        res["measured_vs_planned"] = {"our_pid_GiB": late.get("our_pid_GiB"),
                                      "residency_minus_weights_GiB": round(resid, 3),
                                      "kv_GiB_planned": pf.get("kv_GiB"),
                                      "overhead_beyond_kv_GiB": round(resid - (pf.get("kv_GiB") or 0), 3),
                                      "implied_MARGIN_RATIO": round(abs(resid - (pf.get("kv_GiB") or 0))
                                                                    / max(pf["weights_on_gpu_GiB"], 0.001), 4)}
        w("[回写实测] 本 pid %s GiB ｜ 权重外开销(减 KV 后) %s GiB ｜ 隐含 MARGIN_RATIO=%s"
          % (late.get("our_pid_GiB"), res["measured_vs_planned"]["overhead_beyond_kv_GiB"],
             res["measured_vs_planned"]["implied_MARGIN_RATIO"]))
    paths.append(writejson(0))
    closelog(paths)
    return True


def selftest(a):
    """流程自检：换小模型 + --device none + -ngl 0 + -fit off + 不挂 HON6_RT。
    口径：这只证明「权重不上卡」，不证明「零 GPU 上下文」——实测本 pid 仍有约 0.0977 GiB 的
    WDDM 专用显存读数（05 号 verify.md 记着，原因未定）。"""
    CFG["MODEL"] = r"C:\Users\FFX\.lmstudio\models\kennethge123\latex-voice-qwen3.5-2b-4bit\qwen3.5-2b-Q4_K_M.gguf"
    CFG["NGL"], CFG["DEVICE"], CFG["CTX"] = "0", "none", "4096"
    CFG["PLE_ON"] = "CPU"
    CFG["PP_POINTS"] = "512,1024,2048"
    CFG["GEN_TOKENS"] = "32"
    CFG["COMMIT_MIN_GB"] = "0"
    CFG["MARGIN_FIXED_GB"], CFG["MARGIN_RATIO"] = "13.0", "0.0"   # 与 22 号实测口径一致
    CFG["NO_FIT"] = "1"
    openlog("selftest")
    RUN["res"] = {"task": "20261211-05", "mode": "selftest(CPU-only)", "combo": "selftest",
                  "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": CFG["MODEL"]}
    report_launcher_env()
    port = free_port()
    argv = build_argv(port)
    w("# 自检命令行：%s" % subprocess.list2cmdline(argv))
    slog = os.path.join(HERE, "logs", "server-q4m-selftest-%s.log" % RUN["ts"])
    sfp = open(slog, "w", encoding="utf-8", errors="replace")
    RUN["p"] = subprocess.Popen(argv, stdout=sfp, stderr=subprocess.STDOUT, env=child_env(False), cwd=BIN)
    RUN["pid"] = RUN["p"].pid
    pth, back = write_pid(RUN["pid"])      # 18 号：自检也要走写 pid 这条路（第三次窗口就是这条路径碎的五格）
    RUN["res"]["pid_file"], RUN["res"]["pid_readback"] = pth.replace("/", "\\"), back
    try:
        preflight(time.time())
        st, err = wait_health(port, time.time() + 300)
        RUN["res"]["load_ok"] = st == 200
        RUN["res"]["load_error"] = err
        sample("T1-加载后", time.time())
        pts = [512, 1024, 2048]
        RUN["res"]["measure"] = measure(port, corpus_tokens(port, pts), 32, 600)
        sample("T2-生成后", time.time())
    except Exception as e:
        st = None
        RUN["res"]["error_in_selftest"] = "%s: %s" % (type(e).__name__, e)
        w("[自检失败] %s" % e)
    sfp.close()
    RUN["res"]["cleanup"] = stop_by_pid(time.time())
    RUN["res"]["server_log_scan"] = analyze_log(slog)
    j = writejson(0 if st == 200 else 4)
    closelog([j])
    return 0 if st == 200 else 4


SMALL_MODEL = r"C:\Users\FFX\.lmstudio\models\kennethge123\latex-voice-qwen3.5-2b-4bit\qwen3.5-2b-Q4_K_M.gguf"


def smoke(a):
    """20261211-18 热修新增：不起真模型的「起服务冒烟」，但必须走完整路径：
    建目录→起服务→写 pid→读回→等 /health→按 pid 收尾→复核 pid 消失。
    不做任何 prefill/decode 测量，所以十几秒到半分钟量级。退出码：0=过，2=不过。"""
    CFG["MODEL"] = SMALL_MODEL
    CFG["NGL"], CFG["DEVICE"], CFG["CTX"] = "0", "none", "4096"
    CFG["PLE_ON"], CFG["COMMIT_MIN_GB"], CFG["NO_FIT"] = "CPU", "0", "1"
    CFG["MARGIN_FIXED_GB"], CFG["MARGIN_RATIO"] = "13.0", "0.0"   # 与 22 号口径一致（冒烟是 CPU 档，这个值不影响放行）
    CFG.pop("HON6_RT", None)                       # 冒烟不挂 rt，不读大模型
    openlog("smoke")
    RUN["res"] = {"task": "20261211-18", "mode": "smoke(起服务冒烟)", "combo": "smoke",
                  "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": CFG["MODEL"]}
    record_ot_ple(RUN["res"], build_argv(0))       # 20261211-23：冒烟也写 ot/ple，字段可以离线验
    report_launcher_env()
    steps, ok = [], True
    rd = ensure_runtime_dirs(tag=False)
    for ln in rd["lines"]:
        w("[冒烟] " + ln)
    ok = ok and rd["ok"]
    steps.append(("运行时目录可写", rd["ok"]))
    port = a.port or free_port()
    argv = build_argv(port)
    w("[冒烟] 命令行：%s" % subprocess.list2cmdline(argv))
    slog = os.path.join(HERE, "logs", "server-q4m-smoke-%s.log" % RUN["ts"])
    slog_e = os.path.join(HERE, "logs", "server-q4m-smoke-%s-err.log" % RUN["ts"])
    RUN["res"]["paths_server_log"], RUN["res"]["paths_server_log_err"] = slog.replace("/", "\\"), slog_e.replace("/", "\\")
    sfp = open(slog, "w", encoding="utf-8", errors="replace")
    sfe = open(slog_e, "w", encoding="utf-8", errors="replace")
    st, err = None, "没起成"
    try:
        RUN["p"] = subprocess.Popen(argv, stdout=sfp, stderr=sfe, env=child_env(False), cwd=BIN)
        RUN["pid"] = RUN["p"].pid
        steps.append(("起服务 pid=%s" % RUN["pid"], True))
        pth, back = write_pid(RUN["pid"])
        RUN["res"]["pid_file"], RUN["res"]["pid_readback"] = pth.replace("/", "\\"), back
        steps.append(("写 pid 并读回=%s" % back, back == str(RUN["pid"])))
        st, err = wait_health(port, time.time() + 180)
        steps.append(("/health", st == 200))
    except Exception as e:
        RUN["res"]["error_in_smoke"] = "%s: %s" % (type(e).__name__, e)
        w("[冒烟异常] %s" % e)
        steps.append(("异常：%s" % e, False))
        ok = False
    sfp.close()
    sfe.close()
    cl = stop_by_pid(time.time())
    RUN["res"]["cleanup"] = cl
    steps.append(("按 pid 收尾、pid 已消失", bool(cl.get("pid_gone"))))
    RUN["res"]["server_log_scan"] = analyze_log(slog, slog_e)
    RUN["res"]["load_ok"], RUN["res"]["load_error"] = st == 200, err
    RUN["res"]["smoke_steps"] = [{"step": s, "ok": o} for s, o in steps]
    for name, good in steps:
        w("[冒烟] %s ：%s" % (name, "过" if good else "不过"))
        ok = ok and good
    w("[冒烟] 结论：%s" % ("已过（可以跑真格）" if ok else "未过（先修，不要开窗）"))
    j = writejson(0 if ok else 2)
    closelog([j])
    return 0 if ok else 2


def main():
    global CFG_LOCAL
    ap = argparse.ArgumentParser(description="20261211-12 上卡测量版（2×2 组合，-ot 已修）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--config", default=None,
                    help="换一套参数跑（20261211-11）：例如 --config config-dense4.txt；默认本目录 config-measure.txt")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--combo", help="只跑一个组合：cpu-rt | cpu-nort | gpu-rt | gpu-nort")
    ap.add_argument("--matrix", action="store_true", help="按 config 的 MATRIX 顺序把四格都跑一遍")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--carveout", help="脚本化时给 carve-out 数值（照样与实测比对）")
    ap.add_argument("--load-timeout", type=int, default=2400)
    ap.add_argument("--req-timeout", type=int, default=2400)
    ap.add_argument("--set", dest="setkv", action="append", metavar="KEY=VALUE",
                    help="只对本次进程生效的开关覆盖（可重复），不写回配置文件。"
                         "例：--set HON6_IDX7=1 --set NGL=20；与配置文件同名时以 --set 为准")
    ap.add_argument("--smoke", action="store_true",
                    help="20261211-18：不加载真模型权重的“起服务”冒烟（小模型 + -ngl 0 + --device none + 不挂 rt）："
                         "建目录 → 起服务 → 写 pid → 读回 → /health → 收尾 → 复核 pid 消失。退出码 0=过，非 0=不过")
    a = ap.parse_args()

    # 20261211-11：--config 换整套参数（同一个窗口里跑两个模型文件，四格逻辑与收尾口径不变）
    cf = a.config or CFG_LOCAL
    cf = cf if os.path.isabs(cf) else os.path.join(HERE, cf)
    if not os.path.isfile(cf):
        print("配置文件读不到：%s" % cf)
        return 2
    CFG_LOCAL = cf
    CFG.clear()
    CFG.update(read_cfg(CFG_LOCAL))

    # 20261211-17：--set 覆盖（只在本格生效，配置文件不动；同名键 --set 赢）
    bad_set = []
    for kv in (a.setkv or []):
        if "=" not in kv:
            bad_set.append(kv)
            continue
        k, v = kv.split("=", 1)
        SET_OVERRIDES[k.strip()] = v.strip()
    if bad_set:
        print("--set 写法不对（要 KEY=VALUE）：%s" % " ｜ ".join(bad_set))
        return 2
    for k, v in SET_OVERRIDES.items():
        CFG[k] = v
    # 20261211-21：把「配置文件 + --set」之后的状态当快照，每格开头还原（格子之间不串状态）
    CFG_BASE.clear()
    CFG_BASE.update(CFG)
    if SET_OVERRIDES:
        print("本格覆盖开关（--set，不写回配置）：" + " ｜ ".join("%s=%s" % (k, v) for k, v in SET_OVERRIDES.items()))
        print("配置文件里被 --set 抢掉的键：%s" % (sorted(k for k in SET_OVERRIDES if k in read_cfg(CFG_LOCAL)) or "无"))

    openlog("dryrun" if a.dry_run else "matrix")
    t0 = time.time()
    # 20261211-18：先把运行时目录建好并确认能写，不可写就在起服务前拒掉
    rd = ensure_runtime_dirs(tag=not a.dry_run)
    RUN["res"]["runtime_dirs_ok"] = rd["ok"]
    report_launcher_env()          # 20261211-20：dry-run 也要把子进程会拿到的 HOME / MTP 词表值打出来
    cleanup_stale()
    strata = procs_named("strata*")
    RUN["res"] = {"task": "20261211-12", "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                  "mode": ("selftest" if a.selftest else "dry-run" if a.dry_run else "measure"),
                  "strata_pids_before": strata, "config_file": CFG_LOCAL, "model": g("MODEL"),
                  "matrix": g("MATRIX")}
    w("# 20261211-12 上卡测量版 · %s ｜ 配置：%s" % (time.strftime("%F %T"), CFG_LOCAL))
    w("# 模型：%s" % g("MODEL"))
    w("# 在场 Strata pid：%s" % (sorted(strata) or "无"))
    if not rd["ok"] and not a.dry_run:
        w("运行时目录不可写 → 不起服务（先修目录）")
        RUN["res"]["skipped_reason"] = "runtime dirs"
        pj = writejson(2)
        closelog([pj])
        return 2
    if a.smoke:
        return smoke(a)
    if a.selftest:
        return selftest(a)

    combos = COMBOS
    order = [c.strip() for c in g("MATRIX", "cpu-rt,cpu-nort,gpu-rt,gpu-nort").split(",") if c.strip()]
    if a.combo:
        order = [a.combo]
    if not a.dry_run and not a.matrix and not a.combo:
        order = order[:1]      # 没指定就只跑第一格，避免误跑一整轮
    if not a.dry_run:
        gate = carveout_gate(a)
        RUN["res"]["carveout_gate"] = gate
        if not gate["ok"]:
            w("\n防呆没过：不起任何进程")
            j = writejson(5)
            closelog([j])
            return 5
    plan = [{"combo": c, "ple_on": combos[c][0], "hon6_rt": combos[c][1]} for c in order]
    RUN["res"]["plan"] = plan
    w("\n本轮组合清单：%s" % json.dumps(plan, ensure_ascii=False))
    ok = 0
    for c in order:
        if run_combo(c, combos[c][0], combos[c][1], a, t0):
            ok += 1
    others = procs_named("llama-server*")
    RUN["res"]["other_llama_servers_after"] = others
    RUN["res"]["strata_pids_after"] = procs_named("strata*")
    w("\n本轮完成 %d/%d 组合 ｜ 其它 llama-server：%s ｜ Strata pid：%s"
      % (ok, len(order), others or "无", sorted(RUN["res"]["strata_pids_after"]) or "无"))
    idx = os.path.join(HERE, "logs", "index-q4m-%s.json" % RUN["ts"])
    json.dump({"task": "20261211-05", "ts": RUN["ts"], "plan": plan, "done": ok,
               "log": RUN["log"], "combo_logs": [os.path.join(HERE, "logs", "run-q4m-%s-%s.log" % (c, RUN["ts"])) for c in order],
               "combo_jsons": [os.path.join(HERE, "logs", "result-q4m-%s-%s.json" % (c, RUN["ts"])) for c in order]},
              open(idx, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    w("索引 JSON: %s" % idx.replace("/", "\\"))
    j = writejson(0 if ok else 3)
    closelog([j])
    return 0 if ok else 3


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException as e:
        import traceback
        try:
            if RUN.get("pid"):
                stop_by_pid(time.time())
        except Exception:
            pass
        w("[异常] %s" % e)
        try:
            j = writejson(9, "%s: %s\n%s" % (type(e).__name__, e, traceback.format_exc()))
            closelog([j])
        except Exception:
            pass
        sys.exit(9)
