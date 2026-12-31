# hon6-toolbox — 可复用工具箱

从 `qwen4-hon6-windows`（20261210~13）与 `hon6-Qwen4-35B-A3B-bf16`（01~05）里沉淀出来的**通用工具与口径**。
换一个新模型（或换一台机器）跑同类项目时，从这里起步，不要重新发明。

原始成果目录**一个字没改**；这里全部是副本，只有 `tools/` 里三个脚本的**路径常量**改成了可用环境变量覆盖（改动处都有 `# toolbox 版` 注释）。

- 环境：本机现有 Python 3.10 + numpy（`err_hq.py` 需要 numpy，其余只需标准库）；PowerShell 5（Win11 自带）。
- 这些工具**全部离线**：只读 GGUF 文件头 / 抽样读字节，不加载模型、不建显存上下文、不占显卡。

---

## 1. 工具一览（每工具一行）

| 工具 | 干什么 | 输入 → 输出 | 换项目怎么改 |
|---|---|---|---|
| `tools/check_hon6_criteria.py` | 读 GGUF 头，判这份文件**能否被 hon6 引擎接管**（四道检查 + 快路径配方 + MTP 计数），不加载权重 | gguf 路径（可多片）→ stdout JSON | 引擎换型号：改文件顶部 `NE/HC/LOS/NFF` 维度常量与 `CHECKED` 六族名、白名单类型集合 `KQ`（都在 `hon6t.cpp:336-350`） |
| `tools/estimate_hq.py` | **离线估体积**：按族把元素数 × 该类型 bits/weight 重算，顺带判 hon6 条件；先拿已知产物自检偏差 | 源 gguf + 配方 → `estimate-hq.json` | 改环境变量 `H6_SRC`（源）、`H6_RECIPE`（配方）、`H6_DENSE4`/`H6_P1`（自检基准，可指向任一已知产物）；`BPW` 表按新类型补 |
| `tools/verify_hq.py` | **验产物**：判据全过 + 快路径配方在位 + 体积与估算偏差 <2% | 产物 gguf → `verify-hq.json` | `H6_OUT` 指新产物；`H6_CRIT` 指向本目录那份判据脚本（默认已是） |
| `tools/err_hq.py` | **算量化误差**：同张量解量化后逐元素比（相对 RMSE + 相关性），按"族 × 源类型→产物类型"汇总，并直接给"一跳 vs 二跳"对照＝二次量化多付的代价 | 源两片 + 产物 → `err-hq.json/csv` | 改 `SRC_PARTS` / `HQ`（脚本内 250/254 行）；`SAMPLE`/`ELEM_CAP` 控内存。依赖同目录 `quant_error.py` 的读数函数（已复制进来） |
| `tools/quant_error.py` | 上一行用的 GGUF 读数函数（`rs/rv/scan/sm_arr`）。**注意：它自己的 `deq()` 与对齐有缺陷，只当读数库用，别跑它的 `main()`** | — | 换项目直接用；缺陷修正在 `err_hq.py` 里（见 `notes/03-pitfalls.md` 第 10 条） |
| `tools/run_q4m.py` | **测量台**：预检 → 起服务 → 读显存 → prefill/decode 采样 → 按自己记录的 pid 收尾 → 落 JSON。支持 2×2 四格矩阵（PLE 上卡/放主机 × 挂引擎/不挂） | `--config <配置>` → `logs/result-*.json` | 改配置里的 `MODEL`/`BIN`/`HON6_RT`/`CTX`；`--dry-run` 先看预算，`--smoke` 用 2 GiB 小模型走通管线 |
| `tools/run_hq.cmd` / `run_hq.ps1` | 量化命令原文（`llama-quantize --allow-requantize --tensor-type-file`）+ 每 10 分钟落一行进度 | 源 gguf + 配方 → 产物 gguf | 改 `BIN`（编译产物目录）与 `M`（源）。**`cmd`/`ps1` 文件保持纯 ASCII**，见坑清单第 7 条 |
| `tools/run_p2a.cmd` | 另一条量化命令样例（dense4 那档），对照用 | 同上 | 同上 |
| `tools/recipe-v34-pinned.txt` | 配方样例：**加精度但保住引擎快路径**（注意力/超连接/SSM 输出→q6_K、词嵌入→q8_0，三个专家族不动） | — | 族名照目标模型的张量表换；**不能写注释**（解析器按空白切 token） |
| `tools/recipe-q4-dense4.txt` | 配方样例：引擎自带的 fast 配方（最小体积档） | — | 同上 |
| `tools/config-hq.txt` / `config-q8kxl.txt` / `config-measure.txt` | `run_q4m.py` 的配置样例（含 51.2 万 ctx 档、公网档、四格矩阵版） | — | 路径与 `CTX` 按新模型改；余量口径见 `notes/02-preflight.md` |

## 2. 打包骨架（`bundle-template/`）

一份**已验收**的自包含包骨架，换模型只改两处：`config.txt` 里的 `MODEL`，和 `model\` 目录里的文件。

| 文件 | 干什么 |
|---|---|
| `启动.bat` / `停止.bat` / `自检.bat` | 起服务（先预检）／按记录的 pid 收尾／**只算账不加载模型** |
| `q4m.ps1` | 三个 bat 共用的引擎（纯 PowerShell，Win11 自带，无需装 Python）：预检、carve-out 防呆、`HOME` 补丁、起停、`status`/`mount` 查询 |
| `config.txt` | 全部运行参数，**路径一律相对本目录**（不要写盘符） |
| `webui\index.html` | 离线单文件对话界面，只打本机服务；连接失败会分三种情况报（服务没起 / 端口填错 / 浏览器跨源拦） |

`bin\`（推理二进制）、`runtime\`（HIP 用户态 dll）、`model\` 需要自己按 `notes/01-dependency-checklist.md` 放进去。
已验收的两份成品包（可当参照）：`qwen4-hon6-windows/qwen4_hon6_Qwen4-35B-A3B-dense4/`、`qwen4-hon6-windows/hon6-Qwen4-35B-A3B-q6_K/`。

## 3. 口径笔记（`notes/`）

| 文件 | 内容 |
|---|---|
| `notes/01-dependency-checklist.md` | 打包依赖口径：哪些 dll 必随包、哪些系统自带、哪些**别**随包（含本项目实测补上的漏项） |
| `notes/02-preflight.md` | 预检/自检逻辑要点：预算从哪读、余量为什么是固定 13.0 GiB、为什么不能用显卡上报的 free |
| `notes/03-pitfalls.md` | 十个真实踩过的坑与防线 |
| `notes/dep-inventory-original.md` | 维护官那份原始依赖清单的只读副本（出处 `20261212-01/`） |

---

## 4. 跑过的证据（从本工具箱目录重新复跑，2026-12-13）

```
cd .\hon6-toolbox\tools
python -W ignore estimate_hq.py     -> exit 0   预计 45.29 GiB、hon6 条件全部满足
python -W ignore verify_hq.py       -> exit 0   would_mount=True / dense4_pattern=true / 体积偏差 -0.61%
python -W ignore err_hq.py          -> exit 0   总体相对 RMSE 0.03084（bf16 直产 0.03135）
python -W ignore check_hon6_criteria.py <dense4.gguf>  -> exit 0   would_mount=true
python -W ignore run_q4m.py --config config-hq.txt --dry-run --carveout 64
                                   -> exit 3   预检正确拒绝：显存不够，差 57.97 GiB（Strata 当时占着整卡）
```

产物落在 `tools/`（`estimate-hq.json`、`verify-hq.json`、`err-hq.csv/json`）与 `tools/logs/`。这些是**复跑证据**，不是权威结果；权威结果在原任务目录。

`bundle-template/` 里的脚本**没有在这里跑过**（它要 `model\` 与 `bin\` 才成套）；它的验收证据在 `20261213-06/verify.md`（改名复跑：起服务 → `/health` 200 → chat 200 → 按 pid 收尾 → 残留显存 0.00）。
