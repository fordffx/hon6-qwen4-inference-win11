# 01 · 打包依赖口径（自包含包要带什么、不带什么）

出处：`qwen4-hon6-windows/20261212-01/dep-inventory.md`（维护官）+ 本项目打包时的实测修正（`20261212-03/verify.md`、`20261213-06/`）。
换模型不用重做这一份：**除了模型文件，其余随包内容一模一样。**

## 必随包（离开包就跑不起来）

| 类别 | 内容 | 体积（实测） | 备注 |
|---|---|---:|---|
| 推理二进制 `bin\` | `llama-server.exe`、`llama-server-impl.dll`、`llama.dll`、`llama-common.dll`、`mtmd.dll`、`ggml.dll`、`ggml-base.dll`、`ggml-cpu.dll`、`ggml-hip.dll`、`hon6rt.dll` + `libomp140.x86_64.dll` | 11 个文件 / 144,607,800 B（0.135 GiB） | `ggml-hip.dll` 单个占 93.4 MiB，是大头 |
| HIP 用户态 dll `runtime\` | `amdhip64_7`、`rocm_kpack`、`hipblas`、`rocblas`、`rocsolver`、`libhipblaslt`、`libtensilelite-host`、**`origami`** | 8 个 dll / 76,093,440 B | 来自 ROCm pip wheel（`_rocm_sdk_core/bin` + `_rocm_sdk_devel/bin`），不需要装 SDK |
| rocblas 内核数据 | `runtime\rocblas\library\*`（含 `gfx1151/`） | 150 个文件 / 17,077,219 B | **相对目录结构必须原样保留**：rocblas 按自己所在位置找 `rocblas\library\`（或设 `ROCBLAS_PATH`） |
| OpenMP 运行库 | `libomp140.x86_64.dll` | 634,936 B | **不是系统自带**，来自 VS BuildTools（`VC/Redist/MSVC/<ver>/debug_nonredist/x64/Microsoft.VC143.OpenMP.LLVM`）。漏了它 `ggml-base`/`ggml-cpu` 起不来 |

**随包合计 ≈ 0.222 GiB**（不含模型权重）。机械校验依据：包总字节 − 模型字节 应等于这个量级。

## 别随包（不在依赖链上）

`MIOpen`、`rocFFT`、`rocSPARSE`、`rocRAND` — 实测不在依赖链上；光 MIOpen 就 0.77 GiB。
另外 `_rocm_sdk_devel` 与 `_rocm_sdk_libraries` 下有同名 dll 副本，**只取一份**（原清单曾把两份重复计数）。

## 三条容易漏的

1. **`origami.dll`（432,128 B）不在 `dumpbin /dependents` 清单里** — 它是 `rocblas`/`libhipblaslt` 运行期才加载的。二分验证：只把包内 `bin`+`runtime` 放进搜索路径时能起；去掉 `origami` 立刻 `0xC0000135`（找不到 dll），补上其它候选（hipdnn/hipfft/hiprand/hipsparse）都不管用。**静态依赖清单不足以当打包依据。**
2. **搬不走的**：显卡驱动侧组件（KMD/UMD：`amdkmdag`、`atiumd6a` 等）与 carve-out 设置属机器，不在包里。
3. **新机器必装清单只有一条**：AMD 显卡驱动 `32.0.32015.16001`（Adrenalin 26.11.1）+ 把 carve-out 设成 64 GiB 并重启。
   不需要装：Python、ROCm SDK 安装器、HIP SDK、Visual Studio。
   可能要补：目标机完全没有 VC++ 运行库时装一个 VS2022 x64 redistributable（本机 `MSVCP140`/`VCRUNTIME140` 是系统自带）。

## 换型号（不是 gfx1151）时要改的

- `rocblas\library\` 里只需要对应架构的 `.hsaco` 子目录（例如 `gfx1151`）；换 GPU 架构要换那一份，或整目录都带上。
- 依赖清单本身用 `dumpbin /dependents` 逐 dll 跑一遍即可复用，但**记得用运行期二分补一遍**（见上条 1）。
