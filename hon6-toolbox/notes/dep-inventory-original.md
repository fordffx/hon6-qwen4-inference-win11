# 20261212-01 依赖搬运清单（新机器必装 vs 随包）

| 二进制 | 依赖 DLL | 绝对来源路径 | 大小 | 归类 |
|---|---|---|---|---|
| llama-server.exe | llama-server-impl.dll | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-12/build-hon6/bin | 5047296 | 随包 |
| llama-server.exe | KERNEL32.dll | 系统 | - | 系统自带 |
| llama-server.exe | VCRUNTIME140.dll | 系统/VC++运行库 | - | 系统自带 |
| llama-server.exe | api-ms-win-crt-* x5 | 系统 (UCRT) | - | 系统自带 |
| llama-server-impl.dll | llama-common.dll | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-12/build-hon6/bin | 7179776 | 随包 |
| llama-server-impl.dll | mtmd.dll | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-12/build-hon6/bin | 3474944 | 随包 |
| llama-server-impl.dll | llama.dll | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-12/build-hon6/bin | 5194240 | 随包 |
| llama-server-impl.dll | ggml-base.dll | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-12/build-hon6/bin | 897024 | 随包 |
| llama-server-impl.dll | ggml.dll | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-12/build-hon6/bin | 89088 | 随包 |
| llama-server-impl.dll | WS2_32.dll | 系统 | - | 系统自带 |
| llama-server-impl.dll | MSVCP140.dll / VCRUNTIME140*.dll | 系统/VC++运行库 | - | 系统自带 |
| llama-server-impl.dll | api-ms-win-crt-* x9 | 系统 (UCRT) | - | 系统自带 |
| llama.dll | ggml.dll / ggml-base.dll | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-12/build-hon6/bin | - | 随包 |
| llama.dll | KERNEL32 / MSVCP140 / VCRUNTIME140* / api-ms-win-crt-* x9 | 系统 | - | 系统自带 |
| llama-common.dll | llama.dll / ggml.dll / ggml-base.dll | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-12/build-hon6/bin | - | 随包 |
| llama-common.dll | KERNEL32 / MSVCP140 / WS2_32 / VCRUNTIME140* / api-ms-win-crt-* x10 | 系统 | - | 系统自带 |
| mtmd.dll | llama.dll / ggml.dll / ggml-base.dll | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-12/build-hon6/bin | - | 随包 |
| mtmd.dll | KERNEL32 / MSVCP140 / VCRUNTIME140 / api-ms-win-crt-* x8 | 系统 | - | 系统自带 |
| hon6rt.dll | llama.dll / ggml-base.dll | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-12/build-hon6/bin | - | 随包 |
| hon6rt.dll | **amdhip64_7.dll** | HIP 运行时（见 HIP 段） | - | 随包 |
| hon6rt.dll | MSVCP140 / KERNEL32 / VCRUNTIME140* / api-ms-win-crt-* x9 | 系统 | - | 系统自带 |
| ggml-hip.dll | ggml-base.dll | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-12/build-hon6/bin | - | 随包 |
| ggml-hip.dll | **hipblas.dll + amdhip64_7.dll** | HIP 运行时（见 HIP 段） | - | 随包 |
| ggml-hip.dll | KERNEL32 / MSVCP140 / VCRUNTIME140* / api-ms-win-crt-* x8 | 系统 | - | 系统自带 |
| ggml.dll | ggml-cpu.dll / ggml-hip.dll / ggml-base.dll | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-12/build-hon6/bin | - | 随包 |
| ggml.dll | KERNEL32 / MSVCP140 / VCRUNTIME140 / api-ms-win-crt-* x6 | 系统 | - | 系统自带 |
| ggml-base.dll | **libomp140.x86_64.dll** | MSVC 14.44 自带（openmp） | - | 随包 |
| ggml-base.dll | KERNEL32 / MSVCP140 / VCRUNTIME140* / api-ms-win-crt-* x10 | 系统 | - | 系统自带 |
| ggml-cpu.dll | ggml-base.dll | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-12/build-hon6/bin | - | 随包 |
| ggml-cpu.dll | **libomp140.x86_64.dll** | MSVC 14.44 自带（openmp） | - | 随包 |
| ggml-cpu.dll | KERNEL32 / ADVAPI32 / MSVCP140 / VCRUNTIME140* / api-ms-win-crt-* x8 | 系统 | - | 系统自带 |

## HIP 运行时依赖链（起服务实际要搬的）

| 二进制 | 依赖 DLL | 绝对来源路径 | 大小 | 归类 |
|---|---|---|---|---|
| amdhip64_7.dll | rocm_kpack.dll | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-09/venv/Lib/site-packages/_rocm_sdk_core/bin | 182784 | 随包 |
| amdhip64_7.dll | SETUPAPI / KERNEL32 / USER32 / GDI32 / ADVAPI32 | 系统 | - | 系统自带 |
| hipblas.dll | rocsolver.dll / rocblas.dll | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-09/venv/Lib/site-packages/_rocm_sdk_devel/bin | 29403136 / 21086720 | 随包 |
| rocblas.dll | libhipblaslt.dll / amdhip64_7.dll | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-09/venv/Lib/site-packages/_rocm_sdk_devel/bin ; C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-09/venv/Lib/site-packages/_rocm_sdk_core/bin | 2642432 / 17352192 | 随包 |
| rocsolver.dll | rocblas.dll / amdhip64_7.dll | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-09/venv/Lib/site-packages/_rocm_sdk_devel/bin ; C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-09/venv/Lib/site-packages/_rocm_sdk_core/bin | - | 随包 |
| libhipblaslt.dll | libtensilelite-host.dll / amdhip64_7.dll | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-09/venv/Lib/site-packages/_rocm_sdk_devel/bin ; C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-09/venv/Lib/site-packages/_rocm_sdk_core/bin | 4184576 / - | 随包 |
| libtensilelite-host.dll | （kernel 库是数据文件，见标红节） | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-09/venv/Lib/site-packages/_rocm_sdk_devel/bin | - | 随包 |
| **origami.dll**（Builder 实测补） | 由 libhipblaslt/rocblas 运行期加载，非 dumpbin 静态导入 | C:/Users/FFX/Documents/openbot/qwen4-hon6-windows/20261210-09/venv/Lib/site-packages/_rocm_sdk_devel/bin | 432128 | 随包 |
| rocm_kpack.dll | 仅系统 DLL | - | - | 系统自带 |

## 随包 HIP dll 合计

- HIP 用户态 dll 8 个（amdhip64_7 / rocm_kpack / hipblas / rocblas / rocsolver / libhipblaslt / libtensilelite-host / **origami**）= 76,093,440 B = 0.071 GiB
- 口径说明：`origami.dll` 不是 `dumpbin /dependents` 读出来的（静态导入表里没有），是 Builder 用 `llama-server.exe --version` 逐个二分定出来的 —— 去掉 runtime → 退码 0xC0000135（找不到依赖模块）；只把 origami 加回 → 退码 0。属运行期加载，故本表其余行仍是 dumpbin 口径，此行单独标注。
- 另需 rocblas\library 下 kernel 数据文件（*.hsaco，非 dll）= 17077219 B = 0.016 GiB（150 个文件，`_rocm_sdk_devel/bin/rocblas/library/gfx1151/`；必须与 rocblas.dll 保持相对路径 rocblas\library）
- HIP 部分合计 ≈ 93170659 B ≈ 0.087 GiB（远小于预期：MIOpen / rocFFT / rocSPARSE / rocrand 均不在依赖链上，**不要随包**，光 MIOpen 两个 dll 就 0.77 GiB）
- 注意 hipblas/rocblas 在 _rocm_sdk_devel 与 _rocm_sdk_libraries 下各有一份同名拷贝，打包只取一份

## 搬不走的东西（标红）

- 🔴 **显卡驱动侧组件**：amdhip64_7.dll 运行时要驱动提供的 KMD/UMD（amdkmdag / atiumd6a 等），随包搬不走 → 新机器必须装驱动，口径 32.0.32015.16001 / Adrenalin 26.11.1（更低版本未验证）
- 🔴 **rocblas kernel 路径**：rocblas.dll 按自身位置找 rocblas\library\*gfx1151.hsaco；打包后必须保持该相对目录，或设 ROCBLAS_PATH；缺失时报错不是崩溃
- 🔴 **carve-out 是 BIOS/注册表级**：64 GiB carve-out 属机器设置，新机器需自行设置（本项目实测 64 GiB 档）
- 🔴 **libomp140.x86_64.dll**：不是系统自带，是 VS 构建工具带出来的 OpenMP 运行库，须随包（来源见 steps.md）
- 注册表硬编码依赖：未发现（llama-server 启动不读项目注册表键）

## 新机器必装清单

1. AMD 显卡驱动 32.0.32015.16001（Adrenalin 26.11.1）或同代版本 —— 唯一必装项（提供 HIP/KFD 内核组件）
2. carve-out（VGM）设为 64 GiB 并重启 —— 大模型档位需要；小模型冒烟不设也能跑（超出走共享内存，慢）
3. 无需装：Visual C++ 运行库未单独验证，MSVCP140/VCRUNTIME140 按「系统自带」归类；若目标机无任何 VC 运行库，需补 VS2022 x64 VC++ redistributable
4. 无需装 Python / ROCm SDK 安装器 / HIP SDK：HIP 用户态 dll 已随包

## 随包总体积（决定 bundle 大小）

- llama/hon6 自有二进制 10 个 = 143972864 B = 0.134 GiB（其中 ggml-hip.dll 就占 93.4 MiB）
- libomp140.x86_64.dll = 634936 B，来源：C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Redist/MSVC/14.44.35112/debug_nonredist/x64/Microsoft.VC143.OpenMP.LLVM
- HIP 用户态 dll + rocblas kernel 数据 = 93170659 B = 0.087 GiB
- **随包合计 ≈ 0.222 GiB（不含模型权重）**（可机械复现判据：bundle 177 文件 47,893,601,245 B 减 model 47,655,784,544 B = 237,816,701 B）
