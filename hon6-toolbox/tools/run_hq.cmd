@echo off
rem toolbox: change BIN (build-hon6/bin) and M (source gguf) for a new project.
rem 20261213-04 · llama-quantize pipeline, same shape as 20261211-07/run_p2a.cmd
rem input : public UD-Q8_K_XL shard 1 (read-only, shard 2 auto-detected in the same folder)
rem output: out\Qwen4-35B-A3B-hq-v34.gguf
rem recipe: recipe-v34-pinned.txt (V3+V4: attn/hc/ssm_out -> q6_K, token_embd -> q8_0; expert tiers untouched)
rem NOTE: keep this file ASCII only - cmd.exe codepage breaks multi-byte comments.
call "C:\Users\FFX\Documents\openbot\qwen4-hon6-windows\20261210-12\env.cmd" > nul
set "BIN=C:\Users\FFX\Documents\openbot\qwen4-hon6-windows\20261210-12\build-hon6\bin"
set "M=C:\Users\FFX\.lmstudio\models\unsloth\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
set "O=%~dp0out\Qwen4-35B-A3B-hq-v34.gguf"
echo START %DATE% %TIME%
"%BIN%\llama-quantize.exe" --allow-requantize --max-buffer-size 1024 --tensor-type-file "%~dp0recipe-v34-pinned.txt" --output-tensor-type q4_K --token-embedding-type q8_0 "%M%" "%O%" Q4_K_M
echo QEXIT=%ERRORLEVEL% %DATE% %TIME%
