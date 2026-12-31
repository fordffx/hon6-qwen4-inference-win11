@echo off
rem toolbox: change BIN (build-hon6/bin) and M (source gguf) for a new project.
rem 20261211-07 P2a: full q4-dense4 recipe (second-generation requant from the unsloth shards).
call "C:\Users\FFX\Documents\openbot\qwen4-hon6-windows\20261210-12\env.cmd" > nul
set "BIN=C:\Users\FFX\Documents\openbot\qwen4-hon6-windows\20261210-12\build-hon6\bin"
set "M=C:\Users\FFX\.lmstudio\models\unsloth\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
set "O=C:\Users\FFX\Documents\openbot\qwen4-hon6-windows\20261211-07\out\Qwen4-35B-A3B-dense4.gguf"
echo START %DATE% %TIME%
"%BIN%\llama-quantize.exe" --allow-requantize --max-buffer-size 1024 --tensor-type-file "%~dp0recipe-p2a-pinned.txt" --output-tensor-type q4_K --token-embedding-type q4_K "%M%" "%O%" Q4_K_M
echo QEXIT=%ERRORLEVEL% %DATE% %TIME%
