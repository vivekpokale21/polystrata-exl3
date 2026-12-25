# Project Maya: EXL3 kernels

These files come from https://github.com/mw00/project-maya (release v1.1.17, commit 8d9a9b5d), the EXL3 kernel
sources its DeepSeek engine builds on:

- `engine/src/poly/exl3/exl3.hpp`, `exl3.cu`, `exl3_legacy.cu` (GPU)
- `engine/src/poly/exl3/exl3_cpu.hpp`, `exl3_cpu.cpp` (CPU)

They have been changed and extended since (new kernels, rates and layouts); much of the original code remains.
Project Maya is itself built on Strata. Its EXL3 kernels follow exllamav3's trellis format (`../exllamav3/NOTICE.md`).

Copyright (c) 2026 Peasant Smith (mw00) and the Project Maya contributors, including needmorevram.
MIT License, the full text is in `LICENSE` beside this file. The notice stays with every copy.

History: Strata first ported these files with the DeepSeek-V4.1 engine, under `src/dsv41/vendor/` and
`include/strata/dsv41/` (the first commit of each file there is the unmodified upstream copy; the port's changes follow
in that path's history). The DeepSeek engine was removed in e5806740a. The files were restored from its parent, moved to
`engine/src/poly/exl3/`, and stripped of the DeepSeek engine's and the Metal build's hooks, which their kernels never
read.
