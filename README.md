<h1 align="center">PolyStrata-EXL3</h1>

<p align="center"><b>EXL3 quants of Qwen4-35B-A3B in PolyStrata's strata-poly engine</b><br>
NVIDIA cards (CUDA), Linux and Windows · experts streamed between VRAM and RAM · MIT</p>

This is a fork of [PolyStrata](https://github.com/simplexai-labs/PolyStrata). It teaches PolyStrata's own engine,
strata-poly, to run EXL3 (exllamav3 trellis) weights: the routed experts, the dense layers and the output head. It
also adds a converter that puts an EXL3 quant into a GGUF the engine opens, without quantizing anything again.

The point is the size-for-quality trade of EXL3 on a small card. A Qwen4-35B-A3B built from EXL3 experts is a few GB
smaller than a GGUF of similar quality, so more of its experts fit in VRAM and fewer are read from RAM for each token.
On an 8 GB laptop that means faster prompts and faster writing.

## Numbers

Two pairs, each an EXL3 build against the unsloth GGUF closest to it in quality:

- **KFC-3.65bpw** is spiritbuun's EXL3-KFC 3.50 bpw quant as it comes, with its own EXL3 dense layers and unsloth's
  UD-IQ4_XS for the rest. It is set against **UD-IQ4_XS** (4.57 bpw).
- **KFC-4.28bpw** is the model the [guide](tools/exl3_experts_gguf.md) builds, made to be the closest EXL3 match to
  **UD-Q4_K_XL** (v3.5, about 5.59 bpw). It is KFC 3.50 with every expert KFC keeps at 2 to 3.5 bits taken from
  Mia-AiLab's 4-bit EXL3 quant instead (KFC's 4 and 5-bit experts stay), KFC's EXL3 dense layers, and unsloth's
  UD-Q4_K_S for the rest. Experts average 4.09 bits.

Neither is a download: both are made from the published quants above with this repo's converter, without
quantizing anything again ([guide](tools/exl3_experts_gguf.md)).

RTX 4060 Laptop GPU (8 GB), Ryzen 9 7940HS (CPU at 40 W), 32 GB RAM, Linux. One request at a time through the server,
temperature 0, reasoning off, 256 tokens written, no drafter, the Q8_0 n-gram table for all four. PP is prompt
reading, TG is writing, both in tokens/s.

| model | GB | KL (all) |
|---|---:|---:|
| KFC-3.65bpw (EXL3) | 16.4 | 0.0452 |
| UD-IQ4_XS (GGUF) | 20.5 | 0.0467 |
| KFC-4.28bpw (EXL3) | 19.2 | 0.0365 |
| UD-Q4_K_XL v3.5 (GGUF) | 25.1 | 0.0320 |

GB counts the files without the n-gram table, which all four read from RAM or disk.

UD-IQ4_XS against KFC-3.65bpw:

| context | PP IQ4_XS / KFC | PP lift | TG IQ4_XS / KFC | TG lift |
|---|---:|---:|---:|---:|
| 2K | 1307 / 1777 | +36% | 64.8 / 70.5 | +9% |
| 8K | 1825 / 2697 | +48% | 64.5 / 68.3 | +6% |
| 32K | 2273 / 2888 | +27% | 61.0 / 66.7 | +9% |
| 64K | 2344 / 2959 | +26% | 60.6 / 65.1 | +7% |
| 128K | 2203 / 2731 | +24% | 57.4 / 63.5 | +11% |

UD-Q4_K_XL v3.5 against KFC-4.28bpw:

| context | PP Q4_K_XL / KFC | PP lift | TG Q4_K_XL / KFC | TG lift |
|---|---:|---:|---:|---:|
| 2K | 1045 / 1496 | +43% | 53.0 / 68.1 | +28% |
| 8K | 1688 / 2678 | +59% | 51.5 / 66.8 | +30% |
| 32K | 2188 / 2932 | +34% | 48.7 / 63.4 | +30% |
| 64K | 2019 / 3007 | +49% | 48.8 / 61.2 | +25% |
| 128K | 2146 / 2757 | +28% | 47.7 / 60.4 | +27% |

Quality, as KL divergence to the BF16 model (top-1024 tokens, 32 texts each of wikitext, C4, math and code; lower is
closer):

| model | wikitext | C4 | math | code | all | same top token |
|---|---:|---:|---:|---:|---:|---:|
| KFC-3.65bpw | 0.0518 | 0.0373 | 0.0529 | 0.0405 | 0.0452 | 92.52% |
| UD-IQ4_XS | 0.0619 | 0.0390 | 0.0461 | 0.0323 | 0.0467 | 92.12% |
| KFC-4.28bpw | 0.0453 | 0.0314 | 0.0374 | 0.0284 | 0.0365 | 92.98% |
| UD-Q4_K_XL v3.5 | 0.0412 | 0.0274 | 0.0326 | 0.0223 | 0.0320 | 93.48% |

## What was built

**EXL3 kernels** (`engine/src/poly/exl3/`)

- GPU: started from Project Maya's EXL3 kernels and extended. Prompts decode the trellis straight into tensor-core
  tiles (one grouped launch for every expert of a pack); generation runs a grouped mat-vec that streams the weights
  through a `cp.async` ring; drafted verify windows decode each picked expert once for all its tokens.
- Every rate from 1 to 8 bits in half-bit steps, and experts of different rates in one launch: a quant with
  per-expert rates runs as it was made.
- Cards before sm_80 decode with the older kernels (`exl3_legacy.cu`).
- CPU: the experts that are not in VRAM run on the CPU from the same bytes, with AVX-512 and AVX2 paths that give the
  same bits.
- `exl3_test` and `poly_cpu_exl3_test` check every kernel against a reference decode.

**Engine** (`engine/src/poly/`)

- A loader for per-expert EXL3 rates, with EXL3 dense layers and output head.
- A BF16 residual stream for EXL3 models.
- Prompt reading tuned for EXL3: two layers of expert staging, read groups, the residual kept on the card between
  packs, and the n-gram table's rows read ahead.
- A keep-alive for the n-gram table's disk between tokens, and checkpoints copied through a pinned ring.
- Partitioned top-k select for Qwen4's sparse attention past 4096 blocks.
- CPU expert workers pinned, with the caller moved off their cores.
- Fixes for running short of VRAM: a staging map that runs out gives back what it took, and the DFlash2 drafter takes
  its scratch memory at load instead of mid-prompt.
- Models without EXL3 weights take upstream's code paths: Qwen4 UD-IQ4_XS gives the same output bits as upstream at
  this fork's base (main of 25 Dec 2026, da9849a69).

**Converter** ([`tools/exl3_experts_gguf.py`](tools/exl3_experts_gguf.md))

- Takes a GGUF of the model plus one or more EXL3 quants, and writes a GGUF whose experts (and, if asked, dense
  layers, head and MTP layer) are the quants' own bytes.
- Promotion: experts from a second, higher-rate quant where the first is at given rates, by layer if wanted.
- JSON recipes; the output records its recipe.
- Split output: the experts in a few files by layer, named by a hash of what is in them, so a rebuild writes only what
  changed and variants share files on disk.
- `--dry-run`, `--verify`, `--show` and `--disk`, and input checks before anything is written.
- Plain Python 3, no packages. Its test builds small GGUF and EXL3 files and needs no model or GPU.

## Getting started

[`tools/exl3_experts_gguf.md`](tools/exl3_experts_gguf.md) goes from the downloads to a running model: the sources
(unsloth's UD-Q4_K_S, spiritbuun's EXL3-KFC 3.50 bpw, Mia-AiLab's 4-bit EXL3 as the promotion donor, the Q8_0 n-gram
table, the RadixArk DFlash2 drafter), the build, one converter command for KFC-4.28bpw and the engine flags.

Building the engine:

```
cmake -S engine -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target strata-poly -j8
```

## Limits

- NVIDIA cards (CUDA). The EXL3 kernels also compile for AMD (HIP), but that has never been run.
- Qwen4-35B-A3B is the model that has been converted, tested and measured. Qwen3.8-Flash-Next has the same layer
  names and has run, but has not been benchmarked.
- Everything above was measured on one laptop (RTX 4060 Laptop, sm_89) on Linux. The Windows build has not been tried.

## How it was tested

- Unit tests for every new kernel and for the converter.
- An identity gate after every engine change: three models at a fixed expert placement, 8K prompt, 32 followed tokens,
  top-5 probabilities compared. A change counts as same-bits when every probability matches exactly.
- KL against BF16 logits for quality, and server benchmarks at temperature 0.

## Credits

- [PolyStrata](https://github.com/simplexai-labs/PolyStrata) and Strata: the engine this is built on.
- [Project Maya](https://github.com/mw00/project-maya): the EXL3 kernels this started from
  (`engine/third_party/project-maya/NOTICE.md`).
- [exllamav3](https://github.com/turboderp-org/exllamav3) by turboderp: the EXL3 format
  (`engine/third_party/exllamav3/NOTICE.md`).
- spiritbuun's EXL3-KFC and Mia-AiLab's EXL3 v3 quants; unsloth's GGUFs; RadixArk's DFlash2 drafter.

MIT License (`LICENSE`), as upstream.

---

For everything else (the other models, the terminal app, setup on other hardware) see
[PolyStrata's README](https://github.com/simplexai-labs/PolyStrata#readme).
