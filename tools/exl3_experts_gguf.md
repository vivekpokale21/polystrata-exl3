# exl3_experts_gguf.py: a Qwen4 EXL3 quant into a GGUF

`tools/exl3_experts_gguf.py` makes a GGUF that strata-poly runs from one EXL3 (exllamav3) quant of Qwen4 alone. Its
routed experts and other linears are the quant's own bytes, reordered for strata-poly's kernels. Nothing is quantized
again. The rest of the model (token table, norms, router, Hyper-Connection matrices, n-gram table) is the
checkpoint's own values, laid out as llama.cpp's converter lays them out. It needs Python 3 and no other package.

It can also put an EXL3 quant's experts into an existing GGUF of the same model (`--gguf`, below).

## Qwen4-35B-A3B from start to finish

KFC-4.28bpw: spiritbuun's EXL3-KFC 3.50 bpw quant, with every expert KFC keeps at 2 to 3.5 bits taken from
Mia-AiLab's flat 4-bit EXL3 quant instead (KFC's 4 and 5-bit experts stay). It needs:

| what | where |
|---|---|
| EXL3 quant, every file | `spiritbuun/Qwen4-35B-A3B-EXL3-KFC-3.50bpw` |
| donor (4-bit experts) | `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB` |
| drafter (optional) | `RadixArk/Qwen4-35B-A3B-Dflash2` |

The EXL3 quant's folder must hold its tokenizer files and `ngram_embedding.safetensors` (the n-gram table, 20.8 GB)
beside the model files. From the donor only the `.safetensors` and `config.json` are read.

Build the engine (CUDA, Linux or Windows):

```
cmake -S engine -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target strata-poly -j8
```

Convert (a few minutes):

```
python tools/exl3_experts_gguf.py --exl3 Qwen4-35B-A3B-EXL3-KFC-3.50bpw \
    --donor Qwen4-35B-A3B-EXL3-v3-24GB --donor-rates 2.0,2.5,3.0,3.5 --out KFC-4.28bpw/KFC-4.28bpw.gguf
```

Leave out `--donor` and `--donor-rates` for KFC-3.65bpw, KFC's quant as it is. The output is 20.4 GB of model files
and the 20.8 GB n-gram table, which the engine reads from disk or RAM. The engine flags it runs with on an 8 GB card
and 32 GB of RAM (`--model` takes the output's first file; `--no-draft` in place of `--draft-model` runs without the
drafter):

```
--model KFC-4.28bpw/KFC-4.28bpw.gguf --max-context 262144 --kv q8_0 --kv-block-cache --ple-direct --threads 8
--prompt-batch 2048 --draft-model Qwen4-35B-A3B-Dflash2
```

They go in the `args` of the terminal server's config (`terminal/serve/server.py --engine strata --config FILE`),
as for any strata-poly model. At load the engine quantizes the Hyper-Connection and beta / alpha matrices, which the
checkpoint holds in BF16, to Q8_0 (`STRATA_POLY_HC_Q8=0` keeps them BF16).

## A first build

```
python tools/exl3_experts_gguf.py --exl3 kfc-3.50bpw --out out/model.gguf
```

- `--exl3`: the EXL3 quant's folder (its `.safetensors`, `config.json` and tokenizer files).
- `--split N`: the number of experts files of the output (below), 4 by default. `--split 0` writes one GGUF instead.

### Into an existing GGUF

```
python tools/exl3_experts_gguf.py --gguf Qwen4-...-00001-of-00002.gguf --exl3 kfc-3.50bpw --dense --out out/model.gguf
```

- `--gguf`: the GGUF the rest comes from (metadata, token tables, norms, router). For a split GGUF, its first file.
- `--dense`: also the attention, gated delta net and shared expert linears from EXL3. `--head` takes the output
  matrix, `--mtp` the MTP layer's linears. Each takes a folder of its own after it, e.g. `--dense OTHER_QUANT`.
  Without `--gguf` all three are on.
- With `--split 0`, name the output `NAME-00001-of-0000N.gguf` with the source's count and the source's other files
  are hard-linked beside it under the same numbering: a standard numbered GGUF, which any strata-poly opens.

## Recipes

Keep the options in a JSON file and build from it:

```json
{
  "exl3": "../Qwen4-35B-A3B-EXL3-KFC-3.50bpw",
  "donor": "../Qwen4-35B-A3B-EXL3-v3-24GB",
  "donor_rates": [2.0, 2.5, 3.0, 3.5],
  "split": 4,
  "out": "../KFC-4.28bpw/KFC-4.28bpw.gguf"
}
```

```
python tools/exl3_experts_gguf.py --recipe KFC-4.28bpw.json
```

Paths are relative to the recipe's folder. An option on the command line wins over the recipe. `--save-recipe FILE`
writes the options in effect. Every output records its recipe, and `--show FILE --save-recipe R` gets it back.

## Promotion: experts from a second quant

`--donor DIR --donor-rates 3.0,3.5` takes the donor's expert matrix wherever the `--exl3` quant has one at 3.0 or 3.5
bits and the donor's is at a higher rate. `--donor-layers 20-29,35` limits that to those layers. A recipe's `promote`
list adds more rules:

```json
"promote": [{"donor": "../flat-4bit", "rates": [2.0, 2.5]},
            {"donor": "../flat-5bit", "rates": [3.0, 3.5, 4.0], "layers": "20-29"}]
```

Each expert matrix takes the highest rate among the `--exl3` quant and the donors of every rule that covers its
layer and its `--exl3` rate. The MTP layer's experts are never promoted.

## Split output

By default (`--split 4`) the output is:

- `OUT`: the metadata and every tensor but the routed experts.
- N files of the experts of consecutive layers, named `OUT-stem.experts-L00-L09.<hash>.gguf`. The hash covers what is
  in the file: the source files it is read from (names, sizes and dates), the rates and the donors.
- From an EXL3 quant alone: the n-gram table, `OUT-stem.ngram.<hash>.gguf`. With `--gguf`: hard links to the GGUF's
  other files (Qwen4's per-layer n-gram table). `--engram FILE` links a GGUF n-gram table in place of either.

`OUT` lists these files, and strata-poly opens exactly those. Other GGUF readers need `--split 0`. A rebuild keeps every experts file already there under
its hash, so a change to a few layers writes only their file and `OUT`. Experts files that are no longer listed are
removed. `--reuse DIR` links files of the same hash from another output's folder, so variants share them on disk.
Hard links need the output on the same disk as the files linked.

## Checking

- `--dry-run`: what the output would hold (sizes, bits per weight, rates per layer, which files would be written or
  kept), and nothing written. With `--vram-gib 3.5` it also says about how many experts 3.5 GiB holds. The engine
  counts its own from the VRAM left after the dense weights and the KV cache.
- Before writing, the tool checks that every EXL3 folder is of the model (`config.json`: layers, experts, sizes),
  that it is an EXL3 quant, that every matrix it takes is whole, of a rate the kernels take and a mul1 quant,
  and that the disk has room for what will be written (1 GiB kept spare).
- `--verify` (with the build's options): reads the output back and checks every tensor against the bytes the options
  make. Nothing is written.
- `--show FILE`: what a converted file holds, from the file: its note, recipe, files, rates per layer.
- `--disk DIR...`: for every output in these folders, the bytes it holds, shares with the others, and would free.

## Other models

`ARCHS` in the tool says, for each GGUF architecture, where its layers are in the EXL3 checkpoint, which GGUF tensors
`--dense` takes, and which `config.json` fields must agree with the GGUF. Qwen4-35B-A3B and Qwen3.8-Flash-Next share
the `qwen4exp` entry. A model with other names is a new entry. Converting a checkpoint alone (without `--gguf`) is written for Qwen4's
checkpoints (`Repo` in the tool).

## Tests

`python tools/test_exl3_experts_gguf.py` builds small GGUF and EXL3 files (and a small EXL3 checkpoint with its
tokenizer and n-gram table) and checks the output against the format's definition and llama.cpp's rules. It needs no
model and no GPU.
