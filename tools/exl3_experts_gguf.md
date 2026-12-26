# exl3_experts_gguf.py: EXL3 quants into a Qwen4 GGUF

`tools/exl3_experts_gguf.py` takes a GGUF of the model and one or more EXL3 (exllamav3) quants of the same model, and
writes a GGUF whose routed experts (and, if asked, its other linears) are the EXL3 quants' own bytes. strata-poly runs
the EXL3 tensors with its own kernels. Nothing is quantized again: the output's EXL3 tensors are the quants' trellis,
suh and svh, reordered for the kernels. It needs Python 3 and no other package.

## A first build

```
python tools/exl3_experts_gguf.py --gguf Qwen4-...-00001-of-00002.gguf --exl3 kfc-3.50bpw --dense --out out/model.gguf
```

- `--gguf`: the GGUF the rest comes from (metadata, token tables, norms, router). For a split GGUF, its first file.
- `--exl3`: the EXL3 quant's folder (its `.safetensors` and `config.json`).
- `--dense`: also the attention, gated delta net and shared expert linears from EXL3. `--head` takes the output
  matrix, `--mtp` the MTP layer's linears. Each takes a folder of its own after it, e.g. `--dense OTHER_QUANT`.
- `--split N`: the number of experts files of the output (below), 4 by default. `--split 0` writes a standard
  numbered GGUF instead, which any strata-poly opens: name the output `NAME-00001-of-0000N.gguf` with the source's
  count and the source's other files are hard-linked beside it under the same numbering.

## Recipes

Keep the options in a JSON file and build from it:

```json
{
  "gguf": "../unsloth/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf",
  "exl3": "../kfc-3.50bpw",
  "donor": "../mia-v3-24gb-src",
  "donor_rates": [3.0, 3.5],
  "dense": true,
  "split": 4,
  "out": "../exl3x-kfcp40d/kfcp40d.gguf"
}
```

```
python tools/exl3_experts_gguf.py --recipe kfcp40d.json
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
  in the file: its source files (names, sizes and dates), the rates and the donors.
- Hard links to the GGUF's other files (Qwen4's per-layer n-gram table), or to `--engram FILE` in place of the one
  that holds that table.

`OUT` lists these files, and strata-poly opens exactly those (strata-poly from the change that reads that list on;
an older one, or another GGUF reader, needs `--split 0`). A rebuild keeps every experts file already there under
its hash, so a change to a few layers writes only their file and `OUT`. Experts files that are no longer listed are
removed. `--reuse DIR` links files of the same hash from another output's folder, so variants share them on disk.
Hard links need the output on the same disk as the files linked.

## Checking

- `--dry-run`: what the output would hold (sizes, bits per weight, rates per layer, which files would be written or
  kept), and nothing written. With `--vram-gib 3.5` it also says about how many experts 3.5 GiB holds. The engine
  counts its own from the VRAM left after the dense weights and the KV cache.
- Before writing, the tool checks that every EXL3 folder is of the GGUF's model (`config.json`: layers, experts,
  sizes), that it is an EXL3 quant, that every matrix it takes is whole, of a rate the kernels take and a mul1 quant,
  and that the disk has room for what will be written (1 GiB kept spare).
- `--verify` (with the build's options): reads the output back and checks every tensor against the bytes the options
  make. Nothing is written.
- `--show FILE`: what a converted file holds, from the file: its note, recipe, files, rates per layer.
- `--disk DIR...`: for every output in these folders, the bytes it holds, shares with the others, and would free.

## Other models

`ARCHS` in the tool says, for each GGUF architecture, where its layers are in the EXL3 checkpoint, which GGUF tensors
`--dense` takes, and which `config.json` fields must agree with the GGUF. Qwen4-35B-A3B and Qwen3.8-Flash-Next share
the `qwen4exp` entry. A model with other names is a new entry.

## Tests

`python tools/test_exl3_experts_gguf.py` builds small GGUF and EXL3 files and checks the output against the format's
definition. It needs no model and no GPU.
