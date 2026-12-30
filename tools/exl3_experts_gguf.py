#!/usr/bin/env python3
"""Make a strata-poly GGUF from a Qwen4 EXL3 (exllamav3) quant, or replace a Qwen4 GGUF's routed experts with one's.

    python tools/exl3_experts_gguf.py --exl3 EXL3_DIR --out OUT.gguf
    python tools/exl3_experts_gguf.py --gguf MODEL-00001-of-0000N.gguf --exl3 EXL3_DIR --out OUT-00001-of-0000N.gguf

Without --gguf, everything comes from the EXL3 checkpoint directory (config.json, tokenizer.json, tokenizer_config.json,
chat_template.jinja, generation_config.json, its .safetensors and ngram_embedding.safetensors): the metadata and the
tokenizer as llama.cpp's converter writes them, its EXL3 linears, experts, head and MTP layer as they are, the rest as
llama.cpp makes them from the checkpoint's own values (F32 vectors and router, BF16 matrices; norms + 1, the gated delta
net's value heads tiled, beta | alpha), the indexer's fused q | k EXL3 matrix as it is (the engine splits it), and the
n-gram table's trellis rows as they are (type 224 + K, 130 bytes a row at K 8, per_layer_token_embd.bias beside it):
with --split, the table is a file of its own (OUT's stem + .ngram.<hash>.gguf), kept across rebuilds.  The engine
quantizes the Hyper-Connection and beta / alpha matrices to Q8_0 at load (STRATA_POLY_HC_Q8=0 keeps them BF16).
--donor / promote work as below.  The vision tower is not taken.

With --gguf:

Copies the GGUF (its metadata and every other tensor byte for byte) and writes each layer's ffn_gate_exps,
ffn_up_exps and ffn_down_exps from the EXL3 model's per-expert tensors (model.language_model.layers.L.mlp.experts.E.*,
the MTP layer's from mtp.layers.0.*).  An EXL3 expert tensor keeps the GGUF's dims [n_in, n_out, n_expert] and takes
type 200 + K2 (K2 = the rate in half bits: 202..216); one expert's bytes are

    trellis (n_in/16 x n_out/16 tiles of 16 K2 bytes, band-major) | suh (n_in FP16) | svh (n_out FP16) | zeros

padded to 16 K2 + 2 bytes a 256-weight tile, so the GGUF's block arithmetic holds (block: 256 values).  Band-major:
the n_out/128 bands of 128 outputs one after the other, each its n_in/16 rows of 8 tiles (exllamav3's order inside a
band), so the kernels read a band - their unit of work - in one piece; the file says so by strata.exl3.layout =
band128 (strata/kernels/exl3_format.hpp), which the engine asks for.

A quant whose experts of one layer matrix have rates of their own (per-expert allocation) keeps them: the
tensor's experts back to back at their own sizes, its type the widest rate's, and strata.exl3.rates.<tensor> (uint8
array) each expert's K2.  A layer matrix of one rate is written as before, without the KV.

--head takes the output matrix from the quant's lm_head; --dense the main layers' attention, gated delta net and
shared expert linears (a GGUF tensor of several checkpoint matrices, e.g. attn_qkv_gate = in_proj_qkv | in_proj_z,
has their bytes back to back, their outputs in strata.exl3.parts.<tensor> and, where their rates differ, the rates
in strata.exl3.rates.<tensor>); --mtp the MTP layer's.  Everything else stays the GGUF's: the token and PLE tables,
norms, the router, the hyper-connection and beta / alpha projections, and the indexer (index_qk_proj's k part, 128
outputs, has too few tiles for its suh and svh in this form).  Each of the three takes the --exl3 quant's linears, or
those of the EXL3 directory given after it (e.g. --dense OTHER_QUANT).

--donor DIR --donor-rates 3.0,3.5 promotes: each main layer expert matrix whose --exl3 rate is one of those takes the
donor quant's (trellis, suh, svh) where the donor's rate is higher, e.g. a per-expert allocation's low-rate experts
from a flat 4-bit quant.  The MTP layer's experts stay --exl3's.  --donor-layers 20-29,35 promotes in those layers
only.  A recipe's "promote" list adds rules of the same kind, [{"donor": DIR, "rates": [3.0], "layers": "20-29"}, ...]
("layers" optional), after --donor's: each expert matrix takes the highest rate among --exl3's and the donors of the
rules that cover its layer and its --exl3 rate, e.g. a flat 4-bit donor everywhere and a 5-bit one in a few layers.

--recipe FILE takes the options from a JSON file (keys gguf, exl3, out, donor, donor_rates, donor_layers, promote, head, dense, mtp, split, reuse; a
path relative to the file's folder; head / dense / mtp true for --exl3's linears or a directory); an option given on
the command line wins.  --save-recipe FILE writes the options in effect as such a file.  The output records them in
strata.exl3.recipe.  --dry-run prints what the output would hold (sizes, rates per layer, bits per weight) and writes
nothing.

The output is split by default (--split 4; --split 0 for one numbered GGUF, below).  --split N writes it as several files: OUT (the metadata and every tensor but the routed experts), N files
of the experts of consecutive layers, OUT's stem + .experts-L00-L09.<hash>.gguf (the hash of what is in them: their
sources' files, sizes and dates, rates and donors), and hard links to the source's other shards; OUT's
strata.split.files names them (the engine opens exactly those).  A file already there under its hash is kept, so a
rebuild that changes some layers writes only theirs and the first file; --reuse DIR links such files from another
output's folder (variants share them); this output's experts files no longer named are removed.

With --split 0 the output is a standard numbered GGUF (any strata-poly opens it): its first file, and the source's other files (Qwen4's
per_layer_token_embd), unchanged, hard-linked beside it under its numbered names when OUT ends in -00001-of-NNNNN.gguf
with the source's count.  The EXL3 quant and the GGUF must
be of the same model.  Only mul1 quants are taken.  Needs no third-party package.  Tests: test_exl3_experts_gguf.py.

--verify checks an output against what its options make; --show FILE prints what a converted file holds; --disk DIR...
the bytes outputs hold and share; --engram FILE (with --split) links that table file in place of the source's.  The
whole guide: tools/exl3_experts_gguf.md.
"""
import argparse
import array
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys

MUL1 = 0x83DCD12D
TYPE_EXL3_BASE = 200
ALIGN_DEFAULT = 32


class Gguf:
    """A GGUF v3 file's header: its KVs as raw bytes (copied verbatim) and its tensor infos."""

    _SCALAR = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}

    def __init__(self, path):
        self.path = path
        f = self.f = open(path, 'rb')
        magic, version, n_tensors, n_kv = struct.unpack('<4sIQQ', f.read(24))
        if magic != b'GGUF' or version != 3:
            raise SystemExit(f'{path}: not a GGUF v3 file')
        self.kv = []   # (key, value type, raw value bytes, parsed value or None for long arrays)
        for _ in range(n_kv):
            key = self._str()
            vtype, = struct.unpack('<I', f.read(4))
            start = f.tell()
            value = self._val(vtype)
            end = f.tell()
            f.seek(start)
            self.kv.append((key, vtype, f.read(end - start), value))
        self.tensors = []   # (name, dims, type, offset in the data section)
        for _ in range(n_tensors):
            name = self._str()
            nd, = struct.unpack('<I', f.read(4))
            dims = list(struct.unpack('<%dQ' % nd, f.read(8 * nd)))
            ttype, off = struct.unpack('<IQ', f.read(12))
            self.tensors.append((name, dims, ttype, off))
        self.align = self.get('general.alignment', ALIGN_DEFAULT)
        self.data_start = (f.tell() + self.align - 1) // self.align * self.align
        f.seek(0, 2)
        self.size = f.tell()

    def _str(self):
        n, = struct.unpack('<Q', self.f.read(8))
        return self.f.read(n).decode('utf-8')

    def _val(self, vtype):
        f = self.f
        if vtype == 8:
            return self._str()
        if vtype == 9:
            etype, n = struct.unpack('<IQ', f.read(12))
            if etype in self._SCALAR:
                f.seek(struct.calcsize(self._SCALAR[etype]) * n, 1)
                return None
            return [self._val(etype) for _ in range(n)]
        fmt = self._SCALAR[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

    def get(self, key, default=None):
        for k, _, _, v in self.kv:
            if k == key:
                return v
        return default

    def read(self, offset, n):
        """n bytes at offset into the data section."""
        self.f.seek(self.data_start + offset)
        return self.f.read(n)

    def tensor_bytes(self, i):
        """A tensor's offset and bytes: to the next tensor's offset (or the file's end), its alignment padding included."""
        offs = sorted(t[3] for t in self.tensors)
        off = self.tensors[i][3]
        nxt = next((o for o in offs if o > off), self.size - self.data_start)
        return off, nxt - off


class SafeTensors:
    """The tensors of a directory of .safetensors files, read by name."""

    def __init__(self, directory):
        self.where, self.file_ident, self.ident_cache = {}, {}, {}
        self.ident = [os.path.realpath(directory)]   # what a file built from it depends on (--split's hashes)
        for fn in sorted(os.listdir(directory)):
            if not fn.endswith('.safetensors'):
                continue
            path = os.path.join(directory, fn)
            st = os.stat(path)
            self.ident.append([fn, st.st_size, st.st_mtime_ns])
            self.file_ident[path] = self.ident[-1]
            with open(path, 'rb') as f:
                n, = struct.unpack('<Q', f.read(8))
                header = json.loads(f.read(n))
            for name, info in header.items():
                if name != '__metadata__':
                    self.where[name] = (path, 8 + n, info)
        self.files = {}

    def ident_of(self, prefix):
        """self.ident narrowed to the files holding a tensor under prefix: a file built from those alone keeps its
        hash when the directory gains another file (e.g. the n-gram table's)."""
        if prefix not in self.ident_cache:
            self.ident_cache[prefix] = [self.ident[0]] + [list(x) for x in sorted(
                {tuple(self.file_ident[p]) for n, (p, _, _) in self.where.items() if n.startswith(prefix)})]
        return self.ident_cache[prefix]

    def info(self, name):
        if name not in self.where:
            raise SystemExit(f'the EXL3 model has no tensor {name}')
        return self.where[name][2]

    def read(self, name):
        path, base, info = self.where[name]
        if path not in self.files:
            self.files[path] = open(path, 'rb')
        f = self.files[path]
        a, b = info['data_offsets']
        f.seek(base + a)
        return f.read(b - a)


def kv_num(key, vtype, value):
    return (key, vtype, struct.pack(Gguf._SCALAR[vtype], value), value)


def kv_nums(key, etype, values):
    fmt = Gguf._SCALAR[etype]
    return (key, 9, struct.pack('<IQ', etype, len(values)) + struct.pack('<%d%s' % (len(values), fmt[1]), *values),
            list(values))


TYPE_F32, TYPE_BF16 = 0, 30
TYPE_NGRAM_BASE = 224   # an EXL3 n-gram table (exllamav3's exl3_ngram_trellis): type 224 + K, a row of 128 values a block
TOKEN_NORMAL, TOKEN_CONTROL, TOKEN_UNUSED = 1, 3, 5


def bf16_rows(raw):
    """BF16 bytes as F32 bytes (exact)."""
    h = array.array('H')
    h.frombytes(raw)
    return array.array('I', [v << 16 for v in h]).tobytes()


def f32s(values):
    return struct.pack('<%df' % len(values), *values)


def floats_of_bf16(raw):
    return list(struct.unpack('<%df' % (len(raw) // 2), bf16_rows(raw)))


class Repo:
    """A GGUF's metadata and its tensors made from one EXL3 checkpoint directory alone (config.json, the tokenizer
    files, the .safetensors and the n-gram table's), in place of a GGUF to copy them from.  kv, tensors, get() and
    align as Gguf's; a tensor this class writes has its bytes from produce(name), streamed; the EXL3 linears, the
    experts and the head are main()'s, as for a GGUF.  The tensors as llama.cpp's converter makes them (its qwen4exp
    and Qwen3.5 rules: norms + 1, -exp(A_log), the gated delta net's value heads tiled, beta | alpha), every value
    the checkpoint's own: F32 for vectors and the router, BF16 matrices as they are, the n-gram table's trellis rows
    as they are (type 224 + K, with its per-head bias beside it)."""

    ARCH = 'qwen4exp'
    PRE = {'qwen4exp': 'qwen4'}   # llama.cpp's pre-tokenizer name for the architecture

    def __init__(self, directory):
        self.path = directory
        self.align = ALIGN_DEFAULT
        self.st = SafeTensors(directory)
        self.size = sum(x[1] for x in self.st.ident[1:])   # the checkpoint's bytes (--dry-run's report)

        def load(fn, need=True):
            p = os.path.join(directory, fn)
            if not os.path.exists(p):
                if need:
                    raise SystemExit(f'{directory}: no {fn} (an EXL3 checkpoint without --gguf needs it)')
                return None
            with open(p, encoding='utf-8') as f:
                return f.read() if fn.endswith('.jinja') else json.load(f)
        cfg = load('config.json')
        self.cfg = c = cfg.get('text_config', cfg)
        if (cfg.get('quantization_config') or {}).get('quant_method') != 'exl3':
            raise SystemExit(f'{directory}: config.json is not an EXL3 quant\'s')
        if cfg.get('model_type') not in ('qwen4_moe',) and c.get('model_type') not in ('qwen4_moe_text',):
            raise SystemExit(f'{directory}: model_type {cfg.get("model_type")!r}; without --gguf this tool knows Qwen4 '
                             f'(qwen4_moe) checkpoints')
        gen = load('generation_config.json', False) or {}
        tok = load('tokenizer.json')
        tcfg = load('tokenizer_config.json')
        template = load('chat_template.jinja', False) or tcfg.get('chat_template')
        a = self.ARCH
        n_main, n_mtp = c['num_hidden_layers'], c.get('mtp_num_hidden_layers', 0)
        self.n_main, self.n_layer = n_main, n_main + n_mtp
        full = [t == 'full_attention' for t in c['layer_types']] + [True] * n_mtp   # the MTP layer: full attention
        self.full = full
        self.ple_layers = [i - 1 for i in c['ple_layer_ids']]
        rope = c['rope_parameters']
        ple = f'model.language_model.layers.{self.ple_layers[0]}.ple.ple_embedding.'
        ints = lambda name: list(struct.unpack('<%dq' % (len(self.st.read(name)) // 8), self.st.read(name)))  # noqa: E731
        # the n-gram table: shards of exl3_ngram_trellis rows (exllamav3's ngram_codec.py)
        shards = sorted((n for n in self.st.where if n.startswith(ple + 'ngram_embedding.shard_') and n.endswith('.trellis')),
                        key=lambda n: int(n.rsplit('.shard_', 1)[1].split('.')[0]))
        if len(shards) != c['split_ngram_parts']:
            raise SystemExit(f'{directory}: {len(shards)} n-gram shards, config.json says {c["split_ngram_parts"]} '
                             f'(the table is ngram_embedding.safetensors)')
        meta = self.ngram_meta(shards[0])
        self.ngram_k = int(meta.get('K', 0))
        words = self.st.info(shards[0])['shape'][1]
        self.ple_dim = int(meta.get('row_dim', (words - 1) * 16 // max(self.ngram_k, 1)))
        if meta.get('format') != 'exl3_ngram_trellis' or meta.get('codebook') != 'mul1' or not 1 <= self.ngram_k <= 8 \
                or words != 1 + self.ple_dim * self.ngram_k // 16:
            raise SystemExit(f'{directory}: the n-gram table is {meta}, not exl3_ngram_trellis mul1 K 1..8 rows')
        self.shards = shards
        self.ngram_rows = sum(self.st.info(s)['shape'][0] for s in shards)
        self.ngram_bias = ple + 'ngram_embedding.head_bias'

        vocab = {**tok['model']['vocab'], **{t['content']: t['id'] for t in tok['added_tokens']}}
        n_vocab = c['vocab_size']
        rev = {i: t for t, i in vocab.items()}
        added = {t['id'] for t in tok['added_tokens']}
        tokens = [rev.get(i, f'[PAD{i}]') for i in range(n_vocab)]
        types = [TOKEN_UNUSED if i not in rev else TOKEN_CONTROL if i in added else TOKEN_NORMAL for i in range(n_vocab)]
        merges = [m if isinstance(m, str) else ' '.join(m) for m in tok['model']['merges']]
        eos = vocab[tcfg['eos_token']] if isinstance(tcfg.get('eos_token'), str) else c['eos_token_id']
        pad = vocab[tcfg['pad_token']] if isinstance(tcfg.get('pad_token'), str) else None

        U, I, F, B, Q = 4, 5, 6, 7, 10
        kv = [kv_str('general.architecture', a), kv_str('general.type', 'model')]
        if 'top_k' in gen:
            kv.append(kv_num('general.sampling.top_k', I, gen['top_k']))
        if 'top_p' in gen:
            kv.append(kv_num('general.sampling.top_p', F, gen['top_p']))
        if 'temperature' in gen:
            kv.append(kv_num('general.sampling.temp', F, gen['temperature']))
        kv += [kv_str('general.name', os.path.basename(os.path.normpath(directory))),
               kv_num(f'{a}.block_count', U, self.n_layer),
               kv_num(f'{a}.context_length', U, c['max_position_embeddings']),
               kv_num(f'{a}.embedding_length', U, c['hidden_size']),
               kv_num(f'{a}.attention.head_count', U, c['num_attention_heads']),
               kv_num(f'{a}.attention.head_count_kv', U, c['num_key_value_heads']),
               kv_nums(f'{a}.rope.dimension_sections', I, list(rope.get('mrope_section', [11, 11, 10])) + [0]),
               kv_num(f'{a}.rope.freq_base', F, rope['rope_theta']),
               kv_num(f'{a}.attention.layer_norm_rms_epsilon', F, c['rms_norm_eps']),
               kv_num(f'{a}.expert_count', U, c['num_experts']),
               kv_num(f'{a}.expert_used_count', U, c['num_experts_per_tok']),
               kv_num(f'{a}.attention.key_length', U, c['head_dim']),
               kv_num(f'{a}.attention.value_length', U, c['head_dim']),
               kv_num(f'{a}.expert_feed_forward_length', U, c['moe_intermediate_size']),
               kv_num(f'{a}.expert_shared_feed_forward_length', U, c['shared_expert_intermediate_size']),
               kv_num(f'{a}.nextn_predict_layers', U, n_mtp),
               kv_num(f'{a}.ssm.conv_kernel', U, c['linear_conv_kernel_dim']),
               kv_num(f'{a}.ssm.state_size', U, c['linear_key_head_dim']),
               kv_num(f'{a}.ssm.group_count', U, c['linear_num_key_heads']),
               kv_num(f'{a}.ssm.time_step_rank', U, c['linear_num_value_heads']),
               kv_num(f'{a}.ssm.inner_size', U, c['linear_value_head_dim'] * c['linear_num_value_heads']),
               kv_nums(f'{a}.attention.recurrent_layers', B, [not f for f in full]),
               kv_num(f'{a}.full_attention_interval', U, c.get('full_attention_interval', 4)),
               kv_num(f'{a}.rope.dimension_count', U, int(c['head_dim'] * rope.get('partial_rotary_factor', c.get('partial_rotary_factor', 0.25)))),
               kv_num(f'{a}.hyper_connection.count', U, c['hc_count']),
               kv_num(f'{a}.hyper_connection.low_rank', U, c['hc_lowrank']),
               kv_num(f'{a}.attention.indexer.head_count', U, c['indexer_n_heads']),
               kv_num(f'{a}.attention.indexer.key_length', U, c['indexer_head_dim']),
               kv_num(f'{a}.attention.indexer.top_k', U, c['indexer_budget']),
               kv_nums(f'{a}.attention.compress_ratios', I, [c['indexer_compress_ratio'] if f else 0 for f in full]),
               kv_nums(f'{a}.ple.layers', I, self.ple_layers),
               kv_num(f'{a}.ple.ngram_size', U, c['ngram_size']),
               kv_num(f'{a}.ple.heads_per_ngram', U, c['heads_per_ngram']),
               kv_num(f'{a}.ple.conv_kernel', U, c['ple_conv_kernel_size']),
               kv_num(f'{a}.ple.eos_token_id', U, c['eos_token_id'][-1] if isinstance(c['eos_token_id'], list) else c['eos_token_id'])]
        if cfg.get('image_token_id') is not None:
            kv.append(kv_num(f'{a}.ple.image_token_id', U, cfg['image_token_id']))
        kv += [kv_num(f'{a}.embedding_length_per_layer_input', U, self.ple_dim),
               kv_nums(f'{a}.ple.layer_multipliers', Q, ints(ple + 'layer_multipliers')),
               kv_nums(f'{a}.ple.head_offsets', Q, ints(ple + 'ngram_heads_offsets')),
               kv_nums(f'{a}.ple.head_vocab_sizes', Q, ints(ple + 'ngram_heads_vocab_sizes')),
               kv_str('tokenizer.ggml.model', 'gpt2'), kv_str('tokenizer.ggml.pre', self.PRE[a]),
               kv_strs('tokenizer.ggml.tokens', tokens), kv_nums('tokenizer.ggml.token_type', I, types),
               kv_strs('tokenizer.ggml.merges', merges),
               kv_num('tokenizer.ggml.eos_token_id', U, eos)]
        if pad is not None:
            kv.append(kv_num('tokenizer.ggml.padding_token_id', U, pad))
        kv += [kv_num('tokenizer.ggml.add_bos_token', B, bool(tcfg.get('add_bos_token', False))),
               kv_num('tokenizer.ggml.add_eos_token', B, bool(tcfg.get('add_eos_token', False)))]
        if template:
            kv.append(kv_str('tokenizer.chat_template', template))
        kv += [kv_num('tokenizer.ggml.clean_spaces', B, bool(tcfg.get('clean_up_tokenization_spaces', False))),
               kv_num('general.quantization_version', U, 2)]
        self.kv = kv
        self.tensors, self.make = self.plan()

    def get(self, key, default=None):
        for k, _, _, v in self.kv:
            if k == key:
                return v
        return default

    def ngram_meta(self, shard):
        path = self.st.where[shard][0]
        with open(path, 'rb') as f:
            n, = struct.unpack('<Q', f.read(8))
            return json.loads(f.read(n)).get('__metadata__', {})

    def plan(self):
        """The output's tensors (name, GGUF dims, type, None) and, for the ones made here, a function streaming their
        bytes; the EXL3 ones' type is a placeholder (main() plans them)."""
        c, st = self.cfg, self.st
        E, HC, LR, NE = c['hidden_size'], c['hc_count'], c['hc_lowrank'], c['num_experts']
        HD = E * HC
        nk, nv, dk, dv = (c[k] for k in ('linear_num_key_heads', 'linear_num_value_heads', 'linear_key_head_dim',
                                         'linear_value_head_dim'))
        r = nv // nk
        tiled = [(h % nk) * r + h // nk for h in range(nv)]   # llama.cpp's value head h = the checkpoint's tiled[h]
        out, make = [], {}

        def add(name, dims, ttype, fn=None):
            out.append((name, dims, ttype, None))
            if fn:
                make[name] = fn

        def raw(name, shape=None):
            info = st.info(name)
            if shape is not None and info['shape'] != shape:
                raise SystemExit(f'{name} is {info["shape"]}, expected {shape}')
            return st.read(name)

        def heads(buf, unit):   # pieces of `unit` bytes in value-head order
            return reorder(buf, unit, tiled)

        def vec_f32(name, n, plus=0.0, fix=None):
            def fn():
                v = floats_of_bf16(raw(name))
                if len(v) != n:
                    raise SystemExit(f'{name} has {len(v)} values, expected {n}')
                if fix:
                    v = fix(v)
                yield f32s([x + plus for x in v])
            return fn

        def mat_f32(name, shape):
            return lambda: iter([bf16_rows(raw(name, shape))])

        def mat_bf16(*parts):   # BF16 matrices' rows as they are, the parts' rows one after the other
            return lambda: iter([b''.join(raw(n, s) for n, s in parts)])

        def norm(name, n):   # llama.cpp: every norm but the gated delta net's is stored + 1 (Qwen's zero-centred gammas)
            return vec_f32(name, n, 0.0 if name.endswith('linear_attn.norm.weight') else 1.0)

        def hc(prefix, il, mixer, kind):
            down, up, nrm = (f'{mixer}.input_mix_weight_down.weight', f'{mixer}.input_mix_weight_up.weight',
                             f'{mixer}.hc_norm.weight')
            if kind == 'head':
                add(f'{prefix}_down.weight', [HD, LR], TYPE_BF16, mat_bf16((down, [LR, HD])))
                add(f'{prefix}_norm.weight', [HD], TYPE_F32, norm(nrm, HD))
                add(f'{prefix}_up.weight', [LR, HD], TYPE_BF16, mat_bf16((up, [HD, LR])))
                return
            inject = f'{mixer}.block_inject_weight.weight'
            add(f'{prefix}_down_inject.weight', [HD, LR + HC], TYPE_BF16, mat_bf16((down, [LR, HD]), (inject, [HC, HD])))
            add(f'{prefix}_norm.weight', [HD], TYPE_F32, norm(nrm, HD))
            add(f'{prefix}_up.weight', [LR, HD], TYPE_BF16, mat_bf16((up, [HD, LR])))

        X = -1   # placeholder type: main() plans the EXL3 tensors
        add('token_embd.weight', [E, c['vocab_size']], TYPE_BF16,
            mat_bf16(('model.language_model.embed_tokens.weight', [c['vocab_size'], E])))
        add('per_layer_token_embd.weight', [self.ple_dim, self.ngram_rows], TYPE_NGRAM_BASE + self.ngram_k, self.ngram_table)
        add('per_layer_token_embd.bias', [self.ple_dim, st.info(self.ngram_bias)['shape'][0]], TYPE_F32, self.ngram_bias_f32)
        for il in range(self.n_layer):
            mtp = il >= self.n_main
            p = f'mtp.layers.{il - self.n_main}.' if mtp else f'model.language_model.layers.{il}.'
            b = f'blk.{il}.'
            add(b + 'ffn_gate_inp.weight', [E, NE], TYPE_F32, mat_f32(p + 'mlp.gate.weight', [NE, E]))
            add(b + 'ffn_gate_inp_shexp.weight', [E], TYPE_F32, vec_f32(p + 'mlp.shared_expert_gate.weight', E))
            hc(b + 'hc_attn', il, p + 'attn_hyper_connection', 'block')
            hc(b + 'hc_ffn', il, p + 'mlp_hyper_connection', 'block')
            for w, dims in (('gate', [E, c['moe_intermediate_size'], NE]), ('up', [E, c['moe_intermediate_size'], NE]),
                            ('down', [c['moe_intermediate_size'], E, NE])):
                add(f'{b}ffn_{w}_exps.weight', dims, X)
            S = c['shared_expert_intermediate_size']
            add(b + 'ffn_gate_shexp.weight', [E, S], X)
            add(b + 'ffn_up_shexp.weight', [E, S], X)
            add(b + 'ffn_down_shexp.weight', [S, E], X)
            if self.full[il]:
                Q, KV, hd = c['num_attention_heads'], c['num_key_value_heads'], c['head_dim']
                add(b + 'attn_q.weight', [E, 2 * Q * hd], X)   # q | its output gate
                add(b + 'attn_k.weight', [E, KV * hd], X)
                add(b + 'attn_v.weight', [E, KV * hd], X)
                add(b + 'attn_output.weight', [Q * hd, E], X)
                add(b + 'attn_q_norm.weight', [hd], TYPE_F32, norm(p + 'self_attn.q_norm.weight', hd))
                add(b + 'attn_k_norm.weight', [hd], TYPE_F32, norm(p + 'self_attn.k_norm.weight', hd))
                ih, idim = c['indexer_n_heads'], c['indexer_head_dim']
                fused = p + 'self_attn.indexer.index_qk_proj'
                if fused + '.trellis' in st.where:   # EXL3: one matrix, q | k, split by the engine at load
                    add(b + 'indexer.qk_proj.weight', [E, (ih + 1) * idim], X)
                else:   # BF16: split here, as llama.cpp does
                    w = raw(fused + '.weight', [(ih + 1) * idim, E])
                    q = ih * idim * E * 2
                    add(b + 'indexer.q_proj.weight', [E, ih * idim], TYPE_BF16, (lambda w=w, q=q: iter([w[:q]])))
                    add(b + 'indexer.k_proj.weight', [E, idim], TYPE_BF16, (lambda w=w, q=q: iter([w[q:]])))
                add(b + 'indexer.q_norm.weight', [idim], TYPE_F32, norm(p + 'self_attn.indexer.q_layernorm.weight', idim))
                add(b + 'indexer.k_norm.weight', [idim], TYPE_F32, norm(p + 'self_attn.indexer.k_layernorm.weight', idim))
            else:
                la = p + 'linear_attn.'
                add(b + 'attn_qkv_gate.weight', [E, 2 * nk * dk + 2 * nv * dv], X)
                add(b + 'ssm_out.weight', [nv * dv, E], X)
                add(b + 'ssm_a', [nv], TYPE_F32,
                    vec_f32(la + 'A_log', nv, fix=lambda v: [-math.exp(v[j]) for j in tiled]))
                add(b + 'ssm_dt.bias', [nv], TYPE_F32, vec_f32(la + 'dt_bias', nv, fix=lambda v: [v[j] for j in tiled]))
                add(b + 'ssm_norm.weight', [dv], TYPE_F32, norm(la + 'norm.weight', dv))
                qk = 2 * nk * dk

                def conv(la=la, qk=qk):   # [channels, 1, K] -> [K, channels] floats; the value channels' heads tiled
                    v = bf16_rows(raw(la + 'conv1d.weight'))
                    kk = c['linear_conv_kernel_dim'] * 4
                    yield v[:qk * kk] + reorder(v[qk * kk:], dv * kk, tiled)
                add(b + 'ssm_conv1d.weight', [c['linear_conv_kernel_dim'], qk + nv * dv], TYPE_F32, conv)
                add(b + 'ssm_beta_alpha.weight', [E, 2 * nv], TYPE_BF16,
                    (lambda la=la: iter([heads(raw(la + 'in_proj_b.weight', [nv, E]), 2 * E) +
                                         heads(raw(la + 'in_proj_a.weight', [nv, E]), 2 * E)])))
            if il in self.ple_layers:
                pl = p + 'ple.'
                K = c['ple_conv_kernel_size']
                add(b + 'ple_conv1d.weight', [K, HD], TYPE_F32, mat_f32(pl + 'conv1d.weight', [HD, 1, K]))
                add(b + 'ple_key.weight', [c['ple_embed_dim'], HD], TYPE_BF16, mat_bf16((pl + 'key_proj.weight', [HD, c['ple_embed_dim']])))
                add(b + 'ple_value.weight', [c['ple_embed_dim'], E], TYPE_BF16, mat_bf16((pl + 'value_proj.weight', [E, c['ple_embed_dim']])))
                for n in ('norm_conv', 'norm_key', 'norm_query'):
                    add(f'{b}ple_{n}.weight', [HD], TYPE_F32, norm(f'{pl}{n}.weight', HD))
            if mtp:   # the MTP layer's own: eh_proj = fc_embedding | fc_hidden (the engine's input: enorm(e) | hnorm(h))
                def eh():
                    fe, fh = raw('mtp.fc_embedding.weight', [E, E]), raw('mtp.fc_hidden.weight', [E, E])
                    yield b''.join(fe[o * 2 * E:(o + 1) * 2 * E] + fh[o * 2 * E:(o + 1) * 2 * E] for o in range(E))
                add(b + 'nextn.eh_proj.weight', [2 * E, E], TYPE_BF16, eh)
                add(b + 'nextn.enorm.weight', [E], TYPE_F32, norm('mtp.pre_fc_norm_embedding.weight', E))
                add(b + 'nextn.hnorm.weight', [HD], TYPE_F32, norm('mtp.pre_fc_norm_hidden.weight', HD))
                hc(b + 'nextn.hc_head', il, 'mtp.hyper_connection_mixer', 'head')
        hc('output_hc', None, 'model.language_model.hyper_connection_mixer', 'head')
        add('output.weight', [E, c['vocab_size']], X)
        return out, make

    def ngram_table(self):
        """The n-gram table's rows, shard after shard (each shard's rows are contiguous: 2 + 16 K bytes a row)."""
        for s in self.shards:
            path, base, info = self.st.where[s]
            a, b = info['data_offsets']
            with open(path, 'rb') as f:
                f.seek(base + a)
                left = b - a
                while left:
                    chunk = f.read(min(left, 64 << 20))
                    if not chunk:
                        raise SystemExit(f'{path}: short read in {s}')
                    left -= len(chunk)
                    yield chunk

    def ngram_bias_f32(self):
        """The per-head bias of the n-gram rows (F16 [heads, row]) as F32."""
        raw = self.st.read(self.ngram_bias)
        yield f32s(list(struct.unpack('<%de' % (len(raw) // 2), raw)))

    def tensor_size(self, name, dims, ttype):
        if ttype == TYPE_F32:
            n = 1
            for d in dims:
                n *= d
            return 4 * n
        if ttype == TYPE_BF16:
            n = 1
            for d in dims:
                n *= d
            return 2 * n
        if ttype >= TYPE_NGRAM_BASE:
            return dims[1] * (2 + 16 * (ttype - TYPE_NGRAM_BASE) * dims[0] // 128)
        raise SystemExit(f'{name}: no size for type {ttype}')


EXPERT = re.compile(r'^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$')
# --dense: a main layer's linears from the EXL3 quant, the GGUF tensor's rows the EXL3 parts' stacked
DENSE_PARTS = {
    'attn_qkv_gate': ['linear_attn.in_proj_qkv', 'linear_attn.in_proj_z'],
    'attn_qkv': ['linear_attn.in_proj_qkv'], 'attn_gate': ['linear_attn.in_proj_z'],   # GGUFs that keep them apart
    'ssm_out': ['linear_attn.out_proj'],
    'attn_q': ['self_attn.q_proj'], 'attn_k': ['self_attn.k_proj'], 'attn_v': ['self_attn.v_proj'],
    'attn_output': ['self_attn.o_proj'],
    'ffn_gate_shexp': ['mlp.shared_expert.gate_proj'], 'ffn_up_shexp': ['mlp.shared_expert.up_proj'],
    'ffn_down_shexp': ['mlp.shared_expert.down_proj'],
    'indexer.qk_proj': ['self_attn.indexer.index_qk_proj'],   # q | k in one EXL3 matrix: the engine splits it at load
}


# What the tool knows of a GGUF architecture: where its layers are in the EXL3 checkpoint, which GGUF tensors --dense
# takes and from which checkpoint matrices, and which config.json fields must agree with which GGUF keys ('{a}' the
# architecture; n_main the main layers).  A new model of the same layout is a new entry, or this one if its names match.
ARCHS = {
    'qwen4exp': {   # Qwen4-35B-A3B, Qwen3.8-Flash-Next
        'main': 'model.language_model.layers.{}', 'mtp': 'mtp.layers.{}', 'head': 'lm_head', 'dense': DENSE_PARTS,
        'value_heads': True,   # gated delta net value heads in llama.cpp's order in the GGUF (v_heads)
        'config': (('num_hidden_layers', 'n_main'), ('num_experts', '{a}.expert_count'),
                   ('hidden_size', '{a}.embedding_length'), ('moe_intermediate_size', '{a}.expert_feed_forward_length')),
    },
}


def dense_re(spec):
    return re.compile(r'^blk\.(\d+)\.(' + '|'.join(re.escape(x) for x in sorted(spec['dense'], key=len, reverse=True)) +
                      r')\.weight$')


def exl3_prefix(spec, layer, n_main):
    return spec['mtp'].format(layer - n_main) if layer >= n_main else spec['main'].format(layer)


def check_config(directory, g, arch, spec, n_main):
    """The EXL3 model in directory is of the GGUF's model (config.json against the GGUF's keys) and an EXL3 quant."""
    path = os.path.join(directory, 'config.json')
    if not os.path.exists(path):
        print(f'note: {directory} has no config.json: not checked against the GGUF')
        return
    with open(path, encoding='utf-8') as f:
        c = json.load(f)
    method = (c.get('quantization_config') or {}).get('quant_method')
    if method != 'exl3':
        raise SystemExit(f'{directory}: quant_method {method!r} in config.json, not an EXL3 quant')
    t = c.get('text_config', c)
    for field, key in spec['config']:
        want = n_main if key == 'n_main' else g.get(key.format(a=arch))
        if t.get(field) is not None and want is not None and t.get(field) != want:
            raise SystemExit(f'{directory} is not the GGUF\'s model: config.json {field} {t.get(field)}, the GGUF '
                             f'{key.format(a=arch)} {want}')


def check_matrix(st, prefix, k, n, k2=None):
    """One EXL3 matrix of k inputs and n outputs is whole and of a rate the kernels take (and k2 if given): its rate."""
    tr = st.info(prefix + '.trellis')
    if tr['dtype'] != 'I16' or tr['shape'][:2] != [k // 16, n // 16] or tr['shape'][2] % 8:
        raise SystemExit(f'{prefix}.trellis is {tr["dtype"]} {tr["shape"]}, expected I16 [{k // 16}, {n // 16}, 8 K2]')
    rate = tr['shape'][2] // 8
    if not 2 <= rate <= 16:   # (1 .. 8 bits in half bits, every one: exl3_format.hpp rate_ok)
        raise SystemExit(f'{prefix}: rate {rate / 2} bits is not one the kernels take')
    if k2 is not None and rate != k2:
        raise SystemExit(f'{prefix}: {rate / 2} bits, not the planned {k2 / 2}')
    for part, size in (('suh', k), ('svh', n)):
        info = st.info(f'{prefix}.{part}')
        if info['dtype'] != 'F16' or info['shape'] != [size]:
            raise SystemExit(f'{prefix}.{part} is {info["dtype"]} {info["shape"]}, expected F16 [{size}]')
    if prefix + '.mul1' not in st.where or struct.unpack('<I', st.read(prefix + '.mul1'))[0] != MUL1:
        raise SystemExit(f'{prefix}: not a mul1 quant (codebook multiplier {MUL1:#x}); only mul1 is taken')
    return rate


def to_bands(tr, k, n, k2):
    """exllamav3's row-major tiles (k/16 rows of n/16 tiles of 16 K2 bytes) -> band-major (n/128 bands, each k/16
    rows of 8 tiles)."""
    t = 16 * k2
    row, piece = n // 16 * t, 8 * t
    mv = memoryview(tr)
    return b''.join(mv[r * row + b * piece:r * row + (b + 1) * piece] for b in range(n // 128) for r in range(k // 16))


def reorder(buf, size, src):
    """buf's pieces of `size` bytes in the order src (new piece i = old piece src[i])."""
    mv = memoryview(buf)
    return b''.join(mv[j * size:(j + 1) * size] for j in src)


def v_heads(g, arch):
    """llama.cpp's order of a gated delta net's value heads -> the checkpoint's, by 128-wide blocks: the GGUF keeps
    them tiled over the key heads (head h is the checkpoint's (h % n_k) r + h // n_k, r = n_v / n_k), the checkpoint
    grouped.  A head of whole 128-blocks moves with its rotation blocks: the same matrix, exactly."""
    n_k, n_v, inner = (g.get(f'{arch}.ssm.{x}') for x in ('group_count', 'time_step_rank', 'inner_size'))
    dv = inner // n_v
    if dv % 128:
        raise SystemExit(f'value heads of {dv} are not whole 128-blocks: the order cannot be put right exactly')
    per, r = dv // 128, n_v // n_k
    return inner, [((h % n_k) * r + h // n_k) * per + i for h in range(n_v) for i in range(per)]


def dense_blob(st, prefix, k, n, out_src=None, in_src=None):
    """One dense EXL3 matrix in the GGUF form, its outputs' 128-blocks in the order out_src (new block i = the
    checkpoint's out_src[i]) and its inputs' in in_src; and its rate."""
    k2 = check_matrix(st, prefix, k, n)
    t = 16 * k2
    rows, suh, svh = st.read(prefix + '.trellis'), st.read(prefix + '.suh'), st.read(prefix + '.svh')
    if in_src is not None:   # 8 tile rows (128 inputs) a block, and suh with them
        rows, suh = reorder(rows, 8 * (n // 16) * t, in_src), reorder(suh, 256, in_src)
    bands = to_bands(rows, k, n, k2)
    if out_src is not None:   # a band (128 outputs) a block, and svh with them
        bands, svh = reorder(bands, (k // 16) * 8 * t, out_src), reorder(svh, 256, out_src)
    body = bands + suh + svh
    size = (k * n // 256) * (16 * k2 + 2)
    if len(body) > size:
        raise SystemExit(f'{prefix}: suh and svh do not fit the tiles\' padding ({k} x {n})')
    return body + bytes(size - len(body)), k2


def expert_blob(st, prefix, k, n):
    """One expert matrix as the GGUF tensor's per-expert bytes, and its rate in half bits."""
    k2 = check_matrix(st, prefix, k, n)
    tiles = k * n // 256
    body = to_bands(st.read(prefix + '.trellis'), k, n, k2) + st.read(prefix + '.suh') + st.read(prefix + '.svh')
    size = tiles * (16 * k2 + 2)
    if len(body) > size:
        raise SystemExit(f'{prefix}: suh and svh do not fit the tiles\' padding ({k} x {n})')
    return body + bytes(size - len(body)), k2


SPLIT_DEFAULT = 4      # experts files of a split output (about 3-4 GB each for Qwen4-35B-A3B)
FORMAT = 'exl3x-2'   # --split's hashes: change when what a file holds for the same inputs changes


def kv_str(key, value):
    b = value.encode()
    return (key, 8, struct.pack('<Q', len(b)) + b, value)


def kv_strs(key, values):
    raw = struct.pack('<IQ', 8, len(values)) + b''.join(struct.pack('<Q', len(v.encode())) + v.encode() for v in values)
    return (key, 9, raw, list(values))


def link_beside(sp, path):
    """A hard link of sp at path (False: already there, the same file or a copy of its size)."""
    if os.path.exists(path):
        if not os.path.samefile(path, sp) and os.path.getsize(path) != os.path.getsize(sp):
            raise SystemExit(f'{path} is there and is not {sp}: move it away')
        return False
    try:
        os.link(sp, path)
    except OSError as e:
        raise SystemExit(f'cannot link {sp} beside the output ({e}): the output folder must be on the same disk')
    return True


def reuse_find(directory, fn):
    """A file of another output in directory with fn's layers (or n-gram table) and hash, or None."""
    suffix = fn[fn.index('.experts-L'):] if '.experts-L' in fn else fn[fn.index('.ngram.'):]
    for other in sorted(os.listdir(directory)):
        if other.endswith(suffix):
            return os.path.join(directory, other)
    return None


RECIPE_KEYS = ('gguf', 'exl3', 'out', 'donor', 'donor_rates', 'donor_layers', 'promote', 'head', 'dense', 'mtp', 'split', 'reuse',
               'engram')


def load_recipe(a, path):
    """Fill a's options left unset from the recipe at path (paths relative to its folder)."""
    with open(path, encoding='utf-8') as f:
        r = json.load(f)
    if not isinstance(r, dict) or set(r) - set(RECIPE_KEYS):
        raise SystemExit(f'{path}: a recipe is a JSON object of {", ".join(RECIPE_KEYS)}; unknown: '
                         f'{", ".join(sorted(set(r) - set(RECIPE_KEYS))) if isinstance(r, dict) else "not an object"}')
    here = os.path.dirname(os.path.abspath(path))
    at = lambda v: os.path.normpath(os.path.join(here, os.path.expanduser(v)))   # noqa: E731
    for key in RECIPE_KEYS:
        v = r.get(key)
        if v is None or v is False or getattr(a, key) is not None:
            continue
        if key == 'promote':
            if not isinstance(v, list) or not all(isinstance(x, dict) and {'donor', 'rates'} <= set(x) <= {'donor', 'rates', 'layers'}
                                                  and isinstance(x['rates'], list) for x in v):
                raise SystemExit(f'{path}: "promote" is a list of {{"donor": DIR, "rates": [BITS, ...], "layers": "20-29"}}')
            v = [dict(x, donor=at(x['donor'])) for x in v]
        elif key == 'split':
            v = int(v)
        elif key == 'donor_layers':
            v = str(v)
        elif key == 'donor_rates':
            v = ','.join(str(float(x)) for x in v) if isinstance(v, list) else str(v)
        elif key in ('head', 'dense', 'mtp'):
            v = '' if v is True else at(v)
        else:
            v = at(v)
        setattr(a, key, v)


def recipe_of(a):
    """The options in effect as a recipe (absolute paths)."""
    ab = lambda v: os.path.abspath(v) if v else v   # noqa: E731
    r = {'gguf': ab(a.gguf), 'exl3': ab(a.exl3), 'out': ab(a.out)}
    if a.donor:
        r['donor'] = ab(a.donor)
        r['donor_rates'] = [float(x) for x in a.donor_rates.split(',') if x]
        if a.donor_layers:
            r['donor_layers'] = a.donor_layers
    if a.promote:
        r['promote'] = [dict(x, donor=ab(x['donor'])) for x in a.promote]
    for key in ('head', 'dense', 'mtp'):
        v = getattr(a, key)
        if v is not None:
            r[key] = True if v == '' else ab(v)
    r['split'] = a.split
    if a.reuse:
        r['reuse'] = ab(a.reuse)
    if a.engram:
        r['engram'] = ab(a.engram)
    return r


def rules_text(a):
    """The promotion rules in words, --donor's first."""
    out = [f'{a.donor_rates} from {a.donor}' + (f' in layers {a.donor_layers}' if a.donor_layers else '')] if a.donor else []
    for x in a.promote or []:
        out.append(f'{",".join(str(float(r)) for r in x["rates"])} from {x["donor"]}' +
                   (f' in layers {x["layers"]}' if x.get('layers') else ''))
    return out


def layer_set(text, what):
    """'20-29,35' -> {20, ..., 29, 35}."""
    layers = set()
    for part in str(text).split(','):
        m = re.match(r'^\s*(\d+)\s*(?:-\s*(\d+)\s*)?$', part)
        if not m or (m.group(2) and int(m.group(2)) < int(m.group(1))):
            raise SystemExit(f'{what}: {part!r} is not a layer or a range like 20-29')
        layers.update(range(int(m.group(1)), int(m.group(2) or m.group(1)) + 1))
    return layers


def rate_set(rates, what):
    """['3.0', 3.5] -> {6, 7} (K2s)."""
    out = set()
    for r in rates:
        if r == '':
            continue
        if float(r) * 2 != int(float(r) * 2) or not 1 <= float(r) <= 8:
            raise SystemExit(f'{what}: {r} is not a rate in half bits from 1 to 8')
        out.add(int(float(r) * 2))
    return out


def matrix_bytes(k, n, k2s):
    return sum((k * n // 256) * (16 * k2 + 2) for k2 in k2s)


def summary(mats, n_main, vram_gib=None):
    """mats: (layer, which, k, n, K2 per expert) of every expert tensor.  Bits per weight, rates, the table by layer
    and, given vram_gib, about how many experts that many GiB hold."""
    hist, expert_bytes, weights, per_layer = {}, 0, 0, {}
    for layer, which, k, n, k2s in mats:
        if layer < n_main:
            for k2 in k2s:
                hist[k2] = hist.get(k2, 0) + 1
            expert_bytes += matrix_bytes(k, n, k2s)
            weights += k * n * len(k2s)
        per_layer.setdefault(layer, {})[which] = k2s
    if weights:
        n_exp = len(next(iter(per_layer.values()))['gate'])
        n_all = len([x for x in per_layer if x < n_main]) * n_exp
        per = expert_bytes / n_all
        print(f'experts (main layers) {expert_bytes * 8 / weights:.3f} bits per weight with suh / svh; an expert of a layer '
              f'(gate + up + down) {per / 2**20:.2f} MiB on average, {2**30 / per:.0f} a GiB')
        print('  matrices by rate: ' + ', '.join(f'{k2 / 2:g}: {hist[k2]}' for k2 in sorted(hist)))
        if vram_gib:
            fit = int(vram_gib * 2**30 / per)
            print(f'  about {fit} experts in {vram_gib:g} GiB ({100 * min(fit, n_all) / n_all:.1f}% of the {n_all} main-layer '
                  f'experts; the engine counts its own from the VRAM left after the dense weights and the KV cache)')
    span = lambda xs: f'{min(xs) / 2:g}' if min(xs) == max(xs) else f'{min(xs) / 2:g}..{max(xs) / 2:g}'   # noqa: E731
    for layer in sorted(per_layer):
        d = per_layer[layer]
        mean = sum(sum(d[w]) for w in d) / sum(len(d[w]) for w in d) / 2
        print(f'  layer {layer:2d}{" (MTP)" if layer >= n_main else "      "} gate {span(d["gate"]):9s} up {span(d["up"]):9s} '
              f'down {span(d["down"]):9s} mean {mean:.3f} bits')


def report(g, a, plan, rates, n_main, promoted):
    """--dry-run: what the output would hold."""
    gib = lambda b: b / 2**30   # noqa: E731
    kinds = {}
    for name, dims, ttype, size, src in plan:
        k = ('EXL3 experts' if src[0] == 'exl3' else 'EXL3 linears' if src[0] in ('dense', 'head') else
             'from the checkpoint' if src[0] == 'gen' else 'kept from the GGUF')
        n, b = kinds.get(k, (0, 0))
        kinds[k] = (n + 1, b + size)
    total = sum(p[3] for p in plan)
    print(f'source  {a.gguf or a.exl3} ({g.get("general.architecture")}, {n_main} main layers, {gib(g.size):.2f} GiB)')
    print(f'EXL3    {a.exl3}')
    for rule in rules_text(a):
        print(f'        promoted: {rule}')
    if promoted[1]:
        n, t, before, after = promoted
        print(f'        {n} of {t} main-layer expert matrices promoted: average {before / t / 2:.3f} -> {after / t / 2:.3f} bits')
    for k, (n, b) in kinds.items():
        print(f'  {k:20s} {n:5d} tensors {gib(b):8.2f} GiB')
    print(f'output  {gib(total):.2f} GiB of tensors ({len(plan)} tensors)')
    summary([(src[1], src[2], src[3], src[4], rates.get(name) or [ttype - TYPE_EXL3_BASE] * dims[2])
             for name, dims, ttype, size, src in plan if src[0] == 'exl3'], n_main, a.vram_gib)


def raw_u8s(g, key):
    """A GGUF uint8 array KV (the reader skips long ones) as a list, or None."""
    for k, vtype, raw, _ in g.kv:
        if k == key and vtype == 9 and struct.unpack('<I', raw[:4])[0] == 0:
            return list(raw[12:])
    return None


def model_files(path):
    """A model's files: path, and the files its strata.split.files names, or its numbered shards."""
    g = Gguf(path)
    here = os.path.dirname(os.path.abspath(path))
    names = g.get('strata.split.files')
    if names:
        return g, [os.path.join(here, n) for n in names]
    n = g.get('split.count') or 1
    m = re.match(r'^(.*)-00001-of-(\d{5})\.gguf$', path)
    return g, [f'{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf' for i in range(2, n + 1)] if n > 1 and m else []


def show(path, vram_gib, save):
    """--show: what a converted file holds, from the file."""
    g, rest = model_files(path)
    arch = g.get('general.architecture')
    n_layer = g.get(f'{arch}.block_count') or 0
    n_main = n_layer - (g.get(f'{arch}.nextn_predict_layers') or 0)
    print(f'file    {path} ({arch}, {n_main} main layers)')
    print(f'note    {g.get("strata.exl3.experts") or "(none: not made by this tool)"}')
    recipe = g.get('strata.exl3.recipe')
    print('recipe  ' + (json.dumps(json.loads(recipe), indent=2).replace('\n', '\n        ') if recipe else
                        '(none recorded: made before recipes)'))
    tensors = [(t, g) for t in g.tensors]
    for f in rest:
        if not os.path.exists(f):
            print(f'  missing {f}')
            continue
        o = Gguf(f)
        print(f'  file {os.path.basename(f)} {o.size / 2**30:.2f} GiB, {len(o.tensors)} tensors')
        tensors += [(t, o) for t in o.tensors]
    mats, kinds = [], {}
    for (name, dims, ttype, _), _ in tensors:
        m = EXPERT.match(name)
        exl3 = TYPE_EXL3_BASE < ttype <= TYPE_EXL3_BASE + 16
        kind = 'EXL3 experts' if exl3 and m else 'EXL3 linears' if exl3 else 'GGUF types'
        kinds[kind] = kinds.get(kind, 0) + 1
        if exl3 and m:
            mats.append((int(m.group(1)), m.group(2), dims[0], dims[1],
                         raw_u8s(g, 'strata.exl3.rates.' + name) or [ttype - TYPE_EXL3_BASE] * dims[2]))
    print('tensors ' + ', '.join(f'{k} {v}' for k, v in kinds.items()))
    summary(mats, n_main, vram_gib)
    if save:
        if not recipe:
            raise SystemExit(f'{path} records no recipe')
        with open(save, 'w', encoding='utf-8') as f:
            json.dump(json.loads(recipe), f, indent=2)
            f.write('\n')
        print(f'wrote {save}')


def disk(dirs):
    """--disk: the outputs in dirs, the bytes each holds, shares and would free."""
    variants = []
    for d in dirs:
        for fn in sorted(os.listdir(d)):
            path = os.path.join(d, fn)
            if not fn.endswith('.gguf') or '.experts-L' in fn or re.search(r'-0000[2-9]-of-|-000[1-9]\d-of-', fn):
                continue
            g, rest = model_files(path)
            if not (g.get('strata.exl3.recipe') or g.get('strata.exl3.experts')):
                continue
            variants.append((path, [path] + [f for f in rest if os.path.exists(f)]))
    if not variants:
        raise SystemExit('--disk: no file made by this tool in ' + ', '.join(dirs))
    owners = {}   # inode -> the variants that name it
    for path, files in variants:
        for f in files:
            st = os.stat(f)
            owners.setdefault((st.st_dev, st.st_ino), set()).add(path)
    seen = {}
    print(f'{"holds":>9s} {"shared":>9s} {"frees":>9s}  output')
    for path, files in variants:
        held = shared = frees = 0
        names = {}
        for f in files:
            st = os.stat(f)
            names.setdefault((st.st_dev, st.st_ino), []).append(st)
        for ino, sts in names.items():
            size = sts[0].st_size
            held += size
            seen[ino] = size
            if len(owners[ino]) > 1:
                shared += size
            if sts[0].st_nlink == len(sts):   # no name outside this output
                frees += size
        print(f'{held / 2**30:8.2f}G {shared / 2**30:8.2f}G {frees / 2**30:8.2f}G  {path}')
    print(f'on disk for all of them: {sum(seen.values()) / 2**30:.2f} GiB ("frees": what removing that output alone gives back)')


class Compare:
    """A file opened at a tensor's bytes; write() checks the bytes given are the next ones there."""

    def __init__(self, f, off, name):
        self.f, self.name = f, name
        f.seek(off)

    def write(self, b):
        if self.f.read(len(b)) != b:
            raise SystemExit(f'--verify: {self.name} is not what the options make')


def verify(a, plan, files, linked, out_dir, body_fn):
    """--verify: every tensor of the output (all its files) against the bytes the options make."""
    if not os.path.exists(a.out):
        raise SystemExit(f'--verify: no {a.out}')
    g, rest = model_files(a.out)
    if a.split:
        want = [fn for fn, _, _ in files] + [nm for _, nm in linked]
        if g.get('strata.split.files') != want:
            raise SystemExit(f'--verify: {a.out} names {g.get("strata.split.files")}, these options make {want}')
    where = {t[0]: (t, g) for t in g.tensors}
    for f in rest:
        o = Gguf(f)
        where.update({t[0]: (t, o) for t in o.tensors})
    done = 0
    for entry in plan:
        name, dims, ttype, size, _ = entry
        if name not in where:
            raise SystemExit(f'--verify: the output has no {name}')
        (_, odims, ottype, off), o = where[name]
        if (odims, ottype) != (dims, ttype):
            raise SystemExit(f'--verify: {name} is {odims} type {ottype}, these options make {dims} type {ttype}')
        body_fn(Compare(o.f, o.data_start + off, name), entry)
        done += size
    print(f'verified {len(plan)} tensors, {done / 2**30:.2f} GiB: the output is what its options make')
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--recipe', metavar='FILE', help='take the options from this JSON recipe (the command line wins)')
    ap.add_argument('--save-recipe', metavar='FILE', help='write the options in effect as a recipe')
    ap.add_argument('--dry-run', action='store_true', help='print what the output would hold and write nothing')
    ap.add_argument('--verify', action='store_true', help='check the output against what its options make, write nothing')
    ap.add_argument('--show', metavar='FILE', help='print what a converted file holds (with --save-recipe: write its recipe)')
    ap.add_argument('--disk', nargs='+', metavar='DIR', help='print the outputs in these folders: bytes held, shared, freed')
    ap.add_argument('--vram-gib', type=float, metavar='GIB', help='with --dry-run / --show: about how many experts that holds')
    ap.add_argument('--engram', metavar='FILE', help='with --split: this per_layer_token_embd file in place of the source\'s')
    ap.add_argument('--split', type=int, metavar='N', help=f'write the experts as N files of consecutive layers (default {SPLIT_DEFAULT}; '
                                                            f'0: one standard numbered GGUF)')
    ap.add_argument('--reuse', metavar='DIR', help='with --split: link experts files of the same hash from DIR')
    ap.add_argument('--gguf', help='a GGUF of the model (its first shard, for a split model) to take the metadata and the '
                                   'tensors not taken from EXL3 from; without it, everything comes from --exl3\'s checkpoint')
    ap.set_defaults(promote=None)   # a recipe's "promote" rules
    ap.add_argument('--exl3',
                    help='the EXL3 model\'s directory (its .safetensors): the routed experts, and the parts below given no '
                         'directory of their own')
    ap.add_argument('--out', help='the output GGUF')
    ap.add_argument('--donor', metavar='DIR',
                    help='an EXL3 quant of the same model whose main layers\' expert matrices replace --exl3\'s where '
                         '--exl3\'s rate is one of --donor-rates and the donor\'s is higher (the MTP layer\'s stay)')
    ap.add_argument('--donor-rates', metavar='BITS', help='the --exl3 rates to promote, a comma list (e.g. 3.0,3.5)')
    ap.add_argument('--donor-layers', metavar='LIST', help='promote in these main layers only, e.g. 20-29,35 (default all)')
    ap.add_argument('--head', nargs='?', const='', metavar='DIR',
                    help='also the output matrix (lm_head) from EXL3 (DIR\'s, else --exl3\'s)')
    ap.add_argument('--dense', nargs='?', const='', metavar='DIR',
                    help='also the main layers\' attention, gated delta net and shared expert linears from EXL3 (DIR\'s, '
                         'else --exl3\'s)')
    ap.add_argument('--mtp', nargs='?', const='', metavar='DIR',
                    help='also the MTP layer\'s attention and shared expert linears from EXL3 (DIR\'s, else --exl3\'s; '
                         'a low-rate MTP layer can draft slower than a GGUF one)')
    a = ap.parse_args()
    if a.show:
        return show(a.show, a.vram_gib, a.save_recipe)
    if a.disk:
        return disk(a.disk)
    if a.recipe:
        load_recipe(a, a.recipe)
    missing = [f'--{k}' for k in ('exl3', 'out') if not getattr(a, k)]
    if missing:
        raise SystemExit(f'{", ".join(missing)} needed (on the command line or in --recipe)')
    if a.split is None:
        a.split = SPLIT_DEFAULT
    if a.split < 0:
        raise SystemExit('--split takes the number of experts files (0: one standard numbered GGUF)')
    if a.reuse and not a.split:
        raise SystemExit('--reuse goes with --split')
    if a.engram and not a.split:
        raise SystemExit('--engram goes with --split (the files are named by the first file, not numbered)')
    if (a.donor is None) != (a.donor_rates is None):
        raise SystemExit('--donor and --donor-rates go together')
    if a.donor_layers and not a.donor:
        raise SystemExit('--donor-layers goes with --donor')
    # promotion rules: (donor directory, --exl3 K2s to promote, main layers or None for all)
    rules = []
    if a.donor:
        rules.append((a.donor, rate_set(a.donor_rates.split(','), '--donor-rates'),
                      layer_set(a.donor_layers, '--donor-layers') if a.donor_layers else None))
    for x in a.promote or []:
        rules.append((x['donor'], rate_set(x['rates'], 'promote rates'),
                      layer_set(x['layers'], 'promote layers') if x.get('layers') else None))

    if a.gguf:
        g = Gguf(a.gguf)
    else:   # the checkpoint alone: its linears, head and MTP layer are EXL3 (another directory's if one is given)
        g = Repo(a.exl3)
        for key in ('dense', 'head', 'mtp'):
            if getattr(a, key) is None:
                setattr(a, key, '')
    arch = g.get('general.architecture')
    if arch not in ARCHS:
        raise SystemExit(f'{a.gguf}: architecture {arch}; this tool knows {", ".join(sorted(ARCHS))} (ARCHS)')
    spec = ARCHS[arch]
    dense_name = dense_re(spec)
    n_layer = g.get(f'{arch}.block_count')
    n_main = n_layer - (g.get(f'{arch}.nextn_predict_layers') or 0)
    for _, _, layers in rules:
        if layers and max(layers) >= n_main:
            raise SystemExit(f'--donor-layers / promote layers: the main layers are 0..{n_main - 1}')
    n_expert = g.get(f'{arch}.expert_count')
    dirs = {}   # the EXL3 sources, read once a directory

    def source(d):
        """The EXL3 model of the directory d ('' or None: --exl3's)."""
        d = os.path.realpath(d or a.exl3)
        if d not in dirs:
            check_config(d, g, arch, spec, n_main)
            dirs[d] = SafeTensors(d)
        return dirs[d]

    st = source(None)
    rules = [(source(d), k2s, layers) for d, k2s, layers in rules]

    # the output's tensor infos and where each one's bytes come from
    plan = []   # (name, dims, type, size, source: ('copy', off) | ('exl3', layer, which, k, n, srcs) | ('dense', ...))
    parts = {}  # a dense tensor of more than one EXL3 matrix: their outputs (strata.exl3.parts.<name>)
    rates = {}  # an expert tensor whose experts' rates differ: each one's K2 (strata.exl3.rates.<name>)
    promoted = [0, 0, 0, 0]   # donor expert matrices, all of them; K2 sums before and after
    for i, (name, dims, ttype, _) in enumerate(g.tensors):
        m = EXPERT.match(name)
        d = dense_name.match(name)
        if d and (a.dense if int(d.group(1)) < n_main else a.mtp) is not None:
            layer, which = int(d.group(1)), d.group(2)
            sd = source(a.dense if layer < n_main else a.mtp)
            pre = [f'{exl3_prefix(spec, layer, n_main)}.{p}' for p in spec['dense'][which]]
            if layer >= n_main and not all(p + '.trellis' in sd.where for p in pre):
                raise SystemExit(f'--mtp: the EXL3 model has no {", ".join(pre)} (a quant without its MTP layer\'s linears)')
            k, n = dims
            k2s = [sd.info(p + '.trellis')['shape'][2] // 8 for p in pre]
            ns = [sd.info(p + '.trellis')['shape'][1] * 16 for p in pre]
            if sum(ns) != n or any(sd.info(p + '.trellis')['shape'][0] * 16 != k for p in pre):
                raise SystemExit(f'{name} {dims}: EXL3 parts {spec["dense"][which]} of {ns} outputs at rates {k2s}')
            for p, pn in zip(pre, ns):
                check_matrix(sd, p, k, pn)
            # parts of their own rates (e.g. qkv and z): back to back at their sizes, the rates in a KV
            size = sum((k * pn // 256) * (16 * pk + 2) for pn, pk in zip(ns, k2s))
            plan.append((name, dims, TYPE_EXL3_BASE + max(k2s), size, ('dense', layer, which, k, ns, sd)))
            if len(ns) > 1:
                parts[name] = ns
            if len(set(k2s)) > 1:
                rates[name] = k2s
            continue
        if a.head is not None and name == 'output.weight':   # --head: the output matrix from the quant's lm_head
            k, n = dims
            sh = source(a.head)
            k2 = check_matrix(sh, spec['head'], k, n)
            plan.append((name, dims, TYPE_EXL3_BASE + k2, (k * n // 256) * (16 * k2 + 2), ('head', k, n, sh)))
            continue
        if m:
            layer, which = int(m.group(1)), m.group(2)
            k, n, ne = dims
            if ne != n_expert:
                raise SystemExit(f'{name} is {dims}, expected {n_expert} experts')
            mat = lambda e: f'{exl3_prefix(spec, layer, n_main)}.mlp.experts.{e}.{which}_proj'   # noqa: E731
            rate = lambda s, e: s.info(mat(e) + '.trellis')['shape'][2] // 8   # noqa: E731
            srcs, k2s = [], []
            for e in range(n_expert):
                k2 = rate(st, e)
                own, best = k2, st
                covered = [r for r in rules if layer < n_main and (r[2] is None or layer in r[2])]
                for donor, asked, _ in covered:   # promotion: the highest rate among the donors that cover it
                    if own in asked and rate(donor, e) > k2:
                        k2, best = rate(donor, e), donor
                if covered:
                    promoted[1] += 1
                    promoted[2] += own
                    promoted[0] += best is not st
                    promoted[3] += k2
                check_matrix(best, mat(e), k, n, k2)   # whole, before anything is written
                srcs.append(best)
                k2s.append(k2)
            size = sum((k * n // 256) * (16 * k2 + 2) for k2 in k2s)
            if len(set(k2s)) > 1:   # experts of their own rates: back to back at their sizes, the rates in a KV
                rates[name] = k2s
            plan.append((name, dims, TYPE_EXL3_BASE + max(k2s), size, ('exl3', layer, which, k, n, srcs)))
        elif isinstance(g, Repo):
            if name not in g.make:
                raise SystemExit(f'{name}: the checkpoint has it as EXL3, and no option takes it')
            if a.engram and name.startswith('per_layer_token_embd.'):
                continue   # --engram's table in its place
            plan.append((name, dims, ttype, g.tensor_size(name, dims, ttype), ('gen', name)))
        else:
            off, size = g.tensor_bytes(i)
            plan.append((name, dims, ttype, size, ('copy', off)))
    n_exl3 = sum(1 for p in plan if p[4][0] == 'exl3')
    n_dense = sum(1 for p in plan if p[4][0] in ('dense', 'head'))
    if a.head is not None and not any(p[4][0] == 'head' for p in plan):
        raise SystemExit(f'{a.gguf}: no output.weight (an output tied to the token table is not taken)')
    if n_exl3 != 3 * n_layer:
        raise SystemExit(f'found {n_exl3} expert tensors, expected {3 * n_layer} (gate, up, down of {n_layer} layers)')

    if a.save_recipe:
        with open(a.save_recipe, 'w', encoding='utf-8') as f:
            json.dump(recipe_of(a), f, indent=2)
            f.write('\n')
        print(f'wrote {a.save_recipe}')

    align = g.align
    kv = [e for e in g.kv if e[0] not in ('strata.exl3.experts', 'strata.exl3.layout', 'strata.exl3.recipe') and
          not e[0].startswith(('strata.exl3.parts.', 'strata.exl3.rates.'))]
    if a.split:   # the source's split keys are not this output's; strata.split.files says which files it is
        kv = [e for e in kv if not e[0].startswith('split.') and e[0] != 'strata.split.files']
    rb = json.dumps(recipe_of(a), sort_keys=True).encode()
    kv.append(('strata.exl3.recipe', 8, struct.pack('<Q', len(rb)) + rb, rb.decode()))
    for name, ns in parts.items():   # GGUF array (9) of uint32 (4)
        kv.append(('strata.exl3.parts.' + name, 9, struct.pack('<IQ', 4, len(ns)) + struct.pack(f'<{len(ns)}I', *ns), ns))
    for name, k2s in rates.items():   # GGUF array (9) of uint8 (0): K2 per expert (a dense tensor's: per part), the type the widest
        kv.append(('strata.exl3.rates.' + name, 9, struct.pack('<IQ', 0, len(k2s)) + bytes(k2s), k2s))
    note = 'routed experts from EXL3 ' + os.path.basename(os.path.normpath(a.exl3))
    if a.donor:
        note += f', its {a.donor_rates} promoted from ' + os.path.basename(os.path.normpath(a.donor))
        if a.donor_layers:
            note += f' in layers {a.donor_layers}'
    for x in a.promote or []:
        note += (f', its {",".join(str(float(r)) for r in x["rates"])} promoted from ' + os.path.basename(os.path.normpath(x['donor'])) +
                 (f' in layers {x["layers"]}' if x.get('layers') else ''))
    tail = [kv_str('strata.exl3.experts', note), kv_str('strata.exl3.layout', 'band128')]

    files = []   # --split: (file name, its tensors, its hash) for each experts file, then the source's other shards
    linked = []  # (source shard path, name beside the output)
    out_dir = os.path.dirname(os.path.abspath(a.out))
    stem = os.path.basename(a.out[:-5] if a.out.endswith('.gguf') else a.out)
    if a.split:
        layers = list(range(n_layer))
        n_files = min(a.split, n_layer)   # a file holds one layer at least
        for gi in range(n_files):
            lo, hi = layers[gi * n_layer // n_files], layers[(gi + 1) * n_layer // n_files - 1]
            # by layer, then gate, up, down: one order whatever the source's tensor order, so outputs made with and
            # without --gguf share a file of the same experts
            ents = sorted((p for p in plan if p[4][0] == 'exl3' and lo <= p[4][1] <= hi),
                          key=lambda p: (p[4][1], ('gate', 'up', 'down').index(p[4][2])))
            desc = [FORMAT, align, [(nm, dims, tt, sz, src[1], src[2],
                                     [(srcs.ident_of(exl3_prefix(spec, src[1], n_main) + '.mlp.experts.'), k2)
                                      for srcs, k2 in zip(src[5], rates.get(nm) or [tt - TYPE_EXL3_BASE] * n_expert)])
                                    for nm, dims, tt, sz, src in ents]]
            key = hashlib.sha256(json.dumps(desc).encode()).hexdigest()[:12]
            files.append((f'{stem}.experts-L{lo:02d}-L{hi:02d}.{key}.gguf', ents, key))
        table = [p for p in plan if p[0] == 'per_layer_token_embd.weight' and p[4][0] == 'gen']
        if table:   # the checkpoint's n-gram table: a file of its own, kept across rebuilds under the hash of its source
            desc = [FORMAT, align, table[0][:4], [x for x in g.st.ident[1:] if x[0] in
                                                  {os.path.basename(g.st.where[s][0]) for s in g.shards}]]
            key = hashlib.sha256(json.dumps(desc).encode()).hexdigest()[:12]
            files.append((f'{stem}.ngram.{key}.gguf', table, key))
        n_src = g.get('split.count') or 1
        if n_src > 1:
            m = re.match(r'^(.*)-00001-of-(\d{5})\.gguf$', a.gguf)
            if not m:
                raise SystemExit(f'{a.gguf}: shard 1 of {n_src}, but its name does not end in -00001-of-NNNNN.gguf')
            for i in range(2, n_src + 1):
                sp = f'{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf'
                linked.append((sp, os.path.basename(sp)))
        if a.engram and isinstance(g, Repo):   # a table file in place of the checkpoint's own
            e = Gguf(a.engram)
            got = next((t for t in e.tensors if t[0] == 'per_layer_token_embd.weight'), None)
            if got is None or got[1][1] != g.ngram_rows or len(e.tensors) != 1:
                raise SystemExit(f'--engram: {a.engram} is not a per_layer_token_embd.weight file of one tensor of '
                                 f'{g.ngram_rows} rows')
            linked.append((a.engram, os.path.basename(a.engram)))
        elif a.engram:   # the table's file in place of the source shard that holds it
            table = 'per_layer_token_embd.weight'
            at = [i for i, (sp, _) in enumerate(linked) if any(t[0] == table for t in Gguf(sp).tensors)]
            if not at:
                raise SystemExit(f'--engram: no other shard of {a.gguf} holds {table}')
            want = next(t for t in Gguf(linked[at[0]][0]).tensors if t[0] == table)
            e = Gguf(a.engram)
            got = next((t for t in e.tensors if t[0] == table), None)
            if got is None or got[1] != want[1] or len(e.tensors) != 1:
                raise SystemExit(f'--engram: {a.engram} is not a {table} {want[1]} file of one tensor')
            linked[at[0]] = (a.engram, os.path.basename(a.engram))

    plain = []   # without --split: (source shard, path) for the source's other shards beside the output, numbered like it
    plain_note = None
    n_src = g.get('split.count') or 1
    if not a.split and n_src > 1:
        m = re.match(r'^(.*)-00001-of-(\d{5})\.gguf$', a.gguf)
        mo = re.match(r'^(.*)-00001-of-(\d{5})\.gguf$', os.path.abspath(a.out))
        if m and mo and int(mo.group(2)) == n_src:
            plain = [(f'{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf', f'{mo.group(1)}-{i:05d}-of-{mo.group(2)}.gguf')
                     for i in range(2, n_src + 1)]
        else:
            plain_note = (f'note: the source has {n_src} files and {os.path.basename(a.out)} is not named -00001-of-{n_src:05d}.gguf: '
                          f'link the source\'s other files beside it under the output\'s numbered names yourself')

    if a.dry_run:
        report(g, a, plan, rates, n_main, promoted)
        for sp, path in plain:
            print(f'        {os.path.basename(path)} (the source\'s {os.path.basename(sp)}, linked)')
        if plain_note:
            print(plain_note)
        if a.split:
            print(f'files   {os.path.basename(a.out)} (metadata, kept and EXL3 linear tensors: written)')
            for fn, ents, key in files:
                state = 'kept' if os.path.exists(os.path.join(out_dir, fn)) else \
                    'linked from --reuse' if a.reuse and reuse_find(a.reuse, fn) else 'written'
                print(f'        {fn} ({sum(p[3] for p in ents) / 2**30:.2f} GiB: {state})')
            for sp, nm in linked:
                print(f'        {nm} (the source\'s, linked)')
        return 0

    if not a.verify:   # the disk must hold what is written (an output written again keeps its old copy until the new one is whole)
        in_files = {p[0] for _, ents, _ in files for p in ents}
        need = sum(p[3] + align for p in plan if p[0] not in in_files) + (64 << 20)
        need += sum(sum(p[3] + align for p in ents) for fn, ents, _ in files
                    if not os.path.exists(os.path.join(out_dir, fn)) and not (a.reuse and reuse_find(a.reuse, fn)))
        os.makedirs(out_dir, exist_ok=True)
        free = shutil.disk_usage(out_dir).free
        if need + (1 << 30) > free:
            raise SystemExit(f'the output needs {need / 2**30:.2f} GiB and {out_dir} has {free / 2**30:.2f} GiB free '
                             f'(1 GiB is kept spare): nothing written')

    if spec['value_heads'] and any(p[4][0] == 'dense' for p in plan):
        inner, vsrc = v_heads(g, arch)
    else:
        inner, vsrc = None, None
    if rules:
        n, total, before, after = promoted
        print(f'{n} of {total} main-layer expert matrices promoted from {" and ".join(r for r in [a.donor] + [x["donor"] for x in a.promote or []] if r)}: '
              f'average {before / total / 2:.3f} -> {after / total / 2:.3f} bits', flush=True)

    def body(o, entry, quiet=False):
        """One tensor's bytes into o."""
        name, dims, ttype, size, src = entry
        say = (lambda *x, **k: None) if quiet else print   # noqa: E731
        if src[0] == 'gen':
            left = size
            for chunk in g.make[name]():
                o.write(chunk)
                left -= len(chunk)
            if left:
                raise SystemExit(f'{name}: made {size - left} bytes, planned {size}')
        elif src[0] == 'copy':
            g.f.seek(g.data_start + src[1])
            left = size
            while left:
                chunk = g.f.read(min(left, 64 << 20))
                o.write(chunk)
                left -= len(chunk)
        elif src[0] == 'head':
            blob, _ = dense_blob(src[3], spec['head'], src[1], src[2])
            o.write(blob)
            say(f'{name}: EXL3 {(ttype - TYPE_EXL3_BASE) / 2} bits, {size / 2**20:.1f} MiB', flush=True)
        elif src[0] == 'dense':
            _, layer, which, k, ns, sd = src
            pre = [f'{exl3_prefix(spec, layer, n_main)}.{p}' for p in spec['dense'][which]]
            for p, n in zip(pre, ns):
                out_src = in_src = None
                if p.endswith('in_proj_qkv'):   # q and k as they are, then the value heads
                    v0 = (n - inner) // 128
                    out_src = list(range(v0)) + [v0 + j for j in vsrc]
                elif p.endswith('in_proj_z'):
                    out_src = vsrc
                elif p.endswith('linear_attn.out_proj'):
                    in_src = vsrc
                blob, _ = dense_blob(sd, p, k, n, out_src, in_src)
                o.write(blob)
            mix = f' (parts {[r / 2 for r in rates[name]]})' if name in rates else ''
            say(f'{name}: EXL3 {(ttype - TYPE_EXL3_BASE) / 2} bits{mix}, {size / 2**20:.1f} MiB', flush=True)
        else:
            _, layer, which, k, n, srcs = src
            for e in range(n_expert):
                blob, k2 = expert_blob(srcs[e], f'{exl3_prefix(spec, layer, n_main)}.mlp.experts.{e}.{which}_proj', k, n)
                if k2 != (rates[name][e] if name in rates else ttype - TYPE_EXL3_BASE):
                    raise SystemExit(f'layer {layer} {which}: expert {e} at {k2 / 2} bits, not the planned rate')
                o.write(blob)
            mix = f' (experts {min(rates[name]) / 2}..{max(rates[name]) / 2})' if name in rates else ''
            say(f'{name}: EXL3 {(ttype - TYPE_EXL3_BASE) / 2} bits{mix}, {size / 2**20:.1f} MiB', flush=True)

    def emit(path, kvs, entries, pad_last=False):
        """A GGUF of the KVs kvs and the tensors entries, written beside path and moved over it when whole.  pad_last:
        zeros after the last tensor up to its size at its type's rate, the engine's bound for a tensor of mixed rates."""
        tmp = path + '.part'
        with open(tmp, 'wb') as o:
            o.write(struct.pack('<4sIQQ', b'GGUF', 3, len(entries), len(kvs)))
            for key, vtype, raw, _ in kvs:
                kb = key.encode()
                o.write(struct.pack('<Q', len(kb)) + kb + struct.pack('<I', vtype) + raw)
            off = 0
            offsets = []
            for name, dims, ttype, size, _ in entries:
                nb = name.encode()
                o.write(struct.pack('<Q', len(nb)) + nb + struct.pack('<I', len(dims)) +
                        struct.pack('<%dQ' % len(dims), *dims) + struct.pack('<IQ', ttype, off))
                offsets.append(off)
                off = (off + size + align - 1) // align * align
            o.write(bytes((-o.tell()) % align))
            out_data = o.tell()
            for entry, toff in zip(entries, offsets):
                assert o.tell() == out_data + toff
                body(o, entry)
                o.write(bytes((-entry[3]) % align))   # copied tensors' sizes are whole alignments already
            if pad_last and entries:
                name, dims, ttype, size, _ = entries[-1]
                bound = (dims[0] * dims[1] // 256) * (16 * (ttype - TYPE_EXL3_BASE) + 2) * (dims[2] if len(dims) > 2 else 1)
                o.write(bytes(max(0, bound - (size + (-size) % align))))
        os.replace(tmp, path)

    if a.verify:
        return verify(a, plan, files, linked, out_dir, lambda o, e: body(o, e, quiet=True))

    if not a.split:
        emit(a.out, kv + tail, plan)
        for sp, path in plain:
            if link_beside(sp, path):
                print(f'linked {os.path.basename(path)} (the source\'s {os.path.basename(sp)})')
        if plain_note:
            print(plain_note)
        print(f'wrote {a.out}: {len(plan)} tensors, {n_exl3} of them EXL3 experts, {n_dense} EXL3 dense')
        return 0

    wrote = 0
    for fn, ents, key in files:
        path = os.path.join(out_dir, fn)
        if os.path.exists(path):
            print(f'kept {fn}')
            continue
        found = reuse_find(a.reuse, fn) if a.reuse else None
        if found:
            os.link(found, path)
            print(f'linked {fn} from {found}')
            continue
        own = [kv_str('strata.exl3.key', key)]
        if align != ALIGN_DEFAULT:
            own.insert(0, ('general.alignment', 4, struct.pack('<I', align), align))
        emit(path, own, ents, pad_last=all(p[4][0] == 'exl3' for p in ents))
        wrote += sum(p[3] for p in ents)
        print(f'wrote {fn}')
    for sp, nm in linked:
        if link_beside(sp, os.path.join(out_dir, nm)):
            print(f'linked {nm}')
    names = [fn for fn, _, _ in files] + [nm for _, nm in linked]
    in_files = {p[0] for _, ents, _ in files for p in ents}
    first = [p for p in plan if p[0] not in in_files]
    emit(a.out, kv + [kv_strs('strata.split.files', names)] + tail, first)
    old = re.compile(re.escape(stem) + r'\.(experts-L\d+-L\d+|ngram)\.[0-9a-f]{12}\.gguf$')
    for fn in sorted(os.listdir(out_dir)):
        if old.match(fn) and fn not in names:
            os.remove(os.path.join(out_dir, fn))
            print(f'removed {fn} (no longer named)')
    print(f'wrote {a.out} and {len(files)} experts files ({wrote / 2**30:.2f} GiB of experts written): '
          f'{len(plan)} tensors, {n_exl3} of them EXL3 experts, {n_dense} EXL3 dense')
    return 0

if __name__ == '__main__':
    sys.exit(main())
