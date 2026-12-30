#!/usr/bin/env python3
"""Unit tests for tools/exl3_experts_gguf.py on small synthetic files (no model, no GPU, no third-party package).

A two-layer qwen4exp GGUF (layer 0 a gated delta net layer, layer 1 the MTP layer) and an EXL3 directory of random
trellis bytes: the output's EXL3 tensors are checked against a reference written here from the format's definition
(band-major tiles, suh then svh in the tiles' padding, value heads in llama.cpp's order), and every other tensor and
KV against the input."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exl3_experts_gguf.py')
sys.path.insert(0, os.path.dirname(TOOL))
import exl3_experts_gguf as conv  # noqa: E402

EMBD, N_EXPERT, FF = 2048, 2, 512
N_K, N_V, DV = 2, 4, 128          # delta net: 2 key heads, 4 value heads of 128 (r = 2: the order moves)
INNER, QK = N_V * DV, 256         # value width; q + k width of in_proj_qkv
PLACEHOLDER = 32                  # bytes of every input tensor (the tool copies by offsets; dims are not checked)


def write_gguf(path, kvs, tensors):
    """kvs: (key, type, packed value); tensors: (name, dims, type).  Each tensor PLACEHOLDER bytes of its own."""
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sIQQ', b'GGUF', 3, len(tensors), len(kvs)))
        for key, vtype, raw in kvs:
            f.write(struct.pack('<Q', len(key)) + key.encode() + struct.pack('<I', vtype) + raw)
        for i, (name, dims, ttype) in enumerate(tensors):
            f.write(struct.pack('<Q', len(name)) + name.encode() + struct.pack('<I', len(dims)) +
                    struct.pack(f'<{len(dims)}Q', *dims) + struct.pack('<IQ', ttype, i * PLACEHOLDER))
        f.write(bytes((-f.tell()) % 32))
        for i in range(len(tensors)):
            f.write(bytes([i % 251 + 1]) * PLACEHOLDER)


def u32(v):
    return 4, struct.pack('<I', v)


class Exl3Dir:
    """An EXL3 checkpoint's tensors (trellis, suh, svh, mul1 a matrix), written as one .safetensors file."""

    def __init__(self, rng):
        self.rng, self.mats, self.blobs = rng, {}, {}

    def add(self, prefix, k, n, k2):
        tr = self.rng.randbytes(k // 16 * n // 16 * 16 * k2)
        suh, svh = self.rng.randbytes(2 * k), self.rng.randbytes(2 * n)
        self.mats[prefix] = (k, n, k2, tr, suh, svh)

    def write(self, directory):
        header, data = {}, bytearray()
        for prefix, (k, n, k2, tr, suh, svh) in self.mats.items():
            for part, dtype, shape, raw in (('trellis', 'I16', [k // 16, n // 16, 8 * k2], tr),
                                            ('suh', 'F16', [k], suh), ('svh', 'F16', [n], svh),
                                            ('mul1', 'I32', [], struct.pack('<I', conv.MUL1))):
                header[f'{prefix}.{part}'] = {'dtype': dtype, 'shape': shape,
                                              'data_offsets': [len(data), len(data) + len(raw)]}
                data += raw
        h = json.dumps(header).encode()
        with open(os.path.join(directory, 'model.safetensors'), 'wb') as f:
            f.write(struct.pack('<Q', len(h)) + h + data)


def ref_blob(mat, out_src=None, in_src=None):
    """The GGUF form of one matrix, from the format's definition: tile (r, c) of the checkpoint (r < k/16 input rows,
    c < n/16 output columns, row-major) goes to band c // 8, row r, slot c % 8; blocks of 128 inputs / outputs move
    with their suh / svh; suh and svh follow the tiles, zeros to 16 K2 + 2 bytes a tile."""
    k, n, k2, tr, suh, svh = mat
    t = 16 * k2
    tile = lambda r, c: tr[(r * (n // 16) + c) * t:(r * (n // 16) + c + 1) * t]
    ins = in_src or list(range(k // 128))
    outs = out_src or list(range(n // 128))
    body = bytearray()
    for b in outs:
        for r in range(k // 16):
            src_r = ins[r // 8] * 8 + r % 8
            for s in range(8):
                body += tile(src_r, b * 8 + s)
    body += b''.join(suh[i * 256:(i + 1) * 256] for i in ins) + b''.join(svh[i * 256:(i + 1) * 256] for i in outs)
    size = k * n // 256 * (t + 2)
    return bytes(body) + bytes(size - len(body))


class ConverterTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        rng = random.Random(1225)
        self.gguf, self.exl3, self.out = os.path.join(d, 'in.gguf'), os.path.join(d, 'exl3'), os.path.join(d, 'out.gguf')
        os.mkdir(self.exl3)
        kvs = [('general.architecture', 8, struct.pack('<Q', 8) + b'qwen4exp'),
               ('qwen4exp.block_count', *u32(2)), ('qwen4exp.nextn_predict_layers', *u32(1)),
               ('qwen4exp.expert_count', *u32(N_EXPERT)), ('qwen4exp.ssm.group_count', *u32(N_K)),
               ('qwen4exp.ssm.time_step_rank', *u32(N_V)), ('qwen4exp.ssm.inner_size', *u32(INNER))]
        Q8_0 = 8
        self.tensors = [('token_embd.weight', [EMBD, 1000], Q8_0)]
        for il in range(2):
            self.tensors += [(f'blk.{il}.ffn_gate_exps.weight', [EMBD, FF, N_EXPERT], Q8_0),
                             (f'blk.{il}.ffn_up_exps.weight', [EMBD, FF, N_EXPERT], Q8_0),
                             (f'blk.{il}.ffn_down_exps.weight', [FF, EMBD, N_EXPERT], Q8_0),
                             (f'blk.{il}.ffn_gate_shexp.weight', [EMBD, FF], Q8_0)]
        self.tensors += [('blk.0.attn_qkv_gate.weight', [EMBD, QK + 2 * INNER], Q8_0),
                         ('blk.0.ssm_out.weight', [INNER, EMBD], Q8_0),
                         ('blk.1.attn_q.weight', [EMBD, 512], Q8_0), ('output.weight', [EMBD, 1024], Q8_0)]
        write_gguf(self.gguf, kvs, self.tensors)
        self.kvs = kvs
        x = self.x = Exl3Dir(rng)
        for il, pre in ((0, 'model.language_model.layers.0'), (1, 'mtp.layers.0')):
            for e in range(N_EXPERT):
                x.add(f'{pre}.mlp.experts.{e}.gate_proj', EMBD, FF, 4 + 2 * e + il)   # rates of their own
                x.add(f'{pre}.mlp.experts.{e}.up_proj', EMBD, FF, 8)
                x.add(f'{pre}.mlp.experts.{e}.down_proj', FF, EMBD, 10 - 2 * e)   # mixed: the last tensor of a file
            x.add(f'{pre}.mlp.shared_expert.gate_proj', EMBD, FF, 12)
        x.add('model.language_model.layers.0.linear_attn.in_proj_qkv', EMBD, QK + INNER, 12)
        x.add('model.language_model.layers.0.linear_attn.in_proj_z', EMBD, INNER, 10)    # mixed parts
        x.add('model.language_model.layers.0.linear_attn.out_proj', INNER, EMBD, 12)
        x.add('mtp.layers.0.self_attn.q_proj', EMBD, 512, 8)
        x.add('lm_head', EMBD, 1024, 16)
        x.write(self.exl3)

    def tearDown(self):
        self.tmp.cleanup()

    def open(self, path):
        g = conv.Gguf(path)
        self.addCleanup(g.f.close)
        return g

    def run_tool(self, *flags, ok=True):
        plain = [] if '--split' in flags else ['--split', '0']   # most tests read one file; split has its own
        p = subprocess.run([sys.executable, TOOL, '--gguf', self.gguf, '--exl3', self.exl3, '--out', self.out, *plain, *flags],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode == 0, ok, p.stdout + p.stderr)
        return p

    def tensor(self, g, name):
        i = next(i for i, t in enumerate(g.tensors) if t[0] == name)
        off, _ = g.tensor_bytes(i)
        return g.tensors[i], off

    def check_exl3(self, g, name, blobs, k2s):
        (_, dims, ttype, _), off = self.tensor(g, name)
        want = b''.join(blobs)
        self.assertEqual(ttype, conv.TYPE_EXL3_BASE + max(k2s), name)
        self.assertEqual(g.read(off, len(want)), want, name)
        rates = g.get('strata.exl3.rates.' + name)   # long uint8 arrays read as None: check the raw bytes
        raw = next((r for k, _, r, _ in g.kv if k == 'strata.exl3.rates.' + name), None)
        if len(set(k2s)) > 1:
            self.assertEqual(raw, struct.pack('<IQ', 0, len(k2s)) + bytes(k2s), name)
        else:
            self.assertIsNone(raw, name)
            self.assertIsNone(rates, name)

    def check_copied(self, g, src, names):
        for name in names:
            (_, dims, ttype, _), off = self.tensor(g, name)
            (_, sdims, sttype, _), soff = self.tensor(src, name)
            self.assertEqual((dims, ttype), (sdims, sttype), name)
            self.assertEqual(g.read(off, PLACEHOLDER), src.read(soff, PLACEHOLDER), name)

    def experts(self, g):
        for il, pre in ((0, 'model.language_model.layers.0'), (1, 'mtp.layers.0')):
            for which in ('gate', 'up', 'down'):
                mats = [self.x.mats[f'{pre}.mlp.experts.{e}.{which}_proj'] for e in range(N_EXPERT)]
                self.check_exl3(g, f'blk.{il}.ffn_{which}_exps.weight', [ref_blob(m) for m in mats], [m[2] for m in mats])

    def test_experts_only(self):
        self.run_tool()
        g, src = self.open(self.out), self.open(self.gguf)
        self.experts(g)
        self.check_copied(g, src, ['token_embd.weight', 'blk.0.ffn_gate_shexp.weight', 'blk.0.attn_qkv_gate.weight',
                                   'blk.0.ssm_out.weight', 'blk.1.attn_q.weight', 'output.weight'])
        self.assertEqual(g.get('strata.exl3.layout'), 'band128')
        for key, _, raw, _ in src.kv:   # every input KV kept as it was
            self.assertEqual(next(r for k, _, r, _ in g.kv if k == key), raw, key)

    def test_dense_head(self):
        self.run_tool('--dense', '--head')
        g, src = self.open(self.out), self.open(self.gguf)
        self.experts(g)
        r = N_V // N_K
        vsrc = [(h % N_K) * r + h // N_K for h in range(N_V)]   # DV = 128: a head is one block
        qkv = self.x.mats['model.language_model.layers.0.linear_attn.in_proj_qkv']
        z = self.x.mats['model.language_model.layers.0.linear_attn.in_proj_z']
        out = self.x.mats['model.language_model.layers.0.linear_attn.out_proj']
        v0 = QK // 128
        self.check_exl3(g, 'blk.0.attn_qkv_gate.weight',
                        [ref_blob(qkv, out_src=list(range(v0)) + [v0 + j for j in vsrc]), ref_blob(z, out_src=vsrc)],
                        [12, 10])
        parts = next(r for k, _, r, _ in g.kv if k == 'strata.exl3.parts.blk.0.attn_qkv_gate.weight')
        self.assertEqual(parts, struct.pack('<IQ', 4, 2) + struct.pack('<2I', QK + INNER, INNER))
        self.check_exl3(g, 'blk.0.ssm_out.weight', [ref_blob(out, in_src=vsrc)], [12])
        self.check_exl3(g, 'blk.0.ffn_gate_shexp.weight',
                        [ref_blob(self.x.mats['model.language_model.layers.0.mlp.shared_expert.gate_proj'])], [12])
        self.check_exl3(g, 'output.weight', [ref_blob(self.x.mats['lm_head'])], [16])
        # the MTP layer's linears stay the GGUF's without --mtp
        self.check_copied(g, src, ['token_embd.weight', 'blk.1.attn_q.weight', 'blk.1.ffn_gate_shexp.weight'])

    def test_mtp(self):
        self.run_tool('--mtp')
        g, src = self.open(self.out), self.open(self.gguf)
        self.check_exl3(g, 'blk.1.attn_q.weight', [ref_blob(self.x.mats['mtp.layers.0.self_attn.q_proj'])], [8])
        self.check_exl3(g, 'blk.1.ffn_gate_shexp.weight',
                        [ref_blob(self.x.mats['mtp.layers.0.mlp.shared_expert.gate_proj'])], [12])
        self.check_copied(g, src, ['blk.0.attn_qkv_gate.weight', 'blk.0.ssm_out.weight', 'blk.0.ffn_gate_shexp.weight'])

    def donor_dir(self, name, mats):
        """A second EXL3 directory of the matrices mats: prefix -> (k, n, k2)."""
        d = Exl3Dir(random.Random(len(name)))
        for prefix, (k, n, k2) in mats.items():
            d.add(prefix, k, n, k2)
        path = os.path.join(self.tmp.name, name)
        os.mkdir(path)
        d.write(path)
        return d, path

    def test_donor(self):
        # every expert at 4 bits in the donor; promote --exl3's 2.0 and 5.0: layer 0's gate expert 0 (2.0 -> 4.0)
        # moves, its expert 1 (3.0) is not asked for, down (5.0) has a lower donor rate, the MTP layer stays
        d, path = self.donor_dir('donor', {f'{pre}.mlp.experts.{e}.{w}_proj': (FF if w == 'down' else EMBD,
                                                                               EMBD if w == 'down' else FF, 8)
                                           for pre in ('model.language_model.layers.0', 'mtp.layers.0')
                                           for e in range(N_EXPERT) for w in ('gate', 'up', 'down')})
        p = self.run_tool('--donor', path, '--donor-rates', '2.0,5.0')
        g = self.open(self.out)
        pre = 'model.language_model.layers.0.mlp.experts'
        gate = [d.mats[f'{pre}.0.gate_proj'], self.x.mats[f'{pre}.1.gate_proj']]
        self.check_exl3(g, 'blk.0.ffn_gate_exps.weight', [ref_blob(m) for m in gate], [8, 6])
        for which in ('up', 'down'):
            mats = [self.x.mats[f'{pre}.{e}.{which}_proj'] for e in range(N_EXPERT)]
            self.check_exl3(g, f'blk.0.ffn_{which}_exps.weight', [ref_blob(m) for m in mats], [m[2] for m in mats])
        mtp = [self.x.mats[f'mtp.layers.0.mlp.experts.{e}.gate_proj'] for e in range(N_EXPERT)]
        self.check_exl3(g, 'blk.1.ffn_gate_exps.weight', [ref_blob(m) for m in mtp], [m[2] for m in mtp])
        self.assertIn('1 of 6 main-layer expert matrices promoted', p.stdout)
        self.assertIn('promoted from donor', g.get('strata.exl3.experts'))
        self.run_tool('--donor', path, ok=False)   # without --donor-rates
        # --donor-layers: layer 0 is the only main layer here, so 0 is the same as all; the MTP layer is refused
        self.run_tool('--donor', path, '--donor-rates', '2.0,5.0', '--donor-layers', '0')
        self.check_exl3(self.open(self.out), 'blk.0.ffn_gate_exps.weight', [ref_blob(m) for m in gate], [8, 6])
        self.assertIn('--donor-layers', self.run_tool('--donor', path, '--donor-rates', '2.0', '--donor-layers', '1', ok=False).stderr)
        self.assertIn('--donor-layers', self.run_tool('--donor-layers', '0', ok=False).stderr)
        self.assertIn('not a layer', self.run_tool('--donor', path, '--donor-rates', '2.0', '--donor-layers', '3-1', ok=False).stderr)

    def test_dense_other_dir(self):
        # --dense DIR: the linears from DIR, the experts and the head from --exl3
        mats = {p: m[:3] for p, m in self.x.mats.items() if 'experts' not in p and p.startswith('model.')}
        d, path = self.donor_dir('dense', mats)
        self.run_tool('--dense', path, '--head')
        g = self.open(self.out)
        self.experts(g)
        self.check_exl3(g, 'blk.0.ffn_gate_shexp.weight',
                        [ref_blob(d.mats['model.language_model.layers.0.mlp.shared_expert.gate_proj'])], [12])
        out = d.mats['model.language_model.layers.0.linear_attn.out_proj']
        r = N_V // N_K
        self.check_exl3(g, 'blk.0.ssm_out.weight', [ref_blob(out, in_src=[(h % N_K) * r + h // N_K for h in range(N_V)])],
                        [12])
        self.check_exl3(g, 'output.weight', [ref_blob(self.x.mats['lm_head'])], [16])

    def test_mtp_missing(self):
        del self.x.mats['mtp.layers.0.self_attn.q_proj']
        self.x.write(self.exl3)
        p = self.run_tool('--mtp', ok=False)
        self.assertIn('--mtp', p.stdout + p.stderr)
        self.assertFalse(os.path.exists(self.out))


    def recipe(self, name, **r):
        path = os.path.join(self.tmp.name, name)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(r, f)
        return path

    def run_bare(self, *flags, ok=True):
        plain = [] if {'--split', '--show', '--disk'} & set(flags) else ['--split', '0']
        p = subprocess.run([sys.executable, TOOL, *plain, *flags], capture_output=True, text=True)
        self.assertEqual(p.returncode == 0, ok, p.stdout + p.stderr)
        return p

    def test_recipe(self):
        # paths relative to the recipe's folder, dense true = --exl3's; the output is --dense --head's and records it
        rel = lambda p: os.path.relpath(p, self.tmp.name)   # noqa: E731
        path = self.recipe('r.json', gguf=rel(self.gguf), exl3=rel(self.exl3), out=rel(self.out), dense=True, head=True)
        self.run_bare('--recipe', path)
        g = self.open(self.out)
        self.experts(g)
        self.check_exl3(g, 'output.weight', [ref_blob(self.x.mats['lm_head'])], [16])
        rec = json.loads(g.get('strata.exl3.recipe'))
        self.assertEqual(rec, {'gguf': os.path.abspath(self.gguf), 'exl3': os.path.abspath(self.exl3),
                               'out': os.path.abspath(self.out), 'dense': True, 'head': True, 'split': 0})
        # the command line wins; --save-recipe writes the options in effect, and reading it back builds the same file
        other = os.path.join(self.tmp.name, 'other.gguf')
        saved = os.path.join(self.tmp.name, 'saved.json')
        self.run_bare('--recipe', path, '--out', other, '--save-recipe', saved)
        with open(saved, encoding='utf-8') as f:
            self.assertEqual(json.load(f)['out'], os.path.abspath(other))
        os.remove(other)
        self.run_bare('--recipe', saved)
        a, b = self.open(self.out), self.open(other)
        self.assertEqual(a.tensors, b.tensors)
        self.assertEqual(a.read(0, a.size - a.data_start), b.read(0, b.size - b.data_start))

    def test_recipe_refused(self):
        p = self.run_bare('--recipe', self.recipe('bad.json', gguf=self.gguf, exl3=self.exl3, out=self.out, dens=True), ok=False)
        self.assertIn('unknown: dens', p.stderr)
        p = self.run_bare('--recipe', self.recipe('short.json', gguf=self.gguf), ok=False)
        self.assertIn('--exl3, --out needed', p.stderr)

    def test_dry_run(self):
        p = self.run_tool('--dry-run', '--dense')
        self.assertFalse(os.path.exists(self.out))
        self.assertIn('EXL3 experts', p.stdout)
        self.assertIn('EXL3 linears', p.stdout)
        self.assertIn('layer  0       gate 2..3      up 4         down 4..5', p.stdout)
        self.assertIn('layer  1 (MTP) gate 2.5..3.5', p.stdout)
        self.assertIn('matrices by rate: 2: 1, 3: 1, 4: 3, 5: 1', p.stdout)


    def split_files(self, out):
        g = self.open(out)
        names = next(v for k, _, _, v in g.kv if k == 'strata.split.files')
        return g, names

    def test_split(self):
        # a source of two shards: the experts in two files (a layer each), the second shard linked; the first file has
        # every other tensor, the KVs without the source's split keys, and names the files
        d = self.tmp.name
        src1, src2 = os.path.join(d, 'src-00001-of-00002.gguf'), os.path.join(d, 'src-00002-of-00002.gguf')
        split = [('split.no', 2, struct.pack('<H', 0)), ('split.count', 2, struct.pack('<H', 2))]
        write_gguf(src1, self.kvs + split, self.tensors)
        write_gguf(src2, [('split.no', 2, struct.pack('<H', 1)), ('split.count', 2, struct.pack('<H', 2))],
                   [('per_layer_token_embd.weight', [8, 8], 8)])
        outdir = os.path.join(d, 'o')
        out = os.path.join(outdir, 'm.gguf')
        p = self.run_bare('--gguf', src1, '--exl3', self.exl3, '--out', out, '--split', '2', '--dense')
        g, names = self.split_files(out)
        self.assertEqual(len(names), 3)
        self.assertRegex(names[0], r'^m\.experts-L00-L00\.[0-9a-f]{12}\.gguf$')
        self.assertRegex(names[1], r'^m\.experts-L01-L01\.[0-9a-f]{12}\.gguf$')
        self.assertEqual(names[2], 'src-00002-of-00002.gguf')
        self.assertTrue(os.path.samefile(os.path.join(outdir, names[2]), src2))
        self.assertIsNone(g.get('split.count'))
        self.assertFalse(any('_exps' in t[0] for t in g.tensors))
        self.assertIn('blk.0.attn_qkv_gate.weight', [t[0] for t in g.tensors])
        for i, pre in ((0, 'model.language_model.layers.0'), (1, 'mtp.layers.0')):
            e = self.open(os.path.join(outdir, names[i]))
            self.assertEqual(e.get('strata.exl3.key'), names[i].split('.')[-2])
            name, dims, ttype, off = e.tensors[-1]   # the last tensor fits the file at its type's (widest) rate
            self.assertGreaterEqual(e.size - e.data_start - off, dims[0] * dims[1] // 256 * (16 * (ttype - 200) + 2) * dims[2])
            for which in ('gate', 'up', 'down'):
                mats = [self.x.mats[f'{pre}.mlp.experts.{x}.{which}_proj'] for x in range(N_EXPERT)]
                _, off = self.tensor(e, f'blk.{i}.ffn_{which}_exps.weight')
                want = b''.join(ref_blob(m) for m in mats)
                self.assertEqual(e.read(off, len(want)), want)
        rates = next((r for k, _, r, _ in g.kv if k == 'strata.exl3.rates.blk.0.ffn_gate_exps.weight'), None)
        self.assertIsNotNone(rates)   # per-expert rates stay in the first file, where the engine reads KVs
        # a rebuild of the same: both experts files kept (the same files)
        before = [os.stat(os.path.join(outdir, n)).st_ino for n in names[:2]]
        p = self.run_bare('--gguf', src1, '--exl3', self.exl3, '--out', out, '--split', '2', '--dense')
        self.assertEqual(p.stdout.count('kept m.experts'), 2)
        self.assertEqual([os.stat(os.path.join(outdir, n)).st_ino for n in names[:2]], before)
        # a donor change in layer 0 only: layer 0's file written anew and the old one removed, layer 1's kept
        dn, dpath = self.donor_dir('donor', {f'model.language_model.layers.0.mlp.experts.{x}.{w}_proj':
                                             (FF if w == 'down' else EMBD, EMBD if w == 'down' else FF, 8)
                                             for x in range(N_EXPERT) for w in ('gate', 'up', 'down')})
        p = self.run_bare('--gguf', src1, '--exl3', self.exl3, '--out', out, '--split', '2', '--dense',
                          '--donor', dpath, '--donor-rates', '2.0')
        _, names2 = self.split_files(out)
        self.assertNotEqual(names2[0], names[0])
        self.assertEqual(names2[1], names[1])
        self.assertIn(f'removed {names[0]}', p.stdout)
        self.assertFalse(os.path.exists(os.path.join(outdir, names[0])))
        self.assertIn(f'kept {names[1]}', p.stdout)
        # --reuse: another output's files of the same hash are linked, not written
        out2 = os.path.join(d, 'o2', 'v.gguf')
        p = self.run_bare('--gguf', src1, '--exl3', self.exl3, '--out', out2, '--split', '2', '--dense', '--reuse', outdir)
        _, names3 = self.split_files(out2)
        self.assertEqual(names3[1], 'v' + names[1][1:])
        self.assertTrue(os.path.samefile(os.path.join(d, 'o2', names3[1]), os.path.join(outdir, names[1])))
        self.assertIn('linked v.experts-L01-L01', p.stdout)
        self.assertIn('wrote v.experts-L00-L00', p.stdout)   # layer 0 at the --exl3 rates is in no folder any more
        # the split output holds the same tensor bytes as the one-file output
        self.run_bare('--gguf', src1, '--exl3', self.exl3, '--out', self.out, '--dense')
        whole = self.open(self.out)
        for name in [t[0] for t in whole.tensors]:
            (_, dims, ttype, _), off = self.tensor(whole, name)
            f = next(os.path.join(d, 'o2', n) for n in ['v.gguf'] + names3[:2]
                     if any(t[0] == name for t in self.open(os.path.join(d, 'o2', n)).tensors))
            h = self.open(f)
            (_, hdims, httype, _), hoff = self.tensor(h, name)
            i = next(i for i, t in enumerate(whole.tensors) if t[0] == name)
            self.assertEqual((dims, ttype), (hdims, httype), name)
            n = whole.tensor_bytes(i)[1] if i + 1 < len(whole.tensors) else PLACEHOLDER
            n = min(n, h.size - h.data_start - hoff)
            self.assertEqual(whole.read(off, n), h.read(hoff, n), name)

    def test_split_dry_run(self):
        p = self.run_tool('--dry-run', '--split', '2')
        self.assertIn('out.experts-L00-L00.', p.stdout)
        self.assertIn('written)', p.stdout)
        self.assertFalse(os.path.exists(self.out))
        self.run_tool('--reuse', self.tmp.name, ok=False)   # --reuse without --split


    def test_promote_rules(self):
        # two donors, both covering layer 0's gate experts (2.0 and 3.0 bits): the higher rate wins, in either order; a rule
        # limited to layer 0 leaves nothing else changed; relative donor paths are the recipe's folder's
        mats = lambda k2: {f'model.language_model.layers.0.mlp.experts.{x}.{w}_proj':   # noqa: E731
                           (FF if w == 'down' else EMBD, EMBD if w == 'down' else FF, k2)
                           for x in range(N_EXPERT) for w in ('gate', 'up', 'down')}
        d4, p4 = self.donor_dir('d4', mats(8))
        d6, p6 = self.donor_dir('d6', mats(12))
        pre = 'model.language_model.layers.0.mlp.experts'
        for order in ((p4, p6), (p6, p4)):
            path = self.recipe('r.json', gguf=self.gguf, exl3=self.exl3, out=self.out,
                               promote=[{'donor': os.path.basename(order[0]), 'rates': [2.0, 3.0]},
                                        {'donor': os.path.basename(order[1]), 'rates': [2.0, 3.0], 'layers': '0'}])
            p = self.run_bare('--recipe', path)
            g = self.open(self.out)
            self.check_exl3(g, 'blk.0.ffn_gate_exps.weight', [ref_blob(d6.mats[f'{pre}.0.gate_proj']),
                                                              ref_blob(d6.mats[f'{pre}.1.gate_proj'])], [12, 12])
            for which in ('up', 'down'):
                m = [self.x.mats[f'{pre}.{x}.{which}_proj'] for x in range(N_EXPERT)]
                self.check_exl3(g, f'blk.0.ffn_{which}_exps.weight', [ref_blob(x) for x in m], [x[2] for x in m])
            self.assertIn('2 of 6 main-layer expert matrices promoted', p.stdout)
            self.assertEqual(len(json.loads(g.get('strata.exl3.recipe'))['promote']), 2)
        bad = self.recipe('bad.json', gguf=self.gguf, exl3=self.exl3, out=self.out, promote=[{'donor': p4}])
        self.assertIn('"promote" is a list', self.run_bare('--recipe', bad, ok=False).stderr)


    def test_checks_before_writing(self):
        # a config.json of another model, a matrix without mul1, an unknown architecture: refused, nothing written
        with open(os.path.join(self.exl3, 'config.json'), 'w', encoding='utf-8') as f:
            json.dump({'quantization_config': {'quant_method': 'exl3'}, 'text_config': {'num_experts': N_EXPERT + 1}}, f)
        self.assertIn('num_experts', self.run_tool(ok=False).stderr)
        with open(os.path.join(self.exl3, 'config.json'), 'w', encoding='utf-8') as f:
            json.dump({'quantization_config': {'quant_method': 'gptq'}}, f)
        self.assertIn('not an EXL3 quant', self.run_tool(ok=False).stderr)
        os.remove(os.path.join(self.exl3, 'config.json'))
        self.x.add('mtp.layers.0.mlp.experts.1.down_proj', FF, EMBD, 1)   # the last matrix at 0.5 bits
        self.x.write(self.exl3)
        self.assertIn('not one the kernels take', self.run_tool(ok=False).stderr)
        self.assertFalse(os.path.exists(self.out))

    def test_space_check(self):
        # too little room: refused before anything is written (in process, the free space faked)
        argv = ['x', '--gguf', self.gguf, '--exl3', self.exl3, '--out', self.out]
        with mock.patch.object(sys, 'argv', argv), \
                mock.patch.object(conv.shutil, 'disk_usage', return_value=shutil._ntuple_diskusage(1 << 40, 1 << 40, 1 << 20)), \
                self.assertRaises(SystemExit) as cm, contextlib.redirect_stdout(io.StringIO()):
            conv.main()
        self.assertIn('GiB free', str(cm.exception.code))
        self.assertFalse(os.path.exists(self.out))

    def test_verify(self):
        self.run_tool('--dense', '--head')
        self.assertIn('verified', self.run_tool('--dense', '--head', '--verify').stdout)
        self.assertIn('these options make', self.run_tool('--verify', ok=False).stderr)   # other options, other output
        g = self.open(self.out)
        _, off = self.tensor(g, 'blk.0.ffn_up_exps.weight')
        with open(self.out, 'r+b') as f:   # one byte of an expert flipped
            f.seek(g.data_start + off + 100)
            b = f.read(1)
            f.seek(-1, 1)
            f.write(bytes([b[0] ^ 1]))
        self.assertIn('blk.0.ffn_up_exps.weight', self.run_tool('--dense', '--head', '--verify', ok=False).stderr)

    def test_show_and_disk(self):
        self.run_tool('--dense')
        p = self.run_bare('--show', self.out, '--vram-gib', '0.01')
        self.assertIn('"dense": true', p.stdout)
        self.assertIn('layer  0       gate 2..3      up 4         down 4..5', p.stdout)
        self.assertIn('experts in 0.01 GiB', p.stdout)
        saved = os.path.join(self.tmp.name, 'shown.json')
        self.run_bare('--show', self.out, '--save-recipe', saved)
        with open(saved, encoding='utf-8') as f:
            self.assertEqual(json.load(f)['dense'], True)
        p = self.run_bare('--disk', self.tmp.name)
        self.assertIn(self.out, p.stdout)

    def test_engram(self):
        # --engram: a table file of the same dims in place of the source shard that holds it; another refused
        d = self.tmp.name
        src1, src2 = os.path.join(d, 'src-00001-of-00002.gguf'), os.path.join(d, 'src-00002-of-00002.gguf')
        write_gguf(src1, self.kvs + [('split.no', 2, struct.pack('<H', 0)), ('split.count', 2, struct.pack('<H', 2))], self.tensors)
        write_gguf(src2, [('split.no', 2, struct.pack('<H', 1)), ('split.count', 2, struct.pack('<H', 2))],
                   [('per_layer_token_embd.weight', [8, 8], 8)])
        table = os.path.join(d, 'engram-Q8_0.gguf_file')
        write_gguf(table, [], [('per_layer_token_embd.weight', [8, 8], 8)])
        out = os.path.join(d, 'o', 'm.gguf')
        self.run_bare('--gguf', src1, '--exl3', self.exl3, '--out', out, '--split', '1', '--engram', table)
        _, names = self.split_files(out)
        self.assertEqual(names[-1], 'engram-Q8_0.gguf_file')
        self.assertTrue(os.path.samefile(os.path.join(d, 'o', names[-1]), table))
        wrong = os.path.join(d, 'wrong.gguf_file')
        write_gguf(wrong, [], [('per_layer_token_embd.weight', [8, 16], 8)])
        p = self.run_bare('--gguf', src1, '--exl3', self.exl3, '--out', out, '--split', '1', '--engram', wrong, ok=False)
        self.assertIn('--engram', p.stderr)
        self.assertIn('--engram goes with --split', self.run_tool('--engram', table, ok=False).stderr)


    def test_plain_links_the_other_shards(self):
        # without --split: the source's second file linked beside the output under its numbered name; the output
        # keeps the source's split keys (a standard split GGUF); an output not named -00001-of-00002 gets a note
        d = self.tmp.name
        src1, src2 = os.path.join(d, 'src-00001-of-00002.gguf'), os.path.join(d, 'src-00002-of-00002.gguf')
        write_gguf(src1, self.kvs + [('split.no', 2, struct.pack('<H', 0)), ('split.count', 2, struct.pack('<H', 2))], self.tensors)
        write_gguf(src2, [('split.no', 2, struct.pack('<H', 1)), ('split.count', 2, struct.pack('<H', 2))],
                   [('per_layer_token_embd.weight', [8, 8], 8)])
        os.mkdir(os.path.join(d, 'p'))
        out = os.path.join(d, 'p', 'm-00001-of-00002.gguf')
        p = self.run_bare('--gguf', src1, '--exl3', self.exl3, '--out', out)
        self.assertIn('linked m-00002-of-00002.gguf', p.stdout)
        self.assertTrue(os.path.samefile(os.path.join(d, 'p', 'm-00002-of-00002.gguf'), src2))
        g = self.open(out)
        self.assertEqual(g.get('split.count'), 2)
        self.assertIsNone(g.get('strata.split.files'))
        self.assertNotIn('linked', self.run_bare('--gguf', src1, '--exl3', self.exl3, '--out', out).stdout)   # already there
        p = self.run_bare('--gguf', src1, '--exl3', self.exl3, '--out', os.path.join(d, 'p', 'plain.gguf'))
        self.assertIn('link the source', p.stdout)


    def test_split_order(self):
        # an experts file holds its tensors by layer, then gate, up, down, whatever the GGUF's order: the same file
        # (and name) from a GGUF that lists them otherwise
        self.run_tool('--split', '2')
        _, names = self.split_files(self.out)
        g = self.open(os.path.join(os.path.dirname(self.out), names[0]))
        self.assertEqual([t[0] for t in g.tensors], ['blk.0.ffn_gate_exps.weight', 'blk.0.ffn_up_exps.weight',
                                                     'blk.0.ffn_down_exps.weight'])
        with open(os.path.join(os.path.dirname(self.out), names[0]), 'rb') as f:
            want = f.read()
        shuffled = [t for t in self.tensors if 'down_exps' in t[0]] + [t for t in self.tensors if 'down_exps' not in t[0]]
        write_gguf(self.gguf, self.kvs, shuffled)
        out2 = os.path.join(self.tmp.name, 'o2', 'out.gguf')
        p = subprocess.run([sys.executable, TOOL, '--gguf', self.gguf, '--exl3', self.exl3, '--out', out2, '--split', '2'],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        _, names2 = self.split_files(out2)
        self.assertEqual(names2[0], names[0])
        with open(os.path.join(os.path.dirname(out2), names2[0]), 'rb') as f:
            self.assertEqual(f.read(), want)

    def test_split_is_the_default(self):
        p = subprocess.run([sys.executable, TOOL, '--gguf', self.gguf, '--exl3', self.exl3, '--out', self.out],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        _, names = self.split_files(self.out)
        self.assertEqual(len(names), 2)   # 2 layers here: min(4, layers) files of a layer each
        self.assertEqual(json.loads(self.open(self.out).get('strata.exl3.recipe'))['split'], conv.SPLIT_DEFAULT)


def bf16s(rng, n, scale=0.05):
    """n random BF16 values (bytes) and them as floats."""
    vals = [rng.uniform(-scale, scale) for _ in range(n)]
    raw = struct.pack(f'<{n}f', *vals)
    hi = bytes(b for i in range(0, len(raw), 4) for b in raw[i + 2:i + 4])
    return hi, list(struct.unpack(f'<{n}f', bytes(b for i in range(0, len(hi), 2) for b in (0, 0, hi[i], hi[i + 1]))))


class RepoTest(unittest.TestCase):
    """--exl3 alone: a small Qwen4 EXL3 checkpoint (layer 0 a gated delta net layer with the PLE, layer 1 full
    attention, layer 2 the MTP layer) made into a GGUF; its KVs and the tensors made from the checkpoint's values
    against llama.cpp's rules written here."""
    E, HC, LR, NE, FF, V = 2048, 2, 32, 2, 512, 512
    NK, NV, DK, DV, HD, Q, KV, IH, ID, PH, PE, ROWS = 2, 4, 128, 128, 256, 2, 2, 4, 128, 4, 128, 6

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.dir = os.path.join(self.tmp.name, 'kfc')
        os.mkdir(d)
        self.out = os.path.join(self.tmp.name, 'out', 'solo.gguf')
        rng = self.rng = random.Random(1230)
        E, HC, LR, NE, FF, V = self.E, self.HC, self.LR, self.NE, self.FF, self.V
        NK, NV, DK, DV, HD, Q, KV, IH, ID = self.NK, self.NV, self.DK, self.DV, self.HD, self.Q, self.KV, self.IH, self.ID
        H = E * HC
        text = {'model_type': 'qwen4_moe_text', 'hidden_size': E, 'num_hidden_layers': 2,
                'layer_types': ['linear_attention', 'full_attention'], 'mtp_num_hidden_layers': 1,
                'num_attention_heads': Q, 'num_key_value_heads': KV, 'head_dim': HD, 'max_position_embeddings': 4096,
                'rope_parameters': {'mrope_section': [11, 11, 10], 'rope_theta': 10000000.0, 'partial_rotary_factor': 0.25},
                'rms_norm_eps': 1e-06, 'num_experts': NE, 'num_experts_per_tok': 1, 'moe_intermediate_size': FF,
                'shared_expert_intermediate_size': FF, 'linear_conv_kernel_dim': 4, 'linear_key_head_dim': DK,
                'linear_num_key_heads': NK, 'linear_num_value_heads': NV, 'linear_value_head_dim': DV,
                'full_attention_interval': 2, 'hc_count': HC, 'hc_lowrank': LR, 'indexer_n_heads': IH,
                'indexer_head_dim': ID, 'indexer_budget': 64, 'indexer_compress_ratio': 4, 'ple_layer_ids': [1],
                'ngram_size': 3, 'heads_per_ngram': 2, 'ple_conv_kernel_size': 4, 'ple_embed_dim': self.PE,
                'split_ngram_parts': 2, 'vocab_size': V, 'eos_token_id': 500}
        cfg = {'model_type': 'qwen4_moe', 'text_config': text, 'image_token_id': 501,
               'quantization_config': {'quant_method': 'exl3'}}
        vocab = {f't{i}': i for i in range(V - 20)}
        added = [{'id': 500, 'content': '<|endoftext|>'}, {'id': 501, 'content': '<|image|>'},
                 {'id': 502, 'content': '<|im_end|>'}]
        files = {'config.json': cfg,
                 'tokenizer.json': {'model': {'vocab': vocab, 'merges': ['t1 t2', ['t3', 't4']]}, 'added_tokens': added},
                 'tokenizer_config.json': {'eos_token': '<|im_end|>', 'pad_token': '<|endoftext|>', 'add_bos_token': False},
                 'generation_config.json': {'top_k': 20, 'top_p': 0.95, 'temperature': 1.0}}
        for fn, v in files.items():
            with open(os.path.join(d, fn), 'w') as f:
                json.dump(v, f)
        with open(os.path.join(d, 'chat_template.jinja'), 'w') as f:
            f.write('{{ messages }}')
        x = self.x = Exl3Dir(rng)
        self.bf = {}   # name -> (BF16 bytes, floats, shape)
        def bf(name, *shape):
            n = 1
            for s in shape:
                n *= s
            raw, vals = bf16s(rng, n)
            self.bf[name] = (raw, vals, list(shape))
        for il, pre in ((0, 'model.language_model.layers.0'), (1, 'model.language_model.layers.1'), (2, 'mtp.layers.0')):
            for e in range(NE):
                x.add(f'{pre}.mlp.experts.{e}.gate_proj', E, FF, 4)
                x.add(f'{pre}.mlp.experts.{e}.up_proj', E, FF, 4)
                x.add(f'{pre}.mlp.experts.{e}.down_proj', FF, E, 4)
            for w, k, n in (('gate', E, FF), ('up', E, FF), ('down', FF, E)):
                x.add(f'{pre}.mlp.shared_expert.{w}_proj', k, n, 8)
            bf(f'{pre}.mlp.gate.weight', NE, E)
            bf(f'{pre}.mlp.shared_expert_gate.weight', 1, E)
            for hc in ('attn_hyper_connection', 'mlp_hyper_connection'):
                bf(f'{pre}.{hc}.input_mix_weight_down.weight', LR, H)
                bf(f'{pre}.{hc}.block_inject_weight.weight', HC, H)
                bf(f'{pre}.{hc}.input_mix_weight_up.weight', H, LR)
                bf(f'{pre}.{hc}.hc_norm.weight', H)
            if il == 0:
                la = pre + '.linear_attn'
                x.add(f'{la}.in_proj_qkv', E, 2 * NK * DK + NV * DV, 8)
                x.add(f'{la}.in_proj_z', E, NV * DV, 8)
                x.add(f'{la}.out_proj', NV * DV, E, 8)
                for n_, s in (('A_log', [NV]), ('dt_bias', [NV]), ('norm.weight', [DV]), ('in_proj_a.weight', [NV, E]),
                              ('in_proj_b.weight', [NV, E]), ('conv1d.weight', [2 * NK * DK + NV * DV, 1, 4])):
                    bf(f'{la}.{n_}', *s)
                pl = pre + '.ple'
                bf(f'{pl}.conv1d.weight', H, 1, 4)
                bf(f'{pl}.key_proj.weight', H, self.PE)
                bf(f'{pl}.value_proj.weight', E, self.PE)
                for n_ in ('norm_conv', 'norm_key', 'norm_query'):
                    bf(f'{pl}.{n_}.weight', H)
            else:
                sa = pre + '.self_attn'
                x.add(f'{sa}.q_proj', E, 2 * Q * HD, 8)
                x.add(f'{sa}.k_proj', E, KV * HD, 8)
                x.add(f'{sa}.v_proj', E, KV * HD, 8)
                x.add(f'{sa}.o_proj', Q * HD, E, 8)
                bf(f'{sa}.q_norm.weight', HD)
                bf(f'{sa}.k_norm.weight', HD)
                bf(f'{sa}.indexer.q_layernorm.weight', ID)
                bf(f'{sa}.indexer.k_layernorm.weight', ID)
                if il == 1:
                    x.add(f'{sa}.indexer.index_qk_proj', E, (IH + 1) * ID, 12)
                else:
                    bf(f'{sa}.indexer.index_qk_proj.weight', (IH + 1) * ID, E)
        g = 'model.language_model.'
        bf(g + 'embed_tokens.weight', V, E)
        for p_ in (g + 'hyper_connection_mixer', 'mtp.hyper_connection_mixer'):
            bf(f'{p_}.input_mix_weight_down.weight', LR, H)
            bf(f'{p_}.input_mix_weight_up.weight', H, LR)
            bf(f'{p_}.hc_norm.weight', H)
        bf('mtp.fc_embedding.weight', E, E)
        bf('mtp.fc_hidden.weight', E, E)
        bf('mtp.pre_fc_norm_embedding.weight', E)
        bf('mtp.pre_fc_norm_hidden.weight', H)
        x.add('lm_head', E, V, 16)
        x.write(d)
        self.write_bf16(os.path.join(d, 'model-bf16.safetensors'))
        self.write_ngram(os.path.join(d, 'ngram_embedding.safetensors'))

    def tearDown(self):
        self.tmp.cleanup()

    def write_bf16(self, path):
        header, data = {}, bytearray()
        for name, (raw, _, shape) in self.bf.items():
            header[name] = {'dtype': 'BF16', 'shape': shape, 'data_offsets': [len(data), len(data) + len(raw)]}
            data += raw
        h = json.dumps(header).encode()
        with open(path, 'wb') as f:
            f.write(struct.pack('<Q', len(h)) + h + data)

    def write_ngram(self, path):
        """exllamav3's exl3_ngram_trellis: 2 shards of ROWS rows of 65 words, the head bias, the hash constants."""
        pre = 'model.language_model.layers.0.ple.ple_embedding.'
        self.shards = [self.rng.randbytes(self.ROWS * 130) for _ in range(2)]
        self.bias = [self.rng.uniform(-1, 1) for _ in range(self.PH * 128)]
        self.consts = {'layer_multipliers': [3, 5, 7], 'ngram_heads_offsets': [0, 3, 6, 9],
                       'ngram_heads_vocab_sizes': [3, 3, 3, 3]}
        parts = [(f'{pre}ngram_embedding.shard_{i}.trellis', 'I16', [self.ROWS, 65], s) for i, s in enumerate(self.shards)]
        parts.append((f'{pre}ngram_embedding.head_bias', 'F16', [self.PH, 128], struct.pack(f'<{len(self.bias)}e', *self.bias)))
        parts += [(pre + k, 'I64', [len(v)], struct.pack(f'<{len(v)}q', *v)) for k, v in self.consts.items()]
        header, data = {'__metadata__': {'format': 'exl3_ngram_trellis', 'K': '8', 'row_dim': '128', 'codebook': 'mul1'}}, bytearray()
        for name, dtype, shape, raw in parts:
            header[name] = {'dtype': dtype, 'shape': shape, 'data_offsets': [len(data), len(data) + len(raw)]}
            data += raw
        h = json.dumps(header).encode()
        with open(path, 'wb') as f:
            f.write(struct.pack('<Q', len(h)) + h + data)

    def run_tool(self, *flags, ok=True):
        p = subprocess.run([sys.executable, TOOL, '--exl3', self.dir, '--out', self.out, *flags], capture_output=True, text=True)
        self.assertEqual(p.returncode == 0, ok, p.stdout + p.stderr)
        return p

    def model(self):
        """Every tensor of the output (all its files): name -> (dims, type, bytes)."""
        g = conv.Gguf(self.out)
        self.addCleanup(g.f.close)
        gs = [g] + [conv.Gguf(os.path.join(os.path.dirname(self.out), n)) for n in g.get('strata.split.files') or []]
        out = {}
        for h in gs:
            if h is not g:
                self.addCleanup(h.f.close)
            for i, (name, dims, ttype, _) in enumerate(h.tensors):
                off, size = h.tensor_bytes(i)   # (to the next tensor: with the alignment's zeros)
                n = 1
                for x in dims:
                    n *= x
                if ttype in (0, 30):
                    size = n * (4 if ttype == 0 else 2)
                elif ttype == 232:
                    size = dims[1] * 130
                out[name] = (dims, ttype, h.read(off, size))
        return g, out

    def f32(self, raw):
        return list(struct.unpack(f'<{len(raw) // 4}f', raw))

    def test_kvs(self):
        self.run_tool('--split', '0')
        g, _ = self.model()
        self.assertEqual(g.get('general.architecture'), 'qwen4exp')
        want = {'qwen4exp.block_count': 3, 'qwen4exp.nextn_predict_layers': 1, 'qwen4exp.embedding_length': self.E,
                'qwen4exp.ssm.inner_size': self.NV * self.DV, 'qwen4exp.ssm.group_count': self.NK,
                'qwen4exp.attention.compress_ratios': [0, 4, 4], 'qwen4exp.attention.recurrent_layers': [True, False, False],
                'qwen4exp.rope.dimension_count': 64, 'qwen4exp.rope.dimension_sections': [11, 11, 10, 0],
                'qwen4exp.ple.layers': [0], 'qwen4exp.ple.eos_token_id': 500, 'qwen4exp.ple.image_token_id': 501,
                'qwen4exp.ple.layer_multipliers': [3, 5, 7], 'qwen4exp.embedding_length_per_layer_input': 128,
                'tokenizer.ggml.eos_token_id': 502, 'tokenizer.ggml.padding_token_id': 500,
                'tokenizer.ggml.merges': ['t1 t2', 't3 t4'], 'tokenizer.chat_template': '{{ messages }}',
                'general.sampling.top_k': 20}
        def value(key):   # numeric arrays from their bytes (the reader keeps strings and scalars)
            vtype, raw = next((vt, r) for k, vt, r, _ in g.kv if k == key)
            if vtype != 9:
                return g.get(key)
            etype, n = struct.unpack_from('<IQ', raw)
            if etype == 8:
                return g.get(key)
            fmt = {0: 'B', 4: 'I', 5: 'i', 7: '?', 10: 'Q'}[etype]
            return list(struct.unpack_from(f'<{n}{fmt}', raw, 12))
        for k, v in want.items():
            self.assertEqual(value(k), v, k)
        toks = value('tokenizer.ggml.tokens')
        self.assertEqual((len(toks), toks[0], toks[499], toks[502], toks[503]), (self.V, 't0', '[PAD499]', '<|im_end|>', '[PAD503]'))
        types = value('tokenizer.ggml.token_type')
        self.assertEqual(types[:1] + types[490:504], [1, 1, 1] + [5] * 8 + [3, 3, 3, 5])   # vocab, missing, added

    def test_tensors(self):
        self.run_tool('--split', '0')
        _, t = self.model()
        bf = lambda n: self.bf[n][1]   # noqa: E731
        f32 = lambda n: self.f32(t[n][2])   # noqa: E731
        nk, nv, r = self.NK, self.NV, self.NV // self.NK
        tiled = [(h % nk) * r + h // nk for h in range(nv)]
        la, sa = 'model.language_model.layers.0.linear_attn.', 'model.language_model.layers.1.self_attn.'
        self.assertEqual(f32('blk.0.ssm_norm.weight'), bf(la + 'norm.weight'))   # no + 1
        self.assertEqual(f32('blk.1.attn_q_norm.weight'), [v + 1 for v in bf(sa + 'q_norm.weight')])
        self.assertEqual(f32('blk.0.ssm_a'), [struct.unpack('<f', struct.pack('<f', -math.exp(bf(la + 'A_log')[j])))[0] for j in tiled])
        rows = lambda n: [self.bf[n][0][i * 2 * self.E:(i + 1) * 2 * self.E] for i in range(nv)]   # noqa: E731
        self.assertEqual(t['blk.0.ssm_beta_alpha.weight'][2],
                         b''.join(rows(la + 'in_proj_b.weight')[j] for j in tiled) + b''.join(rows(la + 'in_proj_a.weight')[j] for j in tiled))
        cv = bf(la + 'conv1d.weight')
        qk = 2 * nk * self.DK
        want = cv[:qk * 4] + [v for j in tiled for v in cv[(qk + j * self.DV) * 4:(qk + (j + 1) * self.DV) * 4]]
        self.assertEqual(f32('blk.0.ssm_conv1d.weight'), want)
        fe, fh = self.bf['mtp.fc_embedding.weight'][0], self.bf['mtp.fc_hidden.weight'][0]
        row = 2 * self.E
        self.assertEqual(t['blk.2.nextn.eh_proj.weight'][2], b''.join(fe[o * row:(o + 1) * row] + fh[o * row:(o + 1) * row] for o in range(self.E)))
        down = 'model.language_model.layers.1.attn_hyper_connection.'
        self.assertEqual(t['blk.1.hc_attn_down_inject.weight'][:2], ([self.E * self.HC, self.LR + self.HC], 30))
        self.assertEqual(t['blk.1.hc_attn_down_inject.weight'][2],
                         self.bf[down + 'input_mix_weight_down.weight'][0] + self.bf[down + 'block_inject_weight.weight'][0])
        self.assertEqual(t['token_embd.weight'][:2], ([self.E, self.V], 30))
        w = self.bf['mtp.layers.0.self_attn.indexer.index_qk_proj.weight'][0]
        q = self.IH * self.ID * self.E * 2
        self.assertEqual((t['blk.2.indexer.q_proj.weight'][2], t['blk.2.indexer.k_proj.weight'][2]), (w[:q], w[q:]))
        # the main layers' fused indexer: EXL3, as the format makes it; the n-gram table: the shards' rows, its bias
        self.assertEqual(t['blk.1.indexer.qk_proj.weight'][1], conv.TYPE_EXL3_BASE + 12)
        self.assertEqual(t['blk.1.indexer.qk_proj.weight'][2], ref_blob(self.x.mats[sa + 'indexer.index_qk_proj']))
        self.assertEqual(t['per_layer_token_embd.weight'][:2], ([128, 2 * self.ROWS], 232))
        self.assertEqual(t['per_layer_token_embd.weight'][2], b''.join(self.shards))
        self.assertEqual(t['per_layer_token_embd.bias'][:2], ([128, self.PH], 0))
        self.assertEqual(f32('per_layer_token_embd.bias'), [struct.unpack('<e', struct.pack('<e', v))[0] for v in self.bias])
        self.assertEqual(t['output.weight'][1], conv.TYPE_EXL3_BASE + 16)
        self.assertNotIn('blk.1.indexer.q_proj.weight', t)

    def test_split_and_verify(self):
        self.run_tool()
        g, t = self.model()
        names = g.get('strata.split.files')
        ngram = [n for n in names if '.ngram.' in n]
        self.assertEqual(len(ngram), 1)
        h = conv.Gguf(os.path.join(os.path.dirname(self.out), ngram[0]))
        self.addCleanup(h.f.close)
        self.assertEqual([x[0] for x in h.tensors], ['per_layer_token_embd.weight'])
        self.run_tool('--verify')
        before = os.stat(os.path.join(os.path.dirname(self.out), ngram[0])).st_ino
        self.run_tool()   # a rebuild keeps the table's file
        self.assertEqual(os.stat(os.path.join(os.path.dirname(self.out), ngram[0])).st_ino, before)

    def test_refused(self):
        os.remove(os.path.join(self.dir, 'tokenizer.json'))
        p = self.run_tool('--split', '0', ok=False)
        self.assertIn('no tokenizer.json', p.stderr)


if __name__ == '__main__':
    unittest.main()
