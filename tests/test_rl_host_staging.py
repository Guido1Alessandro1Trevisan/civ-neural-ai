"""Host-staged world features and relations must index exactly like the in-GPU tensors.

`cmd_train` keeps `world_feat` and `world_rel_packed` on the host when either exceeds a third of
free GPU memory (large online updates). These checks cover every indexing form the trainer uses.
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import fc_real_bnw_rl as bnw_rl  # noqa: E402


def _batch(n=37, l=12, d=5):
    g = torch.Generator().manual_seed(7)
    wf = torch.randn((n, l, d), generator=g).to(torch.float16)
    rel = torch.randint(0, 256, (n, (l * l + 3) // 4), generator=g, dtype=torch.uint8)
    return wf, rel


def test_host_tensor_matches_direct_indexing_for_trainer_patterns():
    wf, _ = _batch()
    dev = torch.device("cpu")
    host = bnw_rl._HostTensor(wf, dev, dtype=torch.float32)
    ref = wf.to(torch.float32)
    idx = torch.tensor([36, 0, 5, 5, 19], dtype=torch.long)
    sl = slice(8, 21)
    assert host.shape == ref.shape and host.ndim == 3 and host.nbytes == wf.nbytes
    for key in (sl, (sl, slice(None, 7)), idx, (idx, slice(None, 9)), (slice(None), 0)):
        got = host[key]
        assert got.dtype == torch.float32
        assert torch.equal(got, ref[key])
    assert torch.equal(host.index_select(0, idx), ref.index_select(0, idx))


def test_host_relations_unpack_to_the_same_matrix_as_preloaded_rows():
    _, rel = _batch()
    host = bnw_rl._HostRelations(rel, torch.device("cpu"))
    idx = torch.tensor([3, 30, 3, 11], dtype=torch.long)
    for key in (slice(4, 17), idx):
        assert host[key].dtype == torch.uint8
        assert torch.equal(host[key], rel[key])
        a = bnw_rl._unpack_rel_2bit_varlen_gpu(host[key], l_src=12, l_trim=9)
        b = bnw_rl._unpack_rel_2bit_varlen_gpu(rel[key], l_src=12, l_trim=9)
        assert torch.equal(a, b)
