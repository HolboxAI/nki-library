"""On-device Trn2 adversarial boundary tests for attention_block_tkg dynamic FA early exit.

Covers:
  - Separate 16K and 32K KV cache capacities (keeps compile caches independent)
  - Tile sizes 1024, 2048, 4096, 8192 via COVEX_NKILIB_FA_TILE_SIZE
  - Boundary lengths {2048, 2049, 2050, 4096, 4097, 4098, 8192, 8193, 8194,
    12288, 12289, 12290, 16384, 16385, 16386, 24044}
  - Adversarial needle placed at the exact omitted prior position (mcl - s_active - 1)
  - Heterogeneous batch lengths & shuffled physical KV block IDs
  - Both B=8 (sprior-sharded) and B=32 (batch-sharded) with Llama-3.1-8B TP8 q_head=4

Run under pytest with NKI test orchestrator on Trn2, or standalone via vLLM-Neuron + libtorch_neuronx_lite:
  COVEX_NKILIB_FA_TILE_SIZE=2048 python test_dynamic_fa_boundaries_trn2.py --s-ctx 16384
Add --compare-old to confirm the old `mcl >> 1` shift fails the needle test.
Use --smoke-inputs-only to check input transfers on a Neuron device without compiling
or executing the attention kernel. This does not satisfy the boundary proof gate.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import math
import os
import random
import socket

import numpy as np
import pytest

BOUNDARY_LENGTHS = (
    2048,
    2049,
    2050,
    4096,
    4097,
    4098,
    8192,
    8193,
    8194,
    12288,
    12289,
    12290,
    16384,
    16385,
    16386,
    24044,
)


def make_shuffled_block_table(
    batch: int,
    s_ctx: int,
    block_len: int,
    num_physical_blocks: int | None = None,
    seed: int = 17,
) -> tuple[np.ndarray, int]:
    """Generate a non-contiguous shuffled block table strictly within [0, total_blocks - 1]."""
    blocks_per_seq = s_ctx // block_len
    required_blocks = batch * blocks_per_seq
    total_blocks = required_blocks if num_physical_blocks is None else int(num_physical_blocks)
    if total_blocks < required_blocks:
        raise ValueError(
            f"num_physical_blocks ({total_blocks}) < required logical blocks ({required_blocks})"
        )
    rng = random.Random(seed)
    perm = list(range(total_blocks))
    rng.shuffle(perm)
    table = np.array(perm[:required_blocks], dtype=np.int32).reshape(batch, blocks_per_seq)
    assert int(table.min()) >= 0 and int(table.max()) < total_blocks
    return table, total_blocks


def inject_omitted_token_needle(
    inputs: dict,
    *,
    target_row: int,
    omitted_pos: int,
    block_len: int,
    d_head: int,
    q_target: np.ndarray | None = None,
    w_out_head0: np.ndarray | None = None,
    seed: int = 99,
) -> None:
    """Place a query-aligned K/V needle at the exact prior position omitted by `mcl >> 1`."""
    rng = np.random.default_rng(seed)
    blk_slot = omitted_pos // block_len
    in_blk = omitted_pos % block_len
    phys_blk = int(inputs["active_blocks_table"][target_row, blk_slot])

    if q_target is not None:
        q_vec = np.asarray(q_target, dtype=np.float32).reshape(-1)
        q_norm_sq = float(np.dot(q_vec, q_vec))
        scale = 16.0 * math.sqrt(d_head) / (q_norm_sq + 1e-6)
        needle_k = q_vec * scale
        k_norm = float(np.linalg.norm(needle_k))
        if k_norm > 40.0:
            needle_k = needle_k * (40.0 / k_norm)
    else:
        needle_k = rng.normal(loc=0.0, scale=1.0, size=(d_head,)).astype(np.float32)
        needle_k = (needle_k / (np.linalg.norm(needle_k) + 1e-6)) * 16.0

    if w_out_head0 is not None:
        col0 = np.asarray(w_out_head0, dtype=np.float32)[:, 0]
        needle_v = (col0 / (float(np.linalg.norm(col0)) + 1e-6)) * 8.0
    else:
        needle_v = rng.normal(loc=0.0, scale=4.0, size=(d_head,)).astype(np.float32)

    k_cache = inputs["K_cache"]
    v_cache = inputs["V_cache"]
    # Support both [B_blocks, Hkv, blen, D] and flattened [B_blocks, blen, D] cache views.
    if k_cache.ndim == 4:
        k_cache[phys_blk, :, in_blk, :] = needle_k.astype(k_cache.dtype)
        v_cache[phys_blk, :, in_blk, :] = needle_v.astype(v_cache.dtype)
    else:
        k_cache[phys_blk, in_blk, :] = needle_k.astype(k_cache.dtype)
        v_cache[phys_blk, in_blk, :] = needle_v.astype(v_cache.dtype)


def _active_lengths_for_batch(batch: int, max_context_len: int, s_active: int) -> list[int]:
    if batch == 1:
        return [max_context_len]
    lengths = [max(s_active + 16, (max_context_len * (i + 1)) // batch) for i in range(batch)]
    lengths[0] = max_context_len
    lengths[-1] = max(s_active + 16, min(128, max_context_len - 1))
    return lengths


def _run_case_via_orchestrator(test_manager, platform_target, *, s_ctx: int, batch: int, mcl: int):
    pytest.importorskip("nki")
    from test.integration.nkilib.experimental.transformer import test_attention_block_tkg as base
    from test.integration.nkilib.experimental.transformer.test_attention_block_tkg_utils import AttnBlkTestConfig

    cfg = AttnBlkTestConfig(
        batch=batch,
        q_heads=4,
        kv_heads=1,
        d_head=128,
        H=4096,
        H_actual=None,
        S_ctx=s_ctx,
        S_max_ctx=s_ctx,
        S_tkg=1,
        block_len=32,
        physical_cache_blocks_per_head=batch * (s_ctx // 32) + 32,
        update_cache=False,
        use_pos_id=True,
        max_context_len=mcl,
        lnc=2,
    )
    inputs = base.generate_kernel_inputs(cfg, seed=7)
    shuffled_bt, _ = make_shuffled_block_table(
        batch,
        s_ctx,
        cfg.block_len,
        num_physical_blocks=int(inputs["K_cache"].shape[0]),
        seed=17,
    )
    row_lengths = _active_lengths_for_batch(batch, mcl, cfg.S_tkg)
    for b_idx, rlen in enumerate(row_lengths):
        inputs["pos_ids"][b_idx, 0] = rlen - 1
    inputs["active_blocks_table"][:] = shuffled_bt[:, : inputs["active_blocks_table"].shape[1]]
    assert int(inputs["active_blocks_table"].max()) < int(inputs["K_cache"].shape[0])
    inputs["max_context_len"][0] = mcl
    x0 = inputs["X"][0, 0].astype(np.float32)
    if cfg.rmsnorm_X and inputs.get("rmsnorm_X_gamma") is not None:
        gamma = inputs["rmsnorm_X_gamma"].reshape(-1).astype(np.float32)
        x0 = (x0 / np.sqrt(np.mean(x0 * x0) + 1e-6)) * gamma
    q_target = x0 @ inputs["W_qkv"][:, : cfg.d_head].astype(np.float32)
    w_out_head0 = inputs["W_out"][: cfg.d_head, :].astype(np.float32)
    inject_omitted_token_needle(
        inputs,
        target_row=0,
        omitted_pos=max(0, mcl - 2),
        block_len=cfg.block_len,
        d_head=cfg.d_head,
        q_target=q_target,
        w_out_head0=w_out_head0,
    )

    def same_inputs(_cfg, seed=0):
        cloned = deepcopy(inputs)
        if _cfg.max_context_len is None:
            cloned["max_context_len"] = None
        return cloned

    orig = base.generate_kernel_inputs
    base.generate_kernel_inputs = same_inputs
    try:
        base._run_attention_block_test(test_manager, platform_target, cfg)
        base._run_attention_block_test(test_manager, platform_target, replace(cfg, max_context_len=None))
    finally:
        base.generate_kernel_inputs = orig


@pytest.mark.slow
@pytest.mark.parametrize("mcl", [m for m in BOUNDARY_LENGTHS if m <= 16384])
@pytest.mark.parametrize("batch", [8, 32])
def test_dynamic_fa_boundaries_16k_cache(test_manager, platform_target, mcl: int, batch: int):
    """Adversarial dynamic vs static vs reference check on 16K serving KV capacity."""
    _run_case_via_orchestrator(test_manager, platform_target, s_ctx=16384, batch=batch, mcl=mcl)


@pytest.mark.slow
@pytest.mark.parametrize("mcl", list(BOUNDARY_LENGTHS))
@pytest.mark.parametrize("batch", [8, 32])
def test_dynamic_fa_boundaries_32k_cache(test_manager, platform_target, mcl: int, batch: int):
    """Adversarial dynamic vs static vs reference check on 32K long-context KV capacity."""
    _run_case_via_orchestrator(test_manager, platform_target, s_ctx=32768, batch=batch, mcl=mcl)


def configure_standalone_runtime() -> None:
    """Bootstrap collectives even for a single logical core (two LNC2 programs).

    This standalone path bypasses the serving worker's runtime initialization.
    Set the rendezvous before importing the backend or creating device tensors;
    LNC2 kernels can contain collective operations without a TP process group.
    """
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
    os.environ.setdefault("NEURON_RT_NUM_CORES", "1")
    if not os.environ.get("NEURON_RT_ROOT_COMM_ID"):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{port}"


def run_standalone_trn2(
    s_ctx: int, batch: int, compare_old: bool = False, smoke_inputs_only: bool = False
) -> None:
    """Direct Trn2 execution via vllm_neuron attention_decode + Neuron graph capture."""
    if compare_old and smoke_inputs_only:
        raise ValueError("Input smoke testing cannot substitute for --compare-old boundary proof")
    configure_standalone_runtime()
    import libtorch_neuronx_lite  # noqa: F401  # registers neuron device + compiler backend
    import torch
    try:
        from nkilib.core.attention import attention_tkg_utils
        from nkilib.core.utils.common_types import QuantizationType
    except ImportError:
        from nkilib_src.nkilib.core.attention import attention_tkg_utils
        from nkilib_src.nkilib.core.utils.common_types import QuantizationType
    from vllm_neuron.envs import get_compile_backend_name
    from vllm_neuron.functional.attention.attention_decode import attention_decode

    tile = attention_tkg_utils._FA_TILE_SIZE
    print(
        f"[trn2-boundary] S_ctx={s_ctx} batch={batch} tile={tile} compare_old={compare_old} "
        f"nkilib={attention_tkg_utils.__file__}"
    )

    block_len = 32
    d_head = 128
    q_heads = 4
    H = 4096
    s_active = 1
    lengths = [m for m in BOUNDARY_LENGTHS if m <= s_ctx]
    dev = torch.device("neuron:0")
    backend = get_compile_backend_name()

    def _call_decode(x_t, w_qkv_t, w_out_t, cos_t, sin_t, bt_t, k_t, v_t, pos_t, mcl_t=None):
        res = attention_decode(
            X=x_t,
            X_hidden_dim_actual=H,
            rmsnorm_X_enabled=False,
            W_qkv=w_qkv_t,
            bias_qkv=None,
            quantization_type_qkv=QuantizationType.NONE,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_t,
            sin=sin_t,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=bt_t,
            K_cache=k_t,
            V_cache=v_t,
            attention_mask=None,
            sink=None,
            pos_ids=pos_t,
            max_context_len=mcl_t,
            update_cache=False,
            W_out=w_out_t,
            bias_out=None,
            quantization_type_out=QuantizationType.NONE,
            transposed_out=False,
            out_in_sb=False,
        )
        return res[0] if isinstance(res, (tuple, list)) else res

    @torch.compile(backend=backend, fullgraph=True, dynamic=False)
    def run_static(x_t, w_qkv_t, w_out_t, cos_t, sin_t, bt_t, k_t, v_t, pos_t):
        return _call_decode(x_t, w_qkv_t, w_out_t, cos_t, sin_t, bt_t, k_t, v_t, pos_t, mcl_t=None)

    @torch.compile(backend=backend, fullgraph=True, dynamic=False)
    def run_dynamic(x_t, w_qkv_t, w_out_t, cos_t, sin_t, bt_t, k_t, v_t, pos_t, mcl_t):
        return _call_decode(x_t, w_qkv_t, w_out_t, cos_t, sin_t, bt_t, k_t, v_t, pos_t, mcl_t=mcl_t)

    rng = np.random.default_rng(1234)
    n_blocks_per_seq = s_ctx // block_len
    total_blocks = batch * n_blocks_per_seq + 64
    k_cache_np = rng.normal(0, 0.25, size=(total_blocks, block_len, d_head)).astype(np.float32)
    v_cache_np = rng.normal(0, 0.25, size=(total_blocks, block_len, d_head)).astype(np.float32)
    shuffled_bt, _ = make_shuffled_block_table(
        batch, s_ctx, block_len, num_physical_blocks=total_blocks, seed=17
    )

    w_qkv_np = rng.normal(0, 0.05, size=(H, (q_heads + 2) * d_head)).astype(np.float32)
    w_out_np = rng.normal(0, 0.05, size=(q_heads * d_head, H)).astype(np.float32)
    # Neuron's host-to-device copy requires matching source/destination dtypes.
    # Finish dtype conversion on CPU before transferring any input to the device.
    w_qkv_t = torch.from_numpy(w_qkv_np).to(dtype=torch.bfloat16).to(dev)
    w_out_t = torch.from_numpy(w_out_np).to(dtype=torch.bfloat16).to(dev)
    cos_t = torch.ones((d_head // 2, batch, s_active), dtype=torch.bfloat16, device="cpu").to(dev)
    sin_t = torch.zeros((d_head // 2, batch, s_active), dtype=torch.bfloat16, device="cpu").to(dev)
    bt_t = torch.from_numpy(shuffled_bt).to(dtype=torch.int32).to(dev)

    tested_bug_boundaries = 0
    unaffected_checked = 0
    for mcl in lengths:
        k_np = k_cache_np.copy()
        v_np = v_cache_np.copy()
        x_np = rng.normal(0, 0.25, size=(batch, s_active, H)).astype(np.float32)
        x_t = torch.from_numpy(x_np).to(dtype=torch.bfloat16).to(dev)
        pos_vals = _active_lengths_for_batch(batch, mcl, s_active)
        pos_np = np.array([[float(v - 1)] for v in pos_vals], dtype=np.float32)
        pos_t = torch.from_numpy(pos_np).to(dtype=torch.float32).to(dev)
        omitted_pos = max(0, mcl - 2)
        q_target = x_np[0, 0] @ w_qkv_np[:, :d_head]
        w_out_head0 = w_out_np[:d_head, :]
        inject_omitted_token_needle(
            {"active_blocks_table": shuffled_bt, "K_cache": k_np, "V_cache": v_np},
            target_row=0,
            omitted_pos=omitted_pos,
            block_len=block_len,
            d_head=d_head,
            q_target=q_target,
            w_out_head0=w_out_head0,
        )

        k_t = torch.from_numpy(k_np).to(dtype=torch.bfloat16).to(dev)
        v_t = torch.from_numpy(v_np).to(dtype=torch.bfloat16).to(dev)
        mcl_t = torch.tensor([mcl], dtype=torch.int32, device="cpu").to(dev)

        if smoke_inputs_only:
            inputs = (
                ("W_qkv", w_qkv_t, w_qkv_np),
                ("W_out", w_out_t, w_out_np),
                ("cos", cos_t, np.ones((d_head // 2, batch, s_active), dtype=np.float32)),
                ("sin", sin_t, np.zeros((d_head // 2, batch, s_active), dtype=np.float32)),
                ("active_blocks_table", bt_t, shuffled_bt),
                ("X", x_t, x_np),
                ("pos_ids", pos_t, pos_np),
                ("K_cache", k_t, k_np),
                ("V_cache", v_t, v_np),
                ("max_context_len", mcl_t, np.array([mcl], dtype=np.int32)),
            )
            for name, tensor, source in inputs:
                expected = torch.from_numpy(source).to(dtype=tensor.dtype)
                actual = tensor.cpu()
                if not torch.equal(actual, expected):
                    raise AssertionError(f"Input transfer round-trip mismatch: {name}")
                print(f"  input={name} shape={tuple(tensor.shape)} dtype={tensor.dtype} round_trip=PASS")
            print("[trn2-input-smoke] PASS inputs=10; attention kernel not compiled or executed")
            return

        with torch.no_grad():
            out_static = run_static(x_t, w_qkv_t, w_out_t, cos_t, sin_t, bt_t, k_t, v_t, pos_t)
            out_dyn = run_dynamic(x_t, w_qkv_t, w_out_t, cos_t, sin_t, bt_t, k_t, v_t, pos_t, mcl_t)
        diff = (out_dyn.cpu().float() - out_static.cpu().float()).abs().max().item()
        row0_diff = (out_dyn[0].cpu().float() - out_static[0].cpu().float()).abs().max().item()
        print(f"  mcl={mcl:5d} row0_max_diff={row0_diff:.6f} all_max_diff={diff:.6f}")
        is_bug_boundary = (batch * q_heads < 128) and ((mcl - 1) % (2 * tile) == 0) and (mcl > 1)
        if compare_old:
            if is_bug_boundary:
                tested_bug_boundaries += 1
                assert row0_diff > 0.05, f"Expected needle miss on old kernel at mcl={mcl}, tile={tile}, got {row0_diff}"
            else:
                unaffected_checked += 1
                assert diff < 0.05, f"Unaffected length mismatch in --compare-old at mcl={mcl}, tile={tile}: {diff}"
        else:
            assert diff < 0.05, f"Dynamic FA mismatch at S_ctx={s_ctx}, batch={batch}, mcl={mcl}, tile={tile}: {diff}"

    print(
        f"[trn2-boundary] DONE tested_bug_boundaries={tested_bug_boundaries} "
        f"unaffected_checked={unaffected_checked}"
    )
    if compare_old:
        assert tested_bug_boundaries > 0, (
            f"Vacuous --compare-old run: no bug boundary hit for S_ctx={s_ctx}, batch={batch}, tile={tile}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--s-ctx", type=int, default=16384)
    parser.add_argument("--batch", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-old", action="store_true", help="Assert old (726c501) checkout misses needle at boundaries")
    mode.add_argument("--smoke-inputs-only", action="store_true", help="Check input transfers only; does not prove kernel correctness")
    args = parser.parse_args()
    run_standalone_trn2(
        args.s_ctx, args.batch, compare_old=args.compare_old, smoke_inputs_only=args.smoke_inputs_only
    )
