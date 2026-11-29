"""CPU unit tests for dynamic FA ceiling-half boundary fix and tile config."""

from __future__ import annotations

import ast
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

NKI_ROOT = Path(__file__).resolve().parents[5]
ATTN_TKG_PATH = NKI_ROOT / "src" / "nkilib_src" / "nkilib" / "core" / "attention" / "attention_tkg.py"
ATTN_UTILS_PATH = NKI_ROOT / "src" / "nkilib_src" / "nkilib" / "core" / "attention" / "attention_tkg_utils.py"


def simulate_interleaved_coverage(mcl: int, tile: int, s_active: int = 1, ceil_half: bool = True) -> dict:
    """Model attention_tkg LNC2 interleaved FA coverage for one max_context_len."""
    half = (mcl + (1 if ceil_half else 0)) >> 1
    non_last_tiles = max(((half + tile - 1) // tile) - 1, 0)
    trips = non_last_tiles + 1
    prior_end = mcl - s_active

    visible = set()
    rank_starts = {}
    for rank in (0, 1):
        slots = []
        starts = []
        for j in range(trips):
            offset = (2 * j + rank) * tile
            starts.append(offset)
            slots.extend(("prior", idx) for idx in range(offset, offset + tile))
        if rank == 1:
            slots[-s_active:] = [("active", idx) for idx in range(prior_end, mcl)]
        accepted = {idx for kind, idx in slots if kind == "active" or idx < prior_end}
        visible.update(accepted)
        rank_starts[rank] = starts

    expected = set(range(mcl))
    return {
        "trips": trips,
        "rank_starts": rank_starts,
        "missing": sorted(expected - visible),
        "extra": sorted(visible - expected),
    }


def check_interleaved_coverage_exact(mcl: int, tile: int, s_active: int = 1, ceil_half: bool = True) -> tuple[list[int], list[int]]:
    """O(1) exact analytical check matching simulate_interleaved_coverage.

    Under interleaved tiling, rank 0 covers [2*j*tile, (2*j+1)*tile) and rank 1
    covers [(2*j+1)*tile, (2*j+2)*tile) for j=0..trips-1, with the final s_active
    slots of rank 1's last tile overwritten by active tokens [prior_end, mcl).
    Prior slots are filtered by idx < prior_end, so the union of covered prior
    tokens is [0, min(2 * trips * tile - s_active, prior_end)).
    """
    half = (mcl + (1 if ceil_half else 0)) >> 1
    non_last_tiles = max(((half + tile - 1) // tile) - 1, 0)
    trips = non_last_tiles + 1
    prior_end = mcl - s_active
    covered_prior_end = min(2 * trips * tile - s_active, prior_end)
    missing = list(range(max(0, covered_prior_end), prior_end))
    return missing, []


@pytest.mark.parametrize("tile", [1024, 2048, 4096, 8192])
@pytest.mark.parametrize("s_active", [1, 3, 4])
def test_fixed_ceil_half_covers_all_lengths_up_to_32k(tile: int, s_active: int):
    """Fixed (mcl + 1) >> 1 has zero missing and zero extra tokens across [s_active, 32768]."""
    for mcl in range(s_active, 32769):
        missing, extra = check_interleaved_coverage_exact(mcl, tile=tile, s_active=s_active, ceil_half=True)
        assert not missing, f"Missing slots at mcl={mcl}, tile={tile}, s_active={s_active}: {missing}"
        assert not extra, f"Extra slots at mcl={mcl}, tile={tile}, s_active={s_active}: {extra}"


def test_exact_checker_matches_explicit_simulator_at_boundaries():
    """Cross-check check_interleaved_coverage_exact against slot-by-slot simulator."""
    boundary_points = set(range(1, 257))
    for tile in (1024, 2048, 4096, 8192):
        k = 1
        while 2 * tile * k <= 32768 + 8:
            for d in range(-4, 5):
                mcl = 2 * tile * k + d
                if 1 <= mcl <= 32768:
                    boundary_points.add(mcl)
            k += 1

    for tile in (1024, 2048, 4096, 8192):
        for s_active in (1, 3, 4):
            for ceil_half in (False, True):
                for mcl in sorted(boundary_points):
                    if mcl < s_active:
                        continue
                    sim = simulate_interleaved_coverage(mcl, tile=tile, s_active=s_active, ceil_half=ceil_half)
                    exact_missing, exact_extra = check_interleaved_coverage_exact(
                        mcl, tile=tile, s_active=s_active, ceil_half=ceil_half
                    )
                    assert exact_missing == sim["missing"], (tile, s_active, ceil_half, mcl)
                    assert exact_extra == sim["extra"], (tile, s_active, ceil_half, mcl)


def test_old_truncating_shift_reproduces_exact_omission_boundaries():
    """Old mcl >> 1 fails strictly at 2*tile*k + 1 and drops prior token mcl - s_active - 1."""
    expected_failures = {
        1024: [2048 * k + 1 for k in range(1, 16)],
        2048: [4096 * k + 1 for k in range(1, 8)],
        4096: [8192 * k + 1 for k in range(1, 4)],
        8192: [16385],
    }
    for tile, want_mcls in expected_failures.items():
        observed = []
        for mcl in range(1, 32769):
            missing, _ = check_interleaved_coverage_exact(mcl, tile=tile, s_active=1, ceil_half=False)
            if missing:
                observed.append(mcl)
                assert missing == [mcl - 2], (
                    f"Unexpected missing token at tile={tile}, mcl={mcl}: {missing}"
                )
        assert observed == want_mcls

    # Specifically confirm 12289 fails for 2K tile (4096*3 + 1), NOT for 4K tile.
    assert simulate_interleaved_coverage(12289, tile=2048, s_active=1, ceil_half=False)["missing"] == [12287]
    assert simulate_interleaved_coverage(12289, tile=4096, s_active=1, ceil_half=False)["missing"] == []
    # Specifically confirm 8193 omits prior token 8191 for 4K tile with old math.
    assert simulate_interleaved_coverage(8193, tile=4096, s_active=1, ceil_half=False)["missing"] == [8191]


def test_attention_tkg_source_uses_ceil_half_before_tripcount():
    """Verify attention_tkg.py applies (mcl + 1) >> 1 under interleaved_fa_tiles."""
    source = ATTN_TKG_PATH.read_text()
    tree = ast.parse(source)
    assert "operand0=1" in source
    # Ensure add(1) appears before right_shift(1) inside the interleaved_fa_tiles guard.
    marker = "if atp.interleaved_fa_tiles:"
    idx = source.find(marker)
    assert idx != -1
    snippet = source[idx : idx + 500]
    add_pos = snippet.find("op0=nl.add, operand0=1")
    shift_pos = snippet.find("op0=nl.right_shift, operand0=1")
    assert add_pos != -1 and shift_pos != -1 and add_pos < shift_pos
    assert tree is not None


@pytest.mark.parametrize(
    ("env_val", "expected"),
    [(None, 8192), ("1024", 1024), ("2048", 2048), ("4096", 4096), ("8192", 8192)],
)
def test_fa_tile_size_env_valid_values(env_val: str | None, expected: int):
    """Verify _FA_TILE_SIZE parsing without requiring full nki runtime."""
    env = dict(os.environ)
    env.pop("COVEX_NKILIB_FA_TILE_SIZE", None)
    if env_val is not None:
        env["COVEX_NKILIB_FA_TILE_SIZE"] = env_val
    code = (
        "import os; "
        "_FA_TILE_SIZE = int(os.environ.get('COVEX_NKILIB_FA_TILE_SIZE', 8 * 1024)); "
        "assert _FA_TILE_SIZE == " + str(expected) + "; "
        "assert not (_FA_TILE_SIZE < 512 or _FA_TILE_SIZE > 8 * 1024 or (_FA_TILE_SIZE & (_FA_TILE_SIZE - 1)) != 0)"
    )
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
    # Also verify exact snippet in attention_tkg_utils.py.
    utils_src = ATTN_UTILS_PATH.read_text()
    assert 'os.environ.get("COVEX_NKILIB_FA_TILE_SIZE", 8 * 1024)' in utils_src


@pytest.mark.parametrize("bad_val", ["256", "3000", "16384", "0", "-1024"])
def test_fa_tile_size_env_rejects_invalid_values(bad_val: str):
    """Verify invalid COVEX_NKILIB_FA_TILE_SIZE values raise ValueError in source logic."""
    utils_src = ATTN_UTILS_PATH.read_text()
    snippet = []
    capture = False
    for line in utils_src.splitlines():
        if line.startswith("_FA_TILE_SIZE = int(os.environ.get"):
            capture = True
        if capture:
            snippet.append(line)
            if line.strip() == ")":
                break
    code = "import os\n" + "\n".join(snippet)
    env = dict(os.environ, COVEX_NKILIB_FA_TILE_SIZE=bad_val)
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "ValueError" in proc.stderr


def test_trn2_shuffled_block_table_never_exceeds_allocated_pool():
    """Regression test for OOB block IDs (index 4127 in 4096-block pool) in Trn2 boundary test."""
    trn2_path = NKI_ROOT / "test" / "integration" / "nkilib" / "core" / "attention" / "test_dynamic_fa_boundaries_trn2.py"
    spec = importlib.util.spec_from_file_location("trn2_boundaries", trn2_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)

    table_default, total_default = mod.make_shuffled_block_table(8, 16384, 32, seed=17)
    assert total_default == 4096
    assert int(table_default.min()) >= 0 and int(table_default.max()) < 4096

    table_extra, total_extra = mod.make_shuffled_block_table(
        8, 16384, 32, num_physical_blocks=4128, seed=17
    )
    assert total_extra == 4128
    assert int(table_extra.min()) >= 0 and int(table_extra.max()) < 4128

    with pytest.raises(ValueError, match="num_physical_blocks"):
        mod.make_shuffled_block_table(8, 16384, 32, num_physical_blocks=4000, seed=17)

    trn2_src = trn2_path.read_text()
    assert "physical_cache_blocks_per_head=" in trn2_src
    assert 'num_physical_blocks=int(inputs["K_cache"].shape[0])' in trn2_src


def test_aligned_needle_cpu_sensitivity_at_16385():
    """Verify Q/W_out-aligned needle produces >1.0 output delta when mcl-2 (16383) is omitted."""
    import math
    import numpy as np

    trn2_path = NKI_ROOT / "test" / "integration" / "nkilib" / "core" / "attention" / "test_dynamic_fa_boundaries_trn2.py"
    spec = importlib.util.spec_from_file_location("trn2_boundaries", trn2_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)

    s_ctx, batch, block_len, d_head, q_heads, H, mcl = 32768, 8, 32, 128, 4, 4096, 16385
    omitted_pos = mcl - 2  # 16383
    rng = np.random.default_rng(1234)
    total_blocks = batch * (s_ctx // block_len) + 64
    k_np = rng.normal(0, 0.25, size=(total_blocks, block_len, d_head)).astype(np.float32)
    v_np = rng.normal(0, 0.25, size=(total_blocks, block_len, d_head)).astype(np.float32)
    shuffled_bt, _ = mod.make_shuffled_block_table(batch, s_ctx, block_len, num_physical_blocks=total_blocks, seed=17)
    w_qkv_np = rng.normal(0, 0.05, size=(H, (q_heads + 2) * d_head)).astype(np.float32)
    w_out_np = rng.normal(0, 0.05, size=(q_heads * d_head, H)).astype(np.float32)
    x_np = rng.normal(0, 0.25, size=(batch, 1, H)).astype(np.float32)

    q_target = x_np[0, 0] @ w_qkv_np[:, :d_head]
    w_out_head0 = w_out_np[:d_head, :]
    mod.inject_omitted_token_needle(
        {"active_blocks_table": shuffled_bt, "K_cache": k_np, "V_cache": v_np},
        target_row=0,
        omitted_pos=omitted_pos,
        block_len=block_len,
        d_head=d_head,
        q_target=q_target,
        w_out_head0=w_out_head0,
    )

    # Gather row 0 prior keys/values [0 .. mcl-2] plus active slot at pos=mcl-1
    phys = shuffled_bt[0]
    k_prior = k_np[phys].reshape(-1, d_head)[: mcl - 1]
    v_prior = v_np[phys].reshape(-1, d_head)[: mcl - 1]
    k_active = (x_np[0, 0] @ w_qkv_np[:, q_heads * d_head : (q_heads + 1) * d_head])[None, :]
    v_active = (x_np[0, 0] @ w_qkv_np[:, (q_heads + 1) * d_head :])[None, :]
    k_full = np.concatenate([k_prior, k_active], axis=0)
    v_full = np.concatenate([v_prior, v_active], axis=0)

    def _proj_head0(keys: np.ndarray, vals: np.ndarray) -> np.ndarray:
        scores = (keys @ q_target) / math.sqrt(d_head)
        scores = scores - np.max(scores)
        probs = np.exp(scores)
        probs = probs / np.sum(probs)
        ctx = probs @ vals
        return ctx @ w_out_head0

    out_with = _proj_head0(k_full, v_full)
    keep = np.ones(len(k_full), dtype=bool)
    keep[omitted_pos] = False
    out_without = _proj_head0(k_full[keep], v_full[keep])

    max_abs_delta = float(np.max(np.abs(out_with - out_without)))
    assert max_abs_delta > 1.0, f"Expected > 1.0 needle sensitivity delta, got {max_abs_delta}"


def test_standalone_inputs_do_not_convert_dtype_during_device_copy():
    """Guard the constructor pattern that crashed before the first paid kernel check.

    This checks the transfer invariant on CPU; actual Neuron round-trips are covered
    by the explicit --smoke-inputs-only device mode.
    """
    trn2_path = NKI_ROOT / "test" / "integration" / "nkilib" / "core" / "attention" / "test_dynamic_fa_boundaries_trn2.py"
    tree = ast.parse(trn2_path.read_text())
    standalone = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run_standalone_trn2")
    factories = {"tensor", "as_tensor", "ones", "zeros", "empty", "full"}
    for call in ast.walk(standalone):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
            continue
        keywords = {kw.arg: kw.value for kw in call.keywords}
        is_factory = (
            isinstance(call.func.value, ast.Name)
            and call.func.value.id == "torch"
            and call.func.attr in factories
        )
        if is_factory:
            device = keywords.get("device")
            assert isinstance(device, ast.Constant) and device.value == "cpu", (
                f"Line {call.lineno}: construct on CPU, then transfer without changing dtype"
            )
        if call.func.attr == "to" and "dtype" in keywords:
            assert not call.args and "device" not in keywords, (
                f"Line {call.lineno}: separate dtype conversion from device transfer"
            )


def test_input_smoke_cannot_satisfy_old_kernel_boundary_gate():
    trn2_path = NKI_ROOT / "test" / "integration" / "nkilib" / "core" / "attention" / "test_dynamic_fa_boundaries_trn2.py"
    spec = importlib.util.spec_from_file_location("trn2_boundaries", trn2_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    with pytest.raises(ValueError, match="cannot substitute"):
        mod.run_standalone_trn2(32768, 8, compare_old=True, smoke_inputs_only=True)


def test_standalone_runtime_bootstraps_collectives_before_backend_import(monkeypatch):
    trn2_path = NKI_ROOT / "test" / "integration" / "nkilib" / "core" / "attention" / "test_dynamic_fa_boundaries_trn2.py"
    spec = importlib.util.spec_from_file_location("trn2_boundaries", trn2_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    for key in ("NEURON_RT_ROOT_COMM_ID", "NEURON_LOGICAL_NC_CONFIG", "NEURON_RT_NUM_CORES"):
        monkeypatch.delenv(key, raising=False)
    mod.configure_standalone_runtime()
    host, port = os.environ["NEURON_RT_ROOT_COMM_ID"].split(":")
    assert host == "127.0.0.1" and 0 < int(port) < 65536
    assert os.environ["NEURON_LOGICAL_NC_CONFIG"] == "2"
    assert os.environ["NEURON_RT_NUM_CORES"] == "1"
    monkeypatch.setenv("NEURON_RT_ROOT_COMM_ID", "127.0.0.1:61234")
    mod.configure_standalone_runtime()
    assert os.environ["NEURON_RT_ROOT_COMM_ID"] == "127.0.0.1:61234"
    tree = ast.parse(trn2_path.read_text())
    standalone = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run_standalone_trn2")
    bootstrap = next(node.lineno for node in ast.walk(standalone) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "configure_standalone_runtime")
    backend_import = next(node.lineno for node in ast.walk(standalone) if isinstance(node, ast.Import) and any(alias.name == "libtorch_neuronx_lite" for alias in node.names))
    assert bootstrap < backend_import


def test_full_projected_4head_bf16_reference_overwrite_control_at_16385():
    """Verify full 4-head 4096-dim BF16 reference sensitivity when slot 16383 is overwritten at mcl=16385."""
    import numpy as np

    trn2_path = NKI_ROOT / "test" / "integration" / "nkilib" / "core" / "attention" / "test_dynamic_fa_boundaries_trn2.py"
    spec = importlib.util.spec_from_file_location("trn2_boundaries", trn2_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)

    def trunc_bf16(x: np.ndarray) -> np.ndarray:
        u = x.astype(np.float32).view(np.uint32)
        u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
        return u.view(np.float32)

    s_ctx, batch, block_len, d_head, q_heads, hidden = 32768, 8, 32, 128, 4, 4096
    rng = np.random.default_rng(1234)
    total_blocks = batch * (s_ctx // block_len) + 64
    k_np = rng.normal(0, 0.25, size=(total_blocks, block_len, d_head)).astype(np.float32)
    v_np = rng.normal(0, 0.25, size=(total_blocks, block_len, d_head)).astype(np.float32)
    bt, _ = mod.make_shuffled_block_table(batch, s_ctx, block_len, num_physical_blocks=total_blocks, seed=17)
    w_qkv = trunc_bf16(rng.normal(0, 0.05, size=(hidden, (q_heads + 2) * d_head)).astype(np.float32))
    w_out = trunc_bf16(rng.normal(0, 0.05, size=(q_heads * d_head, hidden)).astype(np.float32))
    x_bf16 = trunc_bf16(rng.normal(0, 0.25, size=(batch, 1, hidden)).astype(np.float32))[0, 0]

    q_target = x_bf16 @ w_qkv[:, :d_head]
    mod.inject_omitted_token_needle(
        {"active_blocks_table": bt, "K_cache": k_np, "V_cache": v_np},
        target_row=0,
        omitted_pos=16383,
        block_len=block_len,
        d_head=d_head,
        q_target=q_target,
        w_out_head0=w_out[:d_head, :],
    )
    k_bf16 = trunc_bf16(k_np)
    v_bf16 = trunc_bf16(v_np)

    ref_intact = mod.compute_full_projected_bf16_reference_row0(
        x_bf16=x_bf16,
        w_qkv_bf16=w_qkv,
        w_out_bf16=w_out,
        bt_row=bt[0],
        k_bf16=k_bf16,
        v_bf16=v_bf16,
        pos_id=16384,
        q_heads=q_heads,
        d_head=d_head,
        block_len=block_len,
        overwrite_slot=None,
    )
    ref_overwritten = mod.compute_full_projected_bf16_reference_row0(
        x_bf16=x_bf16,
        w_qkv_bf16=w_qkv,
        w_out_bf16=w_out,
        bt_row=bt[0],
        k_bf16=k_bf16,
        v_bf16=v_bf16,
        pos_id=16384,
        q_heads=q_heads,
        d_head=d_head,
        block_len=block_len,
        overwrite_slot=16383,
    )
    assert ref_intact.shape == (hidden,)
    assert float(np.max(np.abs(ref_intact - ref_overwritten))) > 0.5
