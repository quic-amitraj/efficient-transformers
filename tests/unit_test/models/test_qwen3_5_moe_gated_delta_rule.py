# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

import json
from copy import deepcopy

import numpy as np
import pytest
import torch

from QEfficient.transformers.models.qwen3_5.modeling_qwen3_5 import QEffQwen3_5GatedDeltaNet
from QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import QEffQwen3_5MoeGatedDeltaNet

MAX_ABS_DEV_RECURSIVE_VS_ORIGINAL = 1e-4


def _make_tiny_gdn_model(model_type):
    from transformers import AutoConfig, AutoModelForCausalLM

    from QEfficient import QEFFAutoModelForCausalLM

    torch.manual_seed(42)
    config = AutoConfig.for_model(
        model_type,
        hidden_size=32,
        intermediate_size=64,
        vocab_size=64,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        max_position_embeddings=4096,
        attn_implementation="eager",
    )
    hf_model = AutoModelForCausalLM.from_config(config).eval()
    qeff_model = QEFFAutoModelForCausalLM(deepcopy(hf_model), continuous_batching=True, qaic_config={})
    return hf_model, qeff_model


@pytest.mark.parametrize("model_type", ["qwen3_5_text", "qwen3_5_moe_text"])
@pytest.mark.parametrize("cpl", [8, 64, 1024])
def test_gdn_cpl_export_prefill_and_decode_parity(model_type, cpl, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    hf_model, qeff_model = _make_tiny_gdn_model(model_type)
    onnx_path = qeff_model.export(export_dir=tmp_path / "export", prefill_seq_len=cpl, offload_pt_weights=False)
    identity = json.loads((onnx_path.parent / "hashed_export_params.json").read_text())
    assert identity["gdn_export_seq_len"] == cpl
    assert qeff_model.model.model.layers[0].linear_attn.gdn_chunk_size == cpl

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])
    specs = qeff_model.model.get_onnx_retained_state_specs(
        batch_size=2, seq_len=cpl, kv_cache_shape=[2, 2, cpl, 8], continuous_batching=True
    )
    states = specs["past_key_values"]
    ort_inputs = {
        name: tensor.numpy().copy()
        for name, tensor in zip(specs["input_names"], [tensor for layer in states for tensor in layer])
    }
    output_names = [output.name for output in session.get_outputs()]
    all_ids = torch.randint(0, hf_model.config.vocab_size, (1, 2 * cpl + 2))
    offset = 0
    # Unpadded calls isolate the traced GDN scan from padding and slot-reuse behavior.
    for length in (cpl, cpl, 1, 1):
        # Limit the KV context to valid positions; the baseline ORT gather does
        # not implement QAIC's sentinel handling for unused context positions.
        if offset:
            states = [list(layer) for layer in states]
            for index, name in enumerate(("past_key.1", "past_value.1")):
                states[1][index] = torch.nn.functional.pad(states[1][index], (0, 0, 0, length))
                ort_inputs[name] = np.pad(ort_inputs[name], ((0, 0), (0, 0), (0, length), (0, 0)))
        ids = all_ids[:, offset : offset + length]
        positions = torch.arange(offset, offset + length).view(1, 1, length).repeat(4, 1, 1)
        batch_index = torch.tensor([[0]])
        with torch.no_grad():
            expected = hf_model(input_ids=all_ids[:, : offset + length], use_cache=False).logits[:, -1:, :]
            actual = qeff_model.model(
                input_ids=ids, position_ids=positions, past_key_values=states, batch_index=batch_index
            )
        torch.testing.assert_close(actual.logits, expected, atol=2e-4, rtol=2e-4)
        ort_inputs.update(input_ids=ids.numpy(), position_ids=positions.numpy(), batch_index=batch_index.numpy())
        outputs = dict(zip(output_names, session.run(None, ort_inputs)))
        np.testing.assert_allclose(outputs["logits"], expected.numpy(), atol=2e-4, rtol=2e-4)
        states = actual.past_key_values
        for name, state in zip(specs["input_names"], [tensor for layer in states for tensor in layer]):
            ort_inputs[name] = outputs[f"{name}_RetainedState"]
            np.testing.assert_allclose(ort_inputs[name], state.numpy(), atol=2e-4, rtol=2e-4)
        offset += length


@pytest.mark.parametrize("model_type", ["qwen3_5_text", "qwen3_5_moe_text"])
def test_gdn_compile_rejects_stale_prefill_export(model_type, tmp_path, monkeypatch):
    _, qeff_model = _make_tiny_gdn_model(model_type)
    onnx_path = qeff_model.export(export_dir=tmp_path / "export", prefill_seq_len=8, offload_pt_weights=False)
    compile_calls = []
    monkeypatch.setattr(qeff_model, "_compile", lambda **kwargs: compile_calls.append(kwargs) or "qpc")
    assert qeff_model.compile(onnx_path=onnx_path, prefill_seq_len=8, full_batch_size=2) == "qpc"
    assert compile_calls[0]["specializations"][0]["seq_len"] == 8

    identity_path = onnx_path.parent / "hashed_export_params.json"
    identity = json.loads(identity_path.read_text())
    identity["gdn_export_seq_len"] = 64
    identity_path.write_text(json.dumps(identity))
    with pytest.raises(ValueError, match="create a fresh export"):
        qeff_model.compile(onnx_path=onnx_path, prefill_seq_len=8, full_batch_size=2)
    identity_path.unlink()
    with pytest.raises(ValueError, match="create a fresh export"):
        qeff_model.compile(onnx_path=onnx_path, prefill_seq_len=8, full_batch_size=2)
    assert len(compile_calls) == 1


def test_gdn_cpl_change_requires_reload_after_weight_offload(tmp_path):
    _, qeff_model = _make_tiny_gdn_model("qwen3_5_text")
    qeff_model.export(export_dir=tmp_path / "export", prefill_seq_len=8, offload_pt_weights=True)
    assert qeff_model._is_weights_offloaded
    with pytest.raises(ValueError, match="reloading the model and a fresh export"):
        qeff_model.compile(prefill_seq_len=64, full_batch_size=2, qaic_config={"gdn_chunk_size": 64})


def _build_chunk_masks(chunk_size: int, device: torch.device):
    mask_causal = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=device), diagonal=0)
    mask_strict = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=device), diagonal=1)
    eye = torch.eye(chunk_size, dtype=torch.float32, device=device)
    return mask_causal, mask_strict, eye


def _run_chunk_rule(solver: str, chunk_size: int = 8):
    torch.manual_seed(0)
    device = torch.device("cpu")
    batch_size, seq_len, num_heads, k_head_dim, v_head_dim = 2, 11, 3, 4, 4

    # Method only depends on these attrs/helpers; full HF model init is not required for this unit test.
    layer = object.__new__(QEffQwen3_5MoeGatedDeltaNet)
    layer.chunk_gated_delta_solver = solver
    layer.torch_dtype = torch.float32
    layer.head_k_dim = k_head_dim

    query = torch.randn(batch_size, seq_len, num_heads, k_head_dim, dtype=torch.float32, device=device)
    key = torch.randn(batch_size, seq_len, num_heads, k_head_dim, dtype=torch.float32, device=device)
    value = torch.randn(batch_size, seq_len, num_heads, v_head_dim, dtype=torch.float32, device=device)
    g = torch.randn(batch_size, seq_len, num_heads, dtype=torch.float32, device=device) * 0.1
    beta = torch.sigmoid(torch.randn(batch_size, seq_len, num_heads, dtype=torch.float32, device=device))

    position_ids = torch.arange(seq_len, device=device, dtype=torch.long).view(1, 1, seq_len).repeat(1, batch_size, 1)
    position_ids[:, 1, -2:] = -1

    mask_causal, mask_strict, eye = _build_chunk_masks(chunk_size, device)

    output, final_state = layer.torch_chunk_gated_delta_rule_qeff(
        query=query,
        key=key,
        value=value,
        g=g,
        beta=beta,
        position_ids=position_ids,
        chunk_size=chunk_size,
        initial_state=None,
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        mask_causal=mask_causal,
        mask_strict=mask_strict,
        ones_lower=None,
        eye=eye,
    )
    return (
        output,
        final_state,
        (batch_size, seq_len, num_heads, v_head_dim),
        (batch_size, num_heads, k_head_dim, v_head_dim),
    )


def test_torch_chunk_gated_delta_rule_qeff_output_and_state_shapes():
    output, final_state, out_shape, state_shape = _run_chunk_rule("recursive_sns")

    assert output.shape == out_shape
    assert final_state is not None
    assert final_state.shape == state_shape
    assert torch.isfinite(output).all()
    assert torch.isfinite(final_state).all()


def test_torch_chunk_gated_delta_rule_qeff_supports_all_solver_modes():
    for solver in ("forward_sub", "recursive_sns", "scaled_newton_schulz", "original", "factorized", "horner"):
        output, final_state, _, _ = _run_chunk_rule(solver)
        assert torch.isfinite(output).all(), f"non-finite output for solver={solver}"
        assert torch.isfinite(final_state).all(), f"non-finite final_state for solver={solver}"


def test_torch_chunk_gated_delta_rule_qeff_recursive_sns_matches_original_max_abs_dev():
    output_recursive, _, _, _ = _run_chunk_rule("recursive_sns")
    # TODO: It would be better to test directly between original HF vs QEFF instead of making copy of original code snippet within qeff.
    output_original, _, _, _ = _run_chunk_rule("original")

    max_abs_dev = (output_recursive - output_original).abs().max().item()
    assert max_abs_dev <= MAX_ABS_DEV_RECURSIVE_VS_ORIGINAL, (
        f"max abs deviation {max_abs_dev:.6e} exceeded threshold "
        f"{MAX_ABS_DEV_RECURSIVE_VS_ORIGINAL:.6e} for recursive_sns vs original"
    )


def test_torch_chunk_gated_delta_rule_qeff_forward_sub_matches_original():
    output_forward_sub, state_forward_sub, _, _ = _run_chunk_rule("forward_sub")
    output_original, state_original, _, _ = _run_chunk_rule("original")

    torch.testing.assert_close(output_forward_sub, output_original)
    torch.testing.assert_close(state_forward_sub, state_original)


@pytest.mark.parametrize("layer_type", [QEffQwen3_5GatedDeltaNet, QEffQwen3_5MoeGatedDeltaNet])
def test_recurrent_step_head_blocks_match_reference(layer_type):
    torch.manual_seed(1)
    batch_size, seq_len, num_heads, k_head_dim, v_head_dim = 3, 1, 8, 4, 5
    layer = object.__new__(layer_type)

    query = torch.randn(batch_size, seq_len, num_heads, k_head_dim)
    key = torch.randn(batch_size, seq_len, num_heads, k_head_dim)
    value = torch.randn(batch_size, seq_len, num_heads, v_head_dim)
    g = torch.randn(batch_size, seq_len, num_heads) * 0.1
    beta = torch.sigmoid(torch.randn(batch_size, seq_len, num_heads))
    recurrent_state = torch.randn(batch_size, num_heads, k_head_dim, v_head_dim)

    query_reference = query.float().clone()
    key_reference = key.float().clone()
    query_reference *= torch.rsqrt((query_reference * query_reference).sum(dim=-1, keepdim=True) + 1e-6)
    key_reference *= torch.rsqrt((key_reference * key_reference).sum(dim=-1, keepdim=True) + 1e-6)
    query_reference *= 1.0 / (k_head_dim**0.5)
    decayed_state = recurrent_state.float() * g[:, 0].float().exp().unsqueeze(-1).unsqueeze(-1)
    kv_memory = (decayed_state * key_reference[:, 0].unsqueeze(-1)).sum(dim=-2)
    delta = (value[:, 0].float() - kv_memory) * beta[:, 0].float().unsqueeze(-1)
    expected_state = decayed_state + key_reference[:, 0].unsqueeze(-1) * delta.unsqueeze(-2)
    expected_output = (expected_state * query_reference[:, 0].unsqueeze(-1)).sum(dim=-2).unsqueeze(1)

    for gdn_num_head_blocks in (1, 2, 3, 8, 16):
        output, state = layer._recurrent_step_batched(
            query,
            key,
            value,
            g,
            beta,
            recurrent_state,
            gdn_num_head_blocks=gdn_num_head_blocks,
        )
        torch.testing.assert_close(output, expected_output)
        torch.testing.assert_close(state, expected_state)


def test_recurrent_step_rejects_non_decode_sequence():
    layer = object.__new__(QEffQwen3_5MoeGatedDeltaNet)
    query = torch.zeros(1, 2, 1, 2)
    key = torch.zeros_like(query)
    value = torch.zeros_like(query)
    g = torch.zeros(1, 2, 1)
    beta = torch.ones_like(g)
    recurrent_state = torch.zeros(1, 1, 2, 2)

    try:
        layer._recurrent_step_batched(query, key, value, g, beta, recurrent_state)
    except ValueError as error:
        assert "sequence_length == 1" in str(error)
    else:
        raise AssertionError("Expected non-decode recurrence to raise ValueError")
