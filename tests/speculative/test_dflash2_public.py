"""Independent CPU oracles for the public DFlashModel contract.

Run with the candidate checkout installed or on PYTHONPATH:
    CUDA_VISIBLE_DEVICES='' python tests/speculative/test_dflash2_public.py

Checkpoint keys/config come from incoai/Qwen3.8-Flash-Next-DFlash2 revision
a22a1744e85c17364dcc54a6a420af7135d4c7f6. The mathematical reference is the
published contract and https://inco.ai/blog/dflash2/, not implementation code.
"""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from bigrabbit.speculative.dflash_model import DFlashModel


CONFIG = {
    "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "dtype": "float32",
    "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2,
    "num_attention_heads": 6, "num_key_value_heads": 2, "head_dim": 4,
    "vocab_size": 37, "num_target_layers": 4, "rms_norm_eps": 1e-5,
    "hidden_act": "silu", "attention_bias": False, "attention_dropout": 0.0,
    "max_position_embeddings": 64, "sliding_window": 16, "use_sliding_window": True,
    "max_window_layers": 2, "layer_types": ["sliding_attention", "sliding_attention"],
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    "bos_token_id": 0, "eos_token_id": 1, "tie_word_embeddings": False,
    "dflash_config": {"block_size": 8, "mask_token_id": 2, "target_layer_ids": [0, 3],
                      "conv_group_size": 16, "conv_kernel_size": 2,
                      "selector_rank": 4, "selector_top_k": 16},
}


def fixture_weights():
    generator = torch.Generator().manual_seed(2449)

    def random(*shape, scale=0.08):
        return torch.randn(*shape, generator=generator) * scale

    weights = {"fc.weight": random(32, 64), "hidden_norm.weight": 1 + random(32),
               "norm.weight": 1 + random(32),
               "candidate_selector.hidden_projection.weight": random(4, 32, scale=0.2),
               "candidate_selector.predecessor_codebook": random(37, 4, scale=0.35),
               "candidate_selector.successor_codebook": random(37, 4, scale=0.35)}
    for layer in range(2):
        prefix = f"layers.{layer}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            weights[prefix + name + ".weight"] = 1 + random(32)
        for name, shape in (("q_proj", (24, 32)), ("k_proj", (8, 32)),
                            ("v_proj", (8, 32)), ("o_proj", (32, 24))):
            weights[prefix + "self_attn." + name + ".weight"] = random(*shape)
        for name in ("q_norm", "k_norm"):
            weights[prefix + "self_attn." + name + ".weight"] = 1 + random(4)
        for name, shape in (("gate_proj", (48, 32)), ("up_proj", (48, 32)), ("down_proj", (32, 48))):
            weights[prefix + "mlp." + name + ".weight"] = random(*shape)
        for name in ("attention_conv", "mlp_conv"):
            base = random(2, 2, 32, scale=0.05)
            base[:, 0] += 0.8
            base[:, 1] += 0.3
            weights[prefix + name + ".base_kernel"] = base
            weights[prefix + name + ".kernel_projection.weight"] = random(8, 32, scale=0.025)
    return weights


def write_checkpoint(path, weights, config=CONFIG):
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config))
    save_file(weights, str(path / "model.safetensors"), metadata={"format": "pt"})
    return DFlashModel(str(path), dtype=torch.float32, device=torch.device("cpu"))


def norm(x, scale):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + CONFIG["rms_norm_eps"]) * scale


def convolution(x, dynamic, base, stage, starts):
    result = torch.zeros_like(x)
    for row in range(len(x)):
        for offset in range(2):
            if row - offset >= int(starts[row]):
                coefficients = base[stage, offset] + dynamic[row, stage, offset].repeat_interleave(16)
                result[row] += coefficients * x[row - offset]
    return result


def forward_reference(inputs, starts, weights):
    weights = {name: value.double() for name, value in weights.items()}
    x, values = inputs.double(), []
    for layer in range(2):
        prefix = f"layers.{layer}."
        u = norm(x, weights[prefix + "input_layernorm.weight"])
        dynamic = (u @ weights[prefix + "attention_conv.kernel_projection.weight"].T).reshape(-1, 2, 2, 2)
        a0 = convolution(u, dynamic, weights[prefix + "attention_conv.base_kernel"], 0, starts)
        v = (a0 @ weights[prefix + "self_attn.v_proj.weight"].T).reshape(-1, 2, 4)
        values.append(v)
        attended = v.repeat_interleave(3, dim=1).reshape(-1, 24)
        a = attended @ weights[prefix + "self_attn.o_proj.weight"].T
        x = x + convolution(a, dynamic, weights[prefix + "attention_conv.base_kernel"], 1, starts)
        m = norm(x, weights[prefix + "post_attention_layernorm.weight"])
        dynamic = (m @ weights[prefix + "mlp_conv.kernel_projection.weight"].T).reshape(-1, 2, 2, 2)
        m0 = convolution(m, dynamic, weights[prefix + "mlp_conv.base_kernel"], 0, starts)
        gate = m0 @ weights[prefix + "mlp.gate_proj.weight"].T
        up = m0 @ weights[prefix + "mlp.up_proj.weight"].T
        mlp = ((gate * torch.sigmoid(gate)) * up) @ weights[prefix + "mlp.down_proj.weight"].T
        x = x + convolution(mlp, dynamic, weights[prefix + "mlp_conv.base_kernel"], 1, starts)
    return norm(x, weights["norm.weight"]), values


class DFlash2PublicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="dflash2-public-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.directory = Path(cls.temporary.name)
        cls.weights = fixture_weights()
        cls.model = write_checkpoint(cls.directory / "valid", cls.weights)

    def attend(self, layer, q, k, v):
        self.assertIn(layer, (0, 1))
        self.assertEqual(q.shape, (len(q), 6, 4))
        self.assertEqual(k.shape, (len(q), 2, 4))
        self.assertEqual(v.shape, k.shape)
        for tensor in (q, k, v):
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertTrue(bool(torch.isfinite(tensor).all()))
        # Identity attention isolates the new convolutions from attention-policy choices.
        return v.repeat_interleave(3, dim=1)

    def assert_close(self, actual, expected):
        torch.testing.assert_close(actual, expected.to(actual.dtype), rtol=3e-5, atol=3e-6)

    def test_loading_uses_official_codebook_keys_and_rejects_invalid_weights(self):
        self.assertTrue(self.model.is_dflash2)
        missing = dict(self.weights)
        del missing["fc.weight"]
        extra = dict(self.weights, unexpected=torch.zeros(1))
        wrong_shape = dict(self.weights)
        wrong_shape["candidate_selector.successor_codebook"] = torch.zeros(37, 5)
        for name, weights in (("missing", missing), ("extra", extra), ("shape", wrong_shape)):
            with self.subTest(name=name), self.assertRaises(Exception):
                write_checkpoint(self.directory / name, weights)

    def test_forward_matches_dynamic_convolution_reference(self):
        generator = torch.Generator().manual_seed(981)
        inputs = torch.randn(7, 32, generator=generator)
        inputs[5].zero_()
        positions = torch.tensor([4, 5, 8, 9, 10, 0, 2])
        starts = torch.tensor([0, 0, 2, 2, 2, 5, 6])
        expected, expected_values = forward_reference(inputs, starts, self.weights)

        def attend(layer, q, k, v):
            self.assert_close(v, expected_values[layer])
            return self.attend(layer, q, k, v)

        actual = self.model.forward(inputs, positions, attend, request_starts=starts)
        self.assert_close(actual, expected)
        self.assertTrue(torch.equal(actual[5], torch.zeros(32)))
        expected_single, _ = forward_reference(inputs[:4], torch.zeros(4, dtype=torch.long), self.weights)
        self.assert_close(self.model.forward(inputs[:4], positions[:4], self.attend), expected_single)

    def test_packed_requests_equal_independent_requests(self):
        inputs = torch.randn(7, 32, generator=torch.Generator().manual_seed(133))
        inputs[5].zero_()
        positions = torch.tensor([3, 4, 9, 10, 11, 0, 5])
        starts = torch.tensor([0, 0, 2, 2, 2, 5, 6])
        packed = self.model.forward(inputs, positions, self.attend, request_starts=starts)
        separate = torch.cat([self.model.forward(inputs[start:end], positions[start:end], self.attend)
                              for start, end in ((0, 2), (2, 5), (5, 6), (6, 7))])
        self.assert_close(packed, separate)

    def test_context_projection_has_no_convolution(self):
        features = torch.randn(3, 64, generator=torch.Generator().manual_seed(52))
        stored = {}
        self.model.project_context(features, torch.zeros(3, dtype=torch.long),
                                   lambda layer, k, v: stored.update({layer: (k, v)}))
        self.assertEqual(set(stored), {0, 1})
        x = norm(features.double() @ self.weights["fc.weight"].double().T,
                 self.weights["hidden_norm.weight"].double())
        for layer, (k, v) in stored.items():
            prefix = f"layers.{layer}.self_attn."
            expected_v = (x @ self.weights[prefix + "v_proj.weight"].double().T).reshape(3, 2, 4)
            projected_k = (x @ self.weights[prefix + "k_proj.weight"].double().T).reshape(3, 2, 4)
            expected_k = norm(projected_k, self.weights[prefix + "k_norm.weight"].double())
            self.assert_close(k, expected_k)
            self.assert_close(v, expected_v)

    def test_v1_ignores_request_starts(self):
        config = copy.deepcopy(CONFIG)
        config["architectures"] = ["DFlashDraftModel"]
        for key in ("conv_group_size", "conv_kernel_size", "selector_rank", "selector_top_k"):
            del config["dflash_config"][key]
        weights = {name: value for name, value in self.weights.items()
                   if not name.startswith("candidate_selector.") and "_conv." not in name}
        model = write_checkpoint(self.directory / "v1", weights, config)
        self.assertFalse(model.is_dflash2)
        x = torch.randn(4, 32, generator=torch.Generator().manual_seed(9))
        positions = torch.arange(4)
        ordinary = model.forward(x, positions, self.attend)
        packed_hint = model.forward(x, positions, self.attend, request_starts=torch.tensor([0, 0, 2, 2]))
        self.assertTrue(torch.equal(ordinary, packed_hint))

    def test_fp8_conversion_scope_and_persistent_weight_bytes(self):
        from bigrabbit.speculative.dflash_quant import Fp8DraftLinear

        path = str(self.directory / "valid")
        baseline = DFlashModel(path, dtype=torch.bfloat16, device=torch.device("cpu"))
        quantized = DFlashModel(path, dtype=torch.bfloat16, device=torch.device("cpu"), dense_quant="fp8")
        expected = {"fc"}
        for layer in range(2):
            expected.update(f"layers.{layer}.self_attn.{name}" for name in ("q_proj", "k_proj", "v_proj", "o_proj"))
            expected.update(f"layers.{layer}.mlp.{name}" for name in ("gate_proj", "up_proj", "down_proj"))
        converted = {name for name, module in quantized.named_modules() if isinstance(module, Fp8DraftLinear)}
        self.assertEqual(converted, expected)
        self.assertEqual(len(converted), 15)
        self.assertFalse(any(isinstance(module, Fp8DraftLinear) for module in baseline.modules()))
        before, after = baseline.state_dict(), quantized.state_dict()
        matrix_keys = {name + ".weight" for name in expected}
        scale_keys = {name + ".weight_scale" for name in expected}
        self.assertEqual(set(after), set(before) | scale_keys)
        for name, tensor in before.items():
            self.assertEqual(after[name].shape, tensor.shape)
            if name in matrix_keys:
                self.assertEqual(tensor.dtype, torch.bfloat16)
                self.assertEqual(after[name].dtype, torch.float8_e4m3fn)
            else:
                self.assertEqual(after[name].dtype, tensor.dtype)
                self.assertTrue(torch.equal(after[name], tensor), f"Unquantized state changed: {name}")
        for name in expected:
            self.assertEqual(after[name + ".weight_scale"].dtype, torch.float32)
            self.assertEqual(after[name + ".weight_scale"].shape, (before[name + ".weight"].shape[0],))
        before_bytes = sum(value.numel() * value.element_size() for value in before.values())
        after_bytes = sum(value.numel() * value.element_size() for value in after.values())
        self.assertEqual(baseline.weight_bytes, before_bytes)
        self.assertEqual(quantized.weight_bytes, after_bytes)
        expected_saving = sum(before[name].numel() - 4 * before[name].shape[0] for name in matrix_keys)
        self.assertEqual(before_bytes - after_bytes, expected_saving)

    def selector_inputs(self, batch, length):
        generator = torch.Generator().manual_seed(876)
        hidden = torch.randn(batch, length, 32, generator=generator)
        logits = torch.linspace(-0.5, 0.5, 37) + 0.05 * torch.randn(batch, length, 37, generator=generator)
        anchors = torch.arange(batch, dtype=torch.long) * 7 + 1
        return hidden, logits, anchors

    def check_selector(self, result, hidden, logits, anchors, temperatures):
        tokens, candidates, q, confidence = result
        batch, length = hidden.shape[:2]
        self.assertEqual(tokens.shape, (batch, length))
        self.assertEqual(candidates.shape, (batch, length, 16))
        self.assertEqual(confidence.shape, (batch, length))
        self.assertEqual(tokens.dtype, torch.int64)
        self.assertEqual(candidates.dtype, torch.int64)
        self.assertEqual(confidence.dtype, torch.float32)
        if temperatures is None:
            self.assertIsNone(q)
        else:
            self.assertEqual(q.shape, candidates.shape)
            self.assertEqual(q.dtype, torch.float32)
        projection = self.weights["candidate_selector.hidden_projection.weight"].double()
        predecessor = self.weights["candidate_selector.predecessor_codebook"].double()
        successor = self.weights["candidate_selector.successor_codebook"].double()
        for row in range(batch):
            previous = int(anchors[row])
            temperature = 0 if temperatures is None else float(temperatures[row])
            for position in range(length):
                ids = candidates[row, position]
                self.assertEqual(set(ids.tolist()), set(logits[row, position].topk(16).indices.tolist()))
                gate = projection @ hidden[row, position].double()
                scores = logits[row, position, ids].double() + (predecessor[previous] * gate * successor[ids]).sum(-1)
                probabilities = torch.softmax(scores / (temperature or 1), dim=-1)
                token = int(tokens[row, position])
                self.assertIn(token, ids.tolist())
                if temperature == 0:
                    self.assertEqual(token, int(ids[scores.argmax()]))
                    if q is not None:
                        self.assertTrue(torch.equal(q[row, position], (ids == token).float()))
                else:
                    torch.testing.assert_close(q[row, position], probabilities.float(), rtol=2e-5, atol=2e-7)
                torch.testing.assert_close(confidence[row, position], probabilities.max().float(), rtol=2e-5, atol=2e-7)
                previous = token

    def test_greedy_selector_uses_anchor_then_selected_predecessors(self):
        for batch, length in ((1, 1), (3, 7)):
            with self.subTest(batch=batch, length=length):
                inputs = self.selector_inputs(batch, length)
                result = self.model.select(*inputs, None)
                self.check_selector(result, *inputs, None)
                if length == 7:
                    self.assertTrue(bool((result[0] != inputs[1].argmax(-1)).any()), "Fixture did not exercise score correction")

    def test_mixed_temperatures_report_the_actual_conditional_q(self):
        inputs = self.selector_inputs(3, 7)
        temperatures = torch.tensor([0.0, 0.65, 1.3])
        result = self.model.select(*inputs, temperatures, generator=torch.Generator().manual_seed(173))
        self.check_selector(result, *inputs, temperatures)

    def test_generator_reproduces_sampling_and_conditionals(self):
        inputs = self.selector_inputs(3, 7)
        temperatures = torch.ones(3)
        first = self.model.select(*inputs, temperatures, generator=torch.Generator().manual_seed(712))
        second = self.model.select(*inputs, temperatures, generator=torch.Generator().manual_seed(712))
        for left, right in zip(first, second):
            self.assertTrue(torch.equal(left, right))
        self.check_selector(first, *inputs, temperatures)

    def test_sampling_frequencies_follow_corrected_q(self):
        weights = dict(self.weights)
        projection, predecessor, successor = torch.zeros(4, 32), torch.zeros(37, 4), torch.zeros(37, 4)
        projection[0, 0] = 1
        predecessor[7, 0] = 2
        successor[:, 0] = torch.linspace(2, -2, 37)
        weights.update({"candidate_selector.hidden_projection.weight": projection,
                        "candidate_selector.predecessor_codebook": predecessor,
                        "candidate_selector.successor_codebook": successor})
        model = write_checkpoint(self.directory / "sampling", weights)
        batch = 4096
        hidden = torch.zeros(batch, 1, 32)
        hidden[:, :, 0] = 1
        logits = (torch.arange(37) * 0.1).expand(batch, 1, 37).clone()
        tokens, candidates, q, confidence = model.select(
            hidden, logits, torch.full((batch,), 7), torch.full((batch,), 0.7),
            generator=torch.Generator().manual_seed(971),
        )
        ids = logits[0, 0].topk(16).indices
        scores = logits[0, 0, ids].double() + 2 * successor[ids, 0].double()
        expected = torch.zeros(37, dtype=torch.double)
        expected[ids] = torch.softmax(scores / 0.7, dim=-1)
        self.assertTrue(bool((tokens.unsqueeze(-1) == candidates).any(-1).all()))
        torch.testing.assert_close(q, expected[candidates].float(), rtol=2e-5, atol=2e-7)
        torch.testing.assert_close(confidence, torch.full_like(confidence, float(expected.max())), rtol=2e-5, atol=2e-7)
        counts = torch.bincount(tokens.flatten(), minlength=37).double()
        # Six binomial standard deviations catches a different sampler without a fragile random exact count.
        tolerance = 6 * torch.sqrt(batch * expected * (1 - expected)) + 4
        self.assertTrue(bool((torch.abs(counts - batch * expected) <= tolerance).all()),
                        f"Observed counts {counts.tolist()} do not follow corrected q")


if __name__ == "__main__":
    unittest.main()
