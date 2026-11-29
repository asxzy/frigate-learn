"""Unit tests: L2-SP numerical correctness, selection rules and memory strategy."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from new_training.losses.l2_sp import L2SP, L2SPSelectionError  # noqa: E402


class TinyNet(nn.Module):
    """Deterministic 2-layer module with a buffer, for hand-computed checks."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(2, 2, bias=True)
        self.fc2 = nn.Linear(2, 1, bias=True)
        self.register_buffer("scale", torch.tensor([3.0, 4.0]))
        with torch.no_grad():
            self.fc1.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
            self.fc1.bias.copy_(torch.tensor([0.5, -0.5]))
            self.fc2.weight.copy_(torch.tensor([[1.0, 1.0]]))
            self.fc2.bias.copy_(torch.tensor([0.25]))

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class TestNumericalCorrectness:
    def test_matches_hand_computed_value(self):
        """theta=[1,2,3,4,0.5,-0.5,1,1,0.25]; theta0=0 -> (w/2)*sum(theta^2)."""
        model = TinyNet()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        reference = {
            name: torch.zeros_like(parameter)
            for name, parameter in model.named_parameters()
        }
        with torch.no_grad():
            model.fc1.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
            model.fc1.bias.copy_(torch.tensor([0.5, -0.5]))
            model.fc2.weight.copy_(torch.tensor([[1.0, 1.0]]))
            model.fc2.bias.copy_(torch.tensor([0.25]))

        weight = 2.0
        penalty = L2SP(model, weight=weight, reference=reference)
        expected_squares = (
            1.0**2 + 2.0**2 + 3.0**2 + 4.0**2
            + 0.5**2 + (-0.5) ** 2
            + 1.0**2 + 1.0**2
            + 0.25**2
        )
        expected = 0.5 * weight * expected_squares
        assert expected_squares == pytest.approx(32.5625)
        assert float(penalty.value(model)) == pytest.approx(expected, rel=1e-6)

    def test_matches_hand_computed_nonzero_reference(self):
        """theta=[2,3], theta0=[1,1] -> diff^2 = 1+4 = 5."""
        model = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[1.0, 1.0]]))
        reference = {"weight": torch.tensor([[1.0, 1.0]])}
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[2.0, 3.0]]))
        penalty = L2SP(model, weight=0.5, reference=reference)
        assert float(penalty.value(model)) == pytest.approx(0.5 * 0.5 * 5.0, rel=1e-6)

    def test_zero_at_reference(self):
        model = TinyNet()
        penalty = L2SP(model, weight=1e-3)
        assert float(penalty.value(model)) == pytest.approx(0.0, abs=1e-12)

    def test_scales_linearly_with_weight(self):
        model = TinyNet()
        reference = {
            name: torch.zeros_like(parameter)
            for name, parameter in model.named_parameters()
        }
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(0.1)
        first = float(L2SP(model, weight=1.0, reference=reference).value(model))
        second = float(L2SP(model, weight=3.0, reference=reference).value(model))
        assert second == pytest.approx(3.0 * first, rel=1e-6)

    def test_gradient_is_weight_times_difference(self):
        """d/dtheta [(w/2)||theta-theta0||^2] = w*(theta-theta0)."""
        model = nn.Linear(2, 1, bias=False)
        reference = {"weight": torch.tensor([[1.0, 1.0]])}
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[3.0, 4.0]]))
        weight = 0.25
        penalty = L2SP(model, weight=weight, reference=reference)
        penalty.value(model).backward()
        expected = weight * torch.tensor([[2.0, 3.0]])
        assert torch.allclose(model.weight.grad, expected, atol=1e-6)


class TestSelectionRules:
    def test_buffers_excluded(self):
        """Changing a buffer must not change the penalty at all."""
        model = TinyNet()
        reference = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }
        penalty = L2SP(model, weight=1.0, reference=reference)
        before = float(penalty.value(model))
        with torch.no_grad():
            model.scale.add_(100.0)
        after = float(penalty.value(model))
        assert after == before
        assert "scale" not in penalty.reference_names

    def test_buffers_are_not_in_the_reference(self):
        model = TinyNet()
        penalty = L2SP(model, weight=1.0)
        assert "scale" not in penalty.reference_names
        parameter_names = {name for name, _ in model.named_parameters()}
        assert set(penalty.reference_names) == parameter_names

    def test_frozen_parameters_excluded_by_default(self):
        model = TinyNet()
        model.fc1.weight.requires_grad_(False)
        penalty = L2SP(model, weight=1.0)
        assert "fc1.weight" not in penalty.reference_names
        assert "fc2.weight" in penalty.reference_names

    def test_include_frozen_option_adds_them(self):
        model = TinyNet()
        model.fc1.weight.requires_grad_(False)
        penalty = L2SP(model, weight=1.0, include_frozen=True)
        assert "fc1.weight" in penalty.reference_names

    def test_frozen_parameter_value_does_not_affect_default_penalty(self):
        model = TinyNet()
        reference = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }
        model.fc1.weight.requires_grad_(False)
        penalty = L2SP(model, weight=1.0, reference=reference)
        before = float(penalty.value(model))
        with torch.no_grad():
            model.fc1.weight.add_(50.0)
        assert float(penalty.value(model)) == before

    def test_correspondence_is_by_name_not_order(self):
        """A model whose parameter order differs must still match by name."""
        model = TinyNet()
        reference = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }
        reordered = dict(reversed(list(reference.items())))
        penalty = L2SP(model, weight=1.0, reference=reordered)
        assert float(penalty.value(model)) == pytest.approx(0.0, abs=1e-12)

    def test_include_regex_narrows_selection(self):
        model = TinyNet()
        penalty = L2SP(model, weight=1.0, include=r"^fc1\.")
        assert set(penalty.reference_names) == {"fc1.weight", "fc1.bias"}

    def test_exclude_regex_removes_parameters(self):
        model = TinyNet()
        penalty = L2SP(model, weight=1.0, exclude=r"bias$")
        assert all(not name.endswith("bias") for name in penalty.reference_names)

    def test_shape_mismatch_raises(self):
        model = TinyNet()
        reference = {"fc1.weight": torch.zeros(3, 3)}
        with pytest.raises(L2SPSelectionError, match="shape"):
            L2SP(model, weight=1.0, reference=reference)

    def test_reference_for_absent_parameter_raises(self):
        model = TinyNet()
        reference = {"does.not.exist": torch.zeros(1)}
        with pytest.raises(L2SPSelectionError, match="does not"):
            L2SP(model, weight=1.0, reference=reference)

    def test_empty_selection_raises(self):
        model = TinyNet()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        with pytest.raises(L2SPSelectionError, match="no parameters selected"):
            L2SP(model, weight=1.0)

    def test_negative_weight_rejected(self):
        with pytest.raises(ValueError, match="weight must be >= 0"):
            L2SP(TinyNet(), weight=-1.0)

    def test_invalid_reference_device_rejected(self):
        with pytest.raises(ValueError, match="reference_device"):
            L2SP(TinyNet(), weight=1.0, reference_device="tpu")

    def test_disappeared_parameter_raises_on_value(self):
        model = TinyNet()
        penalty = L2SP(model, weight=1.0)
        model.fc2 = nn.Identity()
        with pytest.raises(L2SPSelectionError, match="disappeared"):
            penalty.value(model)


class TestMemoryStrategy:
    def test_cpu_reference_is_on_cpu(self):
        model = TinyNet()
        penalty = L2SP(model, weight=1.0, reference_device="cpu")
        assert all(tensor.device.type == "cpu" for tensor in penalty._reference.values())

    def test_device_reference_follows_the_model(self):
        model = TinyNet()
        penalty = L2SP(model, weight=1.0, reference_device="device")
        assert all(
            tensor.device.type == model.fc1.weight.device.type
            for tensor in penalty._reference.values()
        )

    def test_both_strategies_agree(self):
        model = TinyNet()
        reference = {
            name: torch.zeros_like(parameter)
            for name, parameter in model.named_parameters()
        }
        cpu_value = float(L2SP(model, weight=1.0, reference=reference).value(model))
        device_value = float(
            L2SP(model, weight=1.0, reference=reference, reference_device="device").value(
                model
            )
        )
        assert cpu_value == pytest.approx(device_value, rel=1e-6)

    def test_reference_is_a_copy_not_an_alias(self):
        model = TinyNet()
        penalty = L2SP(model, weight=1.0)
        with torch.no_grad():
            model.fc1.weight.add_(10.0)
        assert not torch.equal(
            penalty.reference_tensor("fc1.weight"), model.fc1.weight.detach().cpu()
        )

    def test_describe_reports_parameter_count(self):
        model = TinyNet()
        described = L2SP(model, weight=1e-4).describe()
        assert described["parameters"] == len(list(model.parameters()))
        assert described["weight"] == 1e-4


class TestCallInterface:
    def test_call_reads_student_from_context(self):
        from types import SimpleNamespace

        model = TinyNet()
        penalty = L2SP(model, weight=1.0)
        context = SimpleNamespace(student=SimpleNamespace(model=model))
        value, components = penalty(context)
        assert float(value) == pytest.approx(0.0, abs=1e-12)
        assert "l2_sp" in components
        assert not components["l2_sp"].requires_grad

    def test_missing_student_raises(self):
        from types import SimpleNamespace

        penalty = L2SP(TinyNet(), weight=1.0)
        with pytest.raises(L2SPSelectionError, match="needs a model"):
            penalty(SimpleNamespace(student=None))
