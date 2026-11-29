"""L2-SP parameter selection, reachable from YAML.

The measurement behind this: on the real 50-epoch `v022s` run, the *shared*
hidden convs of the classification branch (`model.22.cv3.*.0`, `.1`) drifted by
8.2x and 9.1x their pretrained norm, while the per-class projection rows
(`model.22.cv3.*.2`) drifted by only 0.64x. A class whose output row is frozen —
because it has no training support — is still destroyed, because the features
feeding that row are shared with the classes that do train and are re-purposed.
Freezing the row is not enough; the features must stay near where they started.

`L2SP` already accepted `include`/`exclude` regexes, but the config layer never
passed them through, so the targeted form of the penalty was unreachable from
YAML. These tests pin the plumbing.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from new_training.config import ConfigError, L2SpConfig  # noqa: E402


class _Block(torch.nn.Module):
    def __init__(self, width: int = 4) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(width, width, 1)
        self.proj = torch.nn.Linear(width, 2)


class _Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cv3_0 = _Block()
        self.cv3_2 = _Block()
        self.backbone = _Block()


class TestSelectionRegexes:
    def _l2(self, **kwargs):
        from new_training.losses.l2_sp import L2SP

        return L2SP(_Model(), **kwargs)

    def test_include_narrows_to_matching_parameters(self):
        l2 = self._l2(weight=1e-3, include=r"cv3_0\.")
        assert l2.parameter_names
        assert all(name.startswith("cv3_0.") for name in l2.parameter_names)

    def test_exclude_removes_matching_parameters(self):
        l2 = self._l2(weight=1e-3, exclude=r"backbone\.")
        assert l2.parameter_names
        assert not any(name.startswith("backbone.") for name in l2.parameter_names)

    def test_no_selection_covers_everything_trainable(self):
        l2 = self._l2(weight=1e-3)
        assert len(l2.parameter_names) > 3

    def test_include_that_matches_nothing_is_refused(self):
        from new_training.losses.l2_sp import L2SPSelectionError

        with pytest.raises(L2SPSelectionError):
            self._l2(weight=1e-3, include=r"does_not_exist\.")


class TestConfigExposesTheSelection:
    def test_defaults_are_unselected(self):
        config = L2SpConfig()
        assert config.include is None
        assert config.exclude is None

    def test_the_fields_are_accepted(self):
        config = L2SpConfig(weight=1e-2, include=r"model\.22\.cv3\.\d+\.[01]\.")
        assert config.include == r"model\.22\.cv3\.\d+\.[01]\."

    def test_an_invalid_regex_is_refused_at_validation(self):
        with pytest.raises(ConfigError, match="not a valid regex"):
            L2SpConfig(include="[unclosed").validate()

    def test_a_valid_regex_passes_validation(self):
        L2SpConfig(include=r"model\.22\.cv3\.\d+\.[01]\.").validate()

    def test_the_yaml_block_is_parsed(self):
        from new_training.config import NewTrainingSettings

        settings = NewTrainingSettings()
        assert settings.l2_sp.include is None


class TestCompositePassesSelectionThrough:
    def test_build_forwards_include_and_exclude(self):
        from types import SimpleNamespace

        from new_training.losses.composite import CompositeLoss

        class Student:
            def __init__(self, model):
                self.model = model

        model = _Model()
        student = Student(model)
        detection = SimpleNamespace(
            class_mask=None,
            criterion=None,
            sample_support=lambda *a, **k: None,
        )
        config = SimpleNamespace(
            enabled=True, weight=1e-2, include=r"cv3_0\.", exclude=r"proj\."
        )
        loss = CompositeLoss.build(
            detection,
            student=student,
            distillation_config=SimpleNamespace(enabled=False),
            l2_sp_config=config,
            fn_config=None,
            teacher_available=False,
        )
        assert loss.l2_sp is not None
        assert loss.l2_sp.parameter_names
        assert all(name.startswith("cv3_0.") for name in loss.l2_sp.parameter_names)
        assert not any("proj" in name for name in loss.l2_sp.parameter_names)
