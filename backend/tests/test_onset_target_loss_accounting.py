import pytest

from app.onset_target_loss_accounting import _isolated_masses, _raw_target_mass, _target_profile


def test_target_profiles_have_the_documented_isolated_mass() -> None:
    assert sum(value for _, value in _target_profile("hard_3_frame")) == pytest.approx(3.0)
    assert sum(value for _, value in _target_profile("soft_triangular_100ms")) == pytest.approx(10.0)


def test_max_overlap_removes_additive_mass_without_changing_isolated_mass() -> None:
    raw = _raw_target_mass(30, [10, 12], "soft_triangular_100ms")

    assert raw.sum() == pytest.approx(20.0)
    assert _isolated_masses(30, [10, 12], "soft_triangular_100ms") == []
