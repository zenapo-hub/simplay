import pytest
import torch

from app.repeated_onset_training import repeated_balanced_onset_loss


def test_balancing_emphasizes_repeats_without_increasing_positive_or_background_mass():
    logits = torch.zeros(5, requires_grad=True)
    target = torch.tensor([1., 1., 1., 0., 0.])
    repeats = torch.tensor([True, False, False, False, False])

    repeated_balanced_onset_loss(logits, target, repeats).backward()

    # At zero logits, each negative contributes +0.5 / 5. The original positive
    # weight mass is 30: half belongs to the one repeat, half to two other notes.
    assert logits.grad.tolist() == pytest.approx([-1.5, -.75, -.75, .1, .1])


@pytest.mark.parametrize("target,repeats", [
    ([1., 1., 0.], [False, False, False]),
    ([1., 1., 0.], [True, True, False]),
    ([0., 0., 0.], [False, False, False]),
])
def test_single_group_and_silent_recordings_keep_ordinary_bce(target, repeats):
    logits = torch.tensor([-1., 2., .5], requires_grad=True)
    target = torch.tensor(target)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=torch.tensor(10.))

    actual = repeated_balanced_onset_loss(logits, target, torch.tensor(repeats))

    assert actual.item() == pytest.approx(expected.item())
    assert torch.autograd.grad(actual, logits)[0].tolist() == pytest.approx(torch.autograd.grad(expected, logits)[0].tolist())


@pytest.mark.parametrize("target,repeats", [
    ([.5, 1.], [False, True]),
    ([0., 1.], [True, False]),
])
def test_balancing_rejects_soft_targets_and_repeats_on_background(target, repeats):
    with pytest.raises(ValueError):
        repeated_balanced_onset_loss(torch.zeros(2), torch.tensor(target), torch.tensor(repeats))
