from __future__ import annotations

import math

import numpy as np
import pytest

from ps2_autopilot.spatial_calibration import MovementSample, fit_movement_calibration


def samples(matrix):
    def sample(stick, seconds):
        velocity = np.asarray(matrix) @ np.asarray(stick)
        return MovementSample(stick, tuple(velocity * seconds), seconds)
    training = [sample(stick, 0.5) for stick in ((.6, 0), (-.6, 0), (0, .6), (0, -.6))]
    validation = [sample(stick, 0.75) for stick in ((.4, .4), (-.4, .4))]
    return training, validation


@pytest.mark.parametrize("matrix", [
    ((2., 0.), (0., 1.5)),
    ((0., -2.), (1.5, 0.)),
    ((-1.5, 0.), (0., 2.)),
    ((1., 1.), (-1., 1.)),
])
def test_calibration_recovers_local_transform_and_advises_direction(matrix):
    training, validation = samples(matrix)
    fitted = fit_movement_calibration(training, validation)
    assert np.allclose(fitted.matrix, matrix)
    assert fitted.max_validation_error < 1e-10
    stick = fitted.suggest((1., -2.), magnitude=.55)
    assert math.hypot(*stick) == pytest.approx(.55)
    predicted = np.asarray(matrix) @ stick
    assert predicted[0] > 0
    assert predicted[1] / predicted[0] == pytest.approx(-2.)
    assert fitted.suggest((0., 0.)) == (0., 0.)


def test_repeated_forward_input_does_not_calibrate_two_axes():
    training = [MovementSample((.6, 0.), (.3, 0.), .5)] * 4
    _, validation = samples(((1., 0.), (0., 1.)))
    with pytest.raises(ValueError, match="both stick axes"):
        fit_movement_calibration(training, validation)


def test_singular_world_transform_rejected():
    training, validation = samples(((1., 1.), (0., 0.)))
    with pytest.raises(ValueError, match="singular or ill-conditioned"):
        fit_movement_calibration(training, validation)


@pytest.mark.parametrize("failure", ["camera_turn", "blocked", "bad_training"])
def test_inconsistent_movement_samples_are_rejected(failure):
    training, validation = samples(((1., 0.), (0., 1.)))
    if failure == "camera_turn":
        validation[0] = MovementSample((.4, .4), (-.3, .3), .75)
    elif failure == "blocked":
        validation[0] = MovementSample((.4, .4), (0., 0.), .75)
    else:
        training[0] = MovementSample((.6, 0.), (.0, .3), .5)
    with pytest.raises(ValueError):
        fit_movement_calibration(training, validation)


def test_invalid_samples_and_reused_validation_rejected():
    training, validation = samples(((1., 0.), (0., 1.)))
    with pytest.raises(ValueError, match="independent"):
        fit_movement_calibration(training, training[:2])
    validation[0] = MovementSample((float("nan"), .4), (.3, .3), .75)
    with pytest.raises(ValueError, match="invalid movement interval"):
        fit_movement_calibration(training, validation)


def test_advisory_stick_rejects_invalid_request():
    training, validation = samples(((1., 0.), (0., 1.)))
    fitted = fit_movement_calibration(training, validation)
    with pytest.raises(ValueError):
        fitted.suggest((1., 0.), magnitude=1.5)
    with pytest.raises(ValueError):
        fitted.suggest((float("inf"), 0.))
