"""Unit tests for the preprocessing pipelines in utils/ephys_preprocessing."""

import numpy as np
import pandas as pd
import pytest
import spikeinterface.full as si

from aeon.dj_pipeline.utils.ephys_preprocessing import (
    insert_bad_channels_into_pipeline,
    resolve_preprocessing_pipeline,
)

pytestmark = pytest.mark.unit


def _split_and_preprocess(rec, pipeline_before, pipeline_after, group_channel_ids):
    """Mirror PreProcessing.make_compute: before-stage, select group channels, after-stage."""
    rec = si.apply_preprocessing_pipeline(rec, pipeline_before)
    rec = rec.select_channels(group_channel_ids)
    return si.apply_preprocessing_pipeline(rec, pipeline_after)


def test_default_pipeline_matches_original_recipe():
    """Without si_pipeline, aeon_default is used: same traces as the old hard-coded recipe."""
    pipeline_before, pipeline_after = resolve_preprocessing_pipeline({})
    default = resolve_preprocessing_pipeline({"si_pipeline": "aeon_default"})
    assert (pipeline_before, pipeline_after) == default
    assert pipeline_before == {}

    rec = si.generate_recording(num_channels=8, durations=[1.0], seed=0)
    original = si.common_reference(si.bandpass_filter(rec, freq_min=300, freq_max=6000), operator="median")
    np.testing.assert_array_equal(
        si.apply_preprocessing_pipeline(rec, pipeline_after).get_traces(), original.get_traces()
    )


def test_staged_pipeline_applies_before_and_after_selection():
    """before_channel_selection runs on full recording, after_channel_selection on group's channels."""
    pipeline_before, pipeline_after = resolve_preprocessing_pipeline(
        {
            "si_pipeline": {
                "before_channel_selection": {"common_reference": {"operator": "median"}},
                "after_channel_selection": {"bandpass_filter": {"freq_min": 300, "freq_max": 6000}},
            }
        }
    )

    rec = si.generate_recording(num_channels=8, durations=[1.0], seed=0)
    group_channel_ids = rec.channel_ids[:3]

    expected_recording = si.bandpass_filter(
        si.common_reference(rec, operator="median").select_channels(group_channel_ids),
        freq_min=300,
        freq_max=6000,
    )
    pp_recording = _split_and_preprocess(rec, pipeline_before, pipeline_after, group_channel_ids)
    np.testing.assert_array_equal(pp_recording.get_traces(), expected_recording.get_traces())


@pytest.mark.parametrize(
    ("si_pipeline", "expected_before", "expected_after"),
    [
        (
            {"before_channel_selection": {"common_reference": {"operator": "median"}}},
            {"common_reference": {"operator": "median"}},
            {},
        ),
        (
            {"after_channel_selection": {"bandpass_filter": {"freq_min": 300, "freq_max": 6000}}},
            {},
            {"bandpass_filter": {"freq_min": 300, "freq_max": 6000}},
        ),
        # Legacy flat dict: every step runs after splitting.
        (
            {"bandpass_filter": {"freq_min": 300, "freq_max": 6000}},
            {},
            {"bandpass_filter": {"freq_min": 300, "freq_max": 6000}},
        ),
    ],
    ids=["before_only", "after_only", "legacy_flat"],
)
def test_partial_and_legacy_pipelines(si_pipeline, expected_before, expected_after):
    """Tests that user input gets resolved as expected for partial and legacy pipelines."""
    assert resolve_preprocessing_pipeline({"si_pipeline": si_pipeline}) == (expected_before, expected_after)


@pytest.mark.parametrize(
    ("preprocessing_params", "error", "match"),
    [
        ({"si_pipline": "aeon_default"}, ValueError, "si_pipline"),
        ({"si_pipeline": "aeon_defualt"}, ValueError, "aeon_defualt"),
        ({"si_pipeline": ["bandpass_filter"]}, TypeError, "registered name or a pipeline dict"),
        ({"si_pipeline": {"before_channel_selection": {"not_a_step": {}}}}, TypeError, "not_a_step"),
    ],
)
def test_invalid_preprocessing_params_raise(preprocessing_params, error, match):
    """Typos in the section or the name, and a value that's neither name nor dict, raise."""
    with pytest.raises(error, match=match):
        resolve_preprocessing_pipeline(preprocessing_params)


BAD_CHANNEL_STEPS = ["detect_and_remove_bad_channels", "detect_and_interpolate_bad_channels"]


@pytest.mark.parametrize("step", BAD_CHANNEL_STEPS)
def test_insert_bad_channels_fills_bad_channel_step(step):
    """Both SpikeInterface bad-channel steps receive the bad channel ids; other steps are untouched."""
    pipeline = {"bandpass_filter": {"freq_min": 300, "freq_max": 6000}, step: {}}
    bad_channel_ids = np.array(["1", "3"])

    new_pipeline = insert_bad_channels_into_pipeline(pipeline, bad_channel_ids)

    np.testing.assert_array_equal(new_pipeline[step]["bad_channel_ids"], bad_channel_ids)
    assert new_pipeline["bandpass_filter"] == {"freq_min": 300, "freq_max": 6000}
    assert list(new_pipeline) == list(pipeline)


@pytest.mark.parametrize(
    "pipeline",
    [
        {},
        {"bandpass_filter": {"freq_min": 300}, "common_reference": {"operator": "median"}},
    ],
    ids=["empty", "no_bad_channel_step"],
)
def test_insert_bad_channels_without_bad_channel_step_is_unchanged(pipeline):
    """Pipelines with no bad-channel step come back unchanged."""
    assert insert_bad_channels_into_pipeline(pipeline, np.array(["1"])) == pipeline


@pytest.mark.parametrize("step", BAD_CHANNEL_STEPS)
def test_insert_bad_channels_does_not_mutate_input(step):
    """Resolved pipelines come from the shared registry, so the input must not be modified."""
    pipeline = {step: {}}
    insert_bad_channels_into_pipeline(pipeline, np.array(["1"]))
    assert pipeline == {step: {}}


@pytest.mark.parametrize("step", BAD_CHANNEL_STEPS)
def test_insert_bad_channels_keeps_other_kwargs(step):
    """Other step kwargs survive."""
    pipeline = {step: {"method": "std"}}
    new_pipeline = insert_bad_channels_into_pipeline(pipeline, np.array(["1"]))
    assert new_pipeline[step]["method"] == "std"
    np.testing.assert_array_equal(new_pipeline[step]["bad_channel_ids"], ["1"])


def _preprocess_like_make_compute(rec, electrodes_df, pipeline_before, pipeline_after):
    """Mirror the channel/bad-channel handling of PreProcessing.make_compute."""
    electrode_group_ids = rec.channel_ids[electrodes_df.channel_idx]

    bad_channel_ids = electrode_group_ids[electrodes_df.is_bad_channel.to_numpy(dtype=bool)]
    pipeline_before = insert_bad_channels_into_pipeline(pipeline_before, bad_channel_ids)
    pipeline_after = insert_bad_channels_into_pipeline(pipeline_after, bad_channel_ids)

    rec = si.apply_preprocessing_pipeline(rec, pipeline_before)
    kept_channel_ids = [c for c in electrode_group_ids if c in rec.channel_ids]
    rec = rec.select_channels(kept_channel_ids)
    return si.apply_preprocessing_pipeline(rec, pipeline_after)


@pytest.fixture
def recording_and_electrodes():
    """An 8-channel recording, a 5-channel electrode group, and two of the group flagged bad."""
    rec = si.generate_recording(num_channels=8, durations=[1.0], seed=0)
    electrodes_df = pd.DataFrame(
        {
            "channel_idx": [1, 2, 3, 5, 6],
            # DataJoint stores `bool` as tinyint and fetches it as int64, not bool.
            "is_bad_channel": np.array([0, 1, 0, 1, 0], dtype=np.int64),
        }
    )
    group_ids = rec.channel_ids[[1, 2, 3, 5, 6]]
    bad_ids = rec.channel_ids[[2, 5]]
    good_ids = rec.channel_ids[[1, 3, 6]]
    return rec, electrodes_df, group_ids, bad_ids, good_ids


@pytest.mark.parametrize("stage", ["before_channel_selection", "after_channel_selection"])
def test_is_bad_channel_removes_flagged_channels(recording_and_electrodes, stage):
    """Flagged electrodes are dropped from the group, whichever stage the remove step is in."""
    rec, electrodes_df, _, _, good_ids = recording_and_electrodes
    si_pipeline = {stage: {"detect_and_remove_bad_channels": {}}}
    pipeline_before, pipeline_after = resolve_preprocessing_pipeline({"si_pipeline": si_pipeline})

    pp_rec = _preprocess_like_make_compute(rec, electrodes_df, pipeline_before, pipeline_after)

    np.testing.assert_array_equal(pp_rec.channel_ids, good_ids)
    np.testing.assert_array_equal(pp_rec.get_traces(), rec.select_channels(good_ids).get_traces())


@pytest.mark.parametrize("stage", ["before_channel_selection", "after_channel_selection"])
def test_is_bad_channel_interpolates_flagged_channels(recording_and_electrodes, stage):
    """Flagged electrodes are interpolated: same channels, bad traces changed, good traces untouched."""
    rec, electrodes_df, group_ids, bad_ids, good_ids = recording_and_electrodes
    si_pipeline = {stage: {"detect_and_interpolate_bad_channels": {}}}
    pipeline_before, pipeline_after = resolve_preprocessing_pipeline({"si_pipeline": si_pipeline})

    pp_rec = _preprocess_like_make_compute(rec, electrodes_df, pipeline_before, pipeline_after)

    if stage == "before_channel_selection":
        expected = si.interpolate_bad_channels(rec, bad_channel_ids=bad_ids).select_channels(group_ids)
    else:
        expected = si.interpolate_bad_channels(rec.select_channels(group_ids), bad_channel_ids=bad_ids)

    np.testing.assert_array_equal(pp_rec.channel_ids, group_ids)
    np.testing.assert_array_equal(pp_rec.get_traces(), expected.get_traces())
    assert not np.array_equal(pp_rec.get_traces(channel_ids=bad_ids), rec.get_traces(channel_ids=bad_ids))
    np.testing.assert_array_equal(
        pp_rec.get_traces(channel_ids=good_ids), rec.get_traces(channel_ids=good_ids)
    )


@pytest.mark.parametrize("step", BAD_CHANNEL_STEPS)
def test_no_flagged_channels_disables_detection(recording_and_electrodes, step):
    """With no electrode flagged, an empty id list is passed, so SpikeInterface detects nothing.

    SpikeInterface only runs its own detection when bad_channel_ids is None. Including a
    bad-channel step therefore never auto-detects: bad channels are defined globally only.
    """
    rec, electrodes_df, group_ids, _, _ = recording_and_electrodes
    electrodes_df = electrodes_df.assign(is_bad_channel=np.int64(0))
    si_pipeline = {"after_channel_selection": {step: {}}}
    pipeline_before, pipeline_after = resolve_preprocessing_pipeline({"si_pipeline": si_pipeline})

    pp_rec = _preprocess_like_make_compute(rec, electrodes_df, pipeline_before, pipeline_after)

    np.testing.assert_array_equal(pp_rec.channel_ids, group_ids)
    np.testing.assert_array_equal(pp_rec.get_traces(), rec.select_channels(group_ids).get_traces())
