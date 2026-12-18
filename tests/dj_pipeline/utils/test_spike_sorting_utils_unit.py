"""Unit tests for spike_sorting_utils pure helpers.

Covers analyzer dir resolution and non-numeric property filtering. Tests
target pure functions with no database dependency. Imports from
aeon.dj_pipeline are done inside test methods (not at module level) so pytest
collection does not trigger aeon/dj_pipeline/__init__.py schema activation.
"""

import os

import numpy as np
import pytest
import spikeinterface as si
from spikeinterface.core.testing import check_recordings_equal

pytestmark = pytest.mark.unit


class TestStripNonNumericProperties:
    """strip_non_numeric_properties keeps numeric properties and removes the rest."""

    def _make_recording(self):
        traces = np.zeros((1000, 4), dtype="int16")
        return si.NumpyRecording(traces, sampling_frequency=30000.0)

    def test_keeps_numeric_strips_string(self):
        from aeon.dj_pipeline.utils.spike_sorting_utils import strip_non_numeric_properties

        rec = self._make_recording()
        rec.set_property("myfloat", np.array([1.0, 2.0, 3.0, 4.0]))  # kind 'f' -> keep
        rec.set_property("myint", np.array([0, 1, 0, 1], dtype="int64"))  # kind 'i' -> keep
        rec.set_property("mybool", np.array([True, False, True, False]))  # kind 'b' -> keep
        rec.set_property("mystr", np.array(["a", "b", "c", "d"]))  # kind 'U' -> strip

        strip_non_numeric_properties(rec)

        keys = set(rec.get_property_keys())
        assert "myfloat" in keys
        assert "myint" in keys
        assert "mybool" in keys
        assert "mystr" not in keys

    def test_keeps_uint_property(self):
        from aeon.dj_pipeline.utils.spike_sorting_utils import strip_non_numeric_properties

        rec = self._make_recording()
        rec.set_property("myuint", np.array([1, 2, 3, 4], dtype="uint32"))  # kind 'u' -> keep

        strip_non_numeric_properties(rec)

        assert "myuint" in set(rec.get_property_keys())


class TestForkSafeJobKwargs:
    """fork_safe_job_kwargs caps the worker count to the cgroup allocation, no fork."""

    def test_respects_cpu_affinity(self, monkeypatch):
        from aeon.dj_pipeline.utils.spike_sorting_utils import fork_safe_job_kwargs

        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2, 3}, raising=False)
        assert fork_safe_job_kwargs("30s")["n_jobs"] == 4

    def test_caps_at_max_jobs(self, monkeypatch):
        from aeon.dj_pipeline.utils.spike_sorting_utils import fork_safe_job_kwargs

        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(64)), raising=False)
        assert fork_safe_job_kwargs("30s", max_jobs=8)["n_jobs"] == 8

    @pytest.mark.parametrize(
        ("max_jobs", "expected"),
        [(1, 1), (16, 16), (None, 32), (-1, 32), (0.5, 32), (64, 64)],
        ids=["serial", "lower", "none", "minus_one", "fraction", "above_default"],
    )
    def test_max_jobs_from_paramset(self, monkeypatch, max_jobs, expected):
        from aeon.dj_pipeline.utils.spike_sorting_utils import fork_safe_job_kwargs

        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(64)), raising=False)
        assert fork_safe_job_kwargs("30s", max_jobs=max_jobs)["n_jobs"] == expected

    def test_fallback_to_cpu_count_without_affinity(self, monkeypatch):
        from aeon.dj_pipeline.utils.spike_sorting_utils import fork_safe_job_kwargs

        monkeypatch.delattr(os, "sched_getaffinity", raising=False)
        monkeypatch.setattr(os, "cpu_count", lambda: 6)
        assert fork_safe_job_kwargs("30s")["n_jobs"] == 6

    def test_thread_pool_and_chunk_passthrough(self, monkeypatch):
        from aeon.dj_pipeline.utils.spike_sorting_utils import fork_safe_job_kwargs

        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1}, raising=False)
        kw = fork_safe_job_kwargs("2s")
        assert kw["pool_engine"] == "thread"
        assert kw["max_threads_per_worker"] == 1
        assert kw["chunk_duration"] == "2s"


class TestExtendClock:
    """extend_clock extrapolates a short Clock file at its own tick rate, within limits."""

    def test_long_enough_clock_unchanged(self):
        from aeon.dj_pipeline.utils.spike_sorting_utils import extend_clock

        onix_ts = np.arange(0, 100, 10, dtype=np.uint64)
        assert extend_clock(onix_ts, n_samples=8, max_extrapolation=5, name="Clock_0.bin") is onix_ts

    def test_short_clock_extrapolated_at_tick_rate(self):
        from aeon.dj_pipeline.utils.spike_sorting_utils import extend_clock

        onix_ts = np.arange(0, 100, 10, dtype=np.uint64)  # 10 samples, 10 ticks apart
        extended = extend_clock(onix_ts, n_samples=13, max_extrapolation=5, name="Clock_0.bin")
        np.testing.assert_array_equal(extended, np.arange(0, 130, 10, dtype=np.uint64))

    @pytest.mark.parametrize(
        ("n_clock", "n_samples"),
        [(10, 16), (1, 2)],  # too many missing samples; too few to take a tick rate from
    )
    def test_raises_when_cannot_extrapolate(self, n_clock, n_samples):
        from aeon.dj_pipeline.utils.spike_sorting_utils import extend_clock

        with pytest.raises(ValueError, match="Clock_0.bin: cannot extrapolate"):
            extend_clock(
                np.arange(n_clock, dtype=np.uint64),
                n_samples=n_samples,
                max_extrapolation=5,
                name="Clock_0.bin",
            )


@pytest.fixture
def sorting_paths(tmp_path, monkeypatch):
    """SortingPaths for a task under a fake ceph root, with a scratch root mirroring it."""
    import aeon.dj_pipeline as pipeline
    from aeon.dj_pipeline.utils.spike_sorting_utils import SortingPaths

    ceph_root = tmp_path / "ceph"
    scratch_root = tmp_path / "scratch"
    scratch_root.mkdir()
    monkeypatch.setattr(
        pipeline,
        "repository_config",
        {"ceph_aeon": str(ceph_root), "ceph_aeon_scratch": str(scratch_root)},
    )
    rel = "exp/subject/insertion_1/ephys_blocks/block/shank3/kilosort4_400"
    paths = SortingPaths(ceph_root / rel)
    assert paths.scratch_dir == scratch_root / rel
    return paths


class TestSortingPaths:
    """Tests for the sorting task file layout."""

    def test_layout(self, sorting_paths):
        """Outputs live under task_dir on ceph; the saved recording goes to scratch."""
        task_dir = sorting_paths.task_dir
        assert sorting_paths.recording_pkl == task_dir / "si_recording.pkl"
        assert sorting_paths.recording_save_path == sorting_paths.scratch_dir / "recording"
        assert sorting_paths.sorting_dir == task_dir / "spike_sorting"
        assert sorting_paths.sorting_pkl == task_dir / "spike_sorting" / "si_sorting.pkl"
        assert sorting_paths.analyzer_dir("zarr") == task_dir / "sorting_analyzer.zarr"
        assert sorting_paths.analyzer_dir("binary") == task_dir / "sorting_analyzer"
        assert sorting_paths.curated_analyzer_dir(2, "zarr") == (
            task_dir / "sorting_analyzer_curated_id2.zarr"
        )
        assert sorting_paths.curated_analyzer_dir(2, "binary") == task_dir / "sorting_analyzer_curated_id2"

    @pytest.mark.parametrize(
        ("config", "expected"),
        [
            ({"ceph_aeon": "{tmp}", "ceph_aeon_scratch": "{tmp}/scratch"}, "scratch/task"),
            ({"ceph_aeon": "{tmp}"}, "task"),
            ({"ceph_aeon": "{tmp}", "ceph_aeon_scratch": "{tmp}/missing_scratch"}, "task"),
            ({"ceph_aeon": "{tmp}/elsewhere", "ceph_aeon_scratch": "{tmp}"}, "task"),
        ],
        ids=["mirrors-task-dir", "no-scratch-root", "scratch-root-missing", "task-dir-outside-ceph"],
    )
    def test_scratch_dir(self, tmp_path, monkeypatch, config, expected):
        """scratch_dir mirrors task_dir under the scratch root, else falls back to task_dir."""
        import aeon.dj_pipeline as pipeline
        from aeon.dj_pipeline.utils.spike_sorting_utils import SortingPaths

        (tmp_path / "scratch").mkdir()
        config = {k: v.format(tmp=tmp_path) for k, v in config.items()}
        monkeypatch.setattr(pipeline, "repository_config", config)
        paths = SortingPaths(tmp_path / "task")
        assert paths.scratch_dir == tmp_path / expected

    @pytest.mark.parametrize("name", ["recording.zarr", "recording"])
    def test_find_preprocessed_recording(self, sorting_paths, name):
        """Either save format's folder is found on scratch."""
        recording_path = sorting_paths.scratch_dir / name
        recording_path.mkdir(parents=True)
        assert sorting_paths.find_preprocessed_recording() == recording_path

    @pytest.mark.parametrize(
        ("names", "error", "match"),
        [
            ([], FileNotFoundError, "re-populate"),
            (["recording.zarr", "recording"], ValueError, "several recordings"),
        ],
        ids=["missing", "several"],
    )
    def test_find_preprocessed_recording_raises(self, sorting_paths, names, error, match):
        """Missing recording (e.g. deleted after PostProcessing) or both zarr and binary folder exist."""
        for name in names:
            (sorting_paths.scratch_dir / name).mkdir(parents=True)
        with pytest.raises(error, match=match):
            sorting_paths.find_preprocessed_recording()

    def test_remove_preprocessed_recording(self, sorting_paths):
        """The saved recording is deleted from scratch; ``si_recording.pkl`` on ceph is kept."""
        (sorting_paths.scratch_dir / "recording.zarr" / "traces").mkdir(parents=True)
        sorting_paths.recording_pkl.parent.mkdir(parents=True)
        sorting_paths.recording_pkl.touch()

        removed = sorting_paths.remove_preprocessed_recording()

        assert removed == sorting_paths.scratch_dir / "recording.zarr"
        assert not removed.exists()
        assert sorting_paths.recording_pkl.exists()

    def test_remove_preprocessed_recording_several_raises(self, sorting_paths):
        """Several recordings are left in place for the user to investigate."""
        recordings = [sorting_paths.scratch_dir / name for name in ["recording.zarr", "recording"]]
        for path in recordings:
            path.mkdir(parents=True)
        with pytest.raises(ValueError, match="several recordings"):
            sorting_paths.remove_preprocessed_recording()
        assert all(path.exists() for path in recordings)

    @pytest.mark.parametrize(
        ("present", "expected"),
        [
            (["sorting_analyzer"], "sorting_analyzer"),
            (["sorting_analyzer.zarr"], "sorting_analyzer.zarr"),
            (["sorting_analyzer", "sorting_analyzer.zarr"], "sorting_analyzer"),
        ],
        ids=["binary", "zarr", "both-prefers-binary"],
    )
    def test_find_analyzer(self, sorting_paths, present, expected):
        """find_analyzer finds the binary or zarr analyzer folder, preferring binary."""
        for name in present:
            (sorting_paths.task_dir / name).mkdir(parents=True)
        assert sorting_paths.find_analyzer() == sorting_paths.task_dir / expected

    def test_find_analyzer_raises(self, sorting_paths):
        """Neither analyzer folder exists."""
        with pytest.raises(FileNotFoundError):
            sorting_paths.find_analyzer()

    @pytest.mark.parametrize("save_format", ["zarr", "binary"])
    def test_find_preprocessed_recording_after_save(self, sorting_paths, save_format):
        """A recording saved to ``recording_save_path`` (as PreProcessing does) is found and loads."""
        recording = si.generate_recording(durations=[1.0], num_channels=4, seed=0)
        sorting_paths.scratch_dir.mkdir(parents=True)
        recording.save(format=save_format, folder=sorting_paths.recording_save_path, overwrite=True)

        check_recordings_equal(si.load(sorting_paths.find_preprocessed_recording()), recording)
