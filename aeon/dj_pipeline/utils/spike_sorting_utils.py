"""Helpers for the spike sorting pipeline: the task file layout and its intermediates."""

import importlib.util
import os
import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path

import datajoint as dj
import numpy as np

import aeon.dj_pipeline as _pipeline

logger = dj.logger


MAX_FORK_SAFE_JOBS = 32  # default cap on SpikeInterface workers


def fork_safe_job_kwargs(chunk_duration: str, max_jobs: int | None = MAX_FORK_SAFE_JOBS) -> dict:
    """SpikeInterface job_kwargs that avoid the SLURM fork/oversubscription hang.

    Uses a thread pool (no fork) and a worker count taken from the cgroup CPU
    allocation (``os.sched_getaffinity``), capped at ``max_jobs`` -- rather than
    ``n_jobs=-1``, which SpikeInterface resolves against ``os.cpu_count()`` (every
    core on the node, not the allocation) and then thrashes or fork-deadlocks.

    ``max_jobs`` may come from a paramset's ``n_jobs``; anything other than a
    positive int, e.g. ``-1`` or ``None``, falls back to ``MAX_FORK_SAFE_JOBS``.
    """
    # Check if OS can access `sched_getaffinity`` method
    sched_affinity = getattr(os, "sched_getaffinity", None)
    n_jobs = len(sched_affinity(0)) if sched_affinity else (os.cpu_count() or 1)
    if not isinstance(max_jobs, int) or max_jobs < 1:
        max_jobs = MAX_FORK_SAFE_JOBS
    return {
        "n_jobs": max(1, min(max_jobs, n_jobs)),
        "pool_engine": "thread",
        "max_threads_per_worker": 1,
        "chunk_duration": chunk_duration,
    }


def extend_clock(onix_ts: np.ndarray, n_samples: int, max_extrapolation: int, name: str) -> np.ndarray:
    """Return ONIX clock times covering ``n_samples`` AmplifierData samples.

    A Clock file longer than its AmplifierData file is returned as is: sample k still
    sits at Clock[k]. A short one is extrapolated linearly at the tick rate of its last
    ``max_extrapolation`` samples, over at most that many samples. Either mismatch
    (a file lost its tail, e.g. in a copying error) is logged under ``name``.

    Raises:
        ValueError: If more than ``max_extrapolation`` samples are missing, or the
            clock has fewer than 2 samples to take a tick rate from.
    """
    n_missing = n_samples - len(onix_ts)
    if n_missing < 0:
        logger.warning(
            f"{name}: AmplifierData file is {-n_missing} samples shorter than its Clock file; "
            f"its chunk ends early."
        )
    if n_missing <= 0:
        return onix_ts
    if n_missing > max_extrapolation or len(onix_ts) < 2:
        raise ValueError(
            f"{name}: cannot extrapolate a {len(onix_ts)}-sample clock over {n_missing} missing "
            f"samples (at most {max_extrapolation})."
        )
    logger.warning(
        f"{name}: Clock file is {n_missing} samples shorter than its AmplifierData file; "
        f"extrapolating the clock over them."
    )
    tail = onix_ts[-max_extrapolation:]
    ticks_per_sample = (float(tail[-1]) - float(tail[0])) / (len(tail) - 1)
    extra = np.round(ticks_per_sample * np.arange(1, n_missing + 1)).astype(np.uint64)
    return np.concatenate([onix_ts, tail[-1] + extra])


@dataclass(frozen=True)
class SortingPaths:
    """Where the files of one sorting task (block x electrode group x paramset) live.

    Everything is under ``task_dir`` in the backed-up ``ceph_aeon`` store (``/ceph/aeon``)
    except the large preprocessed recording, which goes to the mirror of ``task_dir``
    under the non-backed-up ``ceph_aeon_scratch`` root (``/ceph/scratch``; see
    ``scratch_dir``)::

        <task_dir>/si_recording.pkl            PreProcessing: the recording recipe
        <scratch_dir>/recording[.zarr]         PreProcessing: the saved recording,
                                               deleted after PostProcessing
        <task_dir>/spike_sorting/              SpikeSorting, incl. si_sorting.pkl
        <task_dir>/sorting_analyzer[.zarr]     PostProcessing
        <task_dir>/sorting_analyzer_curated_id<N>[.zarr]
                                               ManualCuration (official curation N)

    Build it with ``spike_sorting.PreProcessing.paths(key)`` for a populated task, or
    from ``SortingTask.infer_output_dir(key)`` before PreProcessing has run.

    Attributes:
        task_dir: Absolute path of the task's directory under ``ceph_aeon``, i.e. the sorting root
            joined with ``PreProcessing.sorting_output_dir``.
    """

    task_dir: Path

    @property
    def recording_pkl(self) -> Path:
        """Pickled recording recipe (raw files + preprocessing steps); kept under ``ceph_aeon``."""
        return self.task_dir / "si_recording.pkl"

    @property
    def scratch_dir(self) -> Path:
        """Mirror of ``task_dir`` under the scratch root for the saved recording.

        The preprocessed recording is only read by the sorting step and is not DB-tracked,
        so it goes on the non-backed-up scratch filesystem. The scratch root
        (``ceph_aeon_scratch`` in ``repository_config``, default ``/ceph/scratch``) mirrors
        the ``ceph_aeon`` sub-path.

        Falls back to ``task_dir`` when the scratch root is unset or not an existing
        directory (e.g. local/CI machines without ``/ceph/scratch``), or ``task_dir`` is
        not under ``ceph_aeon``.
        """
        scratch_root = _pipeline.repository_config.get("ceph_aeon_scratch")
        if not scratch_root or not Path(scratch_root).is_dir():
            return self.task_dir
        try:
            rel = self.task_dir.relative_to(_pipeline.repository_config["ceph_aeon"])
        except ValueError:
            return self.task_dir
        return Path(scratch_root) / rel

    @property
    def recording_save_path(self) -> Path:
        """Folder to save the recording to; SpikeInterface appends ``.zarr`` for zarr."""
        return self.scratch_dir / "recording"

    @property
    def sorting_dir(self) -> Path:
        """SpikeSorting's output folder, as passed to ``run_sorter``."""
        return self.task_dir / "spike_sorting"

    @property
    def sorting_pkl(self) -> Path:
        """Pickled sorting written by SpikeSorting once the sorter finishes."""
        return self.sorting_dir / "si_sorting.pkl"

    def analyzer_dir(self, save_format: str) -> Path:
        """Folder for a new sorting analyzer saved in ``save_format`` ("zarr" or "binary")."""
        return self.task_dir / ("sorting_analyzer.zarr" if save_format == "zarr" else "sorting_analyzer")

    def curated_analyzer_dir(self, curation_id: int, save_format: str) -> Path:
        """Folder for the analyzer of curation ``curation_id`` saved in ``save_format``."""
        name = f"sorting_analyzer_curated_id{curation_id}"
        return self.task_dir / (f"{name}.zarr" if save_format == "zarr" else name)

    def find_analyzer(self) -> Path:
        """Return the path of the existing sorting analyzer, preferring binary over zarr.

        Raises:
            FileNotFoundError: If neither sorting_analyzer nor sorting_analyzer.zarr exists.
        """
        for save_format in ("binary", "zarr"):
            analyzer_dir = self.analyzer_dir(save_format)
            if analyzer_dir.exists():
                return analyzer_dir
        raise FileNotFoundError(
            f"Sorting analyzer directory not found in {self.task_dir} "
            f"(checked sorting_analyzer and sorting_analyzer.zarr). "
            f"Please verify the key is correct and that PreProcessing has been run for this block."
        )

    def find_preprocessed_recording(self) -> Path:
        """Return the path of the saved preprocessed recording.

        Raises:
            FileNotFoundError: No recording exists. It is deleted once PostProcessing
                has run, so it has to be regenerated by re-populating PreProcessing.
            ValueError: More than one recording exists, e.g. both a zarr and a binary
                folder, so it is unclear which one to use.
        """
        recordings = sorted(self.scratch_dir.glob("recording*"))
        if not recordings:
            raise FileNotFoundError(
                f"No preprocessed recording found in {self.scratch_dir}. It is deleted after "
                "PostProcessing; to regenerate it, delete this entry's PreProcessing row "
                "(cascades downstream) and re-populate."
            )
        if len(recordings) > 1:
            raise ValueError(f"Found several recordings in {self.scratch_dir}: {recordings}")
        return recordings[0]

    def remove_preprocessed_recording(self) -> Path:
        """Delete the saved preprocessed recording from scratch and return its path.

        Raises:
            FileNotFoundError, ValueError: As ``find_preprocessed_recording``.
        """
        recording = self.find_preprocessed_recording()
        if recording.is_dir():
            shutil.rmtree(recording, ignore_errors=True)
        else:
            recording.unlink(missing_ok=True)
        return recording


def strip_non_numeric_properties(si_recording) -> None:
    """Remove non-numeric recording properties that zarr v2 cannot serialize."""
    for prop in list(si_recording.get_property_keys()):
        values = si_recording.get_property(prop)
        if np.asarray(values).dtype.kind not in ("f", "i", "u", "b"):
            si_recording.delete_property(prop)


### Arrow reader zone ###
# This code will eventually be upstreamed into SpikeInterface.
# Track progress here: https://github.com/SpikeInterface/spikeinterface/pull/4778

# Put everything in a horrible try/except so that the codebase can stil
# run, even if SpikeInterface is not installed. Cannot import within class
# definitions since classes inherit from base SpikeInterface classes

try:
    from spikeinterface.core import BaseRecording, BaseRecordingSegment
    from spikeinterface.core.core_tools import define_function_from_class

    class BonsaiOnixArrowRecordingSegment(BaseRecordingSegment):
        def __init__(self, filepath, channel_ids, batch_len, num_samples, **time_kwargs):
            BaseRecordingSegment.__init__(self, **time_kwargs)

            from pyarrow import memory_map
            from pyarrow.ipc import RecordBatchFileReader

            self._num_samples = num_samples

            self._filepath = filepath
            self._source = memory_map(filepath, "r")
            self._reader = RecordBatchFileReader(self._source)
            self.batch_len = batch_len

            self._all_channel_ids = channel_ids

        def get_num_samples(self) -> int:
            """Returns the number of samples in this signal block.

            Returns:
                SampleIndex : Number of samples in the signal block
            """
            # cache num_samples, since it requires a computation to find them.
            if self._num_samples is None:
                import pyarrow.dataset as ds

                dataset = ds.dataset(self._filepath, format="arrow")
                col = dataset.schema.names[0]
                self._num_samples = dataset.to_table(columns=[col]).num_rows

            return self._num_samples

        def get_traces(
            self,
            start_frame: int | None = None,
            end_frame: int | None = None,
            channel_indices: list[int | str] | None = None,
        ) -> np.ndarray:
            """Materialises actual data traces."""
            if channel_indices is None:
                channel_ids = list(self._all_channel_ids)
            else:
                channel_ids = list(self._all_channel_ids[channel_indices])

            if start_frame is None:
                start_frame = 0
            if end_frame is None:
                end_frame = self.get_num_samples()

            import pyarrow as pa

            # Arrow saves data in "batch"es, in the time dimension, which we can
            # load individually. We need to figure out which batches our requested
            # samples are in.

            batch_size = self.batch_len
            first_batch_idx = start_frame // batch_size
            last_batch_idx = (end_frame - 1) // batch_size

            # This is super easy if our samples are in a single batch
            if first_batch_idx == last_batch_idx:
                batch = self._reader.get_batch(first_batch_idx)
                local_start = start_frame % batch_size
                sliced = batch.slice(local_start, end_frame - start_frame)
                return np.column_stack(
                    [sliced.column(c).to_numpy(zero_copy_only=False) for c in channel_ids]
                )

            # Otherwise, we find all batches, then grab the data
            slices = []
            for b_idx in range(first_batch_idx, last_batch_idx + 1):
                batch = self._reader.get_batch(b_idx)
                b_start = b_idx * batch_size

                local_start = max(0, start_frame - b_start)
                local_end = min(batch.num_rows, end_frame - b_start)

                slices.append(batch.slice(local_start, local_end - local_start).select(channel_ids))

            table = pa.Table.from_batches(slices)
            return np.column_stack([table[c].to_numpy(zero_copy_only=False) for c in channel_ids])

    class BonsaiOnixArrowRecording(BaseRecording):
        """Recording class for the openephys arrow format.

        Parameters
        ----------
        file_path : str
            Path to the directory where the zarr array is stored
        sampling_frequency : float
            The sampling frequency
        stream_name : str, default: AmplifierData
            The stream name of the data you want to load. By default, the ephys AP stream is
            called "AmplifierData".
        gain_to_uV : float or array-like, default: None
            The gain to apply to the traces
        offset_to_uV : float or array-like, default: None
            The offset to apply to the traces
        num_samples : int or None, default None
            The number of samples in the recording. Useful for lazy loading.
        is_filtered : bool or None, default: None
            If True, the recording is assumed to be filtered. If None, is_filtered is not set.

        Returns:
        --------
        recording : BonsaiOnixArrowRecording
            The recording Extractor
        """

        def __init__(
            self,
            file_path: str | Path,
            sampling_frequency: float,
            stream_name="AmplifierData",
            gain_to_uV: float | np.ndarray | None = None,
            offset_to_uV: float | np.ndarray | None = None,
            num_samples: int | None = None,
            is_filtered: bool | None = None,
        ):
            if importlib.util.find_spec("pyarrow") is None:
                raise ImportError("You need to add `pyarrow` to your environment to open .arrow files")
            else:
                from pyarrow import memory_map
                from pyarrow.ipc import RecordBatchFileReader

            file_path = str(file_path)

            source = memory_map(file_path, "r")
            reader = RecordBatchFileReader(source)

            stream_names = reader.schema.names
            if sum([stream_name == name for name in stream_names]) == 1:
                # there is a unique stream matching the name
                channel_ids = [stream_name]
            else:
                channel_ids = [name for name in stream_names if stream_name in name]
            if len(channel_ids) == 0:
                raise ValueError(f"Cannot find any data with `stream_name` = {stream_name}")

            first_batch = reader.get_batch(0)
            batch_len = first_batch.num_rows

            one_channel_index = stream_names.index(channel_ids[0])

            # Arrow uses it's own DataType. For ints and floats, it converts to numpy dtype without issue
            ephys_type = reader.schema[one_channel_index].type
            numpy_type = np.dtype(str(ephys_type))

            source.close()

            BaseRecording.__init__(
                self, sampling_frequency=sampling_frequency, channel_ids=channel_ids, dtype=numpy_type
            )

            rec_segment = BonsaiOnixArrowRecordingSegment(
                file_path,
                batch_len=batch_len,
                sampling_frequency=sampling_frequency,
                channel_ids=np.array(channel_ids),
                num_samples=num_samples,
            )

            self.add_recording_segment(rec_segment)

            if is_filtered is not None:
                self.annotate(is_filtered=is_filtered)

            if gain_to_uV is not None:
                self.set_channel_gains(gain_to_uV)

            if offset_to_uV is not None:
                self.set_channel_offsets(offset_to_uV)

            self._kwargs = {
                "file_path": str(Path(file_path).absolute()),
                "sampling_frequency": sampling_frequency,
                "stream_name": stream_name,
                "gain_to_uV": gain_to_uV,
                "offset_to_uV": offset_to_uV,
                "num_samples": num_samples,
                "is_filtered": is_filtered,
            }

    read_bonsai_onix_arrow = define_function_from_class(
        source_class=BonsaiOnixArrowRecording, name="read_bonsai_onix_arrow"
    )

except ModuleNotFoundError:
    warnings.warn("SpikeInterface is not installed", stacklevel=2)


def create_uncorrupted_arrow_file(corrupted_filepath: Path, fixed_filepath: Path) -> bool:
    """Creates a valid arrow file from a corrupted one.

    When the acquisition system fails suddenly, the arrow files generated do not produce a footer and cannot
    be read using standard tools. This PR reads a corrupted arrow file batch by batch while they are valid.
    Then it recovers this partial data and saves it in a new, uncorrupted arrow file.
    """
    import pyarrow as pa

    recovered_batches = []

    with pa.OSFile(str(corrupted_filepath), "rb") as f:
        # Arrow Files begin with a 6-byte magic word + 2 bytes of padding, which we skip
        # by seeking forwards by 8 bytes
        f.seek(8)

        # We open the arrow file as a Stream, allow us to look through is batch by batch
        reader = pa.ipc.RecordBatchStreamReader(f)

        # First, we get it's header/metadata
        schema = reader.schema

        # Arrow files are saved in batches; each batch contains e.g. one second of data
        # Now read each batch until we find one that we cannot read.
        while True:
            try:
                batch = reader.read_next_batch()
                recovered_batches.append(batch)
            except (OSError, StopIteration):
                # This is the corrupted chunk where the system crashed: stop trying to read batches now.
                break

    # Now save any good batches as a new, clean, arrow file
    if recovered_batches:
        fixed_filepath.parent.mkdir(parents=True, exist_ok=True)
        with pa.OSFile(str(fixed_filepath), "wb") as sink:
            with pa.ipc.new_file(sink, schema) as writer:
                for batch in recovered_batches:
                    writer.write_batch(batch)
        return True

    else:
        logger.warning(f"Found no uncorrupted batches in corrupted file {corrupted_filepath}.")
        return False
