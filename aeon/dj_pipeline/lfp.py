"""Datajoint schema to make an LFP recording from an AP recording."""

from pathlib import Path
from typing import Any

import datajoint as dj
from spikeinterface.extractors.neuropixels_utils import get_neuropixels_sample_shifts_from_probe

from aeon.dj_pipeline import acquisition, ephys, get_schema_name, spike_sorting
from aeon.dj_pipeline.utils.ephys_utils import (
    NP2_FS_HZ,
    read_amplifier_recording,
    read_full_neuropixels_probe,
    resolve_epoch_probe_json,
)
from aeon.dj_pipeline.utils.paths import get_sorting_root_dir
from aeon.dj_pipeline.utils.spike_sorting_utils import fork_safe_job_kwargs

schema = dj.Schema(get_schema_name("lfp"))


@schema
class LfpParamSet(dj.Lookup):
    """Defines a paramset for creating an LFP recording.

    Most importantly, the `params` contain a SpikeInterface preprocessing pipeline, and the
    rate of channel subsampling. The params should look something like:

        params = {
            'si_pipeline': {

            },
            'channel_downsample_rate': 2,
        }
    """

    definition = """ # Parameter set for lfp
    paramset_index: int16
    ---
    paramset_label: varchar(16)
    paramset_description='': varchar(1000)
    params: <blob>
    """


@schema
class LfpRecordingBlock(dj.Computed):
    definition = """
    -> ephys.EphysBlock
    -> spike_sorting.ElectrodeGroup
    -> LfpParamSet
    ---
    execution_time: datetime   # datetime of the start of this step
    execution_duration: float64  # execution duration in hours
    lfp_output_dir: varchar(255)  # output directory relative to the sorting root data directory
    """

    @classmethod
    def infer_output_dir(cls, key: dict[str, Any]) -> Path:
        """Return the absolute output directory for this block's LFP recording."""
        start_str = key["block_start"].strftime("%Y-%m-%dT%H-%M-%S")
        end_str = key["block_end"].strftime("%Y-%m-%dT%H-%M-%S")
        return (
            get_sorting_root_dir()
            / key["experiment_name"]
            / key["subject"]
            / f"insertion_{key['insertion_number']}"
            / "lfp"
            / "lfp_blocks"
            / f"{start_str}_{end_str}"
            / key["electrode_group"]
            / f"lfp_{key['paramset_index']}"
        )

    def make_fetch(self, key):
        """Fetch the block's ephys files, channels, probe and LFP pipeline."""
        lfp_params = (LfpParamSet & key).fetch1("params")
        pipeline = lfp_params["si_pipeline"]
        channel_downsample_rate = lfp_params["channel_downsample_rate"]

        # TODO: refactor so that PreProcessing and LfpRecordingBlock can share fetch code
        ephys_files, dir_types, num_samples_per_chunk = (
            ephys.EphysChunk.File * ephys.EphysChunk.proj("ephys_num_samples")
            & (ephys.EphysBlockInfo.Chunk & key)
            & ["file_name LIKE '%AmplifierData%.bin'", "file_name LIKE '%Probe%.arrow'"]
        ).to_arrays("file_path", "directory_type", "ephys_num_samples", order_by="chunk_start")

        electrodes_query = (
            ephys.EphysBlockInfo.Channel
            * ephys.ElectrodeConfig.Electrode
            * spike_sorting.ElectrodeGroup.Electrode
            * ephys.ProbeType.Electrode
            & key
        )
        # Order explicitly: without it the row order is whatever join plan the server
        # picks, which can flip mid-run (e.g. after an upstream write shifts the table
        # statistics) and fail the `make_fetch` referential-integrity re-check.
        electrodes_df = electrodes_query.to_pandas(order_by="electrode").reset_index()
        electrodes_df.drop(columns=list(key), inplace=True, errors="ignore")
        channel_idx = electrodes_df.channel_idx

        # Number of channels in the raw file, not in the ElectrodeGroup
        num_channels = len(ephys.ElectrodeConfig.Electrode & key)

        raw_ephys_dir = acquisition.Experiment.get_data_directory(key, directory_type="raw-ephys")
        epoch_insertion = (ephys.EphysEpochConfig.Insertion & key).to_dicts()[0]
        epoch_dir = (ephys.EphysEpoch & epoch_insertion).fetch1("epoch_dir")
        probe_filepath = resolve_epoch_probe_json(
            raw_ephys_dir, raw_ephys_dir / epoch_dir, epoch_insertion["config_file_name"]
        )
        probe_part_number = (ephys.Probe & (ephys.ProbeInsertion & key)).fetch1("probe_part_number")

        fs_hz = NP2_FS_HZ
        # Neuropixels 2.0 gain - TODO: read this from the metadata
        gain_to_uV = 3.05176
        offset_to_uV = -2048 * gain_to_uV

        return (
            ephys_files,
            dir_types,
            fs_hz,
            gain_to_uV,
            offset_to_uV,
            num_samples_per_chunk,
            channel_idx,
            num_channels,
            probe_filepath,
            probe_part_number,
            pipeline,
            channel_downsample_rate,
        )

    def make_compute(
        self,
        key,
        ephys_files,
        dir_types,
        fs_hz: float,
        gain_to_uV: float,
        offset_to_uV: float,
        num_samples_per_chunk,
        channel_idx,
        num_channels,
        probe_filepath,
        probe_part_number,
        pipeline,
        channel_downsample_rate,
    ):
        """Load the block's raw recording, apply the LFP pipeline and save it as a binary folder."""
        import spikeinterface as si
        import spikeinterface.preprocessing as spre

        output_dir = self.infer_output_dir(key)
        output_dir.mkdir(parents=True, exist_ok=True)

        # TODO: refactor so that PreProcessing and LfpRecordingBlock can share ephys load code
        si_recs = [
            read_amplifier_recording(
                acquisition.Experiment.get_data_directory(key, directory_type=d) / f,
                fs_hz=fs_hz,
                num_channels=num_channels,
                gain_to_uV=gain_to_uV,
                offset_to_uV=offset_to_uV,
                num_samples=num_samples,
            )
            for f, d, num_samples in zip(ephys_files, dir_types, num_samples_per_chunk, strict=True)
        ]
        recording = si.concatenate_recordings(si_recs)

        probe = read_full_neuropixels_probe(probe_filepath, probe_part_number)
        recording.set_probe(probe=probe)
        recording.set_property("inter_sample_shift", get_neuropixels_sample_shifts_from_probe(probe))

        subsampled_channel_idx = channel_idx[::channel_downsample_rate]
        recording = recording.select_channels(recording.channel_ids[subsampled_channel_idx])

        recording = spre.unsigned_to_signed(recording)
        recording = spre.apply_preprocessing_pipeline(recording, pipeline)

        job_kwargs = fork_safe_job_kwargs("30s")

        recording.save(format="binary", folder=output_dir / "recording", overwrite=True, **job_kwargs)

        return output_dir

    def make_insert(self, key, output_dir):
        """Insert the output directory of the saved LFP recording."""
        self.insert1(
            {
                **key,
                "lfp_output_dir": output_dir.relative_to(get_sorting_root_dir()).as_posix(),
            }
        )


@schema
class LfpRecording(dj.Computed):
    definition = """
    -> ephys.EphysBlockSet
    -> LfpParamSet
    -> spike_sorting.ElectrodeGroup
    ---
    file_path: varchar(255)
    """

    @classmethod
    def infer_output_dir(cls, key: dict[str, Any]) -> Path:
        """Return the absolute output directory for this block set's LFP recording."""
        return (
            get_sorting_root_dir()
            / key["experiment_name"]
            / key["subject"]
            / f"insertion_{key['insertion_number']}"
            / "lfp"
            / "lfp_block_sets"
            / f"block_set_{key['block_set_id']}"
            / f"lfp_{key['paramset_index']}"
            / key["electrode_group"]
        )

    def make(self, key):
        """Concatenate the block set's LfpRecordingBlocks, dropping chunks already included.

        Consecutive blocks can share a boundary chunk. Each chunk is kept only from the
        first block (in time) that contains it: leading chunks a block shares with an
        earlier block are cut off before concatenating. The cut is found from the chunks'
        `ephys_num_samples`, so it never depends on clock syncing.
        """
        import spikeinterface as si

        sorting_root_dir = get_sorting_root_dir()

        # get all blocks from blockset, with their LfpRecordingBlock for this paramset and group
        block_keys = (ephys.EphysBlockSet.EphysBlock & key).proj().to_dicts(order_by="block_start")
        lfp_blocks = (LfpRecordingBlock & key & block_keys).to_dicts(order_by="block_start")
        if len(lfp_blocks) != len(block_keys):
            raise ValueError(
                f"Only {len(lfp_blocks)} of the {len(block_keys)} blocks in {key} have an "
                "LfpRecordingBlock. Populate LfpRecordingBlock first."
            )

        seen_chunks = set()
        recordings = []
        for lfp_block in lfp_blocks:
            chunk_starts, num_samples = (
                ephys.EphysChunk & (ephys.EphysBlockInfo.Chunk & lfp_block)
            ).to_arrays("chunk_start", "ephys_num_samples", order_by="chunk_start")

            # Two LfpRecordingBlocks might share an ephys chunk on the boundary
            # We'll always remove the chunk(s) at the start of the second block
            n_shared = 0
            while n_shared < len(chunk_starts) and chunk_starts[n_shared] in seen_chunks:
                n_shared += 1

            seen_chunks.update(chunk_starts)

            recording = si.load(sorting_root_dir / lfp_block["lfp_output_dir"] / "recording")
            # Raw samples -> LFP frames (the pipeline may have resampled)
            frames_per_sample = recording.sampling_frequency / spike_sorting.NP2_FS_HZ
            start_frame = round(sum(num_samples[:n_shared]) * frames_per_sample)
            recordings.append(recording.frame_slice(start_frame=start_frame, end_frame=None))

        lfp_recording = si.concatenate_recordings(recordings)

        output_dir = self.infer_output_dir(key)
        output_dir.mkdir(parents=True, exist_ok=True)
        file_path = output_dir / "lfp_recording.json"
        lfp_recording.dump_to_json(file_path, relative_to=sorting_root_dir)

        self.insert1({**key, "file_path": file_path.relative_to(sorting_root_dir).as_posix()})

    def load_recording(self, key):
        """Load the LFP recording for the given key."""
        import spikeinterface as si

        sorting_root_dir = get_sorting_root_dir()
        output_dir = self.infer_output_dir(key)

        recording_path = output_dir / "lfp_recording.json"
        recording = si.load(recording_path, relative_to=sorting_root_dir)

        return recording
