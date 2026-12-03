"""Datajoint schema to make an LFP recording from an AP recording."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import datajoint as dj
from spikeinterface.extractors.neuropixels_utils import get_neuropixels_sample_shifts_from_probe

from aeon.dj_pipeline import acquisition, ephys, get_schema_name, spike_sorting
from aeon.dj_pipeline.utils.ephys_utils import (
    read_amplifier_recording,
    read_full_neuropixels_probe,
    resolve_epoch_probe_json,
)
from aeon.dj_pipeline.utils.paths import get_sorting_root_dir
from aeon.dj_pipeline.utils.spike_sorting_utils import fork_safe_job_kwargs

schema = dj.Schema(get_schema_name("lfp"))

# Neuropixels 2.0 gain, as in spike_sorting.PreProcessing - TODO: read this from the metadata
NP2_GAIN_TO_UV = 3.05176
NP2_OFFSET_TO_UV = -2048 * NP2_GAIN_TO_UV


@schema
class LfpParamSet(dj.Lookup):
    definition = """ # Parameter set for lfp
    paramset_index: int16
    ---
    paramset_label: varchar(16)
    paramset_description='': varchar(1000)
    params: <blob>  # dictionary representing a SpikeInterface PreProcessing pipeline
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
            / "lfp_blocks"
            / f"{start_str}_{end_str}"
            / key["electrode_group"]
            / f"lfp_{key['paramset_index']}"
        )

    def make_fetch(self, key):
        """Fetch the block's ephys files, channels, probe and LFP pipeline."""
        pipeline = (LfpParamSet & key).fetch1("params")

        ephys_files, dir_types = (
            ephys.EphysChunk.File
            & (ephys.EphysBlockInfo.Chunk & key)
            & "file_name LIKE '%AmplifierData%.bin'"
        ).to_arrays("file_path", "directory_type", order_by="chunk_start")

        # Raw-data channel indices of the ElectrodeGroup, in electrode order
        channel_idx = (
            ephys.EphysBlockInfo.Channel * spike_sorting.ElectrodeGroup.Electrode & key
        ).to_arrays("channel_idx", order_by="electrode")

        raw_ephys_dir = acquisition.Experiment.get_data_directory(key, directory_type="raw-ephys")
        epoch_insertion = (ephys.EphysEpochConfig.Insertion & key).to_dicts()[0]
        epoch_dir = (ephys.EphysEpoch & epoch_insertion).fetch1("epoch_dir")
        probe_filepath = resolve_epoch_probe_json(
            raw_ephys_dir, raw_ephys_dir / epoch_dir, epoch_insertion["config_file_name"]
        )
        probe_part_number = (ephys.Probe & (ephys.ProbeInsertion & key)).fetch1("probe_part_number")
        num_channels = len(ephys.ElectrodeConfig.Electrode & key)

        return (
            ephys_files,
            dir_types,
            channel_idx,
            num_channels,
            probe_filepath,
            probe_part_number,
            pipeline,
        )

    def make_compute(
        self,
        key,
        ephys_files,
        dir_types,
        channel_idx,
        num_channels,
        probe_filepath,
        probe_part_number,
        pipeline,
    ):
        """Load the block's raw recording, apply the LFP pipeline and save it as a binary folder."""
        import spikeinterface as si
        import spikeinterface.preprocessing as spre

        execution_time = datetime.now(UTC)
        output_dir = self.infer_output_dir(key)
        output_dir.mkdir(parents=True, exist_ok=True)

        # load ephys data
        recording = si.concatenate_recordings(
            [
                read_amplifier_recording(
                    acquisition.Experiment.get_data_directory(key, directory_type=d) / f,
                    num_channels,
                    spike_sorting.NP2_FS_HZ,
                    NP2_GAIN_TO_UV,
                    NP2_OFFSET_TO_UV,
                )
                for f, d in zip(ephys_files, dir_types, strict=True)
            ]
        )
        probe = read_full_neuropixels_probe(probe_filepath, probe_part_number)
        recording.set_probe(probe=probe)
        recording.set_property("inter_sample_shift", get_neuropixels_sample_shifts_from_probe(probe))
        recording = recording.select_channels(recording.channel_ids[channel_idx])

        # apply preprocessing pipeline
        recording = spre.unsigned_to_signed(recording)
        recording = spre.apply_preprocessing_pipeline(recording, pipeline)

        # save binary file
        recording.save(
            format="binary", folder=output_dir / "recording", overwrite=True, **fork_safe_job_kwargs("30s")
        )

        return output_dir, execution_time

    def make_insert(self, key, output_dir, execution_time):
        """Insert the output directory of the saved LFP recording."""
        self.insert1(
            {
                **key,
                "lfp_output_dir": output_dir.relative_to(get_sorting_root_dir()).as_posix(),
                "execution_time": execution_time,
                "execution_duration": (datetime.now(UTC) - execution_time).total_seconds() / 3600,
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

    def make(self, key):
        """Make a lfprecording."""
        # get all blocks from blockset
        # get all `LfpRecordingBlock`s with this LfpParamSet
        # Concatenate them all together using spikeinterface
        # save the spikeinterface json/pickle file at file_path
        # insert into database
        raise NotImplementedError
