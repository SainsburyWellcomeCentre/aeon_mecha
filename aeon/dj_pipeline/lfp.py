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

schema = dj.Schema(get_schema_name("lfp"))

# Neuropixels 2.0 gain, as in spike_sorting.PreProcessing - TODO: read this from the metadata
NP2_GAIN_TO_UV = 3.05176
NP2_OFFSET_TO_UV = -2048 * NP2_GAIN_TO_UV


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
        ephys_files, dir_types = (
            ephys.EphysChunk.File
            & (ephys.EphysBlockInfo.Chunk & key)
            & ["file_name LIKE '%AmplifierData%.bin'", "file_name LIKE '%Probe%.arrow'"]
        ).to_arrays("file_path", "directory_type", order_by="chunk_start")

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

        num_channels = len(channel_idx)

        raw_ephys_dir = acquisition.Experiment.get_data_directory(key, directory_type="raw-ephys")
        epoch_insertion = (ephys.EphysEpochConfig.Insertion & key).to_dicts()[0]
        epoch_dir = (ephys.EphysEpoch & epoch_insertion).fetch1("epoch_dir")
        probe_filepath = resolve_epoch_probe_json(
            raw_ephys_dir, raw_ephys_dir / epoch_dir, epoch_insertion["config_file_name"]
        )
        probe_part_number = (ephys.Probe & (ephys.ProbeInsertion & key)).fetch1("probe_part_number")

        return (
            ephys_files,
            dir_types,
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

        execution_time = datetime.now(UTC)
        output_dir = self.infer_output_dir(key)
        output_dir.mkdir(parents=True, exist_ok=True)

        # TODO: refactor so that PreProcessing and LfpRecordingBlock can share ephys load code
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

        subsampled_channel_idx = channel_idx[::channel_downsample_rate]
        recording = recording.select_channels(recording.channel_ids[subsampled_channel_idx])

        recording = spre.unsigned_to_signed(recording)
        recording = spre.apply_preprocessing_pipeline(recording, pipeline)

        recording.save(format="binary", folder=output_dir / "recording", overwrite=True)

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
        # ephys_block_set = ephys.EphysBlockSet & key
        # get all blocks from blockset
        # get all `LfpRecordingBlock`s with this LfpParamSet
        # Check that none of the blocks have an overlap
        # Concatenate them all together using spikeinterface
        # save the spikeinterface json/pickle file at file_path
        # insert into database
        raise NotImplementedError
