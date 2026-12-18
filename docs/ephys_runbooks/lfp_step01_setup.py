"""LFP runbook -- Set up an LFP parameter set and an EphysBlockSet.

Before LFP can be computed, two things must exist in the database:

    LfpParamSet    -- the SpikeInterface preprocessing pipeline that turns the
                      raw recording into an LFP recording.
    EphysBlockSet  -- a named set of EphysBlocks for one ProbeInsertion. The
                      LFP is computed per block (LfpRecordingBlock) and the
                      blocks in a set are then concatenated into one LFP
                      recording (LfpRecording).

This script:
    1. Inserts an LfpParamSet.
    2. Cuts all the recorded time for each ProbeInsertion into consecutive,
       non-overlapping EphysBlocks.
    3. Groups those blocks into one EphysBlockSet per ProbeInsertion.

Run from the repo root:

    uv run python docs/ephys_runbooks/lfp_step01_setup.py
"""


from datetime import timedelta

import datajoint as dj

from aeon.dj_pipeline.ephys import (
    EphysBlock,
    EphysBlockInfo,
    EphysBlockSet,
    EphysChunk,
    ProbeInsertion,
)
from aeon.dj_pipeline.lfp import LfpParamSet

experiment_name = "abcEphys03-aeon3"
subject = "IAA-1150343"

# Probe insertion to make a block set for. Use `None`` for every insertion.
insertion_number = 1

block_duration_hrs = 5

block_duration = timedelta(hours=block_duration_hrs)

label = "lfp_default"
description = "0.5-600 Hz bandpass, resample to 1.25 kHz"

# A SpikeInterface pipeline dict: ordered step names
# https://spikeinterface.readthedocs.io/en/stable/how_to/build_pipeline_with_dicts.html
pipeline = {
    "phase_shift": {},
    "bandpass_filter": {"freq_min": 0.5, "freq_max": 600.0, "ignore_low_freq_error": True},
    "resample": {"resample_rate": 1250},
}

params = {
    "si_pipeline": pipeline,
    "channel_downsample_rate": 2,
}

# Reuse the paramset_id if this pipeline is already in the table; or add new index.
all_paramset_indices = LfpParamSet.to_arrays("lfp_params_index")
if all_paramset_indices.size > 0:
    lfp_params_index = max(all_paramset_indices) + 1
else:
    lfp_params_index = 0

LfpParamSet.insert1(
    {
        "lfp_params_index": lfp_params_index,
        "lfp_params_label": label,
        "lfp_params_description": description,
        "lfp_params": params,
    }
)
print(f"Inserted LfpParamSet with lfp_params_index={lfp_params_index}")

restriction = {"experiment_name": experiment_name, "subject": subject, "insertion_number": insertion_number}
insertion_keys = (ProbeInsertion & restriction).keys()

for insertion_key in insertion_keys:


    chunk_starts, chunk_ends = (EphysChunk & insertion_key).to_arrays(
        "chunk_start", "chunk_end", order_by="chunk_start"
    )

    # EphysBlockInfo can't separate chunks whose times touch or overlap
    if any(chunk_starts[1:] <= chunk_ends[:-1]):
        raise ValueError(f"{insertion_key} has chunks with touching or overlapping times.")

    # Add whole chunks to a block until the next one would exceed block_duration
    blocks = []
    for chunk_start, chunk_end in zip(chunk_starts, chunk_ends, strict=True):
        if blocks and chunk_end - blocks[-1][0] <= block_duration:
            blocks[-1] = (blocks[-1][0], chunk_end)
        else:
            blocks.append((chunk_start, chunk_end))

    block_keys = [{**insertion_key, "block_start": bstart, "block_end": bend} for bstart, bend in blocks]

    all_block_set_ids = EphysBlockSet.to_arrays("block_set_id")
    if all_block_set_ids.size > 0:
        block_set_id = max(all_block_set_ids) + 1
    else:
        block_set_id = 0

    # Insert the blocks and the block set together, so a failure doesn't leave a partial set.
    with dj.conn().transaction:
        block_set_key = {**insertion_key, "block_set_id": block_set_id}
        EphysBlock.insert(block_keys, skip_duplicates=True)
        EphysBlockSet.insert1(block_set_key)
        EphysBlockSet.EphysBlock.insert([{**block_set_key, **bk} for bk in block_keys])

    print(f"{insertion_key}: inserted EphysBlockSet block_set_id={block_set_id} ({len(blocks)} blocks)")

    # Block metadata (chunks, channels, electrode config), needed downstream.
    EphysBlockInfo.populate(block_keys, display_progress=True, suppress_errors=False)
