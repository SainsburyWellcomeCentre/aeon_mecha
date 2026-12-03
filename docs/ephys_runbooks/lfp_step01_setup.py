"""LFP 01 -- Set up an LFP parameter set and an EphysBlockSet.

Before any LFP can be computed, two things must exist in the database:

    LfpParamSet    -- the SpikeInterface preprocessing pipeline that turns the
                      raw (AP-band) recording into an LFP recording. Insert
                      once globally; reuse it for every experiment.
    EphysBlockSet  -- a named set of EphysBlocks for one ProbeInsertion. The
                      LFP is computed per block (LfpRecordingBlock) and the
                      blocks in a set are then concatenated into one
                      recording (LfpRecording).

This script:
    1. Inserts an LfpParamSet.
    2. Cuts all the recorded time for each ProbeInsertion into consecutive,
       non-overlapping 5-hour EphysBlocks (the last block is shorter: it
       ends at the end of the recording).
    3. Groups those blocks into one EphysBlockSet per ProbeInsertion.

Run from the repo root on an HPC compute node (Ceph must be visible):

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

experiment_name = "abcGolden01-aeon3"
subject = "IAA-1147881"

# Probe insertion to make a block set for, or None for every insertion.
insertion_number = 1

block_duration_hrs = 5

block_duration = timedelta(hours=block_duration_hrs)

label = "lfp_default"
description = "0.5-600 Hz bandpass, resample to 1.25 kHz"

# A SpikeInterface pipeline dict: ordered step names, each mapped to that
# step's keyword arguments. See
# https://spikeinterface.readthedocs.io/en/stable/how_to/build_pipeline_with_dicts.html
pipeline = {
    "phase_shift": {},
    "bandpass_filter": {"freq_min": 0.5, "freq_max": 600.0},
    "resample": {"resample_rate": 1250},
}

# Reuse the paramset if this exact pipeline is already in the table; otherwise add it
# under the next free index.
all_paramset_indices = LfpParamSet.to_arrays("paramset_index")
paramset_index = max(all_paramset_indices) + 1
LfpParamSet.insert1(
    {
        "paramset_index": paramset_index,
        "paramset_label": label,
        "paramset_description": description,
        "params": pipeline,
    }
)
print(f"Inserted LfpParamSet with paramset_index={paramset_index}")

restriction = {"experiment_name": experiment_name, "subject": subject, "insertion_number": insertion_number}
insertion_keys = (ProbeInsertion & restriction).keys()

for insertion_key in insertion_keys:
    chunk_starts, chunk_ends = (EphysChunk & insertion_key).to_arrays("chunk_start", "chunk_end")
    
    start_time = min(chunk_starts) 
    end_time = max(chunk_ends)
    
    candidate_blocks = []
    block_start = start_time
    while block_start < end_time:
        block_end = min(block_start + block_duration, end_time)
        candidate_blocks.append((block_start, block_end))
        block_start = block_end

    blocks = [
        (bstart, bend)
        for bstart, bend in candidate_blocks
        if any((chunk_starts < bend) & (chunk_ends > bstart))
    ]

    block_keys = [{**insertion_key, "block_start": bstart, "block_end": bend} for bstart, bend in blocks]

    # Reuse a block set for this insertion that has exactly these blocks; otherwise
    # make a new one under the next free block_set_id.
    all_block_set_ids = EphysBlockSet.to_arrays("block_set_id")
    block_set_id = max(all_block_set_ids) + 1
    
    # Insert the blocks and the block set together, so a failure leaves no partial set.
    with dj.conn().transaction:
        block_set_key = {**insertion_key, "block_set_id": block_set_id}
        EphysBlock.insert(block_keys, skip_duplicates=True)
        EphysBlockSet.insert1(block_set_key)
        EphysBlockSet.EphysBlock.insert([{**block_set_key, **bk} for bk in block_keys])
    print(f"{insertion_key}: inserted EphysBlockSet block_set_id={block_set_id} ({len(blocks)} blocks)")

    # Block metadata (chunks, channels, electrode config), needed downstream.
    EphysBlockInfo.populate(block_keys, display_progress=True, suppress_errors=False)

