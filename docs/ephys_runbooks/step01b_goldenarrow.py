"""01b -- Ingest actual ephys data, such as chunks.

During an experiment, you would run this file e.g. daily
to ingest all the new ephys data.

    uv run python docs/ephys_runbooks/step01b_goldenarrow.py
"""

# existing functions / utils

from aeon.dj_pipeline.ephys import (
    EphysChunk,
    EphysEpoch,
    EphysEpochConfig,
    EphysSyncModel,
)

EXPERIMENT_NAME = "abcEphys02-aeon3"

# Ingest actual ephys data: Epochs ...
EphysEpoch.ingest_epochs(EXPERIMENT_NAME)
EphysEpochConfig.populate()

# ... sync data ...
EphysSyncModel.ingest(EXPERIMENT_NAME)

# ... and Chunks
EphysChunk.ingest_chunks(EXPERIMENT_NAME)
