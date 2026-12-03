"""Utility functions for the ephys pipeline.

Helpers for probe discovery, subject-probe mapping, probe type creation,
and ONIX/HARP timestamp resolution.
Used by ephys.py table classes.
"""

import json
import re
from datetime import datetime
from pathlib import Path, PureWindowsPath

import datajoint as dj
import numpy as np
import pyarrow.dataset as ds
from probeinterface import read_probeinterface
from probeinterface.neuropixels_tools import (
    _annotate_probe_with_adc_sampling_info,
    build_neuropixels_probe,
)

logger = dj.logger

# Mapping from device directory name to probe_type
DEVICE_PROBE_TYPE_MAP = {
    "NeuropixelsV2Beta": "neuropixels2.0_beta",
    "NeuropixelsV2": "neuropixels2.0-multishank",
}

DEVICE_NAMES = list(DEVICE_PROBE_TYPE_MAP.keys())


def read_full_neuropixels_probe(probe_filepath, probe_part_number):
    """Get a Neuropixels probe.

    Creates a NeuroPixels probe by first building a NeuroPixels probe from the Probe library,
    ultimately from data in ProbeTable (https://github.com/billkarsh/ProbeTable/), then
    slicing to match our configuration.
    """
    # First, load in our probe and find the active channels
    probegroup = read_probeinterface(probe_filepath)
    probe = probegroup.probes[0]

    active_contacts = np.flatnonzero(probe.device_channel_indices != -1)
    readout_order = np.argsort(probe.device_channel_indices[active_contacts])
    sliced_probe = probe.get_slice(active_contacts[readout_order])

    # Build a mock probe from the probe catalog, which contains the groupings for
    # multiplexing. This is the full 5120 channel probe
    try:
        mock_probe = build_neuropixels_probe(probe_part_number=probe_part_number)
    except KeyError:
        logger.warning(
            f"No NeuroPixels probe with probe_part_number = {probe_part_number}. "
            "Cannot attach multiplexing info to recording."
        )
        return sliced_probe

    # check our contacts match the mock by position
    probe_base_point = probe.contact_positions.min(axis=0)
    shifted_positions = sliced_probe.contact_positions - probe_base_point
    mock_positions = {tuple(pos) for pos in mock_probe.contact_positions}
    if not all(tuple(pos) in mock_positions for pos in shifted_positions):
        logger.warning(
            "Read probe cannot be matched with one from NeuroPixels probe library. Cannot attach "
            "multiplexing info and suggests something might be wrong with your probe config."
        )
        return sliced_probe

    # Get the multiplexing info from the mock_probe
    adc_sampling_table = mock_probe.annotations.get("adc_sampling_table")
    ap_sample_frequency_hz = mock_probe.annotations["ap_sample_frequency_hz"]
    lf_sample_frequency_hz = mock_probe.annotations["lf_sample_frequency_hz"]

    # and attach the metadata related to multiplexing to our probe
    _annotate_probe_with_adc_sampling_info(sliced_probe, adc_sampling_table)
    sliced_probe.annotations["ap_sample_frequency_hz"] = ap_sample_frequency_hz
    sliced_probe.annotations["lf_sample_frequency_hz"] = lf_sample_frequency_hz

    return sliced_probe


def read_onix_ts(clock_file):
    """Returns the ephys clock data as a numpy array, from either a .arrow file or a .bin file."""
    if clock_file.suffix == ".arrow":
        dataset = ds.dataset(clock_file, format="ipc")
        table = dataset.to_table(columns=["Clock"])
        onix_ts = table["Clock"].to_numpy()
    else:
        onix_ts = np.memmap(clock_file, mode="r", dtype=np.uint64)

    return onix_ts


def _serial_from_gain_cal(gain_cal: str | None) -> str | None:
    r"""Extract the numeric probe serial from a GainCalibrationFileName path.

    The serial is the name of start of the file e.g.
    ``...\\23107805942\\23107805942_gainCalValues.csv`` -> ``"23107805942"``.
    Returns None if absent or non-numeric.
    """
    if not gain_cal:
        return None
    try:
        serial = PureWindowsPath(gain_cal).name.split("_")[0]

    except Exception:  # noqa: BLE001
        logger.debug(f"Failed to extract serial from GainCalibrationFileName: {gain_cal}")
        return None
    return serial if serial and serial.isdigit() else None


def resolve_ephys_file(raw_bin_path: Path) -> Path:
    """Resolve a raw amplifier ``.bin`` path to the file that exists on disk.

    Compressed raw ephys (from the companion ``aeon_raw_compression`` library) is
    written as a ``.zarr`` archive under a *processed* data root that mirrors the
    raw sub-path: a file at ``.../data/raw/<sub>/<name>.bin`` has its compressed
    twin at ``.../data/processed/<sub>/<name>.zarr``. This resolver prefers that
    ``.zarr`` twin and falls back to the raw ``.bin`` (compression is optional and
    per-user; either or both may be present).

    The raw->processed mapping is a fixed convention, not configurable: replace
    the single ``"raw"`` path component with ``"processed"`` and swap the suffix
    to ``.zarr``. This mirrors ``aeon_raw_compression``'s path mapping
    (``pipeline._processed_zarr_path``) WITHOUT importing that library, since not
    all users install it -- keep the two in sync by hand if either changes.

    Args:
        raw_bin_path: Absolute path to the raw ``.bin`` amplifier file as
            reconstructed by the pipeline (``data_directory / file_path``).

    Returns:
        The ``.zarr`` twin if it exists, else the raw ``.bin`` if it exists.

    Raises:
        ValueError: If the path has more than one ``"raw"`` component (the
            processed-store root would be ambiguous).
        FileNotFoundError: If neither the ``.zarr`` twin nor the ``.bin`` exists.
    """
    raw_bin_path = Path(raw_bin_path)
    parts = raw_bin_path.parts

    if parts.count("raw") > 1:
        raise ValueError(
            f"Cannot resolve compressed twin for {raw_bin_path}: path has "
            "multiple 'raw' components; the processed-store root is ambiguous."
        )

    zarr_candidate = None
    if "raw" in parts:
        i = parts.index("raw")
        zarr_candidate = Path(*parts[:i], "processed", *parts[i + 1 :]).with_suffix(".zarr")

    if zarr_candidate is not None and zarr_candidate.exists():
        return zarr_candidate
    if raw_bin_path.exists():
        return raw_bin_path

    checked = str(raw_bin_path) if zarr_candidate is None else f"{zarr_candidate} or {raw_bin_path}"
    raise FileNotFoundError(f"No ephys file found (checked {checked}).")


def read_amplifier_recording(
    raw_bin_path: Path,
    num_channels: int,
    fs_hz: float,
    gain_to_uV: float = 1.0,
    offset_to_uV: float = 0.0,
):
    """Read an AmplifierData file as a SpikeInterface recording.

    Reads the compressed ``.zarr`` twin if present, else the raw ``.bin``
    (see ``resolve_ephys_file``).
    """
    import spikeinterface as si
    import spikeinterface.extractors as se

    from aeon.dj_pipeline.utils.spike_sorting_utils import read_bonsai_onix_arrow

    resolved = resolve_ephys_file(raw_bin_path)
    if resolved.suffix == ".zarr":
        # The compression library writes zarr from a plain read_binary (no gains),
        # so re-attach the gain/offset metadata the .bin branch sets, to keep the
        # two branches equivalent.
        rec = si.load(resolved)
        rec.set_channel_gains(gain_to_uV)
        rec.set_channel_offsets(offset_to_uV)
        return rec
    elif resolved.suffix == ".arrow":
        rec = read_bonsai_onix_arrow(
            resolved,
            sampling_frequency=fs_hz,
            gain_to_uV=gain_to_uV,
            offset_to_uV=offset_to_uV,
        )
        return rec
    return se.read_binary(
        resolved,
        sampling_frequency=fs_hz,
        dtype=np.uint16,
        num_channels=num_channels,
        gain_to_uV=gain_to_uV,
        offset_to_uV=offset_to_uV,
    )


def get_probe_id_and_part_number(
    metadata: dict | None, device_name: str, probe_label: str
) -> tuple[str | None, str]:
    """Extract probe identifier from metadata.

    For V2Beta hardware (no serial numbers): probe ID = "{device_name}_{label}"

    For V2 hardware: probe ID = serial number from GainCalibrationFileName.
        Returns None if the probe is disabled.

    Five metadata layouts are supported.
    The probe configuration is either inside a subdict indicated by probe label, e.g.:
        metadata/ephys/Headstage/ProbeA/
        metadata/Devices/NeuropixelsV2A/
        metadata/NeuropixelsV2A/
    Here, whether or not a probe is enabled can be found in this subdict
    Or indicated by headstage label, e.g.:
        metadata/Devices/NeuropixelsV2E/
        metdata/NeuropixelsV2E/
    Here, whether or not a probe is anabled can be found in `metadata`.

    Args:
        metadata: Parsed Metadata.yml dict, or None
        device_name: Hardware device name (e.g., "NeuropixelsV2Beta", "NeuropixelsV2")
        probe_label: Probe label from filename (e.g., "ProbeA", "ProbeB")

    Returns:
        Probe identifier string, or None for disabled probes.
    """
    default_id = f"{device_name}_{probe_label}"

    if metadata is None:
        return default_id, ""

    suffix = probe_label[len("Probe") :]  # "A", "B", ...
    probe_part_number = ""

    # There are five formats for the metadata. We want the probe block which is either in e.g.:
    # metadata["ephys"]["Headstage"]["ProbeA"]
    # metadata["Devices"]["NeuropixelsV2A"] <- V2A refers to the probe label
    # metadata["NeuropixelsV2"]
    # metadata["Devices"]["NeuropixelsV2E"] <- V2E refers to the headstage model
    # metadata["NeuroPixelsV2E"]

    if metadata_ephys := metadata.get("ephys"):
        probe_block = metadata_ephys["Headstage"][f"Probe{suffix}"]
        probe_configuration = probe_block["ProbeConfiguration"]
        enable = probe_block.get("Enable", "true")

        # for this metadata format, we can also get the probe_part_number
        implant_metadatas = metadata["subject"]["Implants"]
        for implant_metadata in implant_metadatas:
            if implant_metadata["Probe"] == f"Probe{suffix}":
                probe_part_number = implant_metadata.get("ProbePartNumber", "")
    else:
        device_metadata = metadata.get("Devices", metadata)

        if f"NeuropixelsV2{suffix}" in device_metadata:
            probe_block = device_metadata[f"NeuropixelsV2{suffix}"]
            probe_configuration = probe_block["ProbeConfiguration"]
            enable = probe_block.get("Enable", "true")

        else:
            headstage_block = device_metadata["NeuropixelsV2e"]
            # Either in e.g. ConfigurationA or e.g. ProbeConfigurationA
            probe_configuration = (
                headstage_block.get(f"ProbeConfiguration{suffix}")
                or headstage_block[f"Configuration{suffix}"]
            )

            # for this metadata, the enable is at e.g. root/ProbeA
            enable = device_metadata.get(f"Probe{suffix}", "true")

    if str(enable).lower() == "false":
        return None, ""

    gain_file = probe_configuration.get("GainCalibrationFileName")

    probe_id = _serial_from_gain_cal(gain_file) or default_id
    return probe_id, probe_part_number


def find_or_create_probe_insertion(
    experiment_name: str,
    subject: str | None,
    probe_id: str,
    probe_insertion_table,
    probe_table,
    probe_label,
    epoch_path,
) -> dict:
    """Find existing or create new ProbeInsertion for this (experiment, subject, probe).

    Returns the ProbeInsertion key: {experiment_name, subject, insertion_number}.

    Args:
        experiment_name: Experiment name
        subject: Subject name
        probe_id: Probe identifier (serial number)
        probe_insertion_table: The ProbeInsertion table class
        probe_table: The Probe table class
        probe_label: Label used in probe file (e.g. 'ProbeA')
        epoch_path: Path to the epoch directory

    Returns:
        Dict with ProbeInsertion PK fields
    """
    # Check if a ProbeInsertion already exists for this probe + subject + experiment
    existing = (probe_insertion_table & {"experiment_name": experiment_name, "probe": probe_id}).to_dicts()
    if existing:
        row = existing[0]
        return {
            "experiment_name": row["experiment_name"],
            "subject": row["subject"],
            "insertion_number": row["insertion_number"],
        }

    # See if we can read insertions from metadata
    metadata = parse_epoch_metadata(epoch_path)
    if metadata is None:
        raise ValueError(f"Cannot find probe metadata in {epoch_path}.")

    insertion_number = None
    subject_metadata = metadata.get("subject")
    if subject_metadata:
        subject = subject_metadata["Subject"]
        # using newest format (since golden arrow), where experimenter chooses insertion number
        implants_metadata = subject_metadata["Implants"]
        for probe_metadata in implants_metadata:
            if probe_metadata["Probe"] == probe_label:
                insertion_number = probe_metadata["InsertionNumber"]

    # if we didn't find any metadata for that probe label
    if insertion_number is None:
        # Create new ProbeInsertion with auto-assigned insertion_number
        existing_nums = (
            probe_insertion_table & {"experiment_name": experiment_name, "subject": subject}
        ).to_arrays("insertion_number")
        insertion_number = int(existing_nums.max()) + 1 if len(existing_nums) > 0 else 1

    probe_insertion_table.insert1(
        {
            "experiment_name": experiment_name,
            "subject": subject,
            "insertion_number": insertion_number,
            "probe": probe_id,
        }
    )
    logger.info(
        f"Created ProbeInsertion: experiment={experiment_name}, "
        f"subject={subject}, insertion_number={insertion_number}, probe={probe_id}"
    )
    return {
        "experiment_name": experiment_name,
        "subject": subject,
        "insertion_number": insertion_number,
    }


def read_probe_assignments(
    key: dict,
    epoch_path: Path,
    probe_labels: list[str],
    insertion_table,
    probe_info: dict[str, str],
    *,
    override_dir: "Path | None" = None,
) -> dict | None:
    """Read subject-probe mapping from file or carry forward from previous epoch.

    Priority:
    1. probe_assignments.json in ``override_dir`` (if provided)
    2. probe_assignments.json in the epoch directory on Ceph
    3. Carry-forward from most recent EphysEpoch (same experiment) with Insertion entries

    Carry-forward is scoped to the current experiment (experiment_name in key).
    It cannot cross experiment boundaries.

    Args:
        key: Epoch key (experiment_name, epoch_start)
        epoch_path: Path to epoch directory on Ceph
        probe_labels: Sorted list of probe labels discovered in this epoch
        insertion_table: The EphysEpochConfig.Insertion Part table class
        probe_info: Dict mapping probe_label -> probe_serial (built by caller
            from get_probe_id_and_part_number()). Used to translate serial-keyed
            JSON to label-keyed dict.
        override_dir: Optional local directory to check first. Useful when
            the epoch directory is read-only (e.g. Ceph without write perms).

    Returns:
        Dict mapping probe_label -> {"subject": str}
    """
    # Priority 1: override directory (local fallback for read-only Ceph)
    if override_dir is not None:
        override_path = Path(override_dir) / "probe_assignments.json"
        if override_path.exists():
            logger.info(f"Reading probe assignments from override: {override_path}")
            return _parse_probe_assignments_file(override_path, probe_info)

    # Priority 2: JSON file in epoch directory
    json_path = epoch_path / "probe_assignments.json"
    if json_path.exists():
        return _parse_probe_assignments_file(json_path, probe_info)

    # Priority 3: Carry-forward from most recent epoch in same experiment
    previous_insertions = (
        (
            insertion_table
            & {"experiment_name": key["experiment_name"]}
            & f'epoch_start < "{key["epoch_start"]}"'
        )
        .proj("probe_label", "subject")
        .to_dicts(order_by="epoch_start DESC")
    )

    if previous_insertions:
        # Use only entries from the most recent epoch (first row, ordered DESC)
        latest_start = previous_insertions[0]["epoch_start"]
        carried = {
            row["probe_label"]: {"subject": row["subject"]}
            for row in previous_insertions
            if row["epoch_start"] == latest_start
        }

        if carried:
            logger.info(
                f"Carried forward probe assignments from epoch {latest_start} "
                f"for {key['experiment_name']}: {carried}"
            )
            return carried

    # Nothing found - ok for new metadata format
    return None


def _parse_probe_assignments_file(json_path: Path, probe_info: dict[str, str]) -> dict:
    """Parse probe_assignments.json and translate serial-keyed entries to label-keyed.

    Args:
        json_path: Path to the JSON file
        probe_info: Dict mapping probe_label -> probe_serial (from EphysEpoch.make)

    Returns:
        Dict mapping probe_label -> {"subject": str}
    """
    data = json.loads(json_path.read_text())

    if "version" not in data:
        raise ValueError(
            f"probe_assignments.json at {json_path} is missing 'version' field. "
            f'Expected format: {{"version": 1, "probe_assignments": {{...}}}}'
        )
    if data["version"] != 1:
        raise ValueError(
            f"probe_assignments.json at {json_path} has unsupported version "
            f"{data['version']}. Only version 1 is supported."
        )
    if "probe_assignments" not in data:
        raise ValueError(
            f"probe_assignments.json at {json_path} is missing 'probe_assignments' "
            f'field. Expected format: {{"version": 1, "probe_assignments": {{...}}}}'
        )

    assignments_by_serial = data["probe_assignments"]

    # Translate serial -> label using probe_info (label -> serial)
    result = {}
    for label, serial in probe_info.items():
        if serial not in assignments_by_serial:
            raise ValueError(
                f"Probe serial '{serial}' (label '{label}') not found in "
                f"{json_path}. Available serials: {list(assignments_by_serial.keys())}. "
                f"Add an entry for this serial in the probe_assignments section."
            )
        entry = assignments_by_serial[serial]
        if "subject" not in entry:
            raise ValueError(f"Entry for serial '{serial}' in {json_path} is missing 'subject' field.")
        result[label] = {"subject": entry["subject"]}

    return result


def discover_epoch_probes(epoch_path: Path) -> tuple[str | None, Path | None, list[str]]:
    """Discover ephys device and probe labels in an epoch directory.

    Looks for known device subdirectories (NeuropixelsV2Beta, NeuropixelsV2)
    and parses probe labels from amplifier binary filenames.

    Args:
        epoch_path: Path to the epoch directory

    Returns:
        Tuple of (device_name, device_dir, sorted_probe_labels).
        If no ephys data found, returns (None, None, []).
    """
    device_name = None
    device_dir = None
    for subdir_name in DEVICE_NAMES:
        candidate = epoch_path / subdir_name
        if candidate.exists() and candidate.is_dir():
            device_name = subdir_name
            device_dir = candidate
            break

    if device_name is None or device_dir is None:
        return None, None, []

    amplifier_files = sorted(device_dir.glob(f"{device_name}_Probe*_AmplifierData_*.bin"))
    if not amplifier_files:
        return device_name, device_dir, []

    # e.g., "NeuropixelsV2Beta_ProbeA_AmplifierData_0.bin" -> "ProbeA"
    probe_labels = set()
    for f in amplifier_files:
        match = re.search(rf"{device_name}_(Probe[A-Z])_AmplifierData", f.name)
        if match:
            probe_labels.add(match.group(1))

    return device_name, device_dir, sorted(probe_labels)


def parse_epoch_metadata(epoch_path: Path) -> dict | None:
    """Parse Metadata.yml (JSON format) or Metadata.json from an epoch directory.

    Args:
        epoch_path: Path to the epoch directory

    Returns:
        Parsed metadata dict, or None if not found or unparseable.
    """
    metadata_path = None
    candidate_metadata_paths = [epoch_path / "Metadata.yml", epoch_path / "Metadata.json"]
    for candidate_metadata_path in candidate_metadata_paths:
        if candidate_metadata_path.exists():
            metadata_path = candidate_metadata_path
            break
    if metadata_path is None:
        logger.warning(f"Could not find Epoch Metadata file in {epoch_path}.")
        return None

    try:
        with open(metadata_path) as f:
            return json.load(f)  # JSON despite .yml extension
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"Failed to parse {metadata_path}: {e}")
        return None


def _probe_json_basename(pifn: str | None) -> str | None:
    """Return the basename of a (possibly Windows-style) ProbeInterfaceFileName.

    None/empty indicates a disabled/spoofed probe.
    """
    if pifn is None or pifn == "":
        return None
    return PureWindowsPath(pifn).name or Path(pifn).name


def parse_metadata_probe_configs(epoch_path: Path) -> dict[str, str | None]:
    """Extract per-probe config-file basenames from an epoch's Metadata.yml.

    Reads ``ProbeInterfaceFileName`` for each probe, supporting two layouts:
        New (>= 2026): top-level ``NeuropixelsV2A/B.ProbeConfiguration``.
        Old: ``Devices.NeuropixelsV2e.ConfigurationA/B``.

    Args:
        epoch_path: Path to the epoch directory containing Metadata.yml.

    Returns:
        Dict mapping ``"ProbeA" | "ProbeB" | ...`` to JSON basename or None.
        None indicates a disabled/spoofed probe (ProbeInterfaceFileName is
        null in the metadata).

    Raises:
        FileNotFoundError: If Metadata.yml doesn't exist.
    """
    data = parse_epoch_metadata(epoch_path)
    if data is None:
        raise FileNotFoundError(f"Could not find Epoch Metadata file in {epoch_path}.")

    result: dict[str, str | None] = {}

    metadata_ephys = data.get("ephys", {})

    if metadata_ephys:
        # then we're using version 3
        headstage_metadata = metadata_ephys.get("Headstage")
        for key, probe_data in headstage_metadata.items():
            if re.fullmatch(r"Probe[A-Z]", key):
                probeinterface_filename = probe_data["ProbeConfiguration"]["ProbeInterfaceFileName"]
                result[key] = _probe_json_basename(probeinterface_filename)
        return result

    # New metadata format: probe configs are top-level device blocks
    # "NeuropixelsV2A"/"NeuropixelsV2B", each with a single "ProbeConfiguration".
    new_blocks = {
        k: v
        for k, v in data.items()
        if re.fullmatch(r"NeuropixelsV2[A-Z]", k) and isinstance(v, dict) and "ProbeConfiguration" in v
    }
    if new_blocks:
        for dev_key, block in new_blocks.items():
            suffix = dev_key[len("NeuropixelsV2") :]  # "A", "B", ...
            probe_config = block.get("ProbeConfiguration") or {}
            pifn = probe_config.get("ProbeInterfaceFileName")
            result[f"Probe{suffix}"] = _probe_json_basename(pifn)
        return result

    # Old metadata format: Devices.NeuropixelsV2e.ConfigurationA/B.
    npx = data.get("Devices", {}).get("NeuropixelsV2e", {})
    for cfg_key, cfg_value in npx.items():
        if not cfg_key.startswith("Configuration"):
            continue
        suffix = cfg_key[len("Configuration") :]  # "A", "B", ...
        probe_label = f"Probe{suffix}"
        if not isinstance(cfg_value, dict):
            result[probe_label] = None
            continue
        result[probe_label] = _probe_json_basename(cfg_value.get("ProbeInterfaceFileName"))
    return result


def resolve_epoch_probe_json(
    raw_ephys_dir,
    epoch_path,
    config_file_name: str,
) -> Path:
    """Resolve a probeinterface JSON path by basename.

    Searches ``<raw_ephys_dir>/recording_configurations/`` (production layout)
    first, then ``<epoch_path>/`` (local-copy fallback for test/golden data),
    then ``<epoch_path>/<device_name>/`` for each known device.
    Raises FileNotFoundError if none has the file.
    """
    candidate_paths = [
        Path(raw_ephys_dir) / "recording_configurations" / config_file_name,
        Path(epoch_path) / config_file_name,
        *(Path(epoch_path) / device_name / config_file_name for device_name in DEVICE_NAMES),
    ]
    for candidate_path in candidate_paths:
        if candidate_path.exists():
            return candidate_path
    raise FileNotFoundError(
        f"Probe config JSON not found at any of: {', '.join(map(str, candidate_paths))}"
    )


def load_device_channel_map(json_path: Path) -> dict[int, int]:
    """Return {electrode_site_id: raw_channel_idx} for active contacts.

    Active contacts are those with ``device_channel_indices >= 0`` in the
    probeinterface JSON (-1 marks inactive).

    Args:
        json_path: Path to the probeinterface JSON.

    Raises:
        FileNotFoundError: If json_path doesn't exist.
        ValueError: If the JSON has no device_channel_indices or no active contacts.
    """
    with open(json_path) as f:
        pi_data = json.load(f)

    channel_map: dict[int, int] = {}
    for probe in pi_data.get("probes", []):
        contact_ids = probe.get("contact_ids", [])
        dci = probe.get("device_channel_indices")
        if dci is None:
            raise ValueError(
                f"No device_channel_indices in {json_path}. Cannot determine hardware channel mapping."
            )
        for cid, ch_idx_raw in zip(contact_ids, dci, strict=False):
            ch_idx = int(ch_idx_raw)
            if ch_idx >= 0:
                channel_map[int(cid)] = ch_idx

    if not channel_map:
        raise ValueError(f"No active contacts (device_channel_indices >= 0) in {json_path}.")

    return channel_map


def create_probe_type(
    probe_type: str,
    manufacturer: str,
    probe_name: str,
    probe_type_table,
) -> None:
    """Create a new probe type with electrode geometry from probeinterface.

    Args:
        probe_type: Unique identifier for the probe type
        manufacturer: Probe manufacturer (e.g., "neuropixels")
        probe_name: Specific probe model name (e.g., "NP2004")
        probe_type_table: The ProbeType table class
    """
    import probeinterface as pi

    electrode_df = pi.get_probe(manufacturer=manufacturer, probe_name=probe_name).to_dataframe()
    electrode_df.rename(
        columns={
            "contact_ids": "electrode_name",
            "shank_ids": "shank",
            "x": "x_coord",
            "y": "y_coord",
        },
        inplace=True,
    )
    electrode_df.shank = electrode_df.shank.apply(lambda x: x or 0)
    electrode_df["probe_type"] = probe_type
    electrode_df["electrode"] = electrode_df.index

    with probe_type_table.connection.transaction:
        probe_type_table.insert1({"probe_type": probe_type})
        probe_type_table.Electrode.insert(electrode_df, ignore_extra_fields=True)


def create_electrode_config(
    json_path,
    probe_type_table,
    electrode_config_table,
    *,
    config_name: str | None = None,
    probe_type_name: str | None = None,
) -> tuple[str, str]:
    """Populate ProbeType + ElectrodeConfig from a per-epoch probeinterface JSON.

    ProbeType.Electrode gets the full contact geometry (e.g. 5120 contacts for
    NP 2.0 multishank); ElectrodeConfig.Electrode gets the active subset where
    ``device_channel_indices != -1`` (typically 384). Idempotent.

    Defaults: ``probe_type`` from canonical-cased ``annotations["name"]`` (e.g.
    "Neuropixels 2.0 - multishank" → "neuropixels2.0-multishank");
    ``electrode_config_name`` from ``json_path.stem``.

    Returns:
        (probe_type, electrode_config_name).
    """
    import uuid

    import probeinterface as pi

    json_path = Path(json_path)
    probe_group = pi.read_probeinterface(str(json_path))
    if len(probe_group.probes) != 1:
        raise ValueError(f"Expected exactly one probe in {json_path}, got {len(probe_group.probes)}.")
    probe = probe_group.probes[0]

    if probe_type_name is None:
        raw_name = probe.annotations.get("name", "")
        probe_type_name = raw_name.lower().replace(" - ", "-").replace(" ", "")
    if not probe_type_name:
        raise ValueError(f"Cannot derive probe_type from {json_path} annotations")

    # Build electrode geometry dataframe for ProbeType.Electrode
    electrode_df = probe.to_dataframe()
    electrode_df.rename(
        columns={
            "contact_ids": "electrode_name",
            "shank_ids": "shank",
            "x": "x_coord",
            "y": "y_coord",
        },
        inplace=True,
    )
    electrode_df["shank"] = electrode_df["shank"].apply(lambda x: x if x else 0)
    electrode_df["probe_type"] = probe_type_name
    electrode_df["electrode"] = electrode_df.index

    # No explicit transaction — callers like EphysEpochConfig.make are already
    # inside a populate() transaction, and DataJoint forbids nesting.
    probe_type_table.insert1({"probe_type": probe_type_name}, skip_duplicates=True)
    probe_type_table.Electrode.insert(electrode_df, ignore_extra_fields=True, skip_duplicates=True)

    if config_name is None:
        config_name = json_path.stem

    dci = probe.device_channel_indices
    active_electrode_ids = [i for i, ch in enumerate(dci) if ch != -1]

    electrode_config_key = {
        "probe_type": probe_type_name,
        "electrode_config_name": config_name,
    }
    electrode_config_table.insert1(
        {
            **electrode_config_key,
            "electrode_config_description": f"From {json_path.name}",
            "electrode_config_hash": uuid.uuid4(),
        },
        skip_duplicates=True,
    )
    electrode_config_table.Electrode.insert(
        ({**electrode_config_key, "electrode": int(e)} for e in active_electrode_ids),
        skip_duplicates=True,
    )

    return probe_type_name, config_name


# ---------------------------------------------------------------------------
# ONIX/HARP timestamp resolution helpers
# (shared by EphysSyncModel.ingest and EphysChunk.ingest_chunks in ephys.py)
# ---------------------------------------------------------------------------


def resolve_raw_dir_and_epochs(
    experiment_name: str,
) -> "tuple[Path, dict[str, datetime]] | None":
    """Return (raw_ephys_dir, {epoch_dir_name: epoch_start}) or None.

    Only includes EphysEpoch rows that have a populated EphysEpochConfig
    (i.e. probe discovery succeeded — config failures raise during populate).
    """
    from aeon.dj_pipeline import acquisition
    from aeon.dj_pipeline.ephys import EphysEpoch, EphysEpochConfig

    exp_key = {"experiment_name": experiment_name}
    raw_dir_result = acquisition.Experiment.get_data_directory(exp_key, directory_type="raw-ephys")
    if raw_dir_result is None:
        logger.error(f"raw-ephys data directory not found for {experiment_name}")
        return None
    raw_dir = Path(raw_dir_result)

    ephys_epochs = (EphysEpoch & exp_key & EphysEpochConfig).proj("epoch_dir").to_dicts()

    epoch_dir_to_start: dict[str, datetime] = {}
    for ep in ephys_epochs:
        if ep["epoch_dir"]:
            top_dir = Path(ep["epoch_dir"]).parts[0]
            epoch_dir_to_start[top_dir] = ep["epoch_start"]

    return raw_dir, epoch_dir_to_start


def harp_to_naive(seconds: float) -> datetime:
    """Convert HARP seconds-since-1904 to a timezone-naive datetime (DJ-compatible)."""
    from swc.aeon.io import api as io_api

    dt = io_api.to_datetime(float(seconds))
    return dt.replace(tzinfo=None) if getattr(dt, "tzinfo", None) else dt


def find_nearest_window(window_starts, ts):
    """Index of the last window starting at or before each ``ts``.

    ``ts`` before every window resolves to index 0 (the earliest window is
    extrapolated backward instead of leaving ``ts`` unmatched).

    Args:
        window_starts: Sorted-ascending array of window start values.
        ts: Scalar or array of query values, same unit as ``window_starts``.

    Returns:
        Index (scalar for scalar ``ts``, array for array ``ts``) into ``window_starts``.
    """
    import numpy as np

    idx = np.clip(np.searchsorted(window_starts, ts, side="right") - 1, 0, None)
    return int(idx) if np.ndim(ts) == 0 else idx


def resolve_harp(sync_row: dict, onix_ts: int, _model_cache: "dict | None" = None) -> datetime:
    """Compute the HARP equivalent of an ONIX timestamp from a SyncModel row.

    Fast path: exact match against observed onix_ts_start/onix_ts_end boundaries
    — return the stored harp datetime directly (no model load required).
    Slow path: download the attached model bytes and call LinearRegression.predict.
    Caches loaded models in ``_model_cache`` if provided, keyed on
    ``sync_row["sync_start"]``, to avoid reloading the same model across multiple
    calls within a single ingestion iteration.

    Args:
        sync_row: A dict from EphysSyncModel.to_dicts() with all column values.
        onix_ts: ONIX hardware timestamp to convert.
        _model_cache: Optional dict for caching loaded joblib models within one
            ingestion iteration. Keyed on sync_row["sync_start"].

    Returns:
        Timezone-naive datetime representing the HARP equivalent.
    """
    import joblib
    import numpy as np

    if onix_ts == int(sync_row["onix_ts_start"]):
        harp_dt = sync_row["sync_start"]
        return harp_dt.replace(tzinfo=None) if getattr(harp_dt, "tzinfo", None) else harp_dt
    if onix_ts == int(sync_row["onix_ts_end"]):
        harp_dt = sync_row["sync_end"]
        return harp_dt.replace(tzinfo=None) if getattr(harp_dt, "tzinfo", None) else harp_dt

    cache_key = sync_row["sync_start"]
    if _model_cache is not None and cache_key in _model_cache:
        model = _model_cache[cache_key]
    else:
        model = joblib.load(sync_row["sync_model"])
        if _model_cache is not None:
            _model_cache[cache_key] = model

    harp_seconds = float(model.predict(np.array([[onix_ts]])).flatten()[0])
    return harp_to_naive(harp_seconds)
