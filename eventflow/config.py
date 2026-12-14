"""Project-wide constants: paths, column groups, protocol parameters.

Keeping these in one place means every model and every experiment uses exactly
the same definitions, which is what makes the model comparison fair.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
RESULTS_CSV = ROOT / "experiments" / "results.csv"
FIGURE_DIR = ROOT / "reports" / "figures"



def rel(path: Path) -> str:
    """A path as it should appear in a message or a log: relative to the project.

    The logs under experiments/logs/ are committed, so they must not carry the
    directory layout of whichever machine produced them.
    """
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


TRAIN_CSV = DATA_DIR / "eventflow_train.csv"
TEST_CSV = DATA_DIR / "eventflow_test.csv"
TEST_LABELS_CSV = DATA_DIR / "eventflow_test_labels.csv"

RANDOM_STATE = 2210

# ---------------------------------------------------------------- protocol --
# Test sequences are prefixes of 90-250 events and we must predict the event
# that follows. Local validation therefore scores only predictions of events at
# index >= MIN_EVAL_POS, so validation numbers are comparable to test numbers.
MIN_EVAL_POS = 90

N_FOLDS = 5

# ----------------------------------------------------------------- columns --
TARGET = "event_type"
SEQ_ID = "sequence_id"
EVENT_INDEX = "event_index"
TIMESTAMP = "timestamp"

# The 14 event classes, in a fixed order used everywhere (probability column
# order, confusion matrices, saved predictions).
EVENT_CLASSES = [
    "COMPONENT_REPLACED",
    "CONTROL_ALERT",
    "COOLING_ACTIVATED",
    "COOLING_FAULT",
    "EMERGENCY_STOP",
    "LOAD_DECREASE",
    "LOAD_INCREASE",
    "MAINTENANCE_CHECK",
    "PRESSURE_WARNING",
    "RECOVERY",
    "ROUTINE_CHECK",
    "SENSOR_RESET",
    "TEMP_WARNING",
    "VIBRATION_WARNING",
]
N_CLASSES = len(EVENT_CLASSES)

# Sensor columns that carry measurable information about the next event.
SENSORS_INFORMATIVE = [
    "coolant_flow",
    "vibration_reading",
    "vibration_probe_b",
    "temperature_reading",
    "efficiency_estimate",
    "temp_probe_b",
    "control_signal",
    "power_draw",
    "load_reading",
    "pressure_reading",
    "acoustic_level",
]

# Columns the EDA showed to be uninformative (mutual information with the next
# event < 0.002 nats). Kept only so that ablation A8 can switch them back on.
SENSORS_UNINFORMATIVE = [
    "telemetry_ch_1",
    "telemetry_ch_2",
    "telemetry_ch_3",
    "telemetry_ch_4",
    "ambient_index",
]

ALL_SENSORS = SENSORS_INFORMATIVE + SENSORS_UNINFORMATIVE

# `subsystem` is a deterministic function of `event_type`, so it adds nothing.
# `device_family` / `firmware_channel` are constant within a sequence and have
# no measurable effect; `shift_code` / `operator_group` are sticky random walks.
CATEGORICAL_REDUNDANT = ["subsystem"]
CATEGORICAL_UNINFORMATIVE = [
    "device_family",
    "firmware_channel",
    "shift_code",
    "operator_group",
]

SEVERITY = "severity"
N_SEVERITY = 4

# Number of quantile buckets used to discretise the inter-event gap.
N_GAP_BUCKETS = 16
