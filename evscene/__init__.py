"""evscene: scenario-based synthetic event-camera datasets with ground-truth labels."""
__version__ = "0.1.0.dev0"

from .events import EventArray, EVENT_DTYPE
from .sensor import DVSSensor, SensorConfig, PRESETS, make_config
