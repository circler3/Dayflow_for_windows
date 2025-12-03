import ctypes
import logging

logger = logging.getLogger(__name__)


class LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


def get_idle_seconds() -> int:
    """Return approximate user idle time in seconds using GetLastInputInfo."""
    try:
        last_input = LASTINPUTINFO()
        last_input.cbSize = ctypes.sizeof(LASTINPUTINFO)
        if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(last_input)):
            return 0
        tick_count = ctypes.windll.kernel32.GetTickCount()
        elapsed_ms = tick_count - last_input.dwTime
        return int(elapsed_ms / 1000)
    except Exception as e:
        logger.error(f"Idle detection failed: {e}")
        return 0


def make_is_idle_checker(threshold_seconds: int):
    """Create a callable that returns True when idle time >= threshold."""
    def _is_idle() -> bool:
        return get_idle_seconds() >= max(0, int(threshold_seconds))

    return _is_idle
