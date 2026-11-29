"""Alimentation du poste pendant une campagne sur cluster (plusieurs heures, de nuit).

* ``keep_awake()`` : empêche la mise en veille automatique (inactivité) tant que la
  campagne tourne (Windows : SetThreadExecutionState, sans droits administrateur ;
  macOS : caffeinate). Ne protège PAS contre la fermeture du capot ni le bouton
  d'alimentation.
* ``on_battery()`` : True si le poste est sur batterie (Windows), None si inconnu.
"""
from __future__ import annotations

import contextlib
import shutil
import subprocess
import sys

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


_depth = 0


@contextlib.contextmanager
def keep_awake():
    global _depth
    if _depth > 0:                       # déjà actif (appel imbriqué) : ne rien relâcher en sortie
        _depth += 1
        try:
            yield True
        finally:
            _depth -= 1
        return
    _depth = 1
    active = False
    proc = None
    if sys.platform == "win32":
        import ctypes

        active = bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
    elif sys.platform == "darwin" and shutil.which("caffeinate"):
        proc = subprocess.Popen(["caffeinate", "-i"])
        active = True
    if active:
        print("[alim] mise en veille automatique désactivée pendant la campagne", flush=True)
    try:
        yield active
    finally:
        _depth = 0
        if sys.platform == "win32" and active:
            import ctypes

            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        if proc is not None:
            proc.terminate()


def on_battery() -> bool | None:
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class SYSTEM_POWER_STATUS(ctypes.Structure):
        _fields_ = [("ACLineStatus", wintypes.BYTE), ("BatteryFlag", wintypes.BYTE),
                    ("BatteryLifePercent", wintypes.BYTE), ("SystemStatusFlag", wintypes.BYTE),
                    ("BatteryLifeTime", wintypes.DWORD), ("BatteryFullLifeTime", wintypes.DWORD)]

    st = SYSTEM_POWER_STATUS()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)):
        return None
    if st.ACLineStatus == 0:
        return True
    if st.ACLineStatus == 1:
        return False
    return None
