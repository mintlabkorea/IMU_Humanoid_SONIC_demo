"""XDA callback classes for Awinda wireless master and MTw sensors.

Based on verified patterns from step2_connect_v2.py and step3_receive_data.py.
"""
from typing import Callable, Optional
from threading import Lock

import xsensdeviceapi as xda


class WirelessMasterCallback(xda.XsCallback):
    """Tracks MTw sensor wireless connections/disconnections.

    Args:
        on_change: Optional callback(device_id_str, connectivity_state) for GUI notification.
    """

    def __init__(self, on_change: Optional[Callable[[str, int], None]] = None):
        xda.XsCallback.__init__(self)
        self._lock = Lock()
        self._connected_mtws: set[str] = set()
        self._on_change = on_change

    def onConnectivityChanged(self, dev, state):
        did_str = dev.deviceId().toXsString()
        with self._lock:
            if state == xda.XCS_Wireless:
                self._connected_mtws.add(did_str)
            elif state == xda.XCS_Disconnected:
                self._connected_mtws.discard(did_str)

        if self._on_change is not None:
            self._on_change(did_str, state)

    def connected_count(self) -> int:
        with self._lock:
            return len(self._connected_mtws)

    def connected_ids(self) -> set[str]:
        with self._lock:
            return set(self._connected_mtws)


class MtwCallback(xda.XsCallback):
    """Receives and stores data packets from an individual MTw sensor.

    Also handles battery level responses via onInfoResponse.
    Based on awindamonitor_cpp pattern: requestBatteryLevel() triggers
    onInfoResponse with XIR_BatteryLevel, then read dev.batteryLevel().

    Args:
        device_id: Device ID string for identification.
    """

    def __init__(self, device_id: str):
        xda.XsCallback.__init__(self)
        self._lock = Lock()
        self._device_id = device_id
        self._latest_packet: Optional[xda.XsDataPacket] = None
        self._packet_count: int = 0
        self._battery_level: int = -1  # -1 = unknown

    def onLiveDataAvailable(self, dev, packet):
        with self._lock:
            # Must copy the packet — original is invalidated after callback returns
            self._latest_packet = xda.XsDataPacket(packet)
            self._packet_count += 1

    def onInfoResponse(self, dev, request):
        if request == xda.XIR_BatteryLevel:
            with self._lock:
                self._battery_level = dev.batteryLevel()

    def get_latest_packet(self) -> Optional[xda.XsDataPacket]:
        with self._lock:
            return self._latest_packet

    @property
    def device_id(self) -> str:
        return self._device_id

    @property
    def packet_count(self) -> int:
        with self._lock:
            return self._packet_count

    @property
    def battery_level(self) -> int:
        """Battery level in %. Returns -1 if unknown."""
        with self._lock:
            return self._battery_level
