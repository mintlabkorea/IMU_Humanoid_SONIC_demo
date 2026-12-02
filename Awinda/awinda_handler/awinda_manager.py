"""Awinda connection manager with state machine.

Based on:
- awindamonitor_cpp/mainwindow.cpp (state machine, radio/measurement control)
- step3_receive_data.py (device lookup, callback attachment)
- awindaworkflow.html (state transitions)
"""
import atexit
import enum
from typing import Callable, Optional

import numpy as np
import xsensdeviceapi as xda

from .callbacks import MtwCallback, WirelessMasterCallback


class AwindaState(enum.Enum):
    DISCONNECTED = "Disconnected"
    CONNECTED = "Connected"
    RADIO_ON = "Radio On"
    MEASURING = "Measuring"
    ERROR = "Error"


def _quaternion_to_rotation_matrix(q) -> np.ndarray:
    """Convert XsQuaternion [w, x, y, z] to 3x3 rotation matrix."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - w*z),     2*(x*z + w*y)],
        [    2*(x*y + w*z), 1 - 2*(x*x + z*z),     2*(y*z - w*x)],
        [    2*(x*z - w*y),     2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ], dtype=np.float32)


# Gravity vector in ENU world frame (Z-up, gravity points down)
_GRAVITY_ENU = np.array([0.0, 0.0, -9.81], dtype=np.float32)


class AwindaManager:
    """Manages Awinda Station connection, MTw sensors, and data extraction.

    Args:
        on_state_change: Optional callback(new_state, message) for GUI notification.
        on_mtw_change: Optional callback(device_id_str, connectivity_state) for GUI notification.
    """

    def __init__(
        self,
        on_state_change: Optional[Callable[[AwindaState, str], None]] = None,
        on_mtw_change: Optional[Callable[[str, int], None]] = None,
    ):
        self._on_state_change = on_state_change
        self._on_mtw_change = on_mtw_change

        self._state = AwindaState.DISCONNECTED
        self._control: Optional[xda.XsControl] = None
        self._master = None
        self._master_callback: Optional[WirelessMasterCallback] = None
        self._mtw_callbacks: dict[str, tuple] = {}  # device_id -> (device, MtwCallback)

        atexit.register(self.shutdown)

    @property
    def state(self) -> AwindaState:
        return self._state

    def _set_state(self, new_state: AwindaState, message: str = ""):
        self._state = new_state
        if self._on_state_change is not None:
            self._on_state_change(new_state, message)

    # --- Connection ---

    def scan_and_connect(self) -> bool:
        """Scan ports, find Awinda Master, open port.

        Returns True on success.
        """
        if self._state not in (AwindaState.DISCONNECTED, AwindaState.ERROR):
            return False

        self._control = xda.XsControl_construct()
        if self._control == 0:
            self._set_state(AwindaState.ERROR, "Failed to construct XsControl")
            return False

        ports = xda.XsScanner_scanPorts()
        master_port = None
        for i in range(ports.size()):
            if ports[i].deviceId().isWirelessMaster():
                master_port = ports[i]
                break

        if master_port is None:
            self._set_state(AwindaState.ERROR, "No Awinda Master found")
            self._control.close()
            self._control = None
            return False

        if not self._control.openPort(master_port.portName(), master_port.baudrate()):
            self._set_state(AwindaState.ERROR, f"Could not open {master_port.portName()}")
            self._control.close()
            self._control = None
            return False

        self._master = self._control.device(master_port.deviceId())
        if self._master is None or self._master == 0:
            self._set_state(AwindaState.ERROR, "Could not get master device")
            self._control.close()
            self._control = None
            return False

        # Attach master callback
        self._master_callback = WirelessMasterCallback(on_change=self._on_mtw_change)
        self._master.addCallbackHandler(self._master_callback)

        # Disable radio if already enabled (clean state)
        if self._master.isRadioEnabled():
            self._master.disableRadio()

        master_id = master_port.deviceId().toXsString()
        product = self._master.productCode()
        self._set_state(
            AwindaState.CONNECTED,
            f"{product} ({master_id}) on {master_port.portName()}"
        )
        return True

    # --- Radio ---

    def enable_radio(self, channel: int = 19) -> bool:
        """Enable radio on the given channel. MTw sensors will start connecting.

        Returns True on success.
        """
        if self._state != AwindaState.CONNECTED:
            return False

        if not self._master.enableRadio(channel):
            self._set_state(AwindaState.ERROR, f"Failed to enable radio on channel {channel}")
            return False

        self._set_state(AwindaState.RADIO_ON, f"Channel {channel}, rate {self._master.updateRate()} Hz")
        return True

    def disable_radio(self) -> bool:
        """Disable radio and disconnect all MTw sensors."""
        if self._state not in (AwindaState.RADIO_ON, AwindaState.MEASURING):
            return False

        if self._state == AwindaState.MEASURING:
            self.stop_measurement()

        self._master.disableRadio()
        self._set_state(AwindaState.CONNECTED, "Radio disabled")
        return True

    def set_update_rate(self, rate: int) -> bool:
        """Set update rate. Must be called before gotoMeasurement (RADIO_ON state)."""
        if self._state != AwindaState.RADIO_ON:
            return False
        return self._master.setUpdateRate(rate)

    def set_xda_filter_profile(self, profile: str) -> dict[str, str]:
        """Set the host-side (XDA) sensor-fusion profile on every connected MTw.

        MTw exposes no onboard profiles; fusion runs in the XDA library, which
        offers 'human' (default, magnetometer-referenced heading) and 'VRU'
        (heading not taken from the magnetometer). Opt-in: nothing calls this
        unless a caller asks, so default behaviour is unchanged.

        Must be called in RADIO_ON -- after enable_radio() so the sensors are
        associated, before start_measurement().

        Returns {device_id: profile label read back from the device}, empty on
        wrong state. Read back rather than trusting the setter: a fresh MTw
        reports an empty profile until one is explicitly set.
        """
        if self._state != AwindaState.RADIO_ON or self._master_callback is None:
            return {}
        result = {}
        for mid_str in sorted(self._master_callback.connected_ids()):
            dev = self._control.device(xda.XsDeviceId(int(mid_str, 16)))
            if dev is None:
                continue
            try:
                dev.setXdaFilterProfile(profile)
                result[mid_str] = dev.xdaFilterProfile().label()
            except Exception as e:  # keep the other sensors going
                result[mid_str] = f"<failed: {e}>"
        return result

    def get_supported_update_rates(self) -> list[int]:
        """Get list of supported update rates (available after radio enabled)."""
        if self._master is None:
            return []
        rates = self._master.supportedUpdateRates()
        max_rate = self._master.maximumUpdateRate()
        return [rates[i] for i in range(rates.size()) if rates[i] <= max_rate]

    def get_update_rate(self) -> int:
        if self._master is None:
            return 0
        return self._master.updateRate()

    # --- Sensor info ---

    def connected_sensor_ids(self) -> set[str]:
        if self._master_callback is None:
            return set()
        return self._master_callback.connected_ids()

    def connected_sensor_count(self) -> int:
        if self._master_callback is None:
            return 0
        return self._master_callback.connected_count()

    # --- Measurement ---

    def start_measurement(self) -> bool:
        """Start measurement mode. Attaches data callbacks to each connected MTw.

        Returns True on success.
        """
        if self._state != AwindaState.RADIO_ON:
            return False

        if not self._master.gotoMeasurement():
            self._set_state(AwindaState.ERROR, "Failed to start measurement")
            return False

        # Attach callbacks to each connected MTw
        # Uses the device lookup pattern from step3_receive_data.py (lines 149-159)
        self._mtw_callbacks.clear()
        connected_ids = self._master_callback.connected_ids()

        for mid_str in sorted(connected_ids):
            did = xda.XsDeviceId(int(mid_str, 16))
            mtw_device = self._control.device(did)
            if mtw_device is not None:
                cb = MtwCallback(mid_str)
                mtw_device.addCallbackHandler(cb)
                self._mtw_callbacks[mid_str] = (mtw_device, cb)

        self._set_state(
            AwindaState.MEASURING,
            f"{len(self._mtw_callbacks)} sensor(s) measuring"
        )
        return True

    def stop_measurement(self) -> bool:
        """Stop measurement mode and remove MTw callbacks."""
        if self._state != AwindaState.MEASURING:
            return False

        # Remove MTw callbacks
        for mid_str, (dev, cb) in self._mtw_callbacks.items():
            dev.removeCallbackHandler(cb)
        self._mtw_callbacks.clear()

        self._master.gotoConfig()
        self._set_state(AwindaState.RADIO_ON, "Measurement stopped")
        return True

    # --- Data extraction ---

    def get_sensor_data(self) -> dict[str, dict]:
        """Extract latest R, a, w from each MTw sensor.

        Returns:
            dict mapping device_id_str to {'R': ndarray(3,3), 'a': ndarray(3), 'w': ndarray(3)}.
            Only includes sensors with available data.
        """
        result = {}
        for mid_str, (dev, cb) in self._mtw_callbacks.items():
            packet = cb.get_latest_packet()
            if packet is None:
                continue

            # Rotation matrix (sensor-to-world)
            if not packet.containsOrientation():
                continue
            q = packet.orientationQuaternion()
            R = _quaternion_to_rotation_matrix(q)

            # Acceleration: prefer freeAcceleration (world frame, gravity removed)
            if packet.containsFreeAcceleration():
                fa = packet.freeAcceleration()
                a = np.array([fa[0], fa[1], fa[2]], dtype=np.float32)
            elif packet.containsCalibratedAcceleration():
                # Fallback: remove gravity manually
                ca = packet.calibratedAcceleration()
                cal_acc = np.array([ca[0], ca[1], ca[2]], dtype=np.float32)
                # cal_acc is in sensor frame; transform to world and remove gravity
                a = R @ cal_acc - _GRAVITY_ENU  # equivalent to R @ (cal_acc - R^T @ g)
            else:
                a = np.zeros(3, dtype=np.float32)

            # Angular velocity (sensor frame)
            if packet.containsCalibratedGyroscopeData():
                gyr = packet.calibratedGyroscopeData()
                w = np.array([gyr[0], gyr[1], gyr[2]], dtype=np.float32)
            else:
                w = np.zeros(3, dtype=np.float32)

            # Magnetic field (sensor frame, a.u.). NaN when the MTw output
            # config omits mag -- lets the log itself reveal availability.
            if packet.containsCalibratedMagneticField():
                mf = packet.calibratedMagneticField()
                m = np.array([mf[0], mf[1], mf[2]], dtype=np.float32)
            else:
                m = np.full(3, np.nan, dtype=np.float32)

            result[mid_str] = {'R': R, 'a': a, 'w': w, 'm': m}

        return result

    def get_packet_counts(self) -> dict[str, int]:
        """Get packet count per sensor (for status display)."""
        return {
            mid_str: cb.packet_count
            for mid_str, (dev, cb) in self._mtw_callbacks.items()
        }

    # --- Battery ---

    def request_battery_level(self, device_id: str) -> None:
        """Request battery level for a single MTw sensor.

        Based on awindamonitor_cpp pattern: only one MTw can be queried at a time.
        Result arrives asynchronously via MtwCallback.onInfoResponse.
        """
        if device_id in self._mtw_callbacks:
            dev, cb = self._mtw_callbacks[device_id]
            dev.requestBatteryLevel()

    def get_battery_levels(self) -> dict[str, int]:
        """Get last known battery levels. -1 means unknown."""
        return {
            mid_str: cb.battery_level
            for mid_str, (dev, cb) in self._mtw_callbacks.items()
        }

    # --- Cleanup ---

    def shutdown(self):
        """Full cleanup: stop measurement, disable radio, close control."""
        if self._control is None:
            return

        try:
            if self._state == AwindaState.MEASURING:
                for mid_str, (dev, cb) in self._mtw_callbacks.items():
                    dev.removeCallbackHandler(cb)
                self._mtw_callbacks.clear()
                self._master.gotoConfig()

            if self._master is not None:
                if self._master.isRadioEnabled():
                    self._master.disableRadio()
                if self._master_callback is not None:
                    self._master.removeCallbackHandler(self._master_callback)

            self._control.close()
        except Exception:
            pass
        finally:
            self._control = None
            self._master = None
            self._master_callback = None
            self._state = AwindaState.DISCONNECTED
