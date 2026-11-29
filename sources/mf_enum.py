"""Enumerate Media Foundation capture identities in the same order as OpenCV MSMF.

Enumeration reads activation attributes only; it never activates a camera.
"""
import ctypes
from dataclasses import dataclass
import sys
import uuid


@dataclass(frozen=True)
class CameraDevice:
    index: int
    key: str
    location: str


def list_cameras() -> list[CameraDevice]:
    if sys.platform != "win32":
        return [CameraDevice(i, f"index:{i}", "") for i in range(10)]
    import winreg

    pointer = ctypes.c_void_p
    uint = ctypes.c_uint32
    ole = ctypes.windll.ole32
    platform = ctypes.windll.mfplat

    def guid(value):
        return ctypes.create_string_buffer(uuid.UUID(value).bytes_le)

    def call(obj, slot, types, *args):
        table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(pointer))).contents
        method = ctypes.WINFUNCTYPE(ctypes.c_long, pointer, *types)(table[slot])
        return method(obj, *args)

    def check(status):
        if status < 0:
            raise OSError(f"Media Foundation HRESULT 0x{status & 0xffffffff:08x}")

    # IMFAttributes::SetGUID and GetAllocatedString, as declared in mfobjects.h.
    source_type = guid("c60ac5fe-252a-478f-a0ef-bc8fa5f7cad3")
    video = guid("8ac3587a-4ae7-42d8-99e0-0a6013eef90f")
    symbolic_link = guid("58f0aad8-22bf-4f8a-bb3d-d2c4978c6e2f")
    com = ole.CoInitializeEx(None, 0)
    if com != -2147417850:  # RPC_E_CHANGED_MODE: the caller already initialized COM.
        check(com)
    attributes = pointer()
    devices = ctypes.POINTER(pointer)()
    count = uint()
    started = False
    try:
        check(platform.MFStartup(0x20070, 1))
        started = True
        check(platform.MFCreateAttributes(ctypes.byref(attributes), 1))
        check(call(attributes, 24, [pointer, pointer], source_type, video))
        check(ctypes.windll.mf.MFEnumDeviceSources(
            attributes, ctypes.byref(devices), ctypes.byref(count)))
        result = []
        for index in range(count.value):
            value = pointer()
            length = uint()
            check(call(pointer(devices[index]), 13, [pointer, pointer, pointer],
                       symbolic_link, ctypes.byref(value), ctypes.byref(length)))
            try:
                key = ctypes.wstring_at(value).casefold()
            finally:
                ole.CoTaskMemFree(value)
            parts = key.removeprefix('\\\\?\\').split("#")
            location = ""
            if len(parts) >= 3:
                instance_path = '\\'.join(["SYSTEM", "CurrentControlSet", "Enum", *parts[:3]])
                try:
                    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, instance_path) as entry:
                        location = winreg.QueryValueEx(entry, "LocationInformation")[0]
                except OSError:
                    pass
            result.append(CameraDevice(index, key, location))
        return result
    finally:
        if devices:
            for i in range(count.value):
                call(pointer(devices[i]), 2, [])
            ole.CoTaskMemFree(devices)
        if attributes:
            call(attributes, 2, [])
        if started:
            platform.MFShutdown()
        if com >= 0:
            ole.CoUninitialize()
