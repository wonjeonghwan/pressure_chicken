"""Map saved burner coordinates between the calibration image and a live frame."""

def reference_size(source, frame_size):
    reference = source.get("roi_reference_size") or source.get("resize")
    if reference:
        return tuple(reference)
    # Legacy configurations with an explicit acquisition size were calibrated in
    # VideoSource's output coordinates (it limits oversized frames to full HD).
    if source.get("type", "camera") == "camera" and ("frame_width" in source or "frame_height" in source):
        w = source.get("frame_width", 1920)
        h = source.get("frame_height", 1080)
        factor = min(1, 1920 / w, 1080 / h)
        return int(w * factor), int(h * factor)
    return tuple(frame_size)


def same_aspect(first, second):
    return first[0] * second[1] == second[0] * first[1]


def scale_roi(roi, original, target):
    x, y, w, h = roi
    sx, sy = target[0] / original[0], target[1] / original[1]
    left, top = round(x * sx), round(y * sy)
    return [left, top, max(1, round((x + w) * sx) - left), max(1, round((y + h) * sy) - top)]
