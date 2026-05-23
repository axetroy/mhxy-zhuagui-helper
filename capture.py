import ctypes
import mss
import win32gui
import numpy as np
import cv2


# 避免高 DPI 下坐标缩放导致截错区域
try:
    ctypes.windll.user32.SetProcessDPIAware()
except Exception:
    pass


def _get_client_monitor(hwnd):
    left, top, right, bottom = win32gui.GetClientRect(hwnd)
    x0, y0 = win32gui.ClientToScreen(hwnd, (left, top))
    x1, y1 = win32gui.ClientToScreen(hwnd, (right, bottom))

    return {
        "left": int(x0),
        "top": int(y0),
        "width": int(max(1, x1 - x0)),
        "height": int(max(1, y1 - y0)),
    }


def _get_window_monitor(hwnd):
    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    return {
        "left": int(left),
        "top": int(top),
        "width": int(max(1, right - left)),
        "height": int(max(1, bottom - top)),
    }


def _clip_to_virtual_screen(monitor):
    user32 = ctypes.windll.user32
    vx = int(user32.GetSystemMetrics(76))
    vy = int(user32.GetSystemMetrics(77))
    vw = int(user32.GetSystemMetrics(78))
    vh = int(user32.GetSystemMetrics(79))

    left = max(vx, monitor["left"])
    top = max(vy, monitor["top"])
    right = min(vx + vw, monitor["left"] + monitor["width"])
    bottom = min(vy + vh, monitor["top"] + monitor["height"])

    return {
        "left": int(left),
        "top": int(top),
        "width": int(max(1, right - left)),
        "height": int(max(1, bottom - top)),
    }


def _grab_bgr(sct, monitor):
    raw = np.array(sct.grab(monitor))
    return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)


def capture_window(hwnd):
    if not win32gui.IsWindow(hwnd):
        raise RuntimeError("窗口句柄无效")

    if win32gui.IsIconic(hwnd):
        raise RuntimeError("窗口已最小化，无法捕获有效画面")

    client_monitor = _clip_to_virtual_screen(_get_client_monitor(hwnd))
    window_monitor = _clip_to_virtual_screen(_get_window_monitor(hwnd))

    with mss.mss() as sct:
        img_client = _grab_bgr(sct, client_monitor)
        img_window = _grab_bgr(sct, window_monitor)

    # 自动挑选“信息量更高”的一张，避免某些窗口 client 区域全黑
    std_client = float(np.std(img_client))
    std_window = float(np.std(img_window))
    mean_client = float(np.mean(img_client))
    mean_window = float(np.mean(img_window))

    img = img_client if std_client >= std_window else img_window
    std_img = max(std_client, std_window)

    if std_img < 2.0:
        raise RuntimeError(
            "捕获到黑帧。请确认：1) 游戏窗口未被遮挡 2) 脚本与游戏权限一致(都用管理员或都不用) 3) 关闭独占全屏改为无边框/窗口化。"
            f" [client mean/std={mean_client:.2f}/{std_client:.2f}, window mean/std={mean_window:.2f}/{std_window:.2f}]"
        )

    return img