import win32gui

def list_windows():
    result = []

    def enum(hwnd, _):
        if win32gui.IsWindowVisible(hwnd):
            title = win32gui.GetWindowText(hwnd)
            if title:
                result.append((hwnd, title))

    win32gui.EnumWindows(enum, None)
    return result


def select_window():
    windows = list_windows()

    for i, (_, title) in enumerate(windows):
        print(f"{i}: {title}")

    idx = int(input("请选择窗口编号: "))

    return windows[idx]