from window_selector import select_window
from capture import capture_window
from ocr_engine import run_ocr
from preview_server import start_preview_server_in_background, update_preview_image
import time
import cv2
import os
import re
import numpy as np
from datetime import datetime


# 关键词规则：命中任意 keyword 即触发 action
# 你后续只需要增删这里的规则即可。
KEYWORD_RULES = [
    {
        "name": "抓鬼任务",
        "keywords": ["抓鬼"],
        "action": "start_ghost_hunt",
        "cooldown": 1.0,
    }
]

maps = {
    "傲来国": {
        "name": "aolai",
        "width": 223,
        "height": 150,
    },
    "宝象国": {
        # TODO
        "name": "baoxiang",
        "width": 159,
        "height": 119,
    },
    "大唐境外": {
        "name": "datangjingwai",
        "width": 638,
        "height": 119,
    },
    '建邺城': {
        "name": "jianyecheng",
        "width": 287,
        "height": 143,
    },
    '江南野外': {
        "name": "jiangnanyewai",
        "width": 159,
        "height": 119,
    },
    '女儿村': {
        "name": "nvercun",
        "width": 127,
        "height": 143,
    },
    '普陀山': {
        "name": "putuoshan",
        "width": 95,
        "height": 71,
    },
    '五庄观': {
        "name": "wuzhuangguan",
        "width": 99,
        "height": 74,
    },
    "西梁女国": {
        "name": "xiliangnvguo",
        "width": 163,
        "height": 123,
    },
    '长寿村': {
        "name": "changshoucun",
        "width": 159,
        "height": 208,
    },
    '朱紫国': {
        "name": "zhuziguo",
        "width": 191,
        "height": 119,
    },
}

map_names = set(maps.keys())
LAST_GHOST_HUNT_VERSION = None

def normalize_ocr_result(result):
    if result is None:
        return []
    if isinstance(result, str):
        return [result]
    return [str(x) for x in result if str(x).strip()]


def game_coord_to_pixel(x, y, map_logic_w, map_logic_h, img_w, img_h):
    """将游戏坐标（左下角原点）转换为图片像素坐标（左上角原点）。"""
    x = max(0.0, min(float(x), float(map_logic_w)))
    y = max(0.0, min(float(y), float(map_logic_h)))

    px = int(round((x / map_logic_w) * (img_w - 1))) if map_logic_w > 0 else 0
    py = int(round((1 - (y / map_logic_h)) * (img_h - 1))) if map_logic_h > 0 else 0
    return px, py


def choose_highlight_quadrants(x, y):
    """根据约束求交集，返回需要高亮的数学象限集合（1~4）。"""
    candidates = {1, 2, 3, 4}
    matched = False

    if x > 150 and y > 150:
        candidates &= {1}
        matched = True
    if x > 150:
        candidates &= {1, 4}
        matched = True
    if y > 150:
        candidates &= {1, 2}
        matched = True
    if y < 50:
        candidates &= {3, 4}
        matched = True
    if x < 50:
        candidates &= {2, 3}
        matched = True
    if x < 50 and y < 50:
        candidates &= {3}
        matched = True

    if x > y:
        candidates &= {1, 4}
        matched = True
    if x < y:
        candidates &= {2, 3}
        matched = True

    # 所有规则都没命中且 x/y 接近时，认为四象限都有可能，不标注。
    if not matched and abs(x - y) <= 20:
        return set()

    return candidates


def highlight_ellipse_quadrants(img, cx, cy, rx, ry, quadrants, color=(0, 0, 255), alpha=0.28):
    """在椭圆内按数学象限高亮指定区域。"""
    if not quadrants:
        return

    h, w = img.shape[:2]
    rx = max(1, int(rx))
    ry = max(1, int(ry))

    yy, xx = np.ogrid[:h, :w]
    ellipse_mask = (((xx - cx) / float(rx)) ** 2 + ((yy - cy) / float(ry)) ** 2) <= 1.0

    quadrant_mask = np.zeros((h, w), dtype=bool)
    for q in quadrants:
        if q == 1:
            # 数学第一象限：右上
            quadrant_mask |= (xx >= cx) & (yy <= cy)
        elif q == 2:
            # 数学第二象限：左上
            quadrant_mask |= (xx <= cx) & (yy <= cy)
        elif q == 3:
            # 数学第三象限：左下
            quadrant_mask |= (xx <= cx) & (yy >= cy)
        elif q == 4:
            # 数学第四象限：右下
            quadrant_mask |= (xx >= cx) & (yy >= cy)

    selected_region = ellipse_mask & quadrant_mask
    if not np.any(selected_region):
        return

    overlay = img.copy()
    overlay[selected_region] = color
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, dst=img)

# 下面是一些示例动作函数，你可以根据需要修改或添加新的动作函数。
# x，y 坐标都从左下角开始算，左下角为 (0,0)，右上角为 (地图宽度, 地图高度)
def ghost_hunt(map_name, x, y):
    global LAST_GHOST_HUNT_VERSION
    print(f"执行抓鬼任务 | map={map_name} | pos=({x},{y})")
    # 从 resource/map/{map_name}.jpg 里加载地图图片
    # 获取图片尺寸 (w,h)，计算坐标 (x,y) 在图片上的像素位置 (px, py)，并打印出来
    # 给这个位置画上一个红色的圆点
    # 最后把这张标记了位置的地图图片保存到 debug_frames/ghost_hunt_{map_name}_{timestamp}.jpg

    map_meta = maps.get(map_name)
    if not map_meta:
        print(f"未找到地图配置: {map_name}")
        return

    # map_path = os.path.join("resource", "map", f"{map_name}.jpg")
    map_path = os.path.join("resource", "map", f"{map_meta['name']}.jpg")
    if not os.path.exists(map_path):
        print(f"地图资源不存在: {map_path}")
        return
    
    # 加载地图图片
    map_img = cv2.imread(map_path)
    if map_img is None:
        print(f"地图图片加载失败: {map_path}")
        return
    
    h, w, _ = map_img.shape

    map_logic_w = map_meta.get("width")
    map_logic_h = map_meta.get("height")
    if not map_logic_w or not map_logic_h:
        print(
            f"地图逻辑尺寸不完整: map={map_name}, width={map_logic_w}, height={map_logic_h}，"
            f"将回退为图片尺寸"
        )
        map_logic_w = w
        map_logic_h = h

    try:
        x = int(x)
        y = int(y)
    except (TypeError, ValueError):
        print(f"坐标格式无效: x={x}, y={y}")
        return

    coord_version = f"{map_name}:{x},{y}"
    if coord_version == LAST_GHOST_HUNT_VERSION:
        return

    # 中心点：游戏坐标 -> 像素坐标
    px, py = game_coord_to_pixel(x, y, map_logic_w, map_logic_h, w, h)

    # 半径范围：游戏坐标半径 50，转换为像素半径
    # 注意不能用 (x+50,y) 与中心点做差来算半径，否则靠近边缘会被裁剪导致半径变小。
    # 应使用全局缩放比例，得到与位置无关的像素半径。
    game_radius = 50
    pixel_radius_x = max(1, int(round((game_radius / map_logic_w) * (w - 1)))) if map_logic_w > 0 else 1
    pixel_radius_y = max(1, int(round((game_radius / map_logic_h) * (h - 1)))) if map_logic_h > 0 else 1
    
    print(
        f"  图片尺寸: {w}x{h} | 逻辑尺寸: {map_logic_w}x{map_logic_h} | "
        f"像素位置: ({px}, {py}) | 像素半径: ({pixel_radius_x}, {pixel_radius_y})"
    )

    selected_quadrants = choose_highlight_quadrants(x, y)
    print(f"  命中高亮象限: {sorted(selected_quadrants)}")
    
    # 检查坐标是否在图片范围内
    if not (0 <= px < w and 0 <= py < h):
        print(f"  警告：坐标超出图片范围，将被截断")
        px = max(0, min(px, w - 1))
        py = max(0, min(py, h - 1))
    
    # 在该位置画一个红色圆点
    radius = 6
    color_bgr = (0, 0, 255)  # BGR 格式的红色
    thickness = -1  # -1 表示填充
    cv2.circle(map_img, (px, py), radius, color_bgr, thickness)

    # 画出以中心点为中心、逻辑半径 50 对应的像素范围
    # 即使超出边界 OpenCV 也会自动裁剪，这里额外打印日志便于确认范围是否越界。
    ellipse_left = px - pixel_radius_x
    ellipse_right = px + pixel_radius_x
    ellipse_top = py - pixel_radius_y
    ellipse_bottom = py + pixel_radius_y
    if ellipse_left < 0 or ellipse_top < 0 or ellipse_right >= w or ellipse_bottom >= h:
        print(
            f"  提示：范围圈部分超出图片边界 | bbox=({ellipse_left},{ellipse_top})-({ellipse_right},{ellipse_bottom})"
        )

    cv2.ellipse(map_img, (px, py), (pixel_radius_x, pixel_radius_y), 0, 0, 360, color_bgr, 2)

    # 象限分割线（横轴+纵轴）
    cv2.line(map_img, (max(0, px - pixel_radius_x), py), (min(w - 1, px + pixel_radius_x), py), color_bgr, 1)
    cv2.line(map_img, (px, max(0, py - pixel_radius_y)), (px, min(h - 1, py + pixel_radius_y)), color_bgr, 1)

    # 根据规则高亮部分象限
    highlight_ellipse_quadrants(
        map_img,
        cx=px,
        cy=py,
        rx=pixel_radius_x,
        ry=pixel_radius_y,
        quadrants=selected_quadrants,
        color=(0, 165, 255),  # 橙色高亮
        alpha=0.32,
    )

    # 更新预览页的内存帧，减少磁盘写入
    if update_preview_image(map_img):
        LAST_GHOST_HUNT_VERSION = coord_version
        print("  预览帧已刷新到内存")
    else:
        print("  预览帧刷新失败")

    # 如需保留磁盘落盘，可设置环境变量 SAVE_GHOST_HUNT_TO_DISK=1
    if os.getenv("SAVE_GHOST_HUNT_TO_DISK") == "1":
        output_path = os.path.join("debug_frames", "ghost_hunt.jpg")
        cv2.imwrite(output_path, map_img)
        print(f"  标记位置已保存: {output_path}")

def execute_action(action, matched_text, lines, img, frame_idx):
    if action == "start_ghost_hunt":
        for line in lines:
            if any(map_name in line for map_name in map_names):
                # 在句子 '在金銮殿（47,47）的唐皇' 中提取坐标 (47,47)
                match = re.search(r'(\d+)\s*[,，]\s*(\d+)', line)
                if match:
                    x, y = match.groups()

                    # 根据 maps 找对地名
                    for map_name in maps:
                        if map_name in line:
                            ghost_hunt(map_name, x, y)
                            break
                    return
        return
    else:
        print(f"[ACTION] unknown action={action} | text={matched_text}")

    print(f"[ACTION] unknown action={action} | text={matched_text}")


def handle_ocr_actions(result, img, frame_idx, last_trigger_time):
    lines = normalize_ocr_result(result)
    if not lines:
        return

    now = time.time()

    for line in lines:
        for rule in KEYWORD_RULES:
            if not any(k in line for k in rule["keywords"]):
                continue

            action = rule["action"]
            cooldown = float(rule.get("cooldown", 0.0))
            last = float(last_trigger_time.get(action, 0.0))

            if now - last < cooldown:
                continue

            execute_action(action, line, lines, img, frame_idx)
            last_trigger_time[action] = now


def main():
    hwnd, title = select_window()

    print("已选择:", title)
    print("开始OCR...")
    preview_server = start_preview_server_in_background()
    if preview_server is None:
        print("[PREVIEW] 预览服务未启动，继续仅执行 OCR。")

    os.makedirs("debug_frames", exist_ok=True)
    frame_idx = 0
    last_trigger_time = {}

    try:
        while True:
            frame_idx += 1
            try:
                img = capture_window(hwnd)
            except Exception as e:
                print(f"[CAPTURE] {e}")
                time.sleep(0.5)
                continue

            # regions 参数说明：
            # 1) normalized=True 时，坐标范围是 0~1，格式 (x1, y1, x2, y2)
            #    - x1/y1 是左上角，x2/y2 是右下角
            #    - 例：整图 (0.0, 0.0, 1.0, 1.0)
            #    - 例：左上四分之一区域 (0.0, 0.0, 0.5, 0.5)
            #    - 例：右上四分之一区域 (0.5, 0.0, 1.0, 0.5)
            #    - 例：底部聊天区 (0.02, 0.58, 0.98, 0.96)
            # 2) normalized=False 时，按像素填写 (x1, y1, x2, y2)
            #    - 例：1920x1080 画面底部区域 (40, 620, 1880, 1030)
            # 3) 可传多个区域，按列表填写：
            #    - regions=[(0.0,0.0,0.5,0.5), (0.5,0.0,1.0,0.5)]
            #    - 表示同时识别左上 + 右上两个区域
            # top_right_region = (0.75, 0.25, 1.0, 0.5) # 系统默认的任务栏位置
            # result = run_ocr(img, regions=[top_right_region], normalized=True)

            top_right_region = (120, 320, 330, 450) # 系统默认的任务栏位置
            result = run_ocr(img, regions=[top_right_region])

            # print("===== OCR结果 =====")
            # print(result)

            # 按关键词匹配执行动作（截图、日志等）
            handle_ocr_actions(result, img, frame_idx, last_trigger_time)

            time.sleep(2)
    except KeyboardInterrupt:
        print("\n收到退出信号，正在停止服务...")
    finally:
        if preview_server is not None:
            preview_server.shutdown()
            preview_server.server_close()
            print("[PREVIEW] 预览服务已停止")


if __name__ == "__main__":
    main()