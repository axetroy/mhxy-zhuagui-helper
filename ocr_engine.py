import cv2
import numpy as np
import onnxruntime as ort
import os
import re

try:
    from rapidocr_onnxruntime import RapidOCR
except Exception:
    RapidOCR = None


class OCREngine:
    def __init__(self):
        base_dir = os.path.join(os.path.dirname(__file__), "models")

        self.det_path = os.path.join(base_dir, "det.onnx")
        self.rec_path = os.path.join(base_dir, "rec.onnx")
        self.dict_path = os.path.join(base_dir, "dict.txt")

        # -----------------------
        # GPU（DirectML）
        # -----------------------
        available = ort.get_available_providers()
        self.use_dml = "DmlExecutionProvider" in available
        providers = []
        if self.use_dml:
            providers.append(("DmlExecutionProvider", {}))
        providers.append(("CPUExecutionProvider", {}))

        self.det_session = ort.InferenceSession(self.det_path, providers=providers)
        self.rec_session = ort.InferenceSession(self.rec_path, providers=providers)

        print("[OCR] ORT available providers:", available)
        print("[OCR] DET providers:", self.det_session.get_providers())
        print("[OCR] REC providers:", self.rec_session.get_providers())
        if not self.use_dml:
            print("[OCR][WARN] DmlExecutionProvider 不可用，当前只能走 CPU。")
            print("[OCR][WARN] 请确认安装 onnxruntime-directml，并避免与 onnxruntime 同时冲突安装。")

        # -----------------------
        # 字典
        # -----------------------
        with open(self.dict_path, "r", encoding="utf-8") as f:
            self.dict = [x.strip() for x in f.readlines()]

        self.rapid_ocr = None
        if RapidOCR is not None:
            try:
                self.rapid_ocr = RapidOCR(
                    det_model_path=self.det_path,
                    rec_model_path=self.rec_path,
                    rec_keys_path=self.dict_path,
                    det_use_dml=self.use_dml,
                    rec_use_dml=self.use_dml,
                    cls_use_dml=self.use_dml,
                    det_use_cuda=False,
                    rec_use_cuda=False,
                    cls_use_cuda=False,
                    no_cls=True,
                    print_verbose=False,
                    text_score=0.35,
                )
                print(f"[OCR] rapidocr initialized as primary OCR pipeline (use_dml={self.use_dml})")
            except Exception as e:
                print(f"[OCR][WARN] rapidocr init failed: {e}")

        # -----------------------
        # rec输入尺寸（安全处理）
        # -----------------------
        shape = self.rec_session.get_inputs()[0].shape
        out_shape = self.rec_session.get_outputs()[0].shape

        self.rec_h = int(shape[2]) if isinstance(shape[2], (int, np.integer)) else 48
        self.rec_w = int(shape[3]) if isinstance(shape[3], (int, np.integer)) else 320
        self.rec_classes = int(out_shape[-1]) if isinstance(out_shape[-1], (int, np.integer)) else None

        print(f"[OCR] rec input size: {self.rec_h} x {self.rec_w}")
        print(f"[OCR] rec classes: {self.rec_classes}, dict size: {len(self.dict)}")

        # -----------------------
        # 调试图片落盘配置
        # -----------------------
        self.debug_dir = "debug_preprocess"
        self.debug_save_variants = False
        self.debug_every_n = 1
        self.debug_seq = 0
        os.makedirs(self.debug_dir, exist_ok=True)
        self.debug_crop_dir = "debug_crops"
        os.makedirs(self.debug_crop_dir, exist_ok=True)

        # -----------------------
        # 可配置识别区域
        # -----------------------
        self.region_specs = []
        self.region_normalized = False

    # -----------------------
    # ROI（先稳定用）
    # -----------------------
    def roi(self, img):
        h, w = img.shape[:2]
        return img[int(h * 0.05):int(h * 0.95), int(w * 0.03):int(w * 0.97)]

    def _is_valid_text(self, text):
        s = text.strip()
        if not s:
            return False
        if re.fullmatch(r"[\[\]{}()|\\/\-_=+~`'\".,:;<>!@#$%^&*]+", s):
            return False
        return any(ch.isalnum() or ("\u4e00" <= ch <= "\u9fff") for ch in s)

    def build_image_variants(self, img):
        """
        构建多路预处理图，提升不同颜色/对比度文本召回。
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        _, bin_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # 黄色文本增强（游戏里常见）
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        yellow_mask = cv2.inRange(
            hsv,
            np.array([12, 50, 70], dtype=np.uint8),
            np.array([45, 255, 255], dtype=np.uint8),
        )
        yellow_mask = cv2.morphologyEx(
            yellow_mask,
            cv2.MORPH_DILATE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
            iterations=1,
        )

        # 小字放大 + 轻微锐化
        up = cv2.resize(img, None, fx=1.25, fy=1.25, interpolation=cv2.INTER_CUBIC)
        sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        up_sharp = cv2.filter2D(up, -1, sharpen_kernel)

        return [
            img,
            cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(bin_inv, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(yellow_mask, cv2.COLOR_GRAY2BGR),
            up,
            up_sharp,
        ]

    def save_debug_variants(self, variants, tag):
        if not self.debug_save_variants:
            return

        self.debug_seq += 1
        if self.debug_seq % self.debug_every_n != 0:
            return

        names = ["orig", "gray", "clahe", "bin_inv", "yellow_mask", "up", "up_sharp"]
        for i, v in enumerate(variants):
            name = names[i] if i < len(names) else f"var_{i}"
            out_path = os.path.join(self.debug_dir, f"{self.debug_seq:06d}_{tag}_{name}.png")
            cv2.imwrite(out_path, v)

    def preprocess_image_gray(self, img):
        """
        仅进行灰度处理，并转换回 BGR 供 OCR 模型输入。
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def _to_gray(self, img):
        if img is None or img.size == 0:
            return img
        if len(img.shape) == 2:
            return img
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    def _pp_gray(self, img):
        """彩色图 -> 灰度图"""
        return self._to_gray(img)

    def _pp_binarize(self, img):
        """灰度图 -> 二值图"""
        gray = self._to_gray(img)
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            7,
        )

    def _pp_denoise(self, img):
        """去噪"""
        gray = self._to_gray(img)
        return cv2.medianBlur(gray, 3)

    def _pp_contrast(self, img):
        """对比度增强（CLAHE）"""
        gray = self._to_gray(img)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        return clahe.apply(gray)

    def _pp_sharpen(self, img):
        """锐化"""
        gray = self._to_gray(img)
        sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        return cv2.filter2D(gray, -1, sharpen_kernel)

    def _estimate_skew_angle(self, img_gray):
        """估计图像倾斜角度（度）。"""
        if img_gray is None or img_gray.size == 0:
            return 0.0

        # 前景白字黑底，便于取非零点估计旋转框角度
        _, bw = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        pts = cv2.findNonZero(bw)
        if pts is None or len(pts) < 20:
            return 0.0

        rect = cv2.minAreaRect(pts)
        angle = float(rect[-1])
        if angle < -45:
            angle = 90 + angle
        return angle

    def _deskew(self, img_gray):
        """按估计角度做倾斜校正。"""
        angle = self._estimate_skew_angle(img_gray)
        if abs(angle) < 0.3:
            return img_gray

        h, w = img_gray.shape[:2]
        center = (w // 2, h // 2)
        m = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            img_gray,
            m,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return rotated

    def preprocess_for_ocr(self, img):
        """
        统一预处理管线：
        彩色图 -> 灰度化 -> 二值化 -> 去噪 -> 对比度增强 -> 锐化 -> 倾斜校正 -> BGR

        调试方式：你可以直接注释其中某一步，快速对比识别效果。
        """
        stage = img

        # 1) 灰度化
        stage = self._pp_gray(stage)
        # 2) 二值化
        # stage = self._pp_binarize(stage)
        # 3) 去噪
        # stage = self._pp_denoise(stage)
        # 4) 对比度增强
        # stage = self._pp_contrast(stage)
        # 5) 锐化
        # stage = self._pp_sharpen(stage)
        # 6) 倾斜校正
        # stage = self._deskew(stage)

        # OCR 输入仍用 BGR
        return cv2.cvtColor(stage, cv2.COLOR_GRAY2BGR)

    def set_regions(self, regions, normalized=False):
        """
        设置识别区域。
        regions 支持：
        - [(x1, y1, x2, y2), ...]
        - [{"x": x, "y": y, "w": w, "h": h}, ...]
        normalized=True 时按比例坐标（0~1）解释。
        """
        self.region_specs = regions or []
        self.region_normalized = bool(normalized)

    def clear_regions(self):
        self.region_specs = []
        self.region_normalized = False

    def _parse_region(self, spec):
        if isinstance(spec, dict):
            x = spec.get("x", 0)
            y = spec.get("y", 0)
            w = spec.get("w", 0)
            h = spec.get("h", 0)
            return float(x), float(y), float(x + w), float(y + h)

        if isinstance(spec, (list, tuple)) and len(spec) == 4:
            x1, y1, x2, y2 = spec
            return float(x1), float(y1), float(x2), float(y2)

        raise ValueError(f"非法区域配置: {spec}")

    def _resolve_regions(self, img, regions=None, normalized=None):
        h, w = img.shape[:2]

        specs = self.region_specs if regions is None else (regions or [])
        norm = self.region_normalized if normalized is None else bool(normalized)

        # 未指定时默认整图
        if not specs:
            return [(0, 0, w, h, img)]

        resolved = []
        for spec in specs:
            x1, y1, x2, y2 = self._parse_region(spec)

            if norm:
                x1 *= w
                x2 *= w
                y1 *= h
                y2 *= h

            # 允许用户传入反向坐标，自动纠正为左上/右下
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)

            x1 = max(0, min(w, int(round(x1))))
            y1 = max(0, min(h, int(round(y1))))
            x2 = max(0, min(w, int(round(x2))))
            y2 = max(0, min(h, int(round(y2))))

            if x2 <= x1 or y2 <= y1:
                continue

            crop = img[y1:y2, x1:x2]
            if crop.size > 0:
                resolved.append((x1, y1, x2, y2, crop))

        return resolved if resolved else [(0, 0, w, h, img)]

    def save_debug_crop(self, crop, tag):
        # 仅保留一张“最新裁剪灰度图”，每次覆盖
        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        out_path = os.path.join(self.debug_crop_dir, "latest_crop_gray.png")
        cv2.imwrite(out_path, gray_crop)

    def sort_reading_order(self, items):
        """
        将检测结果按阅读顺序排序：从上到下、同一行从左到右。
        items: [{"text": str, "conf": float, "x": float, "y": float, "h": float}]
        """
        if not items:
            return []

        hs = [max(1.0, float(it.get("h", 1.0))) for it in items]
        median_h = float(np.median(hs)) if hs else 20.0
        line_tol = max(8.0, 0.6 * median_h)

        rough_sorted = sorted(items, key=lambda it: (it["y"], it["x"]))
        lines = []

        for it in rough_sorted:
            placed = False
            for line in lines:
                if abs(it["y"] - line["y_ref"]) <= line_tol:
                    line["items"].append(it)
                    ys = [x["y"] for x in line["items"]]
                    line["y_ref"] = float(np.mean(ys))
                    placed = True
                    break

            if not placed:
                lines.append({"y_ref": it["y"], "items": [it]})

        lines.sort(key=lambda line: line["y_ref"])
        ordered = []
        for line in lines:
            line["items"].sort(key=lambda it: it["x"])
            ordered.extend(line["items"])

        return ordered

    def rapid_forward(self, img, debug_tag="region", offset_x=0, offset_y=0):
        if self.rapid_ocr is None:
            return []

        hits = []

        try:
            out, _ = self.rapid_ocr(img)
        except Exception:
            out = None

        if out:
            for item in out:
                if len(item) < 3:
                    continue
                box = item[0]
                text = str(item[1]).strip()
                conf = float(item[2])
                if conf < 0.22:
                    continue
                if not self._is_valid_text(text):
                    continue
                xs = [float(p[0]) for p in box]
                ys = [float(p[1]) for p in box]
                x = (min(xs) if xs else 0.0) + float(offset_x)
                y = (min(ys) if ys else 0.0) + float(offset_y)
                h = (max(ys) - min(ys)) if ys else 1.0
                hits.append({"text": text, "conf": conf, "x": x, "y": y, "h": h})

        if not hits:
            return []

        return self.sort_reading_order(hits)

    def detect_candidates(self, img):
        if img is None or img.size == 0:
            return []

        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        variants = [
            gray,
            cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray),
        ]

        boxes = []
        for g in variants:
            bw = cv2.adaptiveThreshold(
                g,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                31,
                7,
            )
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
            merged = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel, iterations=1)
            contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                x, y, bw_, bh_ = cv2.boundingRect(cnt)
                if bw_ < max(20, int(w * 0.02)) or bh_ < max(12, int(h * 0.015)):
                    continue
                if bh_ > int(h * 0.4):
                    continue
                if bw_ / max(bh_, 1) < 1.2:
                    continue

                pad_x = int(bw_ * 0.05)
                pad_y = int(bh_ * 0.2)
                x0 = max(0, x - pad_x)
                y0 = max(0, y - pad_y)
                x1 = min(w, x + bw_ + pad_x)
                y1 = min(h, y + bh_ + pad_y)
                boxes.append((x0, y0, x1, y1))

        # 游戏常见文本带兜底
        bands = [(0.58, 0.72), (0.70, 0.84), (0.82, 0.96), (0.30, 0.48)]
        for top, bottom in bands:
            y0 = int(h * top)
            y1 = int(h * bottom)
            if y1 - y0 > 10:
                boxes.append((int(w * 0.03), y0, int(w * 0.97), y1))

        if not boxes:
            return [img]

        # 去重后按阅读顺序排序
        uniq = []
        seen = set()
        for b in boxes:
            key = (b[0] // 8, b[1] // 8, b[2] // 8, b[3] // 8)
            if key in seen:
                continue
            seen.add(key)
            uniq.append(b)
        uniq.sort(key=lambda b: (b[1] // 20, b[0]))

        crops = [img[y0:y1, x0:x1] for (x0, y0, x1, y1) in uniq]
        return [c for c in crops if c.size > 0]

    # -----------------------
    # rec预处理
    # -----------------------
    def preprocess_rec(self, img, normalize=True):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        h, w = img.shape[:2]
        ratio = w / max(h, 1)
        target_w = min(self.rec_w, max(8, int(np.ceil(self.rec_h * ratio))))

        resized = cv2.resize(img, (target_w, self.rec_h))
        canvas = np.zeros((self.rec_h, self.rec_w, 3), dtype=np.uint8)
        canvas[:, :target_w, :] = resized

        img = canvas.astype(np.float32) / 255.0
        if normalize:
            img = (img - 0.5) / 0.5

        img = np.transpose(img, (2, 0, 1))

        img = np.expand_dims(img, 0)

        return img

    # -----------------------
    # rec推理（核心修复点）
    # -----------------------
    def rec_forward(self, img):
        input_name = self.rec_session.get_inputs()[0].name

        # 兼容不同导出模型：先尝试归一化，再尝试非归一化
        variants = [
            self.preprocess_rec(img, normalize=True),
            self.preprocess_rec(img, normalize=False),
        ]

        best = []
        for x in variants:
            outputs = self.rec_session.run(None, {input_name: x})
            decoded = self.decode(outputs)
            if len(decoded) > len(best):
                best = decoded
            if decoded:
                break

        return best

    # -----------------------
    # decode（简化稳定版）
    # -----------------------
    def decode(self, outputs):
        try:
            pred = outputs[0]

            results = []

            for seq in pred:
                idx_seq = np.argmax(seq, axis=-1)
                probs = np.max(seq, axis=-1)

                text = ""
                prev = -1
                confs = []
                for i, idx in enumerate(idx_seq):
                    idx = int(idx)

                    # CTC: 跳过 blank 和重复字符
                    if idx == 0 or idx == prev:
                        prev = idx
                        continue

                    char_pos = idx - 1
                    if 0 <= char_pos < len(self.dict):
                        text += self.dict[char_pos]
                        confs.append(float(probs[i]))
                    prev = idx

                avg_conf = float(np.mean(confs)) if confs else 0.0
                if text and self._is_valid_text(text) and ((len(text) >= 2 and avg_conf >= 0.2) or (len(text) == 1 and avg_conf >= 0.55)):
                    results.append(text)

            return results

        except Exception as e:
            return [f"decode_error: {e}"]

    # -----------------------
    # OCR入口
    # -----------------------
    def ocr(self, img, regions=None, normalized=None):
        cv2.imwrite("debug.png", img)

        selected_regions = self._resolve_regions(img, regions=regions, normalized=normalized)

        merged_items = []
        merged_text_fallback = []
        for idx, (x1, y1, x2, y2, region) in enumerate(selected_regions):
            pre_region = self.preprocess_for_ocr(region)
            # self.save_debug_crop(pre_region, f"region_{idx}_{x1}_{y1}_{x2}_{y2}")
            # 优先走 rapidocr（det+rec 一体），准确率通常更高
            rapid_items = self.rapid_forward(
                pre_region,
                debug_tag=f"region_{idx}_{x1}_{y1}_{x2}_{y2}",
                offset_x=x1,
                offset_y=y1,
            )
            if rapid_items:
                merged_items.extend(rapid_items)

            # rapid 失败再走手写流水线兜底
            if not rapid_items:
                for crop in self.detect_candidates(pre_region):
                    merged_text_fallback.extend(self.rec_forward(crop))

        if merged_items:
            ordered_items = self.sort_reading_order(merged_items)
            return [it["text"] for it in ordered_items if it["text"].strip()]

        return [t for t in merged_text_fallback if t.strip()]

    def ocr_file(self, image_path, regions=None, normalized=None):
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"无法读取图片: {image_path}")
        return self.ocr(img, regions=regions, normalized=normalized)


# =========================
# 全局实例
# =========================
ocr_engine = OCREngine()


def run_ocr(image, regions=None, normalized=None):
    return ocr_engine.ocr(image, regions=regions, normalized=normalized)


def run_ocr_file(image_path, regions=None, normalized=None):
    return ocr_engine.ocr_file(image_path, regions=regions, normalized=normalized)