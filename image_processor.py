"""
图像处理模块 - 光镜照片的预处理、分割与后处理
Image processing module for microscope photo preprocessing, segmentation & post-processing.
"""

import cv2
import numpy as np
from skimage import filters, morphology, segmentation, exposure, feature
from skimage.measure import label, regionprops
from scipy import ndimage
from typing import Tuple, Optional, List, Dict
from enum import Enum


class ThresholdMethod(Enum):
    """可选的二值化方法"""
    OTSU = "otsu"                # 大津法（全局自适应）
    ADAPTIVE_GAUSSIAN = "adaptive_gaussian"  # 自适应高斯
    ADAPTIVE_MEAN = "adaptive_mean"          # 自适应均值
    MANUAL = "manual"            # 手动阈值
    YEN = "yen"                  # Yen 法
    TRIANGLE = "triangle"        # 三角形法
    LI = "li"                    # Li 最小交叉熵
    SAUVOLA = "sauvola"          # Sauvola 局部阈值


class ImageProcessor:
    """
    光镜孔隙图像处理器

    支持多种预处理流水线、二值化方法和后处理操作，
    用于从材料显微照片中精确分割孔隙区域。
    """

    def __init__(self, scale_factor: float = 1.0):
        """
        参数
        ----------
        scale_factor : float
            像素到物理单位的转换系数 (μm/pixel)。
            如果未知，可设为 1.0，结果将以像素为单位。
        """
        self.scale_factor = scale_factor
        self.original_image: Optional[np.ndarray] = None
        self.gray_image: Optional[np.ndarray] = None
        self.binary_mask: Optional[np.ndarray] = None
        self.processed_mask: Optional[np.ndarray] = None
        self._processing_steps: List[str] = []

    # ------------------------------------------------------------------
    # 图像加载
    # ------------------------------------------------------------------

    def load_image(self, path: str) -> np.ndarray:
        """加载图像并保存原始副本"""
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"无法加载图像: {path}")
        self.original_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.original_image

    def load_image_from_array(self, arr: np.ndarray) -> np.ndarray:
        """从 numpy 数组加载图像"""
        if arr.ndim == 2:
            self.original_image = np.stack([arr] * 3, axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 3:
            self.original_image = arr.copy()
        elif arr.ndim == 3 and arr.shape[2] == 4:
            self.original_image = arr[:, :, :3].copy()
        else:
            raise ValueError(f"不支持的数组形状: {arr.shape}")
        return self.original_image

    # ------------------------------------------------------------------
    # 预处理方法
    # ------------------------------------------------------------------

    def to_grayscale(self, method: str = "luminosity") -> np.ndarray:
        """转换为灰度图

        参数
        ----------
        method : str
            'luminosity' - 加权亮度 (0.299R + 0.587G + 0.114B)
            'average'    - 简单平均
            'red'        - 仅红色通道
            'green'      - 仅绿色通道
            'blue'       - 仅蓝色通道
        """
        if self.original_image is None:
            raise RuntimeError("请先加载图像")

        if method == "luminosity":
            self.gray_image = cv2.cvtColor(self.original_image, cv2.COLOR_RGB2GRAY)
        elif method == "average":
            self.gray_image = np.mean(self.original_image, axis=2).astype(np.uint8)
        elif method in ("red", "green", "blue"):
            channel_map = {"red": 0, "green": 1, "blue": 2}
            self.gray_image = self.original_image[:, :, channel_map[method]]
        else:
            raise ValueError(f"未知灰度方法: {method}")

        self._processing_steps.append(f"灰度转换 ({method})")
        return self.gray_image

    def denoise(self,
                method: str = "gaussian",
                kernel_size: int = 5,
                sigma: float = 1.0) -> np.ndarray:
        """降噪处理

        参数
        ----------
        method : str
            'gaussian'  - 高斯滤波
            'median'    - 中值滤波（对椒盐噪声有效）
            'bilateral' - 双边滤波（保边）
            'nlm'       - 非局部均值去噪
        """
        if self.gray_image is None:
            raise RuntimeError("请先转换灰度图")

        if method == "gaussian":
            self.gray_image = cv2.GaussianBlur(
                self.gray_image, (kernel_size, kernel_size), sigma)
        elif method == "median":
            self.gray_image = cv2.medianBlur(self.gray_image, kernel_size)
        elif method == "bilateral":
            self.gray_image = cv2.bilateralFilter(
                self.gray_image, kernel_size, sigma * 50, sigma * 50)
        elif method == "nlm":
            self.gray_image = cv2.fastNlMeansDenoising(
                self.gray_image, None, sigma * 10, 7, 21)
        else:
            raise ValueError(f"未知降噪方法: {method}")

        self._processing_steps.append(f"降噪 ({method}, k={kernel_size})")
        return self.gray_image

    def enhance_contrast(self,
                         method: str = "clahe",
                         clip_limit: float = 2.0) -> np.ndarray:
        """对比度增强

        参数
        ----------
        method : str
            'clahe'       - 自适应直方图均衡化
            'equalize'    - 全局直方图均衡化
            'stretch'     - 线性对比度拉伸
            'gamma'       - Gamma 校正
        """
        if self.gray_image is None:
            raise RuntimeError("请先转换灰度图")

        if method == "clahe":
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
            self.gray_image = clahe.apply(self.gray_image)
        elif method == "equalize":
            self.gray_image = cv2.equalizeHist(self.gray_image)
        elif method == "stretch":
            p2, p98 = np.percentile(self.gray_image, (2, 98))
            self.gray_image = np.clip(
                (self.gray_image - p2) * 255.0 / (p98 - p2), 0, 255).astype(np.uint8)
        elif method == "gamma":
            mean_val = np.mean(self.gray_image) / 255.0
            gamma = np.log(0.5) / np.log(mean_val) if mean_val > 0 else 1.0
            self.gray_image = np.power(
                self.gray_image / 255.0, gamma) * 255
            self.gray_image = self.gray_image.astype(np.uint8)

        self._processing_steps.append(f"对比度增强 ({method})")
        return self.gray_image

    # ------------------------------------------------------------------
    # 二值化（阈值分割）
    # ------------------------------------------------------------------

    def threshold(self,
                  method: ThresholdMethod = ThresholdMethod.OTSU,
                  manual_value: int = 127,
                  block_size: int = 51,
                  c_constant: int = 5,
                  invert: bool = False) -> np.ndarray:
        """二值化分割

        参数
        ----------
        method : ThresholdMethod
            阈值方法
        manual_value : int
            手动阈值 (仅 MANUAL 模式)
        block_size : int
            自适应阈值块大小 (仅 ADAPTIVE_* 模式)
        c_constant : int
            自适应阈值常数
        invert : bool
            是否反转二值图（默认黑色=孔隙，白色=基质）
        """
        if self.gray_image is None:
            raise RuntimeError("请先转换灰度图")

        if method == ThresholdMethod.OTSU:
            thresh_val = filters.threshold_otsu(self.gray_image)
            self.binary_mask = (self.gray_image < thresh_val).astype(np.uint8) * 255

        elif method == ThresholdMethod.YEN:
            thresh_val = filters.threshold_yen(self.gray_image)
            self.binary_mask = (self.gray_image < thresh_val).astype(np.uint8) * 255

        elif method == ThresholdMethod.TRIANGLE:
            thresh_val = filters.threshold_triangle(self.gray_image)
            self.binary_mask = (self.gray_image < thresh_val).astype(np.uint8) * 255

        elif method == ThresholdMethod.LI:
            thresh_val = filters.threshold_li(self.gray_image)
            self.binary_mask = (self.gray_image < thresh_val).astype(np.uint8) * 255

        elif method == ThresholdMethod.ADAPTIVE_GAUSSIAN:
            block_size = block_size if block_size % 2 == 1 else block_size + 1
            self.binary_mask = cv2.adaptiveThreshold(
                self.gray_image, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV if not invert else cv2.THRESH_BINARY,
                block_size, c_constant)

        elif method == ThresholdMethod.ADAPTIVE_MEAN:
            block_size = block_size if block_size % 2 == 1 else block_size + 1
            self.binary_mask = cv2.adaptiveThreshold(
                self.gray_image, 255,
                cv2.ADAPTIVE_THRESH_MEAN_C,
                cv2.THRESH_BINARY_INV if not invert else cv2.THRESH_BINARY,
                block_size, c_constant)

        elif method == ThresholdMethod.SAUVOLA:
            window_size = max(block_size, 15)
            if window_size % 2 == 0:
                window_size += 1
            thresh_sauvola = filters.threshold_sauvola(
                self.gray_image, window_size=window_size, k=0.2)
            self.binary_mask = (self.gray_image < thresh_sauvola).astype(np.uint8) * 255

        elif method == ThresholdMethod.MANUAL:
            if invert:
                self.binary_mask = (self.gray_image > manual_value).astype(np.uint8) * 255
            else:
                self.binary_mask = (self.gray_image < manual_value).astype(np.uint8) * 255

        if invert and method not in (ThresholdMethod.ADAPTIVE_GAUSSIAN,
                                      ThresholdMethod.ADAPTIVE_MEAN,
                                      ThresholdMethod.MANUAL):
            self.binary_mask = 255 - self.binary_mask

        self._processing_steps.append(
            f"二值化 ({method.value}, invert={invert})")
        return self.binary_mask

    # ------------------------------------------------------------------
    # 后处理
    # ------------------------------------------------------------------

    def post_process(self,
                     remove_small: int = 0,
                     remove_large: int = 0,
                     fill_holes: bool = True,
                     morphological_close: bool = True,
                     close_kernel_size: int = 3,
                     morphological_open: bool = False,
                     open_kernel_size: int = 3,
                     edge_exclusion: int = 0) -> np.ndarray:
        """后处理：清理二值掩膜

        参数
        ----------
        remove_small : int
            移除小于此面积（像素）的区域
        remove_large : int
            移除大于此面积（像素）的区域
        fill_holes : bool
            填充孔隙内部空洞
        morphological_close : bool
            形态学闭运算（连接邻近孔隙）
        close_kernel_size : int
            闭运算核大小
        morphological_open : bool
            形态学开运算（去除小噪点）
        open_kernel_size : int
            开运算核大小
        edge_exclusion : int
            排除图像边缘区域的宽度（像素）
        """
        if self.binary_mask is None:
            raise RuntimeError("请先进行二值化")

        mask = self.binary_mask.copy()

        # 排除边缘
        if edge_exclusion > 0:
            mask[:edge_exclusion, :] = 0
            mask[-edge_exclusion:, :] = 0
            mask[:, :edge_exclusion] = 0
            mask[:, -edge_exclusion:] = 0

        # 形态学开运算（先腐蚀后膨胀，去噪）
        if morphological_open:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (open_kernel_size, open_kernel_size))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # 形态学闭运算（先膨胀后腐蚀，连接相邻区域）
        if morphological_close:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (close_kernel_size, close_kernel_size))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # 填充空洞
        if fill_holes:
            mask = ndimage.binary_fill_holes(mask).astype(np.uint8) * 255

        # 按大小过滤连通区域
        if remove_small > 0 or remove_large > 0:
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                mask, connectivity=8)
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                if (remove_small > 0 and area < remove_small) or \
                   (remove_large > 0 and area > remove_large):
                    mask[labels == i] = 0

        self.processed_mask = mask
        self._processing_steps.append(
            f"后处理 (remove_small={remove_small}, fill_holes={fill_holes}, "
            f"close={morphological_close}, open={morphological_open})")
        return self.processed_mask

    # ------------------------------------------------------------------
    # 完整流水线
    # ------------------------------------------------------------------

    def run_pipeline(self,
                     gray_method: str = "luminosity",
                     denoise_method: str = "gaussian",
                     denoise_kernel: int = 5,
                     contrast_method: str = "clahe",
                     threshold_method: ThresholdMethod = ThresholdMethod.OTSU,
                     manual_thresh: int = 127,
                     adaptive_block: int = 51,
                     adaptive_c: int = 5,
                     threshold_invert: bool = False,
                     remove_small: int = 50,
                     fill_holes: bool = True,
                     morph_close: bool = True,
                     close_kernel: int = 3,
                     morph_open: bool = True,
                     open_kernel: int = 3,
                     edge_exclusion: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """一键执行完整处理流水线

        返回 (processed_mask, gray_image)
        """
        self._processing_steps.clear()

        self.to_grayscale(method=gray_method)
        self.denoise(method=denoise_method, kernel_size=denoise_kernel)
        self.enhance_contrast(method=contrast_method)
        self.threshold(
            method=threshold_method,
            manual_value=manual_thresh,
            block_size=adaptive_block,
            c_constant=adaptive_c,
            invert=threshold_invert)
        self.post_process(
            remove_small=remove_small,
            fill_holes=fill_holes,
            morphological_close=morph_close,
            close_kernel_size=close_kernel,
            morphological_open=morph_open,
            open_kernel_size=open_kernel,
            edge_exclusion=edge_exclusion)

        return self.processed_mask, self.gray_image

    # ------------------------------------------------------------------
    # 分析工具
    # ------------------------------------------------------------------

    def get_pore_properties(self) -> List[Dict]:
        """获取每个孔隙的几何属性"""
        if self.processed_mask is None:
            raise RuntimeError("请先完成图像处理")

        label_img = label(self.processed_mask > 0)
        props = regionprops(label_img)

        results = []
        for i, p in enumerate(props):
            results.append({
                "id": i + 1,
                "area_pixels": p.area,
                "area_physical": p.area * self.scale_factor ** 2,
                "perimeter_pixels": p.perimeter,
                "perimeter_physical": p.perimeter * self.scale_factor,
                "equivalent_diameter_pixels": p.equivalent_diameter_area,
                "equivalent_diameter_physical":
                    p.equivalent_diameter_area * self.scale_factor,
                "circularity": (4 * np.pi * p.area) / (p.perimeter ** 2)
                if p.perimeter > 0 else 0,
                "centroid": p.centroid,
                "bbox": p.bbox,  # (min_row, min_col, max_row, max_col)
                "major_axis_length": p.axis_major_length,
                "minor_axis_length": p.axis_minor_length,
                "orientation": p.orientation,
                "solidity": p.solidity,
            })
        return results

    def get_pore_size_distribution(self, num_bins: int = 20) -> Dict:
        """获取孔径分布"""
        props = self.get_pore_properties()
        if not props:
            return {"bins": [], "counts": [], "diameters": []}

        diameters = [p["equivalent_diameter_physical"] for p in props]
        counts, bin_edges = np.histogram(diameters, bins=num_bins)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        return {
            "bins": bin_centers.tolist(),
            "edges": bin_edges.tolist(),
            "counts": counts.tolist(),
            "diameters": diameters,
        }

    def overlay_mask(self,
                     alpha: float = 0.5,
                     pore_color: Tuple[int, int, int] = (255, 0, 0),
                     outline: bool = False) -> np.ndarray:
        """将掩膜叠加到原始图像上"""
        if self.original_image is None or self.processed_mask is None:
            raise RuntimeError("请先加载图像并完成处理")

        overlay = self.original_image.copy()

        if outline:
            # 仅绘制轮廓
            contours, _ = cv2.findContours(
                self.processed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, pore_color, 2)
        else:
            # 半透明填充区域
            mask_3ch = np.stack([self.processed_mask > 0] * 3, axis=-1)
            pore_color_arr = np.array(pore_color, dtype=np.float64).reshape(1, 1, 3)
            overlay = (
                overlay * (1 - alpha * mask_3ch) +
                pore_color_arr * alpha * mask_3ch
            ).astype(np.uint8)

        return overlay

    @property
    def steps_log(self) -> List[str]:
        """返回处理步骤日志"""
        return self._processing_steps.copy()
