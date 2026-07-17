"""
批量处理模块 - 对多张光镜照片进行批量孔隙率分析
Batch processing module for analyzing multiple microscope photos.
"""

import os
import glob
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Optional, Callable
import numpy as np

from image_processor import ImageProcessor, ThresholdMethod
from porosity_calculator import PorosityCalculator, PorosityResult


class BatchProcessor:
    """批量孔隙率分析处理器"""

    def __init__(self,
                 scale_factor: float = 1.0,
                 max_workers: int = 4):
        """
        参数
        ----------
        scale_factor : float
            像素到物理单位的转换系数 (μm/pixel)
        max_workers : int
            并行处理线程数
        """
        self.scale_factor = scale_factor
        self.max_workers = max_workers
        self.results: List[PorosityResult] = []
        self.failed: List[Dict] = []  # 记录失败的文件

        # 默认处理参数
        self.params = {
            "gray_method": "luminosity",
            "denoise_method": "gaussian",
            "denoise_kernel": 5,
            "contrast_method": "clahe",
            "threshold_method": ThresholdMethod.OTSU,
            "manual_thresh": 127,
            "adaptive_block": 51,
            "adaptive_c": 5,
            "threshold_invert": False,
            "remove_small": 50,
            "fill_holes": True,
            "morph_close": True,
            "close_kernel": 3,
            "morph_open": True,
            "open_kernel": 3,
            "edge_exclusion": 0,
            "calculate_local": False,
            "grid_rows": 4,
            "grid_cols": 4,
        }

    def set_params(self, **kwargs):
        """批量设置处理参数"""
        self.params.update(kwargs)

    def find_images(self, directory: str,
                    extensions: Tuple[str, ...] = ('.png', '.jpg', '.jpeg',
                                                    '.tif', '.tiff', '.bmp',
                                                    '.webp')) -> List[str]:
        """在目录中查找所有图像文件"""
        images = []
        for ext in extensions:
            pattern = os.path.join(directory, f"*{ext}")
            images.extend(glob.glob(pattern))
            pattern_upper = os.path.join(directory, f"*{ext.upper()}")
            images.extend(glob.glob(pattern_upper))
        # 去重并排序
        images = sorted(set(images))
        return images

    def process_single(self, image_path: str,
                       progress_callback: Optional[Callable] = None) -> PorosityResult:
        """处理单张图像

        参数
        ----------
        image_path : str
            图像路径
        progress_callback : Callable
            进度回调 (step: int, total: int, message: str)

        返回
        -------
        PorosityResult
        """
        timestamp = datetime.now().isoformat()
        image_name = os.path.basename(image_path)

        proc = ImageProcessor(scale_factor=self.scale_factor)
        calc = PorosityCalculator(scale_factor=self.scale_factor)

        # 加载
        if progress_callback:
            progress_callback(0, 100, f"加载: {image_name}")
        proc.load_image(image_path)

        # 处理流水线
        if progress_callback:
            progress_callback(30, 100, f"处理中: {image_name}")
        mask, gray = proc.run_pipeline(
            gray_method=self.params["gray_method"],
            denoise_method=self.params["denoise_method"],
            denoise_kernel=self.params["denoise_kernel"],
            contrast_method=self.params["contrast_method"],
            threshold_method=self.params["threshold_method"],
            manual_thresh=self.params["manual_thresh"],
            adaptive_block=self.params["adaptive_block"],
            adaptive_c=self.params["adaptive_c"],
            threshold_invert=self.params["threshold_invert"],
            remove_small=self.params["remove_small"],
            fill_holes=self.params["fill_holes"],
            morph_close=self.params["morph_close"],
            close_kernel=self.params["close_kernel"],
            morph_open=self.params["morph_open"],
            open_kernel=self.params["open_kernel"],
            edge_exclusion=self.params["edge_exclusion"],
        )

        # 孔隙属性
        if progress_callback:
            progress_callback(60, 100, f"分析孔隙属性: {image_name}")
        pore_props = proc.get_pore_properties()
        size_dist = proc.get_pore_size_distribution(num_bins=30)

        # 计算孔隙率
        if progress_callback:
            progress_callback(80, 100, f"计算孔隙率: {image_name}")
        result = calc.calculate(
            mask,
            image_name=image_name,
            processing_params=self.params.copy(),
            calculate_local=self.params["calculate_local"],
            grid_rows=self.params["grid_rows"],
            grid_cols=self.params["grid_cols"],
            pore_properties=pore_props,
            size_distribution=size_dist,
            timestamp=timestamp,
        )

        if progress_callback:
            progress_callback(100, 100, f"完成: {image_name}")

        return result

    def process_batch(self,
                      image_paths: List[str],
                      progress_callback: Optional[Callable] = None,
                      parallel: bool = True) -> List[PorosityResult]:
        """批量处理图像

        参数
        ----------
        image_paths : List[str]
            图像文件路径列表
        progress_callback : Callable
            总体进度回调 (completed: int, total: int, message: str)
        parallel : bool
            是否并行处理

        返回
        -------
        List[PorosityResult]
        """
        self.results = []
        self.failed = []
        total = len(image_paths)

        if total == 0:
            return []

        start_time = time.time()

        if parallel and total > 1:
            # 并行处理
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                futures = {}
                for i, path in enumerate(image_paths):
                    future = executor.submit(self.process_single, path)
                    futures[future] = (i, path)

                completed = 0
                for future in as_completed(futures):
                    idx, path = futures[future]
                    try:
                        result = future.result()
                        self.results.append(result)
                    except Exception as e:
                        self.failed.append({
                            "path": path,
                            "error": str(e),
                        })
                    completed += 1
                    if progress_callback:
                        progress_callback(
                            completed, total,
                            f"完成 {completed}/{total}: {os.path.basename(path)}")
        else:
            # 串行处理
            for i, path in enumerate(image_paths):
                try:
                    result = self.process_single(path)
                    self.results.append(result)
                except Exception as e:
                    self.failed.append({
                        "path": path,
                        "error": str(e),
                    })
                if progress_callback:
                    progress_callback(
                        i + 1, total,
                        f"完成 {i+1}/{total}: {os.path.basename(path)}")

        elapsed = time.time() - start_time
        if progress_callback:
            progress_callback(
                total, total,
                f"批量处理完毕 — 成功: {len(self.results)}, "
                f"失败: {len(self.failed)}, 耗时: {elapsed:.1f}s")

        return self.results
