"""
孔隙率计算模块 - 从二值掩膜计算孔隙率及相关统计参数
Porosity calculation module - compute porosity ratio and statistics from binary masks.
"""

import numpy as np
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass, field
import json


@dataclass
class PorosityResult:
    """孔隙率计算结果容器"""

    # 基本孔隙率
    total_porosity: float = 0.0              # 总孔隙率 (0-1)
    total_porosity_percent: float = 0.0      # 总孔隙率 (0-100%)

    # 面积统计
    total_area_pixels: int = 0               # 图像总面积 (像素)
    pore_area_pixels: int = 0                # 孔隙总面积 (像素)
    matrix_area_pixels: int = 0              # 基质面积 (像素)

    # 物理单位面积 (如果提供了 scale_factor)
    total_area_physical: float = 0.0
    pore_area_physical: float = 0.0

    # 孔隙计数
    pore_count: int = 0                      # 孔隙总数

    # 孔径统计
    mean_diameter_pixels: float = 0.0        # 平均等效直径 (像素)
    mean_diameter_physical: float = 0.0      # 平均等效直径 (物理单位)
    median_diameter_pixels: float = 0.0
    median_diameter_physical: float = 0.0
    std_diameter_pixels: float = 0.0
    min_diameter_pixels: float = 0.0
    max_diameter_pixels: float = 0.0

    # 形状统计
    mean_circularity: float = 0.0            # 平均圆度
    mean_solidity: float = 0.0               # 平均坚固度

    # 分区孔隙率 (如需要)
    local_porosity_map: Optional[np.ndarray] = None
    grid_porosity: Optional[List[List[float]]] = None

    # 孔径分布
    size_distribution: Optional[Dict] = None

    # 额外信息
    image_name: str = ""
    processing_params: Dict = field(default_factory=dict)
    timestamp: str = ""

    def to_dict(self) -> Dict:
        """转为可序列化字典"""
        sf = self.processing_params.get("scale_factor", 1.0)

        def _native(val):
            """将 numpy 类型转为 Python 原生类型"""
            if isinstance(val, (np.integer,)):
                return int(val)
            if isinstance(val, (np.floating,)):
                return float(val)
            if isinstance(val, np.ndarray):
                return val.tolist()
            return val

        d = {
            "total_porosity": round(float(self.total_porosity), 6),
            "total_porosity_percent": round(float(self.total_porosity_percent), 3),
            "total_area_pixels": int(self.total_area_pixels),
            "pore_area_pixels": int(self.pore_area_pixels),
            "matrix_area_pixels": int(self.matrix_area_pixels),
            "total_area_physical": round(float(self.total_area_physical), 4),
            "pore_area_physical": round(float(self.pore_area_physical), 4),
            "pore_count": int(self.pore_count),
            "mean_diameter_pixels": round(float(self.mean_diameter_pixels), 3),
            "mean_diameter_physical": round(float(self.mean_diameter_physical), 3),
            "median_diameter_pixels": round(float(self.median_diameter_pixels), 3),
            "median_diameter_physical": round(float(self.median_diameter_physical), 3),
            "std_diameter_pixels": round(float(self.std_diameter_pixels), 3),
            "min_diameter_pixels": round(float(self.min_diameter_pixels), 3),
            "max_diameter_pixels": round(float(self.max_diameter_pixels), 3),
            "mean_circularity": round(float(self.mean_circularity), 4),
            "mean_solidity": round(float(self.mean_solidity), 4),
            "image_name": str(self.image_name),
            "scale_factor_um_per_pixel": _native(sf),
        }
        if self.size_distribution:
            d["size_distribution"] = {
                "bins": [_native(v) for v in self.size_distribution.get("bins", [])],
                "counts": [_native(v) for v in self.size_distribution.get("counts", [])],
            }
        return d

    def to_json(self, indent: int = 2) -> str:
        """导出 JSON"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def __repr__(self) -> str:
        return (
            f"PorosityResult(porosity={self.total_porosity_percent:.2f}%, "
            f"pores={self.pore_count}, "
            f"mean_dia={self.mean_diameter_physical:.2f} µm)"
        )


class PorosityCalculator:
    """孔隙率计算器

    从二值掩膜计算孔隙率及全面的统计参数。
    支持整体孔隙率、局部分区孔隙率和孔径分布分析。
    """

    def __init__(self, scale_factor: float = 1.0):
        """
        参数
        ----------
        scale_factor : float
            像素到物理单位的转换系数 (μm/pixel)
        """
        self.scale_factor = scale_factor

    # ------------------------------------------------------------------
    # 核心计算
    # ------------------------------------------------------------------

    def calculate(self,
                  binary_mask: np.ndarray,
                  image_name: str = "",
                  processing_params: Optional[Dict] = None,
                  calculate_local: bool = False,
                  grid_rows: int = 4,
                  grid_cols: int = 4,
                  pore_properties: Optional[List[Dict]] = None,
                  size_distribution: Optional[Dict] = None,
                  timestamp: str = "") -> PorosityResult:
        """从二值掩膜计算孔隙率

        参数
        ----------
        binary_mask : np.ndarray
            二值掩膜 (孔隙=255, 基质=0)
        image_name : str
            图像名称（用于报告）
        processing_params : Dict
            处理参数记录
        calculate_local : bool
            是否计算分区局部孔隙率
        grid_rows, grid_cols : int
            分区网格大小
        pore_properties : List[Dict]
            预先计算的孔隙属性（避免重复计算）
        size_distribution : Dict
            预先计算的孔径分布
        timestamp : str
            时间戳

        返回
        -------
        PorosityResult
        """
        # 确保掩膜是二值的
        mask_bool = binary_mask > 0

        # 基本面积
        total_area = mask_bool.size
        pore_area = np.count_nonzero(mask_bool)
        matrix_area = total_area - pore_area

        # 孔隙率
        porosity = pore_area / total_area if total_area > 0 else 0.0

        result = PorosityResult()
        result.total_porosity = porosity
        result.total_porosity_percent = porosity * 100.0
        result.total_area_pixels = total_area
        result.pore_area_pixels = pore_area
        result.matrix_area_pixels = matrix_area
        result.total_area_physical = total_area * self.scale_factor ** 2
        result.pore_area_physical = pore_area * self.scale_factor ** 2
        result.image_name = image_name
        result.processing_params = processing_params or {}
        result.timestamp = timestamp

        # 连通域分析
        if pore_area > 0:
            from skimage.measure import label, regionprops
            label_img = label(mask_bool)
            props = regionprops(label_img)
            result.pore_count = len(props)

            if pore_properties is None and len(props) > 0:
                areas = [p.area for p in props]
                perimeters = [p.perimeter for p in props]
                eq_diameters = [p.equivalent_diameter_area for p in props]

                result.mean_diameter_pixels = float(np.mean(eq_diameters))
                result.median_diameter_pixels = float(np.median(eq_diameters))
                result.std_diameter_pixels = float(np.std(eq_diameters))
                result.min_diameter_pixels = float(np.min(eq_diameters))
                result.max_diameter_pixels = float(np.max(eq_diameters))
                result.mean_diameter_physical = (
                    result.mean_diameter_pixels * self.scale_factor)
                result.median_diameter_physical = (
                    result.median_diameter_pixels * self.scale_factor)

                circularities = []
                solidities = []
                for p in props:
                    if p.perimeter > 0:
                        circ = (4 * np.pi * p.area) / (p.perimeter ** 2)
                        circularities.append(min(circ, 1.0))  # 上限为1
                    solidities.append(p.solidity)

                result.mean_circularity = (
                    float(np.mean(circularities)) if circularities else 0.0)
                result.mean_solidity = (
                    float(np.mean(solidities)) if solidities else 0.0)

            elif pore_properties:
                result.pore_count = len(pore_properties)
                dias = [p["equivalent_diameter_pixels"] for p in pore_properties]
                result.mean_diameter_pixels = float(np.mean(dias)) if dias else 0
                result.median_diameter_pixels = float(np.median(dias)) if dias else 0
                result.std_diameter_pixels = float(np.std(dias)) if dias else 0
                result.min_diameter_pixels = float(np.min(dias)) if dias else 0
                result.max_diameter_pixels = float(np.max(dias)) if dias else 0
                result.mean_diameter_physical = (
                    result.mean_diameter_pixels * self.scale_factor)
                result.median_diameter_physical = (
                    result.median_diameter_pixels * self.scale_factor)
                result.mean_circularity = (
                    float(np.mean([p["circularity"] for p in pore_properties]))
                    if pore_properties else 0)
                result.mean_solidity = (
                    float(np.mean([p["solidity"] for p in pore_properties]))
                    if pore_properties else 0)

        # 孔径分布
        if size_distribution is not None:
            result.size_distribution = size_distribution

        # 分区局部孔隙率
        if calculate_local:
            result.local_porosity_map = self._calculate_local_porosity(
                mask_bool, grid_rows, grid_cols)
            result.grid_porosity = result.local_porosity_map.tolist()

        return result

    def _calculate_local_porosity(self,
                                   mask_bool: np.ndarray,
                                   rows: int,
                                   cols: int) -> np.ndarray:
        """计算网格分区的局部孔隙率"""
        h, w = mask_bool.shape
        row_height = h // rows
        col_width = w // cols

        local_map = np.zeros((rows, cols))
        for i in range(rows):
            for j in range(cols):
                r_start = i * row_height
                r_end = r_start + row_height if i < rows - 1 else h
                c_start = j * col_width
                c_end = c_start + col_width if j < cols - 1 else w
                cell = mask_bool[r_start:r_end, c_start:c_end]
                local_map[i, j] = np.count_nonzero(cell) / cell.size

        return local_map

    # ------------------------------------------------------------------
    # 批量计算
    # ------------------------------------------------------------------

    def calculate_batch(self,
                        masks: List[np.ndarray],
                        names: Optional[List[str]] = None,
                        **kwargs) -> List[PorosityResult]:
        """批量计算多张图像的孔隙率"""
        results = []
        for i, mask in enumerate(masks):
            name = names[i] if names and i < len(names) else f"image_{i+1}"
            result = self.calculate(mask, image_name=name, **kwargs)
            results.append(result)
        return results

    # ------------------------------------------------------------------
    # 统计工具
    # ------------------------------------------------------------------

    @staticmethod
    def summary_statistics(results: List[PorosityResult]) -> Dict:
        """汇总多个结果的统计"""
        porosities = [r.total_porosity_percent for r in results]
        counts = [r.pore_count for r in results]
        diameters = [r.mean_diameter_physical for r in results]

        return {
            "sample_count": len(results),
            "porosity_mean": float(np.mean(porosities)),
            "porosity_std": float(np.std(porosities)),
            "porosity_min": float(np.min(porosities)),
            "porosity_max": float(np.max(porosities)),
            "pore_count_mean": float(np.mean(counts)),
            "pore_count_std": float(np.std(counts)),
            "mean_diameter_avg": float(np.mean(diameters)),
            "mean_diameter_std": float(np.std(diameters)),
        }

    @staticmethod
    def compare_results(results: List[PorosityResult]) -> str:
        """生成多结果对比文本"""
        lines = [
            "=" * 60,
            "孔隙率分析结果对比",
            "=" * 60,
            f"{'图像':<20} {'孔隙率(%)':<12} {'孔隙数':<10} {'平均直径(µm)':<14}",
            "-" * 60,
        ]
        for r in results:
            lines.append(
                f"{r.image_name:<20} {r.total_porosity_percent:<12.3f} "
                f"{r.pore_count:<10} {r.mean_diameter_physical:<14.3f}")
        lines.append("-" * 60)
        if len(results) > 1:
            stats = PorosityCalculator.summary_statistics(results)
            lines.extend([
                f"平均孔隙率: {stats['porosity_mean']:.3f}% ± {stats['porosity_std']:.3f}%",
                f"范围: {stats['porosity_min']:.3f}% ~ {stats['porosity_max']:.3f}%",
            ])
        lines.append("=" * 60)
        return "\n".join(lines)
