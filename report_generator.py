"""
报告生成模块 - 生成 Excel 报告和可视化图表
Report generator module - produce Excel reports and visualization charts.
"""

import os
import json
from datetime import datetime
from typing import List, Dict, Optional
import numpy as np

from porosity_calculator import PorosityResult


class ReportGenerator:
    """分析和报告生成器"""

    def __init__(self, output_dir: str = "./reports"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Excel 报告
    # ------------------------------------------------------------------

    def export_excel(self,
                     results: List[PorosityResult],
                     filename: Optional[str] = None) -> str:
        """导出 Excel 报告

        参数
        ----------
        results : List[PorosityResult]
            孔隙率计算结果列表
        filename : str
            输出文件名（不含扩展名）

        返回
        -------
        str : 输出文件路径
        """
        try:
            from openpyxl import Workbook
            from openpyxl.styles import (
                Font, PatternFill, Alignment, Border, Side, numbers)
            from openpyxl.utils import get_column_letter
        except ImportError:
            raise ImportError("请安装 openpyxl: pip install openpyxl")

        if filename is None:
            filename = f"porosity_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        wb = Workbook()

        # ---- Sheet 1: 汇总 ----
        ws_summary = wb.active
        ws_summary.title = "孔隙率汇总"

        # 标题样式
        header_font = Font(name="Microsoft YaHei", bold=True, size=12, color="FFFFFF")
        header_fill = PatternFill(start_color="2F5496", end_color="2F5496", fill_type="solid")
        header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell_align = Alignment(horizontal="center", vertical="center")
        thin_border = Border(
            left=Side(style="thin"), right=Side(style="thin"),
            top=Side(style="thin"), bottom=Side(style="thin"))

        # 表头
        headers = [
            "图像名称", "孔隙率 (%)", "总孔隙面积 (µm²)",
            "孔隙数量", "平均直径 (µm)", "中位直径 (µm)",
            "标准差 (µm)", "最小直径 (µm)", "最大直径 (µm)",
            "平均圆度", "平均坚固度"
        ]
        for col, h in enumerate(headers, 1):
            cell = ws_summary.cell(row=1, column=col, value=h)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = header_align
            cell.border = thin_border

        # 数据行
        for row_idx, r in enumerate(results, 2):
            data = [
                r.image_name,
                round(r.total_porosity_percent, 3),
                round(r.pore_area_physical, 2),
                r.pore_count,
                round(r.mean_diameter_physical, 3),
                round(r.median_diameter_physical, 3),
                round(r.std_diameter_pixels * r.processing_params.get("scale_factor", 1.0), 3),
                round(r.min_diameter_pixels * r.processing_params.get("scale_factor", 1.0), 3),
                round(r.max_diameter_pixels * r.processing_params.get("scale_factor", 1.0), 3),
                round(r.mean_circularity, 4),
                round(r.mean_solidity, 4),
            ]
            for col, val in enumerate(data, 1):
                cell = ws_summary.cell(row=row_idx, column=col, value=val)
                cell.alignment = cell_align
                cell.border = thin_border

        # 统计行
        if len(results) > 1:
            stat_row = len(results) + 3
            ws_summary.cell(row=stat_row, column=1, value="统计汇总").font = Font(
                bold=True, size=11)
            porosities = [r.total_porosity_percent for r in results]
            stats = [
                ("平均值", np.mean(porosities)),
                ("标准差", np.std(porosities)),
                ("最小值", np.min(porosities)),
                ("最大值", np.max(porosities)),
            ]
            for i, (label, val) in enumerate(stats):
                ws_summary.cell(row=stat_row + 1 + i, column=1,
                                value=label).font = Font(bold=True)
                ws_summary.cell(row=stat_row + 1 + i, column=2,
                                value=round(val, 3))

        # 调整列宽
        for col in range(1, len(headers) + 1):
            ws_summary.column_dimensions[get_column_letter(col)].width = 16

        # ---- Sheet 2: 孔径分布 ----
        ws_dist = wb.create_sheet("孔径分布")
        has_distribution = any(r.size_distribution for r in results)

        if has_distribution:
            for r_idx, r in enumerate(results):
                if r.size_distribution is None:
                    continue
                dist = r.size_distribution
                bins = dist.get("bins", [])
                counts = dist.get("counts", [])

                # 每个样品一个区块
                start_col = r_idx * 3 + 1
                ws_dist.cell(row=1, column=start_col,
                             value=f"{r.image_name} - 直径区间").font = Font(bold=True)
                ws_dist.cell(row=1, column=start_col + 1,
                             value="计数").font = Font(bold=True)

                for i, (b, c) in enumerate(zip(bins, counts)):
                    ws_dist.cell(row=2 + i, column=start_col,
                                 value=round(b, 3))
                    ws_dist.cell(row=2 + i, column=start_col + 1, value=c)
                ws_dist.column_dimensions[get_column_letter(start_col)].width = 14
                ws_dist.column_dimensions[get_column_letter(start_col + 1)].width = 10
        else:
            ws_dist.cell(row=1, column=1, value="无孔径分布数据")

        # ---- Sheet 3: 处理参数 ----
        ws_params = wb.create_sheet("处理参数")
        ws_params.cell(row=1, column=1, value="参数").font = Font(bold=True)
        ws_params.cell(row=1, column=2, value="值").font = Font(bold=True)

        if results:
            params = results[0].processing_params
            # 将 ThresholdMethod 枚举转为字符串
            display_params = {}
            for k, v in params.items():
                if hasattr(v, 'value'):
                    display_params[k] = v.value
                else:
                    display_params[k] = str(v)

            for i, (k, v) in enumerate(display_params.items(), 2):
                ws_params.cell(row=i, column=1, value=k)
                ws_params.cell(row=i, column=2, value=v)
        ws_params.column_dimensions['A'].width = 20
        ws_params.column_dimensions['B'].width = 20

        filepath = os.path.join(self.output_dir, f"{filename}.xlsx")
        wb.save(filepath)
        return filepath

    # ------------------------------------------------------------------
    # JSON 报告
    # ------------------------------------------------------------------

    def export_json(self,
                    results: List[PorosityResult],
                    filename: Optional[str] = None) -> str:
        """导出 JSON 报告"""
        if filename is None:
            filename = f"porosity_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        data = {
            "report_time": datetime.now().isoformat(),
            "sample_count": len(results),
            "results": [r.to_dict() for r in results],
        }

        if len(results) > 1:
            from porosity_calculator import PorosityCalculator
            data["statistics"] = PorosityCalculator.summary_statistics(results)

        filepath = os.path.join(self.output_dir, f"{filename}.json")
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return filepath

    # ------------------------------------------------------------------
    # 可视化图表
    # ------------------------------------------------------------------

    def generate_charts(self,
                        results: List[PorosityResult],
                        save: bool = True,
                        show: bool = False) -> List[str]:
        """生成可视化图表

        参数
        ----------
        results : List[PorosityResult]
        save : bool
            是否保存图片
        show : bool
            是否显示图表

        返回
        -------
        List[str] : 保存的文件路径列表
        """
        import matplotlib
        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # 字体设置 (优先中文，回退到英文)
        import warnings
        warnings.filterwarnings("ignore", category=UserWarning, message=".*Glyph.*missing.*")
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans', 'Arial']
        plt.rcParams['axes.unicode_minus'] = False
        # 检测可用中文字体
        from matplotlib.font_manager import FontManager
        fm = FontManager()
        available_fonts = {f.name for f in fm.ttflist}
        self._has_cjk = bool({"Microsoft YaHei", "SimHei"} & available_fonts)

        saved_files = []

        # --- 图1: 孔隙率柱状图 ---
        fig1, ax1 = plt.subplots(figsize=(10, 5))
        names = [r.image_name for r in results]
        porosities = [r.total_porosity_percent for r in results]
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(results)))

        bars = ax1.bar(range(len(results)), porosities, color=colors, edgecolor='black')
        ax1.set_xticks(range(len(results)))
        ax1.set_xticklabels(names, rotation=45, ha='right', fontsize=9)

        if self._has_cjk:
            ax1.set_ylabel("孔隙率 (%)", fontsize=12)
            ax1.set_title("样品孔隙率对比", fontsize=14, fontweight='bold')
        else:
            ax1.set_ylabel("Porosity (%)", fontsize=12)
            ax1.set_title("Sample Porosity Comparison", fontsize=14, fontweight='bold')
        ax1.set_ylim(0, max(porosities) * 1.2 if porosities else 100)

        # 在柱上标注数值
        for bar, val in zip(bars, porosities):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                     f"{val:.2f}%", ha='center', va='bottom', fontsize=9)

        fig1.tight_layout()
        if save:
            path = os.path.join(self.output_dir, "chart_porosity_comparison.png")
            fig1.savefig(path, dpi=150, bbox_inches='tight')
            saved_files.append(path)
        if show:
            plt.show()
        else:
            plt.close(fig1)

        # --- 图2: 孔径分布直方图 ---
        if results and results[0].size_distribution:
            fig2, ax2 = plt.subplots(figsize=(10, 5))
            for r in results:
                if r.size_distribution:
                    bins = r.size_distribution.get("bins", [])
                    counts = r.size_distribution.get("counts", [])
                    if bins and counts:
                        ax2.plot(bins, counts, 'o-', linewidth=1.5,
                                 markersize=4, label=r.image_name, alpha=0.7)
            if self._has_cjk:
                ax2.set_xlabel("等效直径 (µm)", fontsize=12)
                ax2.set_ylabel("频数", fontsize=12)
                ax2.set_title("孔径分布", fontsize=14, fontweight='bold')
            else:
                ax2.set_xlabel("Equivalent Diameter (um)", fontsize=12)
                ax2.set_ylabel("Frequency", fontsize=12)
                ax2.set_title("Pore Size Distribution", fontsize=14, fontweight='bold')
            ax2.legend(fontsize=8, loc='upper right')
            fig2.tight_layout()
            if save:
                path = os.path.join(self.output_dir, "chart_pore_size_distribution.png")
                fig2.savefig(path, dpi=150, bbox_inches='tight')
                saved_files.append(path)
            if show:
                plt.show()
            else:
                plt.close(fig2)

        # --- 图3: 综合仪表板 (单样品) ---
        if len(results) == 1:
            r = results[0]
            fig3, axes = plt.subplots(2, 2, figsize=(12, 9))

            # 孔隙率仪表盘
            ax_gauge = axes[0, 0]
            gauge_title = "孔隙率 (%)" if self._has_cjk else "Porosity (%)"
            self._draw_gauge(ax_gauge, r.total_porosity_percent, gauge_title)

            # 关键指标
            ax_info = axes[0, 1]
            ax_info.axis('off')
            if self._has_cjk:
                info_text = (
                    f"图像: {r.image_name}\n"
                    f"━━━━━━━━━━━━━━\n"
                    f"孔隙率: {r.total_porosity_percent:.3f}%\n"
                    f"孔隙面积: {r.pore_area_physical:.1f} µm²\n"
                    f"总分析面积: {r.total_area_physical:.1f} µm²\n"
                    f"孔隙数量: {r.pore_count}\n"
                    f"━━━━━━━━━━━━━━\n"
                    f"平均直径: {r.mean_diameter_physical:.2f} µm\n"
                    f"中位直径: {r.median_diameter_physical:.2f} µm\n"
                    f"直径标准差: {r.std_diameter_pixels * r.processing_params.get('scale_factor', 1.0):.2f} µm\n"
                    f"平均圆度: {r.mean_circularity:.4f}\n"
                    f"平均坚固度: {r.mean_solidity:.4f}"
                )
            else:
                info_text = (
                    f"Image: {r.image_name}\n"
                    f"━━━━━━━━━━━━━━\n"
                    f"Porosity: {r.total_porosity_percent:.3f}%\n"
                    f"Pore Area: {r.pore_area_physical:.1f} um2\n"
                    f"Total Area: {r.total_area_physical:.1f} um2\n"
                    f"Pore Count: {r.pore_count}\n"
                    f"━━━━━━━━━━━━━━\n"
                    f"Mean Diameter: {r.mean_diameter_physical:.2f} um\n"
                    f"Median Diameter: {r.median_diameter_physical:.2f} um\n"
                    f"Std Diameter: {r.std_diameter_pixels * r.processing_params.get('scale_factor', 1.0):.2f} um\n"
                    f"Mean Circularity: {r.mean_circularity:.4f}\n"
                    f"Mean Solidity: {r.mean_solidity:.4f}"
                )
            ax_info.text(0.05, 0.95, info_text, transform=ax_info.transAxes,
                         fontsize=11, verticalalignment='top', fontfamily='monospace')

            # 孔径分布
            if r.size_distribution:
                ax_hist = axes[1, 0]
                bins = r.size_distribution.get("bins", [])
                counts = r.size_distribution.get("counts", [])
                if bins and counts:
                    ax_hist.bar(bins, counts, width=(bins[1]-bins[0])*0.8 if len(bins) > 1 else 1,
                                color='steelblue', edgecolor='white', alpha=0.8)
                    if self._has_cjk:
                        ax_hist.set_xlabel("等效直径 (µm)")
                        ax_hist.set_ylabel("频数")
                        ax_hist.set_title("孔径分布直方图")
                    else:
                        ax_hist.set_xlabel("Equivalent Diameter (um)")
                        ax_hist.set_ylabel("Frequency")
                        ax_hist.set_title("Pore Size Distribution Histogram")

            # 孔隙率饼图
            ax_pie = axes[1, 1]
            sizes = [r.pore_area_pixels, r.matrix_area_pixels]
            if self._has_cjk:
                labels = [f'孔隙\n{r.total_porosity_percent:.2f}%',
                          f'基质\n{100-r.total_porosity_percent:.2f}%']
                ax_pie.set_title("孔隙/基质比例")
            else:
                labels = [f'Pores\n{r.total_porosity_percent:.2f}%',
                          f'Matrix\n{100-r.total_porosity_percent:.2f}%']
                ax_pie.set_title("Pore/Matrix Ratio")
            colors_pie = ['#FF6B6B', '#4ECDC4']
            ax_pie.pie(sizes, labels=labels, colors=colors_pie,
                       autopct='', startangle=90, textprops={'fontsize': 11})

            fig3.tight_layout()
            if save:
                path = os.path.join(self.output_dir, "chart_dashboard.png")
                fig3.savefig(path, dpi=150, bbox_inches='tight')
                saved_files.append(path)
            if show:
                plt.show()
            else:
                plt.close(fig3)

        return saved_files

    def _draw_gauge(self, ax, value: float, title: str,
                    max_val: float = 100.0):
        """绘制简单的仪表盘"""
        import matplotlib.patches as patches

        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-0.5, 1.5)
        ax.set_aspect("equal")
        ax.axis("off")

        # 背景弧
        theta = np.linspace(np.pi, 0, 100)
        for i, (t_start, t_end, color) in enumerate([
            (np.pi, np.pi * 0.75, "#4CAF50"),      # 低
            (np.pi * 0.75, np.pi * 0.25, "#FFC107"),  # 中
            (np.pi * 0.25, 0, "#F44336"),           # 高
        ]):
            t = np.linspace(t_start, t_end, 50)
            x = np.cos(t)
            y = np.sin(t)
            ax.fill_between(x, y * 0.8, y * 1.0, alpha=0.3, color=color)

        # 指针
        angle = np.pi * (1 - value / max_val)
        ax.annotate("", xy=(np.cos(angle), np.sin(angle)),
                    xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color="black",
                                    lw=2.5, shrinkB=0))

        # 数值
        ax.text(0, -0.1, f"{value:.2f}%", ha="center", va="center",
                fontsize=20, fontweight="bold")
        ax.text(0, -0.35, title, ha="center", va="center", fontsize=11)

    # ------------------------------------------------------------------
    # 文本报告
    # ------------------------------------------------------------------

    def generate_text_report(self, results: List[PorosityResult]) -> str:
        """生成纯文本报告"""
        lines = [
            "=" * 65,
            "        光镜照片孔隙率分析报告",
            f"        生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 65,
            "",
            f"分析样品数: {len(results)}",
            "",
        ]

        for i, r in enumerate(results, 1):
            lines.extend([
                f"--- 样品 {i}: {r.image_name} ---",
                f"  孔隙率:          {r.total_porosity_percent:.3f}%",
                f"  孔隙面积:        {r.pore_area_physical:.1f} µm²",
                f"  基质面积:        {r.matrix_area_pixels * r.processing_params.get('scale_factor', 1.0)**2:.1f} µm²",
                f"  孔隙总数:        {r.pore_count}",
                f"  平均孔径:        {r.mean_diameter_physical:.2f} µm",
                f"  中位孔径:        {r.median_diameter_physical:.2f} µm",
                f"  孔径标准差:      {r.std_diameter_pixels * r.processing_params.get('scale_factor', 1.0):.2f} µm",
                f"  最小/最大孔径:   {r.min_diameter_pixels * r.processing_params.get('scale_factor', 1.0):.2f} / {r.max_diameter_pixels * r.processing_params.get('scale_factor', 1.0):.2f} µm",
                f"  平均圆度:        {r.mean_circularity:.4f}",
                f"  平均坚固度:      {r.mean_solidity:.4f}",
                "",
            ])

        if len(results) > 1:
            from porosity_calculator import PorosityCalculator
            stats = PorosityCalculator.summary_statistics(results)
            lines.extend([
                "--- 统计汇总 ---",
                f"  平均孔隙率:      {stats['porosity_mean']:.3f}% ± {stats['porosity_std']:.3f}%",
                f"  孔隙率范围:      {stats['porosity_min']:.3f}% ~ {stats['porosity_max']:.3f}%",
                f"  平均孔隙数:      {stats['pore_count_mean']:.1f} ± {stats['pore_count_std']:.1f}",
                f"  平均孔径:        {stats['mean_diameter_avg']:.2f} µm",
            ])

        lines.append("")
        lines.append("=" * 65)
        return "\n".join(lines)
