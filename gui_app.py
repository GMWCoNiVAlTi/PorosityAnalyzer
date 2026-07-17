"""
GUI 应用程序 - 基于 Tkinter 的孔隙率分析图形界面
GUI application - Tkinter-based graphical interface for porosity analysis.
"""

import os
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from datetime import datetime
from typing import Optional, List

import numpy as np
from PIL import Image, ImageTk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from image_processor import ImageProcessor, ThresholdMethod
from porosity_calculator import PorosityCalculator, PorosityResult
from batch_processor import BatchProcessor
from report_generator import ReportGenerator


class PorosityAnalyzerApp:
    """孔隙率分析器 GUI 主应用"""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("光镜照片孔隙率分析系统")
        self.root.geometry("1280x820")
        self.root.minsize(1024, 680)

        # 状态变量
        self.processor = ImageProcessor(scale_factor=1.0)
        self.calculator = PorosityCalculator(scale_factor=1.0)
        self.batch = BatchProcessor()
        self.reporter = ReportGenerator(output_dir="./reports")

        self.current_image_path: Optional[str] = None
        self.current_result: Optional[PorosityResult] = None
        self.batch_results: List[PorosityResult] = []
        self.original_image: Optional[np.ndarray] = None
        self.binary_mask: Optional[np.ndarray] = None
        self.overlay_image: Optional[np.ndarray] = None

        # 处理参数
        self.params = {
            "gray_method": tk.StringVar(value="luminosity"),
            "denoise_method": tk.StringVar(value="gaussian"),
            "denoise_kernel": tk.IntVar(value=5),
            "contrast_method": tk.StringVar(value="clahe"),
            "threshold_method": tk.StringVar(value="otsu"),
            "manual_thresh": tk.IntVar(value=127),
            "adaptive_block": tk.IntVar(value=51),
            "adaptive_c": tk.IntVar(value=5),
            "threshold_invert": tk.BooleanVar(value=False),
            "remove_small": tk.IntVar(value=50),
            "fill_holes": tk.BooleanVar(value=True),
            "morph_close": tk.BooleanVar(value=True),
            "close_kernel": tk.IntVar(value=3),
            "morph_open": tk.BooleanVar(value=True),
            "open_kernel": tk.IntVar(value=3),
            "edge_exclusion": tk.IntVar(value=0),
            "scale_factor": tk.DoubleVar(value=1.0),
        }

        self._build_ui()
        self._update_preview_placeholder()

    # ==================================================================
    # UI 构建
    # ==================================================================

    def _build_ui(self):
        """构建完整的用户界面"""
        # 主容器
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # 左侧面板 - 控制
        left_panel = ttk.Frame(main_frame, width=380)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 5))
        left_panel.pack_propagate(False)

        self._build_control_panel(left_panel)

        # 右侧面板 - 图像和结果
        right_panel = ttk.Frame(main_frame)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self._build_display_panel(right_panel)

    def _build_control_panel(self, parent: ttk.Frame):
        """构建控制面板"""
        # 滚动容器
        canvas = tk.Canvas(parent, highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=canvas.yview)
        scroll_frame = ttk.Frame(canvas)

        scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # 绑定鼠标滚轮
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)

        # --- 文件操作 ---
        file_frame = ttk.LabelFrame(scroll_frame, text="文件操作", padding=8)
        file_frame.pack(fill=tk.X, padx=5, pady=(5, 2))

        ttk.Button(file_frame, text="打开单张图像",
                   command=self._open_single_image).pack(fill=tk.X, pady=2)
        ttk.Button(file_frame, text="打开批量文件夹",
                   command=self._open_batch_folder).pack(fill=tk.X, pady=2)

        self.file_label = ttk.Label(file_frame, text="未加载图像",
                                    foreground="gray", wraplength=340)
        self.file_label.pack(fill=tk.X, pady=(5, 0))

        # --- 标尺设置 ---
        scale_frame = ttk.LabelFrame(scroll_frame, text="标尺设置", padding=8)
        scale_frame.pack(fill=tk.X, padx=5, pady=2)

        ttk.Label(scale_frame, text="像素比例 (µm/pixel):").pack(side=tk.LEFT)
        ttk.Entry(scale_frame, textvariable=self.params["scale_factor"],
                  width=10).pack(side=tk.LEFT, padx=5)
        ttk.Button(scale_frame, text="应用",
                   command=self._apply_scale).pack(side=tk.LEFT)

        # --- 预处理 ---
        preproc_frame = ttk.LabelFrame(scroll_frame, text="预处理", padding=8)
        preproc_frame.pack(fill=tk.X, padx=5, pady=2)

        # 灰度方法
        ttk.Label(preproc_frame, text="灰度转换:").pack(anchor=tk.W)
        gray_combo = ttk.Combobox(preproc_frame, textvariable=self.params["gray_method"],
                                  values=["luminosity", "average", "red", "green", "blue"],
                                  state="readonly", width=20)
        gray_combo.pack(fill=tk.X, pady=(0, 5))

        # 降噪方法
        ttk.Label(preproc_frame, text="降噪方法:").pack(anchor=tk.W)
        denoise_combo = ttk.Combobox(preproc_frame,
                                     textvariable=self.params["denoise_method"],
                                     values=["gaussian", "median", "bilateral", "nlm"],
                                     state="readonly", width=20)
        denoise_combo.pack(fill=tk.X, pady=(0, 2))

        ttk.Label(preproc_frame, text="核大小:").pack(anchor=tk.W)
        ttk.Scale(preproc_frame, from_=1, to=15,
                  variable=self.params["denoise_kernel"],
                  orient=tk.HORIZONTAL).pack(fill=tk.X)
        ttk.Label(preproc_frame, textvariable=self.params["denoise_kernel"]).pack()

        # 对比度增强
        ttk.Label(preproc_frame, text="对比度增强:").pack(anchor=tk.W, pady=(5, 0))
        contrast_combo = ttk.Combobox(preproc_frame,
                                      textvariable=self.params["contrast_method"],
                                      values=["clahe", "equalize", "stretch", "gamma"],
                                      state="readonly", width=20)
        contrast_combo.pack(fill=tk.X)

        # --- 二值化 ---
        thresh_frame = ttk.LabelFrame(scroll_frame, text="二值化（阈值分割）", padding=8)
        thresh_frame.pack(fill=tk.X, padx=5, pady=2)

        thresh_combo = ttk.Combobox(thresh_frame,
                                    textvariable=self.params["threshold_method"],
                                    values=["otsu", "yen", "triangle", "li",
                                            "adaptive_gaussian", "adaptive_mean",
                                            "sauvola", "manual"],
                                    state="readonly", width=20)
        thresh_combo.pack(fill=tk.X)

        # 手动阈值滑块
        manual_frame = ttk.Frame(thresh_frame)
        manual_frame.pack(fill=tk.X, pady=(5, 0))
        ttk.Label(manual_frame, text="手动阈值:").pack(side=tk.LEFT)
        ttk.Scale(manual_frame, from_=0, to=255,
                  variable=self.params["manual_thresh"],
                  orient=tk.HORIZONTAL).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        ttk.Label(manual_frame, textvariable=self.params["manual_thresh"],
                  width=4).pack(side=tk.LEFT)

        # 自适应参数
        adapt_frame = ttk.Frame(thresh_frame)
        adapt_frame.pack(fill=tk.X, pady=2)
        ttk.Label(adapt_frame, text="自适应块大小:").pack(side=tk.LEFT)
        ttk.Entry(adapt_frame, textvariable=self.params["adaptive_block"],
                  width=6).pack(side=tk.LEFT, padx=5)
        ttk.Label(adapt_frame, text="常数C:").pack(side=tk.LEFT)
        ttk.Entry(adapt_frame, textvariable=self.params["adaptive_c"],
                  width=6).pack(side=tk.LEFT, padx=5)

        ttk.Checkbutton(thresh_frame, text="反转二值图",
                        variable=self.params["threshold_invert"]).pack(anchor=tk.W)

        # --- 后处理 ---
        post_frame = ttk.LabelFrame(scroll_frame, text="后处理", padding=8)
        post_frame.pack(fill=tk.X, padx=5, pady=2)

        ttk.Label(post_frame, text="移除小于 (像素):").pack(anchor=tk.W)
        ttk.Entry(post_frame, textvariable=self.params["remove_small"],
                  width=10).pack(anchor=tk.W, pady=(0, 5))

        ttk.Label(post_frame, text="排除边缘 (像素):").pack(anchor=tk.W)
        ttk.Entry(post_frame, textvariable=self.params["edge_exclusion"],
                  width=10).pack(anchor=tk.W, pady=(0, 5))

        ttk.Checkbutton(post_frame, text="填充空洞",
                        variable=self.params["fill_holes"]).pack(anchor=tk.W)
        ttk.Checkbutton(post_frame, text="形态学开运算（去噪）",
                        variable=self.params["morph_open"]).pack(anchor=tk.W)
        ttk.Checkbutton(post_frame, text="形态学闭运算（连接孔隙）",
                        variable=self.params["morph_close"]).pack(anchor=tk.W)

        kernel_frame = ttk.Frame(post_frame)
        kernel_frame.pack(fill=tk.X)
        ttk.Label(kernel_frame, text="核大小:").pack(side=tk.LEFT)
        ttk.Entry(kernel_frame, textvariable=self.params["close_kernel"],
                  width=6).pack(side=tk.LEFT, padx=5)

        # --- 操作按钮 ---
        action_frame = ttk.Frame(scroll_frame, padding=5)
        action_frame.pack(fill=tk.X, padx=5, pady=5)

        ttk.Button(action_frame, text="▶ 执行分析",
                   command=self._run_analysis).pack(fill=tk.X, pady=2)
        ttk.Button(action_frame, text="📊 导出报告",
                   command=self._export_report).pack(fill=tk.X, pady=2)
        ttk.Button(action_frame, text="🔄 重置参数",
                   command=self._reset_params).pack(fill=tk.X, pady=2)

        # 进度条
        self.progress = ttk.Progressbar(scroll_frame, mode='indeterminate')
        self.progress.pack(fill=tk.X, padx=5, pady=2)

        # 状态信息
        self.status_label = ttk.Label(scroll_frame, text="就绪",
                                      foreground="gray", wraplength=340)
        self.status_label.pack(fill=tk.X, padx=5, pady=2)

    def _build_display_panel(self, parent: ttk.Frame):
        """构建显示面板"""
        # 上部: 图像预览
        preview_frame = ttk.LabelFrame(parent, text="图像预览", padding=5)
        preview_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 5))

        # 使用 Notebook 切换视图
        self.view_notebook = ttk.Notebook(preview_frame)
        self.view_notebook.pack(fill=tk.BOTH, expand=True)

        # 原图标签页
        self.original_frame = ttk.Frame(self.view_notebook)
        self.view_notebook.add(self.original_frame, text="原图")
        self.original_label = ttk.Label(self.original_frame)
        self.original_label.pack(fill=tk.BOTH, expand=True)

        # 掩膜标签页
        self.mask_frame = ttk.Frame(self.view_notebook)
        self.view_notebook.add(self.mask_frame, text="二值掩膜")
        self.mask_label = ttk.Label(self.mask_frame)
        self.mask_label.pack(fill=tk.BOTH, expand=True)

        # 叠加标签页
        self.overlay_frame = ttk.Frame(self.view_notebook)
        self.view_notebook.add(self.overlay_frame, text="叠加视图")
        self.overlay_label = ttk.Label(self.overlay_frame)
        self.overlay_label.pack(fill=tk.BOTH, expand=True)

        # 下部: 结果展示
        result_frame = ttk.LabelFrame(parent, text="分析结果", padding=5)
        result_frame.pack(fill=tk.BOTH, expand=False, pady=(0, 0))

        # 结果文本
        self.result_text = tk.Text(result_frame, height=12, wrap=tk.WORD,
                                   font=("Consolas", 10))
        result_scroll = ttk.Scrollbar(result_frame, orient=tk.VERTICAL,
                                      command=self.result_text.yview)
        self.result_text.configure(yscrollcommand=result_scroll.set)

        self.result_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        result_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    # ==================================================================
    # 事件处理
    # ==================================================================

    def _open_single_image(self):
        """打开单张图像文件"""
        file_path = filedialog.askopenfilename(
            title="选择光镜照片",
            filetypes=[
                ("图像文件", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp"),
                ("所有文件", "*.*"),
            ]
        )
        if not file_path:
            return

        try:
            self.processor.load_image(file_path)
            self.current_image_path = file_path
            self.original_image = self.processor.original_image
            self.file_label.config(
                text=f"已加载: {os.path.basename(file_path)}",
                foreground="black")
            self.status_label.config(text="图像已加载，请点击执行分析")
            self._display_image(self.original_image, self.original_label)
        except Exception as e:
            messagebox.showerror("错误", f"加载图像失败:\n{e}")

    def _open_batch_folder(self):
        """打开批量文件夹"""
        folder = filedialog.askdirectory(title="选择包含光镜照片的文件夹")
        if not folder:
            return

        images = self.batch.find_images(folder)
        if not images:
            messagebox.showinfo("提示", "所选文件夹中未找到图像文件")
            return

        msg = f"找到 {len(images)} 张图像，是否开始批量处理？\n\n前5个文件:\n"
        for img in images[:5]:
            msg += f"  - {os.path.basename(img)}\n"
        if len(images) > 5:
            msg += f"  ... 等共 {len(images)} 个文件"

        if messagebox.askyesno("确认批量处理", msg):
            self._run_batch_processing(images)

    def _apply_scale(self):
        """应用标尺比例"""
        sf = self.params["scale_factor"].get()
        self.processor.scale_factor = sf
        self.calculator.scale_factor = sf
        self.batch.scale_factor = sf
        self.status_label.config(text=f"标尺已更新: {sf:.4f} µm/pixel")

    def _run_analysis(self):
        """执行单张图像分析"""
        if self.original_image is None:
            messagebox.showwarning("提示", "请先打开一张图像")
            return

        # 同步处理参数
        self._sync_params_to_batch()

        def _task():
            self.progress.start()
            self.status_label.config(text="正在分析...")

            try:
                # 执行处理流水线
                mask, gray = self.processor.run_pipeline(
                    gray_method=self.params["gray_method"].get(),
                    denoise_method=self.params["denoise_method"].get(),
                    denoise_kernel=self.params["denoise_kernel"].get(),
                    contrast_method=self.params["contrast_method"].get(),
                    threshold_method=ThresholdMethod(
                        self.params["threshold_method"].get()),
                    manual_thresh=self.params["manual_thresh"].get(),
                    adaptive_block=self.params["adaptive_block"].get(),
                    adaptive_c=self.params["adaptive_c"].get(),
                    threshold_invert=self.params["threshold_invert"].get(),
                    remove_small=self.params["remove_small"].get(),
                    fill_holes=self.params["fill_holes"].get(),
                    morph_close=self.params["morph_close"].get(),
                    close_kernel=self.params["close_kernel"].get(),
                    morph_open=self.params["morph_open"].get(),
                    open_kernel=self.params["open_kernel"].get(),
                    edge_exclusion=self.params["edge_exclusion"].get(),
                )
                self.binary_mask = mask

                # 孔隙属性
                pore_props = self.processor.get_pore_properties()
                size_dist = self.processor.get_pore_size_distribution(num_bins=30)

                # 计算孔隙率
                proc_params = {k: v.get() for k, v in self.params.items()}
                proc_params["threshold_method"] = self.params["threshold_method"].get()

                self.current_result = self.calculator.calculate(
                    mask,
                    image_name=os.path.basename(self.current_image_path),
                    processing_params=proc_params,
                    calculate_local=True,
                    grid_rows=8,
                    grid_cols=8,
                    pore_properties=pore_props,
                    size_distribution=size_dist,
                    timestamp=datetime.now().isoformat(),
                )

                # 叠加图像
                self.overlay_image = self.processor.overlay_mask(
                    alpha=0.4, pore_color=(255, 0, 0))

                # 更新 UI (主线程)
                self.root.after(0, self._update_display)

            except Exception as e:
                self.root.after(0, lambda: self._on_error(str(e)))
            finally:
                self.root.after(0, lambda: self.progress.stop())

        threading.Thread(target=_task, daemon=True).start()

    def _run_batch_processing(self, image_paths: List[str]):
        """后台批量处理"""
        self._sync_params_to_batch()

        def _task():
            self.progress.start()

            def progress_cb(completed, total, msg):
                self.root.after(0, lambda: self.status_label.config(text=msg))
                self.root.after(0, lambda: self.progress.config(
                    mode='determinate', maximum=total, value=completed))

            try:
                self.batch_results = self.batch.process_batch(
                    image_paths,
                    progress_callback=progress_cb,
                    parallel=True,
                )
                self.root.after(0, self._update_batch_display)
            except Exception as e:
                self.root.after(0, lambda: self._on_error(str(e)))
            finally:
                self.root.after(0, lambda: self.progress.config(mode='indeterminate'))
                self.root.after(0, lambda: self.progress.stop())

        threading.Thread(target=_task, daemon=True).start()

    def _update_display(self):
        """更新显示"""
        # 图像
        self._display_image(self.original_image, self.original_label)
        if self.binary_mask is not None:
            self._display_image(self.binary_mask, self.mask_label, is_gray=True)
        if self.overlay_image is not None:
            self._display_image(self.overlay_image, self.overlay_label)

        # 结果文本
        self.result_text.delete(1.0, tk.END)
        if self.current_result:
            r = self.current_result
            sf = self.params["scale_factor"].get()
            text = (
                f"═══ 孔隙率分析结果 ═══\n"
                f"图像: {r.image_name}\n"
                f"分析时间: {r.timestamp[:19]}\n\n"
                f"■ 孔隙率: {r.total_porosity_percent:.3f}%\n"
                f"■ 孔隙面积: {r.pore_area_physical:.1f} µm²\n"
                f"■ 基质面积: {r.matrix_area_pixels * sf**2:.1f} µm²\n"
                f"■ 总分析面积: {r.total_area_physical:.1f} µm²\n\n"
                f"■ 孔隙数量: {r.pore_count}\n"
                f"■ 平均等效直径: {r.mean_diameter_physical:.2f} µm\n"
                f"■ 中位等效直径: {r.median_diameter_physical:.2f} µm\n"
                f"■ 直径标准差: {r.std_diameter_pixels * sf:.2f} µm\n"
                f"■ 最小/最大直径: {r.min_diameter_pixels * sf:.2f} / {r.max_diameter_pixels * sf:.2f} µm\n\n"
                f"■ 平均圆度: {r.mean_circularity:.4f} (1=完美圆形)\n"
                f"■ 平均坚固度: {r.mean_solidity:.4f} (1=完全实心)\n"
                f"■ 处理步骤: {' → '.join(self.processor.steps_log)}"
            )
            self.result_text.insert(1.0, text)

        self.status_label.config(
            text=f"分析完成 — 孔隙率: {self.current_result.total_porosity_percent:.2f}%")

    def _update_batch_display(self):
        """更新批量处理结果"""
        self.result_text.delete(1.0, tk.END)

        if not self.batch_results:
            self.result_text.insert(1.0, "无结果")
            return

        text = self.calculator.compare_results(self.batch_results)
        text += "\n\n"

        if self.batch.failed:
            text += f"\n⚠ 失败文件 ({len(self.batch.failed)}):\n"
            for f in self.batch.failed:
                text += f"  - {os.path.basename(f['path'])}: {f['error']}\n"

        self.result_text.insert(1.0, text)
        self.status_label.config(
            text=f"批量处理完成 — {len(self.batch_results)} 张成功, "
                 f"{len(self.batch.failed)} 张失败")

    def _export_report(self):
        """导出报告"""
        results = None
        if self.batch_results:
            results = self.batch_results
        elif self.current_result:
            results = [self.current_result]
        else:
            messagebox.showwarning("提示", "请先执行分析")
            return

        # 选择导出格式
        export_type = messagebox.askyesnocancel(
            "导出报告",
            "是(Y) = Excel 报告\n否(N) = JSON 报告\n取消 = 不导出")

        if export_type is None:
            return

        try:
            if export_type:
                filepath = self.reporter.export_excel(results)
            else:
                filepath = self.reporter.export_json(results)

            # 生成图表
            chart_files = self.reporter.generate_charts(results, save=True, show=False)

            msg = f"报告已导出:\n{filepath}\n\n图表文件:\n"
            for cf in chart_files:
                msg += f"  - {cf}\n"

            messagebox.showinfo("导出成功", msg)
        except Exception as e:
            messagebox.showerror("导出失败", str(e))

    def _reset_params(self):
        """重置参数为默认值"""
        defaults = {
            "gray_method": "luminosity",
            "denoise_method": "gaussian",
            "denoise_kernel": 5,
            "contrast_method": "clahe",
            "threshold_method": "otsu",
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
        }
        for k, v in defaults.items():
            self.params[k].set(v)
        self.status_label.config(text="参数已重置为默认值")

    def _sync_params_to_batch(self):
        """将 GUI 参数同步到批量处理器"""
        self.batch.scale_factor = self.params["scale_factor"].get()
        self.processor.scale_factor = self.params["scale_factor"].get()
        self.calculator.scale_factor = self.params["scale_factor"].get()

        self.batch.set_params(
            gray_method=self.params["gray_method"].get(),
            denoise_method=self.params["denoise_method"].get(),
            denoise_kernel=self.params["denoise_kernel"].get(),
            contrast_method=self.params["contrast_method"].get(),
            threshold_method=ThresholdMethod(self.params["threshold_method"].get()),
            manual_thresh=self.params["manual_thresh"].get(),
            adaptive_block=self.params["adaptive_block"].get(),
            adaptive_c=self.params["adaptive_c"].get(),
            threshold_invert=self.params["threshold_invert"].get(),
            remove_small=self.params["remove_small"].get(),
            fill_holes=self.params["fill_holes"].get(),
            morph_close=self.params["morph_close"].get(),
            close_kernel=self.params["close_kernel"].get(),
            morph_open=self.params["morph_open"].get(),
            open_kernel=self.params["open_kernel"].get(),
            edge_exclusion=self.params["edge_exclusion"].get(),
        )

    def _display_image(self, img: np.ndarray, label: ttk.Label,
                       is_gray: bool = False):
        """在 Label 中显示图像"""
        if img is None:
            return

        # 获取显示区域大小
        max_w = 600
        max_h = 400

        h, w = img.shape[:2]
        scale = min(max_w / w, max_h / h, 1.0)
        new_w, new_h = int(w * scale), int(h * scale)

        if is_gray:
            display = Image.fromarray(img).resize((new_w, new_h), Image.NEAREST)
        else:
            display = Image.fromarray(img).resize((new_w, new_h), Image.LANCZOS)

        photo = ImageTk.PhotoImage(display)
        label.configure(image=photo)
        label.image = photo  # 保持引用

    def _update_preview_placeholder(self):
        """显示预览占位符"""
        # 创建空白占位图像
        placeholder = np.ones((400, 600, 3), dtype=np.uint8) * 240
        for label in [self.original_label, self.mask_label, self.overlay_label]:
            self._display_image(placeholder, label)

    def _on_error(self, error_msg: str):
        """显示错误"""
        self.progress.stop()
        messagebox.showerror("处理错误", f"分析过程中出错:\n\n{error_msg}")
        self.status_label.config(text=f"错误: {error_msg[:80]}...")


def main():
    """启动 GUI 应用"""
    root = tk.Tk()

    # 设置样式
    style = ttk.Style()
    available_themes = style.theme_names()
    preferred = ["clam", "vista", "winnative", "default"]
    for p in preferred:
        if p in available_themes:
            style.theme_use(p)
            break

    app = PorosityAnalyzerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
