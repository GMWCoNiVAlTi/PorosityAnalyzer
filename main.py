#!/usr/bin/env python3
"""
光镜照片孔隙率分析系统
=======================

基于光学显微镜照片自动计算材料样品孔隙率的完整工具。

功能:
  - GUI 模式:       python main.py
  - 命令行单张分析: python main.py --image <path>
  - 命令行批量分析: python main.py --batch <directory>
  - 生成测试图像:   python main.py --demo

依赖安装:
  pip install -r requirements.txt
"""

import sys
import os
import argparse
import json
from datetime import datetime


def check_dependencies():
    """检查依赖是否安装"""
    missing = []
    for module, package in [
        ("cv2", "opencv-python"),
        ("numpy", "numpy"),
        ("skimage", "scikit-image"),
        ("matplotlib", "matplotlib"),
        ("PIL", "Pillow"),
    ]:
        try:
            __import__(module)
        except ImportError:
            missing.append(package)

    if missing:
        print("=" * 60)
        print("  缺少以下依赖包，请先安装:")
        print(f"  pip install {' '.join(missing)}")
        print("  或一键安装全部依赖:")
        print("  pip install -r requirements.txt")
        print("=" * 60)
        sys.exit(1)


def generate_demo_images(output_dir: str = "./demo_images", num_images: int = 3):
    """生成模拟光镜照片用于演示和测试

    创建具有圆形孔隙特征的合成图像，以便在缺少真实光镜照片时测试程序。
    """
    import numpy as np
    from PIL import Image, ImageDraw
    import random

    os.makedirs(output_dir, exist_ok=True)
    random.seed(42)
    np.random.seed(42)

    print(f"正在生成 {num_images} 张模拟光镜照片到 {output_dir}/ ...")

    for idx in range(num_images):
        # 模拟材料基质背景
        w, h = 1024, 768
        # 背景: 带纹理的灰色调
        bg = np.random.randint(160, 200, (h, w), dtype=np.uint8)

        # 添加一些纹理（模拟晶粒结构）
        noise = np.random.randn(h, w) * 15
        bg = np.clip(bg + noise, 0, 255).astype(np.uint8)

        # 转换为 RGB
        img_rgb = np.stack([bg] * 3, axis=-1)

        # 使用 PIL 绘制圆形孔隙
        pil_img = Image.fromarray(img_rgb)
        draw = ImageDraw.Draw(pil_img)

        num_pores = random.randint(40, 80)
        porosity_target = random.uniform(0.08, 0.25)  # 目标孔隙率 8%-25%

        for _ in range(num_pores):
            # 随机位置
            cx = random.randint(20, w - 20)
            cy = random.randint(20, h - 20)

            # 孔隙半径 (模拟不同的孔径分布)
            radius = random.uniform(5, 45)

            # 孔隙颜色: 比背景暗（在光镜中孔隙通常较暗）
            pore_color = random.randint(0, 60)

            # 绘制孔隙
            x0, y0 = cx - radius, cy - radius
            x1, y1 = cx + radius, cy + radius
            draw.ellipse([x0, y0, x1, y1], fill=pore_color, outline=None)

        # 添加一些不规则孔隙
        for _ in range(num_pores // 3):
            cx = random.randint(20, w - 20)
            cy = random.randint(20, h - 20)
            points = []
            num_vertices = random.randint(6, 12)
            avg_radius = random.uniform(8, 35)
            for i in range(num_vertices):
                angle = 2 * np.pi * i / num_vertices
                r = avg_radius * random.uniform(0.6, 1.4)
                px = cx + r * np.cos(angle)
                py = cy + r * np.sin(angle)
                points.append((px, py))
            draw.polygon(points, fill=random.randint(0, 60), outline=None)

        filepath = os.path.join(output_dir, f"sample_{idx+1:03d}.png")
        pil_img.save(filepath)
        print(f"  已生成: {filepath}")

    print(f"\n完成! 共生成 {num_images} 张模拟光镜照片。")
    print(f"可以使用以下命令分析: python main.py --batch {output_dir}")


def run_cli_single(image_path: str, output_dir: str = "./reports",
                   scale_factor: float = 1.0,
                   threshold_method: str = "otsu",
                   manual_thresh: int = 127,
                   remove_small: int = 50,
                   save_mask: bool = False,
                   show_charts: bool = False):
    """命令行单张图像分析"""
    from image_processor import ImageProcessor, ThresholdMethod
    from porosity_calculator import PorosityCalculator
    from report_generator import ReportGenerator

    print(f"\n分析图像: {image_path}")
    print("-" * 50)

    # 处理
    proc = ImageProcessor(scale_factor=scale_factor)
    calc = PorosityCalculator(scale_factor=scale_factor)

    proc.load_image(image_path)
    mask, gray = proc.run_pipeline(
        threshold_method=ThresholdMethod(threshold_method),
        manual_thresh=manual_thresh,
        remove_small=remove_small,
        fill_holes=True,
        morph_close=True,
        morph_open=True,
    )

    # 分析
    pore_props = proc.get_pore_properties()
    size_dist = proc.get_pore_size_distribution()

    result = calc.calculate(
        mask,
        image_name=os.path.basename(image_path),
        processing_params={"threshold_method": threshold_method,
                           "remove_small": remove_small,
                           "scale_factor": scale_factor},
        pore_properties=pore_props,
        size_distribution=size_dist,
        timestamp=datetime.now().isoformat(),
    )

    # 输出
    print(f"  孔隙率:        {result.total_porosity_percent:.3f}%")
    print(f"  孔隙面积:      {result.pore_area_physical:.1f} µm²")
    print(f"  孔隙数量:      {result.pore_count}")
    print(f"  平均等效直径:  {result.mean_diameter_physical:.2f} µm")
    print(f"  中位等效直径:  {result.median_diameter_physical:.2f} µm")
    print(f"  平均圆度:      {result.mean_circularity:.4f}")
    print(f"  处理步骤:      {' → '.join(proc.steps_log)}")
    print("-" * 50)

    # 保存掩膜
    if save_mask:
        import cv2
        mask_path = os.path.join(output_dir, f"{os.path.splitext(os.path.basename(image_path))[0]}_mask.png")
        os.makedirs(output_dir, exist_ok=True)
        cv2.imwrite(mask_path, mask)
        print(f"  掩膜已保存: {mask_path}")

        overlay = proc.overlay_mask(alpha=0.4)
        overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        overlay_path = os.path.join(output_dir, f"{os.path.splitext(os.path.basename(image_path))[0]}_overlay.png")
        cv2.imwrite(overlay_path, overlay_bgr)
        print(f"  叠加图已保存: {overlay_path}")

    # 报告
    reporter = ReportGenerator(output_dir=output_dir)
    reporter.export_json([result])
    reporter.generate_charts([result], save=True, show=show_charts)
    report_text = reporter.generate_text_report([result])
    print(f"\n{report_text}")

    return result


def run_cli_batch(directory: str, output_dir: str = "./reports",
                  scale_factor: float = 1.0,
                  threshold_method: str = "otsu",
                  remove_small: int = 50,
                  max_workers: int = 4):
    """命令行批量分析"""
    from batch_processor import BatchProcessor
    from report_generator import ReportGenerator
    from image_processor import ThresholdMethod

    print(f"\n批量分析目录: {directory}")
    print("-" * 50)

    bp = BatchProcessor(scale_factor=scale_factor, max_workers=max_workers)
    bp.set_params(
        threshold_method=ThresholdMethod(threshold_method),
        remove_small=remove_small,
    )

    images = bp.find_images(directory)

    if not images:
        print(f"错误: 在 {directory} 中未找到图像文件")
        sys.exit(1)

    print(f"找到 {len(images)} 张图像")

    def progress_cb(completed, total, msg):
        print(f"  [{completed}/{total}] {msg}")

    results = bp.process_batch(images, progress_callback=progress_cb, parallel=True)

    # 报告
    reporter = ReportGenerator(output_dir=output_dir)
    excel_path = reporter.export_excel(results)
    json_path = reporter.export_json(results)
    chart_files = reporter.generate_charts(results, save=True, show=False)
    report_text = reporter.generate_text_report(results)

    print(f"\n{report_text}")
    print(f"\n报告已导出:")
    print(f"  Excel: {excel_path}")
    print(f"  JSON:  {json_path}")
    for cf in chart_files:
        print(f"  图表:  {cf}")

    if bp.failed:
        print(f"\n⚠ 以下文件处理失败:")
        for f in bp.failed:
            print(f"  - {os.path.basename(f['path'])}: {f['error']}")


def main():
    parser = argparse.ArgumentParser(
        description="光镜照片孔隙率分析系统 - 从显微镜图像计算样品孔隙率",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py                          # 启动图形界面
  python main.py --image sample.png       # 命令行分析单张图像
  python main.py --batch ./photos/        # 批量分析文件夹
  python main.py --demo                   # 生成模拟测试图像
  python main.py --demo --image demo_images/sample_001.png  # 生成后立即分析
        """
    )

    parser.add_argument("--image", "-i", type=str, help="单张图像路径")
    parser.add_argument("--batch", "-b", type=str, help="批量分析文件夹路径")
    parser.add_argument("--output", "-o", type=str, default="./reports",
                        help="报告输出目录 (默认: ./reports)")
    parser.add_argument("--scale", "-s", type=float, default=1.0,
                        help="像素比例 µm/pixel (默认: 1.0)")
    parser.add_argument("--threshold", "-t", type=str, default="otsu",
                        choices=["otsu", "yen", "triangle", "li",
                                 "adaptive_gaussian", "adaptive_mean",
                                 "sauvola", "manual"],
                        help="阈值方法 (默认: otsu)")
    parser.add_argument("--manual-thresh", type=int, default=127,
                        help="手动阈值 0-255 (默认: 127)")
    parser.add_argument("--remove-small", type=int, default=50,
                        help="移除小于此面积的区域 (默认: 50)")
    parser.add_argument("--save-mask", action="store_true",
                        help="保存二值掩膜和叠加图像")
    parser.add_argument("--show-charts", action="store_true",
                        help="显示 matplotlib 图表")
    parser.add_argument("--workers", "-w", type=int, default=4,
                        help="并行线程数 (默认: 4)")
    parser.add_argument("--demo", "-d", action="store_true",
                        help="生成模拟光镜照片用于测试")
    parser.add_argument("--demo-dir", type=str, default="./demo_images",
                        help="模拟图像输出目录")

    args = parser.parse_args()

    # 检查依赖
    check_dependencies()

    # 生成演示图像
    if args.demo:
        generate_demo_images(args.demo_dir)
        if not args.image and not args.batch:
            print("\n提示: 使用 --image 或 --batch 分析生成的图像")
            return

    # 批量模式
    if args.batch:
        run_cli_batch(
            args.batch,
            output_dir=args.output,
            scale_factor=args.scale,
            threshold_method=args.threshold,
            remove_small=args.remove_small,
            max_workers=args.workers,
        )
        return

    # 单张图像命令行模式
    if args.image:
        run_cli_single(
            args.image,
            output_dir=args.output,
            scale_factor=args.scale,
            threshold_method=args.threshold,
            manual_thresh=args.manual_thresh,
            remove_small=args.remove_small,
            save_mask=args.save_mask,
            show_charts=args.show_charts,
        )
        return

    # 默认: 启动 GUI
    from gui_app import main as gui_main
    gui_main()


if __name__ == "__main__":
    main()
