@echo off
chcp 65001 >nul
echo ============================================
echo   光镜照片孔隙率分析系统 - 演示启动
echo ============================================
echo.
echo 正在检查依赖...
pip install -r requirements.txt --quiet
echo.
echo 正在生成模拟测试图像...
python main.py --demo
echo.
echo 正在分析模拟图像...
python main.py --image demo_images/sample_001.png --save-mask --show-charts
echo.
echo ============================================
echo   分析完成! 报告在 ./reports 目录
echo   按任意键启动图形界面，或 Ctrl+C 退出
echo ============================================
pause >nul
python main.py
