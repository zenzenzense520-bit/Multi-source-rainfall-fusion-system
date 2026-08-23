"""setup.py — 编译 fast_core C++ 扩展

编译器优先级：
1. MSVC (cl.exe) — Python 官方推荐
2. MinGW-w64 (g++.exe) — Dev-C++ 自带

手动编译（不走 setup.py）：
  scripts/build_cpp.bat
"""
import os
import sys
import sysconfig
from setuptools import setup, Extension

# Python 头文件路径
inc = sysconfig.get_path("include")

# 尝试定位 MSVC，失败则用 MinGW
extra_compile = []
extra_link = []
cmdclass = {}

ext = Extension(
    "fast_core",
    sources=["codes2/cpp_core/fast_core.cpp"],
    include_dirs=[inc],
    language="c++",
    extra_compile_args=["/std:c++14", "/O2", "/openmp"] if sys.platform == "win32" else ["-std=c++14", "-O3", "-fopenmp"],
)

# 如果 MSVC 不可用，切换到 MinGW
if sys.platform == "win32":
    msvc_available = os.system("cl.exe >nul 2>&1") == 0
    if not msvc_available:
        # 使用 MinGW
        mingw_base = r"C:\Program Files (x86)\Dev-Cpp\MinGW64\bin"
        mingw_gpp = os.path.join(mingw_base, "g++.exe")
        if os.path.exists(mingw_gpp):
            os.environ["CC"] = mingw_gpp
            os.environ["CXX"] = mingw_gpp
            ext.extra_compile_args = ["-std=c++14", "-O3", "-fopenmp", "-shared"]
            ext.extra_link_args = ["-shared", "-static-libgcc", "-static-libstdc++"]

setup(
    name="fast_core",
    version="0.1.0",
    description="高性能计算内核 (C++)",
    ext_modules=[ext],
    py_modules=["fast_core"],
)
