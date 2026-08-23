/**
 * fast_core_dll.c — 高性能计算内核 (C DLL 接口)
 *
 * 编译: g++ -shared -o fast_core.dll fast_core_dll.c -O3 -static-libgcc
 * 用法: Python ctypes 加载
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
  #define EXPORT __declspec(dllexport)
#else
  #define EXPORT
#endif

/**
 * 多源加权融合 3D
 * @param sources  展平的 3D 数组列表 [n_src * T * Y * X]
 * @param weights  权重数组 [n_src]
 * @param n_src    源数量
 * @param T        时间维
 * @param Y        行维
 * @param X        列维
 * @param fill     填充值
 * @param out      输出数组 [T * Y * X]（预分配）
 */
EXPORT void weighted_fusion_3d(
    const float* const* sources,
    const double* weights,
    int n_src, int T, int Y, int X,
    double fill, float* out)
{
    int total = T * Y * X;
    for (int i = 0; i < total; i++) {
        double v_sum = 0.0, w_sum = 0.0;
        for (int s = 0; s < n_src; s++) {
            float val = sources[s][i];
            if (isnan(val)) continue;
            if (fabs((double)val - fill) < 1e-6) continue;
            v_sum += weights[s] * val;
            w_sum += weights[s];
        }
        out[i] = (w_sum > 0.0) ? (float)(v_sum / w_sum) : 0.0f;
    }
}

/**
 * 邻域均值 2D
 */
EXPORT void neighborhood_mean_2d(
    const float* grid, int Y, int X,
    int radius, double fill, float* out)
{
    double r2 = (double)(radius * radius);
    for (int y = 0; y < Y; y++) {
        for (int x = 0; x < X; x++) {
            double v_sum = 0.0;
            int count = 0;
            int y0 = (y - radius >= 0) ? y - radius : 0;
            int y1 = (y + radius < Y) ? y + radius : Y - 1;
            int x0 = (x - radius >= 0) ? x - radius : 0;
            int x1 = (x + radius < X) ? x + radius : X - 1;
            for (int dy = y0; dy <= y1; dy++) {
                for (int dx = x0; dx <= x1; dx++) {
                    double d2 = (double)((dy-y)*(dy-y) + (dx-x)*(dx-x));
                    if (d2 > r2) continue;
                    float val = grid[dy * X + dx];
                    if (isnan(val)) continue;
                    if (fabs((double)val - fill) < 1e-6) continue;
                    v_sum += val;
                    count++;
                }
            }
            out[y * X + x] = (count > 0) ? (float)(v_sum / count) : 0.0f;
        }
    }
}

/**
 * 快速分位数 1D
 */
EXPORT double quantile_1d(const float* data, int n, double q)
{
    if (n == 0) return NAN;

    /* 复制有效值 */
    float* buf = (float*)malloc(n * sizeof(float));
    int valid = 0;
    for (int i = 0; i < n; i++) {
        if (!isnan(data[i])) buf[valid++] = data[i];
    }
    if (valid == 0) { free(buf); return NAN; }

    /* 简单排序（分位数计算用） */
    for (int i = 1; i < valid; i++) {
        float key = buf[i];
        int j = i - 1;
        while (j >= 0 && buf[j] > key) {
            buf[j+1] = buf[j];
            j--;
        }
        buf[j+1] = key;
    }

    double idx = q * (valid - 1);
    int lo = (int)idx;
    int hi = lo + 1;
    if (hi >= valid) hi = lo;
    double frac = idx - lo;
    double result = buf[lo] * (1.0 - frac) + buf[hi] * frac;
    free(buf);
    return result;
}
