/**
 * fast_core_dll.c — 高性能计算内核 (C DLL 接口)
 *
 * 编译: gcc -std=c99 -shared -o fast_core.dll fast_core_dll.c -O3 -static-libgcc -lm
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

/**
 * 插入排序辅助函数（用于中值滤波的小数组排序）
 */
static void insertion_sort(float* arr, int n) {
    for (int i = 1; i < n; i++) {
        float key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
}

/**
 * 邻域中值 2D（固定 size x size 方窗）
 * @param grid   输入 2D 数组 [Y * X]
 * @param Y      行数
 * @param X      列数
 * @param size   窗口边长（奇数，如 3）
 * @param fill   填充值
 * @param out    输出 2D 数组 [Y * X]（预分配）
 */
EXPORT void neighborhood_median_2d(
    const float* grid, int Y, int X,
    int size, double fill, float* out)
{
    int half = size / 2;
    int max_elems = size * size;
    float* buf = (float*)malloc(max_elems * sizeof(float));

    for (int y = 0; y < Y; y++) {
        for (int x = 0; x < X; x++) {
            int cnt = 0;
            int y0 = (y - half >= 0) ? y - half : 0;
            int y1 = (y + half < Y) ? y + half : Y - 1;
            int x0 = (x - half >= 0) ? x - half : 0;
            int x1 = (x + half < X) ? x + half : X - 1;
            for (int dy = y0; dy <= y1; dy++) {
                for (int dx = x0; dx <= x1; dx++) {
                    float val = grid[dy * X + dx];
                    if (isnan(val)) continue;
                    if (fabs((double)val - fill) < 1e-6) continue;
                    buf[cnt++] = val;
                }
            }
            if (cnt == 0) {
                out[y * X + x] = 0.0f;
            } else {
                insertion_sort(buf, cnt);
                int mid = cnt / 2;
                if (cnt % 2 == 0) {
                    out[y * X + x] = (buf[mid - 1] + buf[mid]) * 0.5f;
                } else {
                    out[y * X + x] = buf[mid];
                }
            }
        }
    }
    free(buf);
}

/**
 * 二分查找：在升序数组 arr[0..n-1] 中找 x 的位置，返回左侧索引 lo
 * 使得 arr[lo] <= x < arr[lo+1]，用于线性插值
 */
static int bisect_left(const float* arr, int n, float x) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (arr[mid] < x) lo = mid + 1;
        else hi = mid;
    }
    if (lo >= n) lo = n - 1;
    if (lo < 0) lo = 0;
    return lo;
}

/**
 * 批量分位数映射 (Quantile Mapping)
 *
 * 对输入数组中 >= rain_threshold 的有效像素执行 QM 校正：
 *   q_x = interp(x, m_sorted, q)       // 模型值 → 分位数
 *   y   = interp(q_x, q, o_sorted)     // 分位数 → 观测值
 *
 * @param data_in     输入展平数组 [n]
 * @param n           元素数
 * @param m_sorted    模型排序数组 [m_len]
 * @param m_len       m_sorted 长度
 * @param o_sorted    观测排序数组 [o_len]
 * @param o_len       o_sorted 长度
 * @param q_arr       分位数数组 [q_len]
 * @param q_len       q_arr 长度
 * @param rain_thr    降水阈值（低于此值不做映射）
 * @param data_out    输出展平数组 [n]（预分配）
 */
EXPORT void quantile_mapping(
    const float* data_in, int n,
    const float* m_sorted, int m_len,
    const float* o_sorted, int o_len,
    const float* q_arr, int q_len,
    double rain_thr, float* data_out)
{
    for (int i = 0; i < n; i++) {
        float x = data_in[i];
        data_out[i] = x;  /* 默认保留原值 */

        if (isnan(x)) continue;
        if ((double)x < rain_thr) continue;

        /* 步骤1: 在 m_sorted 中二分查找 x 的位置 → 线性插值得到分位数 q_x */
        int lo = bisect_left(m_sorted, m_len, x);
        int hi = lo + 1;
        if (hi >= m_len) hi = lo;
        double frac_m = (m_len > 1) ?
            (double)(x - m_sorted[lo]) / (double)(m_sorted[hi] - m_sorted[lo] + 1e-30) : 0.0;
        if (frac_m < 0.0) frac_m = 0.0;
        if (frac_m > 1.0) frac_m = 1.0;
        double qx = (double)q_arr[lo] * (1.0 - frac_m) + (double)q_arr[hi] * frac_m;

        /* 步骤2: 在 q_arr 中二分查找 qx → 线性插值得到校正值 y */
        lo = bisect_left(q_arr, q_len, (float)qx);
        hi = lo + 1;
        if (hi >= q_len) hi = lo;
        double frac_q = (q_len > 1) ?
            (qx - (double)q_arr[lo]) / ((double)q_arr[hi] - (double)q_arr[lo] + 1e-30) : 0.0;
        if (frac_q < 0.0) frac_q = 0.0;
        if (frac_q > 1.0) frac_q = 1.0;
        double y = (double)o_sorted[lo] * (1.0 - frac_q) + (double)o_sorted[hi] * frac_q;

        data_out[i] = (y > 0.0) ? (float)y : 0.0f;
    }
}
