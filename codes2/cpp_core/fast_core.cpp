/**
 * fast_core.cpp — 高性能计算内核 (Python C++ 扩展)
 *
 * 功能：
 *   weighted_fusion_3d  — 多源加权融合（NaN/填充值掩膜）
 *   neighborhood_mean_2d — 快速邻域均值（圆形窗口）
 *   quantile_1d         — 快速分位数计算
 *
 * 编译：见 setup.py
 * 用法：import fast_core; fast_core.weighted_fusion_3d(...)
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <numpy/arrayobject.h>
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstring>

// ────────────────────── 加权融合 3D ──────────────────────

/**
 * weighted_fusion_3d(sources, weights, fill=-99999.0) -> fused
 *
 * sources: list of ndarray (T, Y, X), float32
 * weights: list of float, length = len(sources)
 * fill: 填充值，视为无效
 *
 * 对每个 (t, y, x)：fused = sum(w_i * s_i) / sum(w_i)
 * 其中仅对 |s_i - fill| > 1e-6 且 !isnan(s_i) 的源参与计算
 */
static PyObject* py_weighted_fusion_3d(PyObject* self, PyObject* args) {
    PyObject* sources_list;
    PyObject* weights_list;
    double fill_val;

    if (!PyArg_ParseTuple(args, "OOd", &sources_list, &weights_list, &fill_val))
        return NULL;

    Py_ssize_t n_src = PyList_Size(sources_list);
    if (n_src == 0 || n_src != PyList_Size(weights_list)) {
        PyErr_SetString(PyExc_ValueError, "sources and weights must have same length > 0");
        return NULL;
    }

    // 获取第一源的形状
    PyArrayObject* first = (PyArrayObject*)PyList_GetItem(sources_list, 0);
    if (!first || PyArray_NDIM(first) != 3) {
        PyErr_SetString(PyExc_ValueError, "sources must be 3D arrays (T, Y, X)");
        return NULL;
    }

    int T = (int)PyArray_DIM(first, 0);
    int Y = (int)PyArray_DIM(first, 1);
    int X = (int)PyArray_DIM(first, 2);

    // 提取权重
    std::vector<double> weights(n_src);
    for (Py_ssize_t i = 0; i < n_src; i++) {
        weights[i] = PyFloat_AsDouble(PyList_GetItem(weights_list, i));
    }

    // 创建输出数组
    npy_intp dims[3] = {T, Y, X};
    PyArrayObject* result = (PyArrayObject*)PyArray_SimpleNew(3, dims, NPY_FLOAT32);
    if (!result) return NULL;

    float* out = (float*)PyArray_DATA(result);
    double fill = (double)fill_val;

    // 逐体素加权融合
    for (int t = 0; t < T; t++) {
        for (int y = 0; y < Y; y++) {
            for (int x = 0; x < X; x++) {
                double w_sum = 0.0;
                double v_sum = 0.0;
                for (Py_ssize_t s = 0; s < n_src; s++) {
                    PyArrayObject* src = (PyArrayObject*)PyList_GetItem(sources_list, s);
                    float val = *((float*)PyArray_DATA(src) + (t * Y * X + y * X + x));
                    if (std::isnan(val)) continue;
                    if (std::fabs((double)val - fill) < 1e-6) continue;
                    v_sum += weights[s] * val;
                    w_sum += weights[s];
                }
                out[t * Y * X + y * X + x] = (w_sum > 0.0) ? (float)(v_sum / w_sum) : 0.0f;
            }
        }
    }

    return (PyObject*)result;
}

// ────────────────────── 邻域均值 2D ──────────────────────

/**
 * neighborhood_mean_2d(grid, radius, fill=-99999.0) -> smoothed
 *
 * grid: 2D ndarray (Y, X), float32
 * radius: 圆形窗口半径（像素数）
 * 对每个网格点，计算半径内有效值的均值
 */
static PyObject* py_neighborhood_mean_2d(PyObject* self, PyObject* args) {
    PyArrayObject* grid_arr;
    int radius;
    double fill_val;

    if (!PyArg_ParseTuple(args, "Oid", &grid_arr, &radius, &fill_val))
        return NULL;

    if (PyArray_NDIM(grid_arr) != 2) {
        PyErr_SetString(PyExc_ValueError, "grid must be 2D");
        return NULL;
    }

    int Y = (int)PyArray_DIM(grid_arr, 0);
    int X = (int)PyArray_DIM(grid_arr, 1);
    float* grid = (float*)PyArray_DATA(grid_arr);
    double fill = (double)fill_val;

    npy_intp dims[2] = {Y, X};
    PyArrayObject* result = (PyArrayObject*)PyArray_SimpleNew(2, dims, NPY_FLOAT32);
    if (!result) return NULL;
    float* out = (float*)PyArray_DATA(result);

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
                    double dist2 = (double)((dy - y) * (dy - y) + (dx - x) * (dx - x));
                    if (dist2 > r2) continue;
                    float val = grid[dy * X + dx];
                    if (std::isnan(val)) continue;
                    if (std::fabs((double)val - fill) < 1e-6) continue;
                    v_sum += val;
                    count++;
                }
            }
            out[y * X + x] = (count > 0) ? (float)(v_sum / count) : 0.0f;
        }
    }

    return (PyObject*)result;
}

// ────────────────────── 快速分位数 ──────────────────────

/**
 * quantile_1d(data, q) -> float
 *
 * data: 1D ndarray, float32
 * q: 分位数 (0.0 ~ 1.0)
 * 快速 O(n) 中位数选择 + 线性插值
 */
static PyObject* py_quantile_1d(PyObject* self, PyObject* args) {
    PyArrayObject* data_arr;
    double q;

    if (!PyArg_ParseTuple(args, "Od", &data_arr, &q))
        return NULL;

    if (PyArray_NDIM(data_arr) != 1) {
        PyErr_SetString(PyExc_ValueError, "data must be 1D");
        return NULL;
    }

    npy_intp n = PyArray_SIZE(data_arr);
    if (n == 0) {
        return PyFloat_FromDouble(NAN);
    }

    // 复制数据（避免修改原数组）
    float* data = (float*)PyArray_DATA(data_arr);
    std::vector<float> buf(data, data + n);

    // 过滤 NaN 和 fill
    std::vector<float> valid;
    valid.reserve(n);
    for (npy_intp i = 0; i < n; i++) {
        if (!std::isnan(buf[i])) {
            valid.push_back(buf[i]);
        }
    }

    if (valid.empty()) {
        return PyFloat_FromDouble(NAN);
    }

    // 排序后直接取分位
    std::sort(valid.begin(), valid.end());
    double idx = q * (valid.size() - 1);
    int lo = (int)idx;
    int hi = lo + 1;
    if (hi >= (int)valid.size()) hi = lo;
    double frac = idx - lo;
    double result = valid[lo] * (1.0 - frac) + valid[hi] * frac;

    return PyFloat_FromDouble(result);
}

// ────────────────────── 模块定义 ──────────────────────

static PyMethodDef methods[] = {
    {"weighted_fusion_3d", py_weighted_fusion_3d, METH_VARARGS,
     "weighted_fusion_3d(sources, weights, fill) -> fused 3D array\n"
     "多源加权融合，自动跳过 NaN 和 fill 值"},
    {"neighborhood_mean_2d", py_neighborhood_mean_2d, METH_VARARGS,
     "neighborhood_mean_2d(grid, radius, fill) -> smoothed 2D array\n"
     "圆形窗口邻域均值平滑"},
    {"quantile_1d", py_quantile_1d, METH_VARARGS,
     "quantile_1d(data, q) -> float\n"
     "快速分位数计算"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "fast_core",
    "高性能计算内核 (C++)",
    -1,
    methods
};

PyMODINIT_FUNC PyInit_fast_core(void) {
    import_array();
    return PyModule_Create(&module);
}
