// Optional CPU replay kernels. Do not use fast-math or FMA contraction.
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>

static int valid(PyArrayObject *a, int ndim, int dtype) {
    return PyArray_NDIM(a) == ndim && PyArray_TYPE(a) == dtype &&
           PyArray_ISCARRAY_RO(a) && PyArray_ISNOTSWAPPED(a);
}

static PyObject *invalid(void) {
    PyErr_SetString(PyExc_ValueError, "invalid shape, layout, dtype or index in CPU predictor");
    return NULL;
}

static PyObject *ema(PyObject *self, PyObject *args) {
    PyArrayObject *prev, *share;
    double alpha;
    if (!PyArg_ParseTuple(args, "O!O!d", &PyArray_Type, &prev, &PyArray_Type, &share, &alpha)) return NULL;
    if (!valid(prev,1,NPY_DOUBLE) || !valid(share,1,NPY_DOUBLE) ||
        PyArray_SIZE(prev) != PyArray_SIZE(share)) return invalid();
    npy_intp n = PyArray_SIZE(prev);
    PyArrayObject *out = (PyArrayObject *)PyArray_SimpleNew(1, &n, NPY_DOUBLE);
    if (!out) return NULL;
    const double *x = PyArray_DATA(share), *p = PyArray_DATA(prev);
    double *y = PyArray_DATA(out);
    for (npy_intp i = 0; i < n; i++) y[i] = alpha*x[i] + (1.0-alpha)*p[i];
    return (PyObject *)out;
}

static PyObject *mean_window(PyObject *self, PyObject *args) {
    PyArrayObject *ring;
    int start, count;
    if (!PyArg_ParseTuple(args, "O!ii", &PyArray_Type, &ring, &start, &count)) return NULL;
    if (!valid(ring,2,NPY_DOUBLE) || start < 0 || count < 1 ||
        start > PyArray_DIM(ring,0) - count) return invalid();
    npy_intp n = PyArray_DIM(ring,1);
    PyArrayObject *out = (PyArrayObject *)PyArray_ZEROS(1, &n, NPY_DOUBLE, 0);
    if (!out) return NULL;
    double *y = PyArray_DATA(out);
    const double *x = PyArray_DATA(ring);
    for (npy_intp j = start; j < (npy_intp)start + count; j++)
        for (npy_intp i = 0; i < n; i++) y[i] += x[j*n+i];
    for (npy_intp i = 0; i < n; i++) y[i] /= count;
    return (PyObject *)out;
}

static PyObject *route(PyObject *self, PyObject *args) {
    PyArrayObject *ids, *src, *table, *pred;
    double margin, bias;
    if (!PyArg_ParseTuple(args, "O!O!O!O!dd", &PyArray_Type, &ids, &PyArray_Type, &src,
                          &PyArray_Type, &table, &PyArray_Type, &pred, &margin, &bias)) return NULL;
    if (!valid(ids,2,NPY_INT64) || !valid(src,1,NPY_INT64) ||
        !valid(table,2,NPY_INT64) || !valid(pred,1,NPY_DOUBLE) ||
        PyArray_DIM(ids,0) != PyArray_SIZE(src) || PyArray_DIM(table,1) == 0) return invalid();
    const npy_int64 *e = PyArray_DATA(ids), *s = PyArray_DATA(src), *t = PyArray_DATA(table);
    const double *v = PyArray_DATA(pred);
    npy_intp width = PyArray_DIM(table,1), ranks = PyArray_SIZE(pred), k = PyArray_DIM(ids,1);
    PyArrayObject *out = (PyArrayObject *)PyArray_SimpleNew(2, PyArray_DIMS(ids), NPY_INT64);
    if (!out) return NULL;
    npy_int64 *y = PyArray_DATA(out);
    for (npy_intp i = 0; i < PyArray_DIM(ids,0); i++) {
        if (s[i] < 0 || s[i] >= ranks) goto fail;
        for (npy_intp a = i*k; a < (i+1)*k; a++) {
            if (e[a] < 0 || e[a] >= PyArray_DIM(table,0)) goto fail;
            const npy_int64 *row = t + e[a]*width;
            npy_int64 best = row[0];
            if (best < 0 || best >= ranks) goto fail;
            double first = v[best] + (best == s[i] ? 0.0 : bias), low = first;
            for (npy_intp j = 1; j < width; j++) {
                npy_int64 r = row[j];
                if (r == -1) continue;
                if (r < 0 || r >= ranks) goto fail;
                double score = v[r] + (r == s[i] ? 0.0 : bias);
                if (score < low) { low = score; best = r; }
            }
            y[a] = first - low > margin ? best : row[0];
        }
    }
    return (PyObject *)out;
fail:
    Py_DECREF(out);
    return invalid();
}

static PyMethodDef methods[] = {
    {"ema", ema, METH_VARARGS, "One EMA update."},
    {"mean_window", mean_window, METH_VARARGS, "Chronological mean."},
    {"route", route, METH_VARARGS, "Locality bias and strict replica margin."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_predict_cpu", NULL, -1, methods};
PyMODINIT_FUNC PyInit__predict_cpu(void) {
    import_array();
    return PyModule_Create(&module);
}
