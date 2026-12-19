#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>

/* Optional exact arithmetic kernels for the fixed 320 x 240 downward sensor.
 * Follow the reference NumPy operation order and its float/double boundaries.
 * Compile without FMA contraction or fast math. */
#include <math.h>
#include <stdint.h>

enum { width = 320, height = 240 };

static void rolling_maps(const double *restrict u0, const double *restrict v0,
                  const float *restrict time, double mount, double omega,
                  double vx, double vy, float *restrict u, float *restrict v) {
    for (int row = 0; row < height; ++row) {
        double t = time[row], yaw = mount * 0.017453 + omega * t;
        double du = (row - 120) * yaw;
        for (int col = 0; col < width; ++col) {
            int i = row * width + col;
            u[i] = (float)(u0[i] - du + vx * t);
            v[i] = (float)(v0[i] + (col - 160) * yaw - vy * t);
        }
    }
}

static void expose_pixels(const float *restrict image, const float *restrict noise,
                   float intensity, double quality, uint8_t *restrict out) {
    for (int i = 0; i < width * height; ++i) {
        float p = image[i];
        float std = sqrtf(1.5f + 0.045f * (p > 0 ? p : 0)) * intensity;
        double exposed = p + noise[i] * (std / quality);
        out[i] = (uint8_t)(exposed >= 255 ? 255 : exposed > 0 ? exposed : 0);
    }
}

// Reject incompatible storage before reading or changing any array.
static void *array(PyObject *obj, int type, npy_intp size, int writable) {
    if (!PyArray_Check(obj)) return NULL;
    PyArrayObject *a = (PyArrayObject *)obj;
    if (!PyArray_ISCARRAY_RO(a) || !PyArray_ISNOTSWAPPED(a) ||
        PyArray_TYPE(a) != type || PyArray_SIZE(a) != size ||
        (writable && !PyArray_ISWRITEABLE(a))) return NULL;
    return PyArray_DATA(a);
}

static PyObject *invalid(void) {
    PyErr_SetString(PyExc_ValueError, "Unexpected Go2 kernel buffer size, layout or type");
    return NULL;
}

static PyObject *maps(PyObject *self, PyObject *args) {
    PyObject *a, *b, *c;
    double mount, omega, vx, vy;
    if (!PyArg_ParseTuple(args, "OOOdddd", &a, &b, &c, &mount, &omega, &vx, &vy))
        return NULL;
    double *u0 = array(a, NPY_DOUBLE, width * height, 0);
    double *v0 = array(b, NPY_DOUBLE, width * height, 0);
    float *time = array(c, NPY_FLOAT, height, 0);
    if (!u0 || !v0 || !time) return invalid();
    npy_intp dims[] = {height, width};
    PyArrayObject *u = (PyArrayObject *)PyArray_SimpleNew(2, dims, NPY_FLOAT);
    if (!u) return NULL;
    PyArrayObject *v = (PyArrayObject *)PyArray_SimpleNew(2, dims, NPY_FLOAT);
    if (!v) { Py_DECREF(u); return NULL; }
    Py_BEGIN_ALLOW_THREADS
    rolling_maps(u0, v0, time, mount, omega, vx, vy, PyArray_DATA(u), PyArray_DATA(v));
    Py_END_ALLOW_THREADS
    return Py_BuildValue("NN", u, v);
}

static PyObject *pixels(PyObject *self, PyObject *args) {
    PyObject *a, *b;
    double intensity, quality;
    if (!PyArg_ParseTuple(args, "OOdd", &a, &b, &intensity, &quality)) return NULL;
    float *image = array(a, NPY_FLOAT, width * height, 0);
    float *noise = array(b, NPY_FLOAT, width * height, 0);
    if (!image || !noise) return invalid();
    npy_intp dims[] = {height, width};
    PyArrayObject *out = (PyArrayObject *)PyArray_SimpleNew(2, dims, NPY_UINT8);
    if (!out) return NULL;
    Py_BEGIN_ALLOW_THREADS
    expose_pixels(image, noise, (float)intensity, quality, PyArray_DATA(out));
    Py_END_ALLOW_THREADS
    return (PyObject *)out;
}

// Advance exactly one hardware tick. Bent propellers use the NumPy path
// because libm and NumPy may round the vibration sine differently.
static PyObject *motors(PyObject *self, PyObject *args) {
    double t, base, step, circle, nominal;
    PyObject *items;
    if (!PyArg_ParseTuple(args, "O!ddddd", &PyTuple_Type, &items,
                          &t, &base, &step, &circle, &nominal)) return NULL;
    if (PyTuple_GET_SIZE(items) != 13) return invalid();
    #define GET(i, type, count, write) array(PyTuple_GET_ITEM(items, i), type, count, write)
    npy_bool *flying = GET(0, NPY_BOOL, 5, 0);
    npy_bool *failed = GET(1, NPY_BOOL, 20, 0);
    double *power = GET(2, NPY_DOUBLE, 20, 0);
    double *armed = GET(3, NPY_DOUBLE, 5, 1);
    double *rpm = GET(4, NPY_DOUBLE, 20, 1);
    double *phase = GET(5, NPY_DOUBLE, 20, 1);
    double *delay = GET(6, NPY_DOUBLE, 20, 0);
    double *up = GET(7, NPY_DOUBLE, 20, 0);
    double *down = GET(8, NPY_DOUBLE, 20, 0);
    double *eff = GET(9, NPY_DOUBLE, 5, 0);
    double *bent = GET(10, NPY_DOUBLE, 20, 0);
    double *guard = GET(11, NPY_DOUBLE, 20, 0);
    double *ctrl = GET(12, NPY_DOUBLE, 20, 1);
    #undef GET
    if (!flying || !failed || !power || !armed || !rpm || !phase || !delay ||
        !up || !down || !eff || !bent || !guard || !ctrl) return invalid();
    for (int k = 0; k < 20; ++k)
        if (bent[k] != 0 || phase[k] < 0 || rpm[k] < 0) Py_RETURN_FALSE;
    for (int i = 0; i < 5; ++i) {
        if (!flying[i]) armed[i] = -1;
        else if (armed[i] < 0) armed[i] = t;
        for (int k = i * 4; k < i * 4 + 4; ++k) {
            double ramp = (t - armed[i] - delay[k]) / 0.075;
            double target = base * sqrt(power[k] / nominal)
                            * (ramp < 0 ? 0 : ramp > 1 ? 1 : ramp);
            double rate = target > rpm[k] ? up[k] : down[k];
            rpm[k] += rate * (target - rpm[k]);
            if (failed[k]) rpm[k] = 0;
            phase[k] = fmod(phase[k] + rpm[k] * step, circle);
            double speed = rpm[k] / base;
            double thrust = speed * speed * nominal * eff[i] * (1 - 0.12 * guard[k]);
            ctrl[k] = thrust < 0 ? 0 : thrust > 0.42 ? 0.42 : thrust;
        }
    }
    Py_RETURN_TRUE;
}

// Only filter the completed solver manifold for the damage model. Preserve
// contact order, duplicates and the strided layout of mjContact.geom.
static PyObject *contacts(PyObject *self, PyObject *args) {
    PyArrayObject *ids, *pairs, *always = NULL, *address = NULL, *dim = NULL, *forces = NULL;
    PyObject *a, *b;
    double decay, slip;
    if (!PyArg_ParseTuple(args, "O!O!OOdd|O!O!O!O!", &PyArray_Type, &ids, &PyArray_Type,
                          &pairs, &a, &b, &decay, &slip, &PyArray_Type, &always,
                          &PyArray_Type, &address, &PyArray_Type, &dim,
                          &PyArray_Type, &forces)) return NULL;
    double *impulse = array(a, NPY_DOUBLE, 20, 1);
    double *rubbing = array(b, NPY_DOUBLE, 20, 1);
    if (!impulse || !rubbing || PyArray_NDIM(ids) != 2 ||
        PyArray_DIM(ids, 1) != 2 || PyArray_TYPE(ids) != NPY_INT32 ||
        !PyArray_ISALIGNED(ids) || !PyArray_ISNOTSWAPPED(ids) ||
        PyArray_NDIM(pairs) != 2 || PyArray_DIM(pairs, 0) != PyArray_DIM(pairs, 1) ||
        PyArray_TYPE(pairs) != NPY_BOOL) return invalid();
    npy_intp size = PyArray_DIM(pairs, 0);
    // Optional post-solver load filter for 3D pyramidal contacts only.
    if (always) {
        if (!address || !dim || !forces || PyArray_NDIM(always) != 2 ||
            PyArray_DIM(always, 0) != size || PyArray_DIM(always, 1) != size ||
            PyArray_TYPE(always) != NPY_BOOL || PyArray_NDIM(forces) != 1 ||
            PyArray_TYPE(forces) != NPY_DOUBLE || !PyArray_ISALIGNED(forces) ||
            !PyArray_ISNOTSWAPPED(forces)) return invalid();
        PyArrayObject *fields[] = {address, dim};
        for (int t = 0; t < 2; t++) {
            PyArrayObject *field = fields[t];
            if (PyArray_NDIM(field) != 1 || PyArray_DIM(field, 0) != PyArray_DIM(ids, 0) ||
                PyArray_TYPE(field) != NPY_INT32 || !PyArray_ISALIGNED(field) ||
                !PyArray_ISNOTSWAPPED(field)) return invalid();
        }
    }
    PyObject *indices = PyList_New(0);
    if (!indices) return NULL;
    for (npy_intp k = 0; k < PyArray_DIM(ids, 0); ++k) {
        npy_intp i = *(npy_int32 *)PyArray_GETPTR2(ids, k, 0);
        npy_intp j = *(npy_int32 *)PyArray_GETPTR2(ids, k, 1);
        if (i < 0) i += size;
        if (j < 0) j += size;
        if (i < 0 || j < 0 || i >= size || j >= size) {
            Py_DECREF(indices);
            return invalid();
        }
        if (*(npy_bool *)PyArray_GETPTR2(pairs, i, j)) {
            if (always && !*(npy_bool *)PyArray_GETPTR2(always, i, j) &&
                *(npy_int32 *)PyArray_GETPTR1(dim,k) == 3) {
                npy_intp start = *(npy_int32 *)PyArray_GETPTR1(address,k);
                if (start < 0) continue;
                if (start > PyArray_DIM(forces,0) - 4) {
                    Py_DECREF(indices);
                    return invalid();
                }
                double normal = 0;
                for (int n=0; n<4; n++)
                    normal += *(double *)PyArray_GETPTR1(forces,start+n);
                if (normal <= .45) continue;
            }
            PyObject *index = PyLong_FromSsize_t(k);
            if (!index || PyList_Append(indices, index) < 0) {
                Py_XDECREF(index);
                Py_DECREF(indices);
                return NULL;
            }
            Py_DECREF(index);
        }
    }
    for (int k = 0; k < 20; ++k) {
        impulse[k] *= decay;
        rubbing[k] *= slip;
    }
    return indices;
}

static PyMethodDef methods[] = {
    {"contacts", contacts, METH_VARARGS, NULL},
    {"rolling_maps", maps, METH_VARARGS, NULL},
    {"expose_pixels", pixels, METH_VARARGS, NULL},
    {"motors", motors, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_go2_kernels", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__go2_kernels(void) {
    import_array();
    return PyModule_Create(&module);
}
