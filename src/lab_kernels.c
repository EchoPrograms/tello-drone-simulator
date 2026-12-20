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
    PyErr_SetString(PyExc_ValueError, "Unexpected Tello kernel buffer size, layout or type");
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

// Sum the exact forces returned by mj_contactForce, including tangential
// loads. Stable first-contact order matters for simultaneous recoil.
static PyObject *wrenches(PyObject *self, PyObject *args) {
    PyObject *a[10];
    double dt;
    if (!PyArg_ParseTuple(args,"OOOOOOOOOOd",&a[0],&a[1],&a[2],&a[3],&a[4],
                          &a[5],&a[6],&a[7],&a[8],&a[9],&dt)) return NULL;
    if (!PyArray_Check(a[0]) || !PyArray_Check(a[4])) return invalid();
    npy_intp count = PyArray_SIZE((PyArrayObject*)a[0])/2;
    npy_intp ngeom = PyArray_SIZE((PyArrayObject*)a[4]);
    int32_t *ids = array(a[0],NPY_INT32,2*count,0);
    double *pos = array(a[1],NPY_DOUBLE,3*count,0);
    double *frames = array(a[2],NPY_DOUBLE,9*count,0);
    double *force = array(a[3],NPY_DOUBLE,6*count,0);
    npy_intp *rails = array(a[4],NPY_INTP,ngeom,0);
    npy_intp *members = array(a[5],NPY_INTP,ngeom,0);
    double *guard = array(a[6],NPY_DOUBLE,20,1);
    double *hubs = array(a[7],NPY_DOUBLE,60,0);
    double *xyz = array(a[8],NPY_DOUBLE,15,0);
    double *rot = array(a[9],NPY_DOUBLE,45,0);
    if (!ids || !pos || !frames || !force || !rails || !members ||
        !guard || !hubs || !xyz || !rot) return invalid();
    double sum[40][6] = {{0}};
    int seen[40] = {0}, order[40], n=0;
    for (npy_intp j=0; j<2*count; ++j) {
        int g=ids[j];
        if (g<0 || g>=ngeom || rails[g]>=20 || members[g]>=20) return invalid();
    }
    for (npy_intp j=0; j<2*count; ++j) {
        int g=ids[j], rail=rails[g]>=0;
        npy_intp motor=rail?rails[g]:members[g];
        if (motor<0) continue;
        const double *f=force+6*(j/2);
        if (rail) guard[motor]=fmin(1,guard[motor]+fmax(0,f[0]-.2)*dt*32);
        if (f[0]<=.45) continue;
        const double *basis=frames+9*(j/2), *r=rot+9*(motor/4), *h=hubs+3*motor;
        double p[3], offset[3], world[3];
        for (int k=0;k<3;k++) {
            p[k]=pos[3*(j/2)+k]-xyz[3*(motor/4)+k];
            offset[k]=r[3*k]*h[0]+r[3*k+1]*h[1]+r[3*k+2]*h[2];
            world[k]=(j%2?1:-1)*(f[0]*basis[k]+f[1]*basis[k+3]+f[2]*basis[k+6]);
        }
        for (int id=motor+(rail?0:20);id<40;id+=20) {
            if (!seen[id]) {seen[id]=1; order[n++]=id;}
            double *w=sum[id], d[3];
            for (int k=0;k<3;k++) {
                w[k]+=world[k];
                d[k]=p[k]-offset[k]*(id<20?1:.52);
            }
            w[3]+=d[1]*world[2]-d[2]*world[1];
            w[4]+=d[2]*world[0]-d[0]*world[2];
            w[5]+=d[0]*world[1]-d[1]*world[0];
        }
    }
    PyObject *out=PyDict_New();
    if (!out) return NULL;
    for (int j=0;j<n;j++) {
        npy_intp six=6;
        PyObject *key=PyLong_FromLong(order[j]);
        PyObject *val=PyArray_SimpleNew(1,&six,NPY_DOUBLE);
        if (val) memcpy(PyArray_DATA((PyArrayObject*)val),sum[order[j]],6*sizeof(double));
        if (!key || !val || PyDict_SetItem(out,key,val)<0) {
            Py_XDECREF(key);Py_XDECREF(val);Py_DECREF(out);return NULL;
        }
        Py_DECREF(key);Py_DECREF(val);
    }
    return out;
}

static PyMethodDef methods[] = {
    {"wrenches", wrenches, METH_VARARGS, NULL},
    {"contacts", contacts, METH_VARARGS, NULL},
    {"rolling_maps", maps, METH_VARARGS, NULL},
    {"expose_pixels", pixels, METH_VARARGS, NULL},
    {"motors", motors, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_tello_kernels", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__tello_kernels(void) {
    import_array();
    return PyModule_Create(&module);
}
