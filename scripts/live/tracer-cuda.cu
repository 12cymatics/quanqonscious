#include <algorithm>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <memory>
#include <node_api.h>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
struct Grid {
  int nr, nth, nz, count, refinements, pinned;
  double R, h, dth;
  const double *rc, *rf, *extended, *centres, *faces, *stencilC, *stencilF, *angles;
};

struct alignas(16) Polynomial {
  double y0, d01, d012, d0123;
};

struct Family {
  int rows, stride, floor, sign;
  double offset;
  const double *values, *heights, *radius, *vertical, *stencil;
  Polynomial *polynomials;
};

struct Observation {
  const double *eta, *ht, *axis;
  Family u, v, w;
};

struct Tolerance {
  double elapsed, atol, rtol, stol;
};

struct Interval {
  double begin, width;
  int depth;
};

struct Surface {
  double H, ht, hx, hy, height;
};

struct Derivatives {
  double value, radial, angular;
};

struct Stats {
  double evaluations, accepted, refined, error;
  int failure;
};

enum Error {
  OK,
  Crossing,
  NonFinitePosition,
  InvalidHeight,
  Outside,
  NonFiniteVelocity,
  BoundaryFailure,
  ToleranceFailure,
  InvalidEstimate
};

__device__ __constant__ double A[6] = {0, 1.0 / 5, 3.0 / 10, 3.0 / 5, 1, 7.0 / 8};
__device__ __constant__ double B[6][5] = {
    {},
    {1.0 / 5},
    {3.0 / 40, 9.0 / 40},
    {3.0 / 10, -9.0 / 10, 6.0 / 5},
    {-11.0 / 54, 5.0 / 2, -70.0 / 27, 35.0 / 27},
    {1631.0 / 55296, 175.0 / 512, 575.0 / 13824, 44275.0 / 110592, 253.0 / 4096}};
__device__ __constant__ double C5[6] = {37.0 / 378, 0, 250.0 / 621, 125.0 / 594, 0, 512.0 / 1771};
__device__ __constant__ double C4[6] = {2825.0 / 27648, 0,      18575.0 / 48384, 13525.0 / 55296,
                                        277.0 / 14336,  1.0 / 4};

__device__ int wrap(int k, int n) { return ((k % n) + n) % n; }

__device__ int bracket(const double *nodes, int count, double x) {
  int lo = 0, hi = count - 1;
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (nodes[mid] <= x)
      lo = mid;
    else
      hi = mid;
  }
  return lo;
}

__device__ double ringValue(const Grid &g, const double *field, int ring, int k) {
  if (ring == 0)
    return field[wrap(k + g.nth / 2, g.nth)];
  if (ring == g.nr + 1) {
    if (g.pinned)
      return 0;
    ring = g.nr;
  }
  return field[(ring - 1) * g.nth + wrap(k, g.nth)];
}

__device__ Derivatives axisSurface(const Grid &g, const double *field, const double *axis, double r,
                                   double theta, int k, double weight) {
  const double c = cos(theta), s = sin(theta), r0 = g.rc[0];
  const double a = field[wrap(k, g.nth)], b = field[wrap(k + 1, g.nth)];
  const double edge = (1 - weight) * a + weight * b;
  const double linear = axis[1] * c + axis[2] * s;
  const double tangent = -axis[1] * s + axis[2] * c;
  const double remainder = edge - axis[0] - r0 * linear, q = r / r0;
  return {axis[0] + r * linear + q * q * remainder, linear + (2 * r * remainder) / (r0 * r0),
          r * tangent + q * q * ((b - a) / g.dth - r0 * tangent)};
}

__device__ Surface surface(const Grid &g, const Observation &o, double x, double y, double r,
                           double theta) {
  if (r == 0) {
    const double H = g.h + o.axis[0];
    return {H, o.axis[3], o.axis[1], o.axis[2], H};
  }
  const double tt = theta / g.dth - 0.5;
  const int k = int(floor(tt));
  const double t = tt - k, c = x / r, s = y / r;
  if (r < g.rc[0]) {
    const auto a = axisSurface(g, o.eta, o.axis, r, theta, k, t);
    const double ht = axisSurface(g, o.ht, o.axis + 3, r, theta, k, t).value;
    const double H = g.h + a.value;
    return {H, ht, a.radial * c - (a.angular * s) / r, a.radial * s + (a.angular * c) / r, H};
  }
  const int a = bracket(g.extended, g.nr + 2, r);
  const double r0 = g.extended[a], r1 = g.extended[a + 1], f = (r - r0) / (r1 - r0);
  const double e00 = ringValue(g, o.eta, a, k), e01 = ringValue(g, o.eta, a, k + 1);
  const double e10 = ringValue(g, o.eta, a + 1, k), e11 = ringValue(g, o.eta, a + 1, k + 1);
  const double dr = ((1 - t) * (e10 - e00) + t * (e11 - e01)) / (r1 - r0);
  const double dt = ((1 - f) * (e01 - e00) + f * (e11 - e10)) / g.dth;
  const double lo = (1 - f) * ((1 - t) * e00 + t * e01), hi = f * ((1 - t) * e10 + t * e11);
  const double ht =
      (1 - f) * ((1 - t) * ringValue(g, o.ht, a, k) + t * ringValue(g, o.ht, a, k + 1)) +
      f * ((1 - t) * ringValue(g, o.ht, a + 1, k) + t * ringValue(g, o.ht, a + 1, k + 1));
  return {g.h + lo + hi, ht, dr * c - (dt * s) / r, dr * s + (dt * c) / r, g.h + (lo + hi)};
}

__global__ void preparePolynomials(Grid g, Observation o) {
  const Family &fam = blockIdx.y == 0 ? o.u : blockIdx.y == 1 ? o.v : o.w;
  const int id = int(blockIdx.x * blockDim.x + threadIdx.x), count = g.nz - 2;
  if (id >= fam.rows * g.nth * count)
    return;
  const int start = id % count, col = id / count;
  const double *w = fam.stencil + start * 9;
  const int j = col * fam.stride + start + fam.floor - 1;
  const double y0 = start == 0 ? 0 : fam.values[j];
  const double y1 = fam.values[j + 1], y2 = fam.values[j + 2], y3 = fam.values[j + 3];
  const double d01 = (y1 - y0) * w[3], d12 = (y2 - y1) * w[4], d23 = (y3 - y2) * w[5];
  const double d012 = (d12 - d01) * w[6], d123 = (d23 - d12) * w[7];
  fam.polynomials[id] = Polynomial{y0, d01, d012, (d123 - d012) * w[8]};
}

__device__ double column(const Grid &g, const Family &fam, int a, int k, double z) {
  double sign = 1;
  if (a < 0) {
    a = -1 - a;
    k += g.nth / 2;
    sign = fam.sign;
  }
  if (a >= fam.rows || fam.radius[a] == g.R || z == 0)
    return 0;
  const int col = a * g.nth + wrap(k, g.nth);
  const double sigma = z / fam.heights[col];
  int start = bracket(fam.vertical, g.nz + 1, sigma) - 1;
  if (start < 0)
    start = 0;
  if (start + 4 > g.nz + 1)
    start = g.nz - 3;
  const Polynomial p = fam.polynomials[col * (g.nz - 2) + start];
  const double *s = fam.stencil + 9 * start;
  return sign *
         (p.y0 + (sigma - s[0]) * (p.d01 + (sigma - s[1]) * (p.d012 + (sigma - s[2]) * p.d0123)));
}

__device__ double component(const Grid &g, const Family &fam, double r, double theta, double z) {
  const double *rn = fam.radius;
  int a, b;
  double r0, r1;
  if (r < rn[0]) {
    a = -1;
    b = 0;
    r0 = -rn[0];
    r1 = rn[0];
  } else if (r >= rn[fam.rows - 1]) {
    a = rn[fam.rows - 1] == g.R ? fam.rows - 2 : fam.rows - 1;
    b = a + 1;
    r0 = rn[a];
    r1 = g.R;
  } else {
    a = bracket(rn, fam.rows, r);
    b = a + 1;
    r0 = rn[a];
    r1 = rn[b];
  }
  const double f = (r - r0) / (r1 - r0), tt = theta / g.dth - fam.offset;
  const int k = int(floor(tt));
  const double t = tt - k;
  return (1 - f) * ((1 - t) * column(g, fam, a, k, z) + t * column(g, fam, a, k + 1, z)) +
         f * ((1 - t) * column(g, fam, b, k, z) + t * column(g, fam, b, k + 1, z));
}

__device__ double3 ordinaryVelocity(const Grid &g, const Observation &o, double r, double theta,
                                    double z, double c, double s) {
  const double ur = component(g, o.u, r, theta, z), ut = component(g, o.v, r, theta, z);
  return make_double3(ur * c - ut * s, ur * s + ut * c, component(g, o.w, r, theta, z));
}

__device__ __noinline__ double3 innerVelocity(const Grid &g, const Observation &o, double r,
                                              double theta, double z) {
  double ux = 0, uy = 0, w0 = 0, w1 = 0;
  const double r0 = g.rc[0], r1 = g.rc[1];
  for (int k = 0; k < g.nth; k++) {
    const double th = (k + 0.5) * g.dth, u = column(g, o.u, 0, k, z);
    ux += (2 * u * g.angles[2 * k]) / g.nth;
    uy += (2 * u * g.angles[2 * k + 1]) / g.nth;
    w0 += component(g, o.w, r0, th, z) / g.nth;
    w1 += component(g, o.w, r1, th, z) / g.nth;
  }
  const double3 center = make_double3(ux, uy, (r1 * r1 * w0 - r0 * r0 * w1) / (r1 * r1 - r0 * r0));
  if (r == 0)
    return center;
  double3 gx{}, gy{};
  for (int k = 0; k < g.nth; k++) {
    const double th = (k + 0.5) * g.dth, ct = g.angles[2 * k], st = g.angles[2 * k + 1];
    const double3 v = ordinaryVelocity(g, o, r0, th, z, ct, st);
    const double c = (2 * ct) / (g.nth * r0), s = (2 * st) / (g.nth * r0);
    gx.x += (v.x - center.x) * c;
    gx.y += (v.y - center.y) * c;
    gx.z += (v.z - center.z) * c;
    gy.x += (v.x - center.x) * s;
    gy.y += (v.y - center.y) * s;
    gy.z += (v.z - center.z) * s;
  }
  const double c = cos(theta), s = sin(theta), q = r / r0;
  const double3 edge = ordinaryVelocity(g, o, r0, theta, z, c, s);
  const auto blend = [&](double origin, double boundary, double x, double y) {
    const double linear = x * c + y * s;
    return origin + r * linear + q * q * (boundary - origin - r0 * linear);
  };
  return make_double3(blend(center.x, edge.x, gx.x, gy.x), blend(center.y, edge.y, gx.y, gy.y),
                      blend(center.z, edge.z, gx.z, gy.z));
}

__device__ __noinline__ Error derivative(const Grid &g, const Observation &o, double3 p, double r,
                                         double theta, double3 &v) {
  const Surface a = surface(g, o, p.x, p.y, r, theta);
  if (!isfinite(a.H) || !(a.H > 0))
    return InvalidHeight;
  const double z = p.z * a.H;
  if (!isfinite(z) || !isfinite(a.height) || r > g.R || z < 0 || z > a.height)
    return Outside;
  if (r == g.R || z == 0)
    v = make_double3(0, 0, 0);
  else if (r < g.rc[0])
    v = innerVelocity(g, o, r, theta, z);
  else
    v = ordinaryVelocity(g, o, r, theta, z, cos(theta), sin(theta));
  v.z = (v.z - p.z * (a.ht + v.x * a.hx + v.y * a.hy)) / a.H;
  return OK;
}

__device__ Error domain(const Grid &g, double3 p, double &r) {
  if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z))
    return NonFinitePosition;
  r = hypot(p.x, p.y);
  if (r > g.R || p.z < 0 || p.z > 1)
    return Crossing;
  return OK;
}

__device__ Error evaluate(const Grid &g, const Observation &old, const Observation &next, double3 p,
                          double alpha, double3 &k) {
  double r;
  Error status = domain(g, p, r);
  if (status != OK)
    return status;
  const double theta = atan2(p.y, p.x);
  double3 f0{}, f1{};
  if (alpha != 1 && (status = derivative(g, old, p, r, theta, f0)) != OK)
    return status;
  if (alpha != 0 && (status = derivative(g, next, p, r, theta, f1)) != OK)
    return status;
  k.x = (1 - alpha) * f0.x + alpha * f1.x;
  k.y = (1 - alpha) * f0.y + alpha * f1.y;
  k.z = (1 - alpha) * f0.z + alpha * f1.z;
  if (!isfinite(k.x) || !isfinite(k.y) || !isfinite(k.z))
    return NonFiniteVelocity;
  return OK;
}

__device__ Error attempt(const Grid &g, const Observation &old, const Observation &next, double3 p,
                         Interval step, Tolerance tol, Stats &stats, double3 &candidate,
                         double &error) {
  double3 k[6];
  for (int stage = 0; stage < 6; stage++) {
    double3 s = p;
    for (int j = 0; j < stage; j++) {
      const double q = step.width * B[stage][j];
      s.x += q * k[j].x;
      s.y += q * k[j].y;
      s.z += q * k[j].z;
    }
    const double alpha = (step.begin + A[stage] * step.width) / tol.elapsed;
    const Error status = evaluate(g, old, next, s, alpha, k[stage]);
    if (status != OK)
      return status;
    stats.evaluations++;
  }
  candidate = p;
  double3 e{};
  for (int j = 0; j < 6; j++) {
    const double a = step.width * C5[j], b = step.width * (C5[j] - C4[j]);
    candidate.x += a * k[j].x;
    candidate.y += a * k[j].y;
    candidate.z += a * k[j].z;
    e.x += b * k[j].x;
    e.y += b * k[j].y;
    e.z += b * k[j].z;
  }
  double radius;
  const Error status = domain(g, candidate, radius);
  if (status != OK)
    return status;
  const double dx = fabs(e.x) / (tol.atol + tol.rtol * fmax(fabs(p.x), fabs(candidate.x)));
  const double dy = fabs(e.y) / (tol.atol + tol.rtol * fmax(fabs(p.y), fabs(candidate.y)));
  const double ds = fabs(e.z) / (tol.stol + tol.rtol * fmax(fabs(p.z), fabs(candidate.z)));
  if (isnan(dx) || isnan(dy) || isnan(ds))
    return InvalidEstimate;
  error = fmax(fmax(dx, dy), ds);
  return OK;
}

__global__ void integrate(Grid g, Observation old, Observation next, Tolerance tol, double3 *points,
                          Stats *report, Interval *pending) {
  const int id = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (id >= g.count)
    return;
  Interval step{0, tol.elapsed, 0};
  double3 current = points[id];
  Stats local{};
  int stack = 0;
  while (true) {
    double3 candidate;
    double error;
    const Error result = attempt(g, old, next, current, step, tol, local, candidate, error);
    if (result == OK && error <= 1) {
      current = candidate;
      local.accepted++;
      local.error = fmax(local.error, error);
      if (stack == 0)
        break;
      step = pending[size_t(--stack) * g.count + id];
    } else if (result == Crossing || result == InvalidEstimate || result == OK) {
      const double half = step.width / 2;
      const double mid = step.begin + half;
      if (step.depth >= g.refinements || mid == step.begin || mid == step.begin + step.width) {
        local.failure = result == Crossing ? BoundaryFailure : ToleranceFailure;
        break;
      }
      pending[size_t(stack++) * g.count + id] = {mid, half, step.depth + 1};
      step = {step.begin, half, step.depth + 1};
      local.refined++;
    } else {
      local.failure = result;
      break;
    }
  }
  points[id] = current;
  report[id] = local;
}

void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("CUDA tracers: ") + cudaGetErrorString(status));
}

void require(bool valid, const char *what) {
  if (!valid)
    throw std::runtime_error(what);
}

napi_value property(napi_env env, napi_value obj, const char *key) {
  napi_value value;
  require(napi_get_named_property(env, obj, key, &value) == napi_ok, key);
  return value;
}

double number(napi_env env, napi_value obj, const char *key) {
  double v;
  require(napi_get_value_double(env, property(env, obj, key), &v) == napi_ok && std::isfinite(v),
          key);
  return v;
}

int dimension(napi_env env, napi_value obj, const char *key, int minimum) {
  const double n = number(env, obj, key);
  require(n >= minimum && n <= 12000000 && std::floor(n) == n, key);
  return int(n);
}

double *array(napi_env env, napi_value obj, const char *key, size_t count) {
  size_t length;
  void *data;
  napi_typedarray_type type;
  require(napi_get_typedarray_info(env, property(env, obj, key), &type, &length, &data, nullptr,
                                   nullptr) == napi_ok &&
              type == napi_float64_array && length == count && data,
          key);
  return static_cast<double *>(data);
}

const char *message(int code) {
  switch (code) {
  case NonFinitePosition:
    return "Tracer integration produced a non-finite coordinate.";
  case InvalidHeight:
    return "Liquid height must be positive and finite.";
  case Outside:
    return "Velocity query is outside the liquid domain.";
  case NonFiniteVelocity:
    return "The fluid observation returned a non-finite tracer velocity.";
  case BoundaryFailure:
    return "Tracer integration would leave the liquid domain after refinement.";
  case ToleranceFailure:
    return "Tracer integration could not meet its requested error tolerance within the refinement "
           "limit.";
  default:
    return "Unknown CUDA tracer error.";
  }
}

struct Session {
  Grid g{};
  Observation before{}, after{};
  cudaStream_t stream{};
  double *fixed = nullptr, *fields = nullptr, *staging = nullptr;
  Polynomial *coefficients = nullptr;
  double3 *positions = nullptr, *result = nullptr;
  Interval *pending = nullptr;
  size_t fieldSize = 0, blockCount = 0, outputBytes = 0;
  ~Session() {
    if (stream)
      cudaStreamSynchronize(stream);
    if (fixed)
      cudaFree(fixed);
    if (fields)
      cudaFree(fields);
    if (coefficients)
      cudaFree(coefficients);
    if (positions)
      cudaFree(positions);
    if (pending)
      cudaFree(pending);
    if (staging)
      cudaFreeHost(staging);
    if (result)
      cudaFreeHost(result);
    if (stream)
      cudaStreamDestroy(stream);
  }

  Observation frame(double *data, Polynomial *poly) const {
    const size_t a = size_t(g.nr) * g.nth, b = a + g.nth, n = g.nz - 2;
    const double *eta = data, *ht = eta + a, *u = ht + a;
    const double *v = u + b * g.nz, *w = v + a * g.nz;
    const double *hu = w + a * (g.nz + 1), *hv = hu + b, *hw = hv + a, *axis = hw + a;
    require(size_t(axis + 6 - data) == fieldSize, "CUDA tracer field layout mismatch");
    return {eta,
            ht,
            axis,
            {g.nr + 1, g.nz, 0, -1, 0.5, u, hu, g.rf, g.centres, g.stencilC, poly},
            {g.nr, g.nz, 0, -1, 0.0, v, hv, g.rc, g.centres, g.stencilC, poly + b * n},
            {g.nr, g.nz + 1, 1, 1, 0.5, w, hw, g.rc, g.faces, g.stencilF, poly + (a + b) * n}};
  }

  void upload(const Observation &o, const double *data, double *host) {
    std::memcpy(host, data, fieldSize * sizeof(double));
    check(cudaMemcpyAsync(const_cast<double *>(o.eta), host, fieldSize * sizeof(double),
                          cudaMemcpyHostToDevice, stream));
    preparePolynomials<<<dim3(blockCount, 3), 128, 0, stream>>>(g, o);
    check(cudaGetLastError());
  }

  void init(napi_env env, napi_value config) {
    const size_t r = g.nr = dimension(env, config, "nr", 4);
    const size_t n = g.nth = dimension(env, config, "nth", 8);
    const size_t z = g.nz = dimension(env, config, "nz", 4);
    const size_t count = g.count = dimension(env, config, "count", 1);
    g.refinements = dimension(env, config, "maxRefinements", 0);
    g.pinned = dimension(env, config, "pinned", 0);
    g.R = number(env, config, "R");
    g.h = number(env, config, "h");
    g.dth = number(env, config, "dth");
    require(g.pinned <= 1 && n % 2 == 0 && g.R > 0 && g.h > 0 && g.dth > 0 &&
                r * n <= 12000000 / (z + 1),
            "Invalid CUDA tracer geometry");
    const size_t a = r * n, b = a + n;
    const size_t fixedLength = r + r + 1 + r + 2 + 2 * (z + 1) + 18 * (z - 2) + 2 * n;
    fieldSize = 2 * a + b * z + a * z + a * (z + 1) + b + 2 * a + 6;
    const size_t polynomialCount = (b + 2 * a) * (z - 2);
    blockCount = (b * (z - 2) + 127) / 128;
    outputBytes = count * (sizeof(double3) + sizeof(Stats));
    const auto *nodes = array(env, config, "fixed", fixedLength);
    const auto *input = array(env, config, "fields", fieldSize);
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaMalloc(&fixed, fixedLength * sizeof(double)));
    check(cudaMalloc(&fields, 2 * fieldSize * sizeof(double)));
    check(cudaMalloc(&coefficients, 2 * polynomialCount * sizeof(Polynomial)));
    check(cudaMalloc(&positions, outputBytes));
    if (g.refinements)
      check(cudaMalloc(&pending, count * g.refinements * sizeof(Interval)));
    check(cudaMallocHost(&staging, (2 * fieldSize + 3 * count) * sizeof(double)));
    check(cudaMallocHost(&result, outputBytes));
    g.rc = fixed;
    g.rf = g.rc + r;
    g.extended = g.rf + r + 1;
    g.centres = g.extended + r + 2;
    g.faces = g.centres + z + 1;
    g.stencilC = g.faces + z + 1;
    g.stencilF = g.stencilC + 9 * (z - 2);
    g.angles = g.stencilF + 9 * (z - 2);
    require(size_t(g.angles + 2 * n - fixed) == fixedLength, "Invalid tracer grid layout");
    before = frame(fields, coefficients);
    after = frame(fields + fieldSize, coefficients + polynomialCount);
    check(cudaMemcpyAsync(fixed, nodes, fixedLength * sizeof(double), cudaMemcpyHostToDevice,
                          stream));
    upload(before, input, staging);
    check(cudaStreamSynchronize(stream));
  }

  void step(napi_env env, napi_value state) {
    const Tolerance tol{number(env, state, "elapsed"), number(env, state, "atol"),
                        number(env, state, "rtol"), number(env, state, "stol")};
    require(tol.elapsed > 0 && tol.atol > 0 && tol.rtol > 0 && tol.stol > 0,
            "Invalid CUDA tracer step or tolerance");
    const size_t count = g.count;
    const auto *coordinates = array(env, state, "coordinates", 3 * count);
    auto *target = array(env, state, "target", 3 * count);
    auto *stats = array(env, state, "stats", 4);
    const auto *observation = array(env, state, "fields", fieldSize);
    napi_valuetype type;
    require(napi_typeof(env, property(env, state, "previous"), &type) == napi_ok,
            "Invalid previous tracer frame");
    if (type != napi_null)
      upload(before, array(env, state, "previous", fieldSize), staging + fieldSize);
    upload(after, observation, staging);
    auto *input = staging + 2 * fieldSize;
    std::memcpy(input, coordinates, count * sizeof(double3));
    check(
        cudaMemcpyAsync(positions, input, count * sizeof(double3), cudaMemcpyHostToDevice, stream));
    integrate<<<(count + 63) / 64, 64, 0, stream>>>(
        g, before, after, tol, positions, reinterpret_cast<Stats *>(positions + count), pending);
    check(cudaGetLastError());
    check(cudaMemcpyAsync(result, positions, outputBytes, cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    const auto *reports = reinterpret_cast<const Stats *>(result + count);
    Stats total{};
    for (size_t i = 0; i < count; ++i) {
      const auto &r = reports[i];
      if (r.failure)
        throw std::runtime_error("CUDA tracer " + std::to_string(i) + ": " + message(r.failure));
      total.evaluations += r.evaluations;
      total.accepted += r.accepted;
      total.refined += r.refined;
      total.error = std::max(total.error, r.error);
    }
    std::memcpy(target, result, count * sizeof(double3));
    stats[0] = total.evaluations;
    stats[1] = total.accepted;
    stats[2] = total.refined;
    stats[3] = total.error;
    std::swap(before, after);
  }
};

enum class Task { Open, Step, Close };
using Owner = std::unique_ptr<Session>;

template <Task task> napi_value invoke(napi_env env, napi_callback_info info) {
  try {
    size_t count = 1;
    napi_value arg, result;
    void *context;
    require(napi_get_cb_info(env, info, &count, &arg, nullptr, &context) == napi_ok,
            "Invalid CUDA tracer arguments");
    auto &session = *static_cast<Owner *>(context);
    if constexpr (task == Task::Close) {
      session.reset();
      return nullptr;
    }
    require(count == 1, "CUDA tracer state required");
    if constexpr (task == Task::Open) {
      require(!session, "A CUDA tracer cloud is already open");
      int device;
      cudaDeviceProp props;
      check(cudaGetDevice(&device));
      check(cudaGetDeviceProperties(&props, device));
      auto fresh = std::make_unique<Session>();
      fresh->init(env, arg);
      require(napi_create_string_utf8(env, props.name, NAPI_AUTO_LENGTH, &result) == napi_ok,
              "Invalid CUDA tracer device name");
      session = std::move(fresh);
      return result;
    }
    require(bool(session), "No CUDA tracer cloud is active");
    session->step(env, arg);
    return nullptr;
  } catch (const std::exception &e) {
    napi_throw_error(env, nullptr, e.what());
    return nullptr;
  }
}

napi_value init(napi_env env, napi_value exports) {
  auto owner = std::make_unique<Owner>();
  napi_property_descriptor methods[] = {
      {"open", nullptr, invoke<Task::Open>, nullptr, nullptr, nullptr, napi_default, owner.get()},
      {"step", nullptr, invoke<Task::Step>, nullptr, nullptr, nullptr, napi_default, owner.get()},
      {"close", nullptr, invoke<Task::Close>, nullptr, nullptr, nullptr, napi_default,
       owner.get()}};
  if (napi_define_properties(env, exports, 3, methods) != napi_ok ||
      napi_add_env_cleanup_hook(
          env, [](void *p) { delete static_cast<Owner *>(p); }, owner.get()) != napi_ok) {
    napi_throw_error(env, nullptr, "CUDA tracer module initialization failed");
    return nullptr;
  }
  owner.release();
  return exports;
}
}
NAPI_MODULE(tracer_cuda, init)
