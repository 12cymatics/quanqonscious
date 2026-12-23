#include "viscosity.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace viscous {
namespace {
constexpr int stride = 35;
enum Component { U, V, W };

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void check(cudaError_t code) {
  if (code != cudaSuccess)
    throw std::runtime_error(std::string("CUDA viscosity: ") + cudaGetErrorString(code));
}

struct Family {
  int nI, nJ, sLo, axisSign;
  double thOff;
  const double *rn, *rb, *sn, *sb, *field, *height;
};

__host__ __device__ Family family(const Grid &g, int axis) {
  if (axis == U)
    return {g.nr + 1, g.nz, 0, -1, 0.5, g.rf, g.rbU, g.sc, g.sf, g.u, g.hcolU};
  if (axis == V)
    return {g.nr, g.nz, 0, -1, 0.0, g.rc, g.rf, g.sc, g.sf, g.v, g.hcolV};
  return {g.nr, g.nz + 1, 1, 1, 0.5, g.rc, g.rf, g.sf, g.sbW, g.w, g.hcolW};
}

struct Window {
  int first, offset;
};

struct Plan {
  const Window *radial, *vertical, *column;
};

int polynomial(const Grid &g, const double *nodes) {
  std::uint32_t key = 2166136261u ^ 4u;
  for (int j = 0; j < 4; ++j) {
    double x = nodes[j] == 0.0 ? 0.0 : nodes[j];
    std::uint64_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    key = (key ^ std::uint32_t(bits)) * 16777619u;
    key = (key ^ std::uint32_t(bits >> 32)) * 16777619u;
  }
  const unsigned mask = g.polynomialHashSize - 1;
  unsigned slot = key & mask;
  for (int probe = 0; probe < g.polynomialHashSize; ++probe) {
    const double id = g.polynomialHash[slot];
    if (id == 0.0)
      break;
    require(id >= 1 && id <= g.polynomialRows && id == std::floor(id),
            "Invalid viscous polynomial hash entry");
    int offset = (int(id) - 1) * stride;
    const double *row = g.polynomialTable + offset;
    if (row[0] == 4 && row[3] == nodes[0] && row[4] == nodes[1] && row[5] == nodes[2] &&
        row[6] == nodes[3]) {
      require(row[2] > 0, "Invalid viscous polynomial scale");
      for (int j = 0; j < stride; ++j)
        require(std::isfinite(row[j]), "Nonfinite viscous polynomial coefficient");
      return offset;
    }
    slot = (slot + 1u) & mask;
  }
  throw std::runtime_error("Viscous stencil missing from the committed polynomial table");
}

void windows(const Grid &g, int axis, std::vector<Window> &out) {
  const Family f = family(g, axis);
  const int aHi = f.rn[f.nI - 1] < g.R ? f.nI : f.nI - 1;
  const int aLo = f.rn[0] > 0 ? -f.nI : 0;
  const int jLo = f.sn[0] > f.sb[0] ? -1 : 0;
  const int jHi = f.nJ - 1;
  require(jHi - jLo >= 3, "Insufficient vertical nodes for viscosity");
  double nodes[4];
  for (int A = 1; A <= g.nr; ++A) {
    int first = A - 2;
    if (first + 3 > aHi)
      first = aHi - 3;
    if (first < aLo)
      first = aLo;
    for (int j = 0; j < 4; ++j) {
      int i = first + j;
      nodes[j] = i >= f.nI ? g.R : i >= 0 ? f.rn[i] : -f.rn[-1 - i];
    }
    out.push_back({first, polynomial(g, nodes)});
  }
  for (int B = f.sLo; B < f.nJ; ++B) {
    int first = B - 2;
    if (first < jLo)
      first = jLo;
    if (first + 3 > jHi)
      first = jHi - 3;
    for (int j = 0; j < 4; ++j) {
      const int b = first + j;
      nodes[j] = b < 0 ? f.sb[0] : b >= f.nJ ? f.sb[f.nJ] : f.sn[b];
    }
    out.push_back({first, polynomial(g, nodes)});
  }
  for (int j = 0; j + 3 < f.nJ; ++j)
    out.push_back({j, polynomial(g, f.sn + j)});
}

struct Fault {
  int code, component, index;
};

struct Work {
  Grid g;
  Plan plans[3];
  int left, right;
  double *radial, *angular, *vertical;
  Fault *fault;
};

__device__ void fail(const Work &s, int code) {
  if (atomicCAS(&s.fault->code, 0, code) == 0) {
    s.fault->component = blockIdx.y;
    s.fault->index = blockIdx.x * blockDim.x + threadIdx.x;
  }
}

__device__ int wrap(int k, int n) { return ((k % n) + n) % n; }

template <bool derivative>
__device__ double evaluate(const Work &s, int offset, const double *values, double x) {
  const double *row = s.g.polynomialTable + offset;
  if (!isfinite(x))
    fail(s, 1);
  const double coordinate = (x - row[1]) / row[2];
  const double a = values[0], b = values[3];
  const double anchor = a == b ? a : ((a >= 0) == (b >= 0) ? a + (b - a) * 0.5 : a * 0.5 + b * 0.5);
  double total = derivative ? 0.0 : anchor;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (!isfinite(values[j]))
      fail(s, 2);
    const double *coefficients = row + (derivative ? 23 + j * 3 : 7 + j * 4);
    double weight = 0.0;
#pragma unroll
    for (int k = derivative ? 2 : 3; k >= 0; --k)
      weight = weight * coordinate + coefficients[k];
    total += derivative ? weight * ((values[j] - anchor) / row[2]) : weight * (values[j] - anchor);
  }
  if (!isfinite(total))
    fail(s, 3);
  return total;
}

template <bool bracket>
__device__ double column(const Work &s, const Family &f, int axis, int a, int k, double z,
                         int lev) {
  const int n = s.g.nth;
  int aa = a, kk = k;
  double sign = 1.0;
  if (a < 0) {
    aa = -1 - a;
    kk = k + (n >> 1);
    sign = double(f.axisSign);
  }
  const int col = aa * n + wrap(kk, n);
  const double Hc = f.height[col];
  if (!(Hc > 0) || !isfinite(Hc))
    fail(s, 4);
  const double ss = z / Hc;
  int first = lev - 1;
  if constexpr (bracket) {
    int lo = 0, hi = f.nJ - 1;
    while (hi - lo > 1) {
      int m = (lo + hi) >> 1;
      if (f.sn[m] <= ss)
        lo = m;
      else
        hi = m;
    }
    first = lo - 1;
  }
  if (first + 4 > f.nJ)
    first = f.nJ - 4;
  if (first < 0)
    first = 0;
  return sign *
         evaluate<false>(s, s.plans[axis].column[first].offset, f.field + col * f.nJ + first, ss);
}

struct Hat {
  int lo, hi, nth;
  double fr, ft;

  __device__ Hat(const Grid &g, double r, double th) {
    int a = 0, upper = g.nr + 1;
    while (upper - a > 1) {
      const int m = (a + upper) >> 1;
      if (g.rx[m] < r)
        a = m;
      else
        upper = m;
    }
    fr = (r - g.rx[a]) / (g.rx[a + 1] - g.rx[a]);
    const double tt = th / g.dth - 0.5;
    const double base = floor(tt);
    ft = tt - base;
    nth = g.nth;
    lo = a * nth + wrap(int(base), nth);
    hi = a * nth + wrap(int(base) + 1, nth);
  }

  __device__ double read(const double *field) const {
    return (1 - fr) * ((1 - ft) * field[lo] + ft * field[hi]) +
           fr * ((1 - ft) * field[lo + nth] + ft * field[hi + nth]);
  }
};

template <bool bracket>
__device__ double radialDerivative(const Work &s, const Family &f, int axis, int i, int k, double z,
                                   int lev, double r) {
  const Window stencil = s.plans[axis].radial[i];
  double values[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int a = stencil.first + j;
    values[j] = a >= f.nI ? 0.0 : column<bracket>(s, f, axis, a, k, z, lev);
  }
  return evaluate<true>(s, stencil.offset, values, r);
}

__global__ void radialFaces(Work s) {
  const Grid &g = s.g;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = g.nr * g.nth * g.nz;
  if (c >= count)
    return;
  const int axis = blockIdx.y;
  const Family f = family(g, axis);
  const int i = c / (g.nth * g.nz), k = c / g.nz % g.nth, b = c % g.nz + f.sLo;
  const double rface = f.rb[i + 1];
  const double g0 = Hat(g, rface, (k + f.thOff) * g.dth).read(g.Hx);
  const double dsb = f.sb[b + 1] - f.sb[b], mid = 0.5 * (f.sb[b] + f.sb[b + 1]);
  const double d = radialDerivative<false>(s, f, axis, i, k, mid * g0, b, rface);
  const double flux = rface * g.dth * g0 * dsb * d;
  if (!(g0 > 0) || !isfinite(flux))
    fail(s, 5);
  s.radial[axis * count + c] = flux;
}

__global__ void angularFaces(Work s) {
  const Grid &g = s.g;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = g.nr * g.nth * g.nz;
  if (c >= count)
    return;
  const int axis = blockIdx.y;
  const Family f = family(g, axis);
  const int i = c / (g.nth * g.nz), k = c / g.nz % g.nth, b = c % g.nz + f.sLo;
  if (axis == U && i == 0)
    return;
  const double dra = f.rb[i + 1] - f.rb[i];
  const double g0 = Hat(g, f.rn[i], (k + f.thOff) * g.dth - 0.5 * g.dth).read(g.Hx);
  const double dsb = f.sb[b + 1] - f.sb[b], mid = 0.5 * (f.sb[b] + f.sb[b + 1]);
  const double z = mid * g0;
  const double d =
      (column<false>(s, f, axis, i, k, z, b) - column<false>(s, f, axis, i, k - 1, z, b)) /
      ((k - (k - 1)) * g.dth);
  const double flux = dra * g0 * dsb * d / f.rn[i];
  if (!(g0 > 0) || !isfinite(flux))
    fail(s, 6);
  s.angular[axis * count + c] = flux;
}

__device__ double surfaceFlux(const Grid &g, int axis, int i, int k) {
  const int e = i * g.nth + k;
  if (axis == V)
    return 0.5 * (g.fst[i * g.nth + wrap(k - 1, g.nth)] + g.fst[e]);
  if (axis == W)
    return g.fsz[e];
  const double lo = g.fsr[e - g.nth], hi = g.fsr[e];
  const double wa = g.drc[i - 1], wb = g.drc[i];
  return lo + (wa / (wa + wb)) * (hi - lo);
}

__global__ void verticalFaces(Work s) {
  const Grid &g = s.g;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int depth = g.nz + 1, count = g.nr * g.nth * depth;
  if (c >= count)
    return;
  const int axis = blockIdx.y;
  const Family f = family(g, axis);
  const int i = c / (g.nth * depth), k = c / depth % g.nth, B = c % depth + f.sLo;
  if (axis == U && i == 0)
    return;
  const double dra = f.rb[i + 1] - f.rb[i], proj = f.rn[i] * dra * g.dth;
  double flux;
  if (B > f.nJ - 1) {
    flux = proj * surfaceFlux(g, axis, i, k);
  } else {
    const double sface = f.sb[B];
    const Window stencil = s.plans[axis].vertical[B - f.sLo];
    const int col = i * g.nth + k;
    const double H = f.height[col];
    if (!(H > 0) || !isfinite(H))
      fail(s, 4);
    double values[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int b = stencil.first + j;
      values[j] = b < 0 || b >= f.nJ ? 0.0 : f.field[col * f.nJ + b];
    }
    const double dsg = evaluate<true>(s, stencil.offset, values, sface);
    const double z = sface * H;
    const double dSigR = radialDerivative<true>(s, f, axis, i, k, z, 0, f.rn[i]);
    double theta[5];
#pragma unroll
    for (int j = 0; j < 5; ++j)
      theta[j] = column<true>(s, f, axis, i, k + j - 2, z, 0);
    const double left = evaluate<true>(s, s.left, theta, 0);
    const double right = evaluate<true>(s, s.right, theta + 1, 0);
    const double dSigTh = 0.5 * (left + right) / g.dth;
    const Hat hat(g, f.rn[i], (k + f.thOff) * g.dth);
    const double sr = hat.read(g.Hxr), st = hat.read(g.Hxt);
    flux = proj * (dsg / H - sface * sr * dSigR - (sface * st / (f.rn[i] * f.rn[i])) * dSigTh);
  }
  if (!isfinite(flux))
    fail(s, 7);
  s.vertical[axis * count + c] = flux;
}

__global__ void divergence(Work s) {
  const Grid &g = s.g;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = g.nr * g.nth * g.nz;
  if (c >= count)
    return;
  const int axis = blockIdx.y;
  const Family f = family(g, axis);
  const int col = c / g.nz, i = col / g.nth, k = col % g.nth, j = c % g.nz;
  if (axis == U && i == 0)
    return;
  const int b = j + f.sLo;
  const int p = axis * count + c;
  const int q = (axis * g.nr * g.nth + col) * (g.nz + 1) + j;
  const int kp = k + 1 == g.nth ? 0 : k + 1;
  const double dsb = f.sb[b + 1] - f.sb[b], dra = f.rb[i + 1] - f.rb[i];
  const double H = f.height[col], r = f.rn[i];
  if (!(H > 0) || !isfinite(H))
    fail(s, 4);
  double flux = 0.0;
  if (f.rb[i] != 0)
    flux += -s.radial[p - g.nth * g.nz];
  flux += s.radial[p];
  flux += -s.angular[p];
  flux += s.angular[p + (kp - k) * g.nz];
  flux += -s.vertical[q];
  flux += s.vertical[q + 1];
  double lap = flux / (r * dra * g.dth * H * dsb);
  if (axis == U) {
    const Family v = family(g, V);
    const double inv = 1 / (r * r), z = g.sc[j] * H;
    const double vA = 0.5 * (column<false>(s, v, V, i - 1, k, z, j) +
                             (i <= g.nr - 1 ? column<false>(s, v, V, i, k, z, j) : 0.0));
    const double vB = 0.5 * (column<false>(s, v, V, i - 1, k + 1, z, j) +
                             (i <= g.nr - 1 ? column<false>(s, v, V, i, k + 1, z, j) : 0.0));
    lap += -inv * g.u[c] - 2 * inv * (vB - vA) / g.dth;
    g.lapU[c] = lap;
  } else if (axis == V) {
    const Family u = family(g, U);
    const double inv = 1 / (r * r), z = g.sc[j] * H;
    const double uA =
        0.5 * (column<false>(s, u, U, i, k - 1, z, j) + column<false>(s, u, U, i + 1, k - 1, z, j));
    const double uB =
        0.5 * (column<false>(s, u, U, i, k, z, j) + column<false>(s, u, U, i + 1, k, z, j));
    lap += -inv * g.v[c] + 2 * inv * (uB - uA) / g.dth;
    g.lapV[c] = lap;
  } else {
    g.lapW[c] = lap;
  }
  if (!isfinite(lap))
    fail(s, 8);
}

void coordinate(const double *nodes, int count) {
  require(nodes && std::isfinite(nodes[0]), "Missing viscous grid coordinates");
  for (int j = 1; j < count; ++j)
    require(std::isfinite(nodes[j]) && nodes[j] > nodes[j - 1], "Invalid viscous grid spacing");
}

struct Session {
  Grid hostGrid{};
  Work work{};
  cudaStream_t stream{};
  Window *plans = nullptr;
  double *host = nullptr, *gpu = nullptr;
  Fault *fault = nullptr;
  size_t ne, nu, nv, nw, nx, inputs;

  ~Session() {
    if (stream)
      cudaStreamSynchronize(stream);
    if (work.fault)
      cudaFree(work.fault);
    if (fault)
      cudaFreeHost(fault);
    if (plans)
      cudaFree(plans);
    if (gpu)
      cudaFree(gpu);
    if (host)
      cudaFreeHost(host);
    if (stream)
      cudaStreamDestroy(stream);
  }

  void init(const Grid &g) {
    require(g.nr >= 4 && g.nth >= 8 && !(g.nth & 1) && g.nz >= 4 && g.nr <= 12000000 / g.nth / g.nz,
            "Invalid CUDA viscous grid dimensions");
    require(g.R > 0 && std::isfinite(g.R) && g.dth > 0 && std::isfinite(g.dth),
            "Invalid viscous cell radius or angular spacing");
    require(g.polynomialTable && g.polynomialHash && g.polynomialRows > 0 &&
                g.polynomialRows <= 12000000 / stride &&
                g.polynomialHashSize >= 2 * g.polynomialRows &&
                !(g.polynomialHashSize & (g.polynomialHashSize - 1)),
            "Missing committed viscous polynomial table");
    coordinate(g.rf, g.nr + 1);
    coordinate(g.rc, g.nr);
    coordinate(g.sf, g.nz + 1);
    coordinate(g.sc, g.nz);
    coordinate(g.rx, g.nr + 2);
    coordinate(g.rbU, g.nr + 2);
    coordinate(g.sbW, g.nz + 2);
    require(g.rf[0] == 0 && g.rc[0] > 0 && g.sf[0] == 0 && g.sc[0] > 0 && g.drc,
            "Invalid viscous grid origin");
    for (int i = 0; i < g.nr; ++i)
      require(g.drc[i] > 0 && std::isfinite(g.drc[i]), "Invalid viscous radial cell width");
    hostGrid = g;
    Grid &d = work.g;
    d.nr = g.nr;
    d.nth = g.nth;
    d.nz = g.nz;
    d.R = g.R;
    d.dth = g.dth;
    const double theta[] = {-2, -1, 0, 1, 2};
    work.left = polynomial(g, theta);
    work.right = polynomial(g, theta + 1);
    std::vector<Window> indices;
    size_t begin[3];
    for (int axis = 0; axis < 3; ++axis) {
      begin[axis] = indices.size();
      windows(g, axis, indices);
    }
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaMalloc(&plans, indices.size() * sizeof(Window)));
    for (int axis = 0; axis < 3; ++axis) {
      const Window *first = plans + begin[axis];
      work.plans[axis] = {first, first + g.nr, first + g.nr + g.nz};
    }
    check(cudaMemcpyAsync(plans, indices.data(), indices.size() * sizeof(Window),
                          cudaMemcpyHostToDevice, stream));
    const size_t r = g.nr, a = g.nth, z = g.nz;
    ne = r * a;
    nu = (r + 1) * a * z;
    nv = ne * z;
    nw = ne * (z + 1);
    nx = (r + 2) * a;
    inputs = nu + nv + nw + 3 * nx + 6 * ne + a;
    const size_t fixed =
        (r + 1) + (z + 1) + r + z + r + (r + 2) + (r + 2) + (z + 2) + stride * g.polynomialRows;
    const size_t total = inputs + 3 * nv + 6 * nv + 3 * nw + fixed;
    check(cudaMallocHost(&host, (inputs + 3 * nv) * sizeof(double)));
    check(cudaMallocHost(&fault, sizeof(Fault)));
    check(cudaMalloc(&gpu, total * sizeof(double)));
    check(cudaMalloc(&work.fault, sizeof(Fault)));
    size_t used = 0;
    auto reserve = [&](size_t n) {
      double *p = gpu + used;
      used += n;
      return p;
    };
    d.u = reserve(nu);
    d.v = reserve(nv);
    d.w = reserve(nw);
    d.Hx = reserve(nx);
    d.Hxr = reserve(nx);
    d.Hxt = reserve(nx);
    d.hcolU = reserve(ne + a);
    d.hcolV = reserve(ne);
    d.hcolW = reserve(ne);
    d.fsr = reserve(ne);
    d.fst = reserve(ne);
    d.fsz = reserve(ne);
    require(used == inputs, "CUDA viscous field layout mismatch");
    d.lapU = reserve(nv);
    d.lapV = reserve(nv);
    d.lapW = reserve(nv);
    work.radial = reserve(3 * nv);
    work.angular = reserve(3 * nv);
    work.vertical = reserve(3 * nw);
    auto upload = [&](const double *src, size_t n) {
      double *p = reserve(n);
      check(cudaMemcpyAsync(p, src, n * sizeof(double), cudaMemcpyHostToDevice, stream));
      return p;
    };
    d.rf = upload(g.rf, r + 1);
    d.sf = upload(g.sf, z + 1);
    d.rc = upload(g.rc, r);
    d.sc = upload(g.sc, z);
    d.drc = upload(g.drc, r);
    d.rx = upload(g.rx, r + 2);
    d.rbU = upload(g.rbU, r + 2);
    d.sbW = upload(g.sbW, z + 2);
    d.polynomialTable = upload(g.polynomialTable, stride * g.polynomialRows);
    require(used == total, "CUDA viscous operator layout mismatch");
    check(cudaStreamSynchronize(stream));
  }

  void step(const Grid &g) {
    const Grid &d = work.g;
    require(g.nr == d.nr && g.nth == d.nth && g.nz == d.nz && g.R == d.R && g.dth == d.dth &&
                g.polynomialTable == hostGrid.polynomialTable &&
                g.polynomialHash == hostGrid.polynomialHash &&
                g.polynomialRows == hostGrid.polynomialRows &&
                g.polynomialHashSize == hostGrid.polynomialHashSize && g.rf == hostGrid.rf &&
                g.sf == hostGrid.sf && g.rc == hostGrid.rc && g.sc == hostGrid.sc &&
                g.drc == hostGrid.drc && g.rx == hostGrid.rx && g.rbU == hostGrid.rbU &&
                g.sbW == hostGrid.sbW,
            "CUDA viscous grid changed during an active session");
    require(g.lapU && g.lapV && g.lapW, "Missing viscous momentum output");
    auto load = [&](const double *target, const double *src, size_t n) {
      require(src, "Missing viscous field");
      std::memcpy(host + (target - gpu), src, n * sizeof(double));
    };
    load(d.u, g.u, nu);
    load(d.v, g.v, nv);
    load(d.w, g.w, nw);
    load(d.Hx, g.Hx, nx);
    load(d.Hxr, g.Hxr, nx);
    load(d.Hxt, g.Hxt, nx);
    load(d.hcolU, g.hcolU, ne + g.nth);
    load(d.hcolV, g.hcolV, ne);
    load(d.hcolW, g.hcolW, ne);
    load(d.fsr, g.fsr, ne);
    load(d.fst, g.fst, ne);
    load(d.fsz, g.fsz, ne);
    check(cudaMemsetAsync(work.fault, 0, sizeof(Fault), stream));
    check(cudaMemcpyAsync(gpu, host, inputs * sizeof(double), cudaMemcpyHostToDevice, stream));
    constexpr unsigned threads = 128;
    const dim3 cells((nv + threads - 1) / threads, 3);
    const dim3 layers((nw + threads - 1) / threads, 3);
    radialFaces<<<cells, threads, 0, stream>>>(work);
    check(cudaGetLastError());
    angularFaces<<<cells, threads, 0, stream>>>(work);
    check(cudaGetLastError());
    verticalFaces<<<layers, threads, 0, stream>>>(work);
    check(cudaGetLastError());
    divergence<<<cells, threads, 0, stream>>>(work);
    check(cudaGetLastError());
    const size_t axisRow = g.nth * g.nz;
    double *result = host + inputs;
    check(cudaMemcpyAsync(result + axisRow, d.lapU + axisRow, (3 * nv - axisRow) * sizeof(double),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(fault, work.fault, sizeof(Fault), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (fault->code) {
      const char *errors[] = {"",
                              "polynomial coordinate",
                              "polynomial sample",
                              "polynomial value",
                              "column height",
                              "radial flux",
                              "angular flux",
                              "vertical flux",
                              "Laplacian"};
      throw std::runtime_error(std::string("Invalid CUDA viscous ") + errors[fault->code] +
                               " in component " + std::to_string(fault->component) + " at index " +
                               std::to_string(fault->index));
    }
    std::memcpy(g.lapU + axisRow, result + axisRow, (nv - axisRow) * sizeof(double));
    std::memcpy(g.lapV, result + nv, nv * sizeof(double));
    for (size_t col = 0; col < ne; ++col)
      std::memcpy(g.lapW + col * (g.nz + 1) + 1, result + 2 * nv + col * g.nz,
                  g.nz * sizeof(double));
  }
};

std::unique_ptr<Session> session;
}

std::string device() {
  int id;
  cudaDeviceProp properties;
  cudaFuncAttributes attributes;
  check(cudaGetDevice(&id));
  check(cudaGetDeviceProperties(&properties, id));
  check(cudaFuncGetAttributes(&attributes, divergence));
  return properties.name;
}

void open(const Grid &g) {
  require(!session, "CUDA viscosity is already active");
  auto next = std::make_unique<Session>();
  next->init(g);
  session = std::move(next);
}

void compute(const Grid &g) {
  require(bool(session), "CUDA viscosity is not initialized");
  session->step(g);
}

void close() { session.reset(); }
}
