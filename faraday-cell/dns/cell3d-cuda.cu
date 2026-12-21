#include <cuda_runtime.h>
#include <node_api.h>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include "cell3d-transport.hpp"

namespace {
void check(cudaError_t code) {
  if (code != cudaSuccess)
    throw std::runtime_error(std::string("CUDA momentum transport: ") + cudaGetErrorString(code));
}

void require(bool ok, const char *what) {
  if (!ok)
    throw std::runtime_error(what);
}

struct Grid {
  int nr, nth, nz;
  double dth;
  double *rf, *sf, *rc, *drc, *dsc, *drf, *dsf, *table;
  double *u, *v, *w, *om, *H, *Hr, *Hth, *Ht, *advU, *advV, *advW;
};

__global__ void advect(Grid g) {
  const int cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (cell >= g.nr * g.nth * g.nz)
    return;
  const int i = cell / (g.nth * g.nz), k = (cell / g.nz) % g.nth, b = cell % g.nz;
  int error = 0, row = -1, col = -1;
  CellTransport flow{g.nr,    g.nth,  g.nz,   g.nz + 1, g.dth, g.rf,  g.sf, g.rc, g.drc, g.dsc,
                     g.drf,   g.dsf,  g.u,    g.v,      g.w,   g.om,  g.H,  g.Hr, g.Hth, g.Ht,
                     g.table, g.advU, g.advV, g.advW,   1,     error, row,  col};
  if (blockIdx.y == 0) {
    if (i > 0) {
      flow.transportU(i, k, b);
      flow.curvatureU(i, k, b);
      if (!isfinite(g.advU[cell]))
        __trap();
    }
  } else if (blockIdx.y == 1) {
    flow.transportV(i, k, b);
    flow.curvatureV(i, k, b);
    if (!isfinite(g.advV[cell]))
      __trap();
  } else {
    flow.transportW(i, k, b + 1);
  }
}

napi_value property(napi_env env, napi_value obj, const char *key) {
  napi_value v;
  require(napi_get_named_property(env, obj, key, &v) == napi_ok, key);
  return v;
}

double number(napi_env env, napi_value obj, const char *key) {
  double v;
  require(napi_get_value_double(env, property(env, obj, key), &v) == napi_ok && std::isfinite(v), key);
  return v;
}

int dimension(napi_env env, napi_value obj, const char *key, int minimum) {
  double v = number(env, obj, key);
  require(v >= minimum && v <= 12000000 && std::floor(v) == v, key);
  return int(v);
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

struct Session {
  Grid grid{};
  cudaStream_t stream{};
  cudaEvent_t start{}, stop{};
  double *host = nullptr, *gpu = nullptr;
  size_t fixed, inputs, outputs, nu, nv, nw, ne;
  bool busy = false;
  ~Session() {
    if (stream)
      cudaStreamSynchronize(stream);
    if (start)
      cudaEventDestroy(start);
    if (stop)
      cudaEventDestroy(stop);
    if (gpu)
      cudaFree(gpu);
    if (host)
      cudaFreeHost(host);
    if (stream)
      cudaStreamDestroy(stream);
  }

  void init(napi_env env, napi_value config) {
    size_t r = grid.nr = dimension(env, config, "nr", 4);
    size_t a = grid.nth = dimension(env, config, "nth", 8);
    size_t z = grid.nz = dimension(env, config, "nz", 4);
    grid.dth = number(env, config, "dth");
    require(a % 2 == 0 && grid.dth > 0 && r * a <= 12000000 / (z + 1), "Invalid CUDA cell shape");
    ne = r * a;
    nu = (r + 1) * a * z;
    nv = ne * z;
    nw = ne * (z + 1);
    const size_t rows = (2 * r + 2 * z + 4) * CellTransport::TRANSPORT_STRIDE;
    fixed = (r + 1) + (z + 1) + r + r + z + (r + 1) + (z + 1) + rows;
    inputs = nu + nv + 2 * nw + 4 * ne + a;
    outputs = nu + nv + nw;
    const size_t bytes = sizeof(double) * (fixed + inputs + outputs);
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    check(cudaMallocHost(&host, bytes));
    check(cudaMalloc(&gpu, bytes));
    size_t offset = 0;
    auto reserve = [&](size_t n) {
      double *p = gpu + offset;
      offset += n;
      return p;
    };
    auto upload = [&](const char *key, size_t n) {
      std::memcpy(host + offset, array(env, config, key, n), sizeof(double) * n);
      return reserve(n);
    };
    grid.rf = upload("rf", r + 1);
    grid.sf = upload("sf", z + 1);
    grid.rc = upload("rc", r);
    grid.drc = upload("drc", r);
    grid.dsc = upload("dsc", z);
    grid.drf = upload("drf", r + 1);
    grid.dsf = upload("dsf", z + 1);
    grid.table = upload("table", rows);
    require(offset == fixed, "CUDA stencil layout");
    grid.u = reserve(nu);
    grid.v = reserve(nv);
    grid.w = reserve(nw);
    grid.om = reserve(nw);
    grid.H = reserve(ne);
    grid.Hr = reserve(ne + a);
    grid.Hth = reserve(ne);
    grid.Ht = reserve(ne);
    require(offset == fixed + inputs, "CUDA field layout");
    grid.advU = reserve(nu);
    grid.advV = reserve(nv);
    grid.advW = reserve(nw);
    require(offset == fixed + inputs + outputs, "CUDA momentum layout");
    check(cudaMemcpyAsync(gpu, host, fixed * sizeof(double), cudaMemcpyHostToDevice, stream));
    check(cudaMemsetAsync(grid.advU, 0, outputs * sizeof(double), stream));
    check(cudaStreamSynchronize(stream));
  }

  void launch(napi_env env, napi_value state) {
    require(!busy, "Pending CUDA momentum update");
    auto load = [&](const char *key, double *p, size_t n) {
      std::memcpy(host + (p - gpu), array(env, state, key, n), n * sizeof(double));
    };
    load("u", grid.u, nu);
    load("v", grid.v, nv);
    load("w", grid.w, nw);
    load("om", grid.om, nw);
    load("H", grid.H, ne);
    load("Hr", grid.Hr, ne + grid.nth);
    load("Hth", grid.Hth, ne);
    load("Ht", grid.Ht, ne);
    busy = true;
    check(
        cudaMemcpyAsync(grid.u, host + fixed, inputs * sizeof(double), cudaMemcpyHostToDevice, stream));
    check(cudaEventRecord(start, stream));
    advect<<<dim3((nv + 127) / 128, 3), 128, 0, stream>>>(grid);
    check(cudaGetLastError());
    check(cudaEventRecord(stop, stream));
    check(cudaMemcpyAsync(host + fixed + inputs, grid.advU, outputs * sizeof(double),
                          cudaMemcpyDeviceToHost, stream));
  }

  double finish(napi_env env, napi_value state) {
    require(busy, "No pending CUDA momentum update");
    check(cudaStreamSynchronize(stream));
    float ms;
    check(cudaEventElapsedTime(&ms, start, stop));
    auto store = [&](const char *key, double *p, size_t n) {
      std::memcpy(array(env, state, key, n), host + (p - gpu), n * sizeof(double));
    };
    store("advU", grid.advU, nu);
    store("advV", grid.advV, nv);
    store("advW", grid.advW, nw);
    busy = false;
    return ms;
  }
};

enum class Task { Open, Launch, Finish, Close };
struct Owner {
  std::unique_ptr<Session> session;
};

template <Task task> napi_value invoke(napi_env env, napi_callback_info info) {
  try {
    size_t count = 1;
    napi_value arg, value;
    void *context;
    require(napi_get_cb_info(env, info, &count, &arg, nullptr, &context) == napi_ok, "CUDA arguments");
    auto &session = static_cast<Owner *>(context)->session;
    if constexpr (task == Task::Close) {
      session.reset();
      return nullptr;
    }
    require(count == 1, "CUDA state required");
    if constexpr (task == Task::Open) {
      require(!session, "A CUDA cell is already active");
      int device;
      cudaDeviceProp props;
      check(cudaGetDevice(&device));
      check(cudaGetDeviceProperties(&props, device));
      auto fresh = std::make_unique<Session>();
      fresh->init(env, arg);
      require(napi_create_string_utf8(env, props.name, NAPI_AUTO_LENGTH, &value) == napi_ok,
              "CUDA device name");
      session = std::move(fresh);
      return value;
    }
    require(bool(session), "No CUDA cell");
    if constexpr (task == Task::Launch) {
      session->launch(env, arg);
      return nullptr;
    }
    require(napi_create_double(env, session->finish(env, arg), &value) == napi_ok, "CUDA event timing");
    return value;
  } catch (const std::exception &e) {
    napi_throw_error(env, nullptr, e.what());
    return nullptr;
  }
}

napi_value init(napi_env env, napi_value exports) {
  auto owner = std::make_unique<Owner>();
  napi_property_descriptor methods[] = {
      {"open", nullptr, invoke<Task::Open>, nullptr, nullptr, nullptr, napi_default, owner.get()},
      {"launch", nullptr, invoke<Task::Launch>, nullptr, nullptr, nullptr, napi_default, owner.get()},
      {"finish", nullptr, invoke<Task::Finish>, nullptr, nullptr, nullptr, napi_default, owner.get()},
      {"close", nullptr, invoke<Task::Close>, nullptr, nullptr, nullptr, napi_default, owner.get()}};
  if (napi_define_properties(env, exports, 4, methods) != napi_ok ||
      napi_add_env_cleanup_hook(
          env, [](void *p) { delete static_cast<Owner *>(p); }, owner.get()) != napi_ok) {
    napi_throw_error(env, nullptr, "CUDA module initialization failed");
    return nullptr;
  }
  owner.release();
  return exports;
}
}
NAPI_MODULE(cell3d_cuda, init)
