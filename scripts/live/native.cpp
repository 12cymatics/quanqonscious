#include <node_api.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "viscosity.hpp"

namespace {
[[noreturn]] void failure();
#define __builtin_trap() failure()
#include "../../dns/faraday_cell3d.cpp"
#undef __builtin_trap

[[noreturn]] void failure() {
  throw std::runtime_error("Native cell error " + std::to_string(lastError) + " at (" +
                           std::to_string(errI) + ", " + std::to_string(errK) + ")");
}
void check() {
  if (lastError)
    failure();
}
void expect(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
void valid(napi_status status) {
  expect(status == napi_ok, "Invalid native cell argument or result");
}

napi_value property(napi_env env, napi_value o, const char *name) {
  napi_value value;
  valid(napi_get_named_property(env, o, name, &value));
  return value;
}
void set(napi_env env, napi_value o, const char *key, napi_value value) {
  valid(napi_set_named_property(env, o, key, value));
}
double number(napi_env env, napi_value value) {
  double result;
  valid(napi_get_value_double(env, value, &result));
  expect(std::isfinite(result), "Nonfinite numerical input to the native cell");
  return result;
}
napi_value scalar(napi_env env, double x) {
  expect(std::isfinite(x), "Nonfinite native cell result");
  napi_value value;
  valid(napi_create_double(env, x, &value));
  return value;
}
int integer(double x) {
  expect(x >= 0 && x <= ARENA && x == std::floor(x),
         "Invalid native cell dimension or table index");
  return static_cast<int>(x);
}
napi_value view(napi_env env, double *field, int n) {
  expect(field && n > 0 && n <= ARENA && field >= arena && field <= arena + arenaUsed - n,
         "Native array outside cell arena");
  napi_value bytes, vector;
  valid(napi_create_external_arraybuffer(env, field, n * sizeof(double), nullptr, nullptr, &bytes));
  valid(napi_create_typedarray(env, napi_float64_array, n, bytes, 0, &vector));
  return vector;
}
struct CompensatedSum {
  double sum = 0, correction = 0;
  void add(double x) {
    const double y = x - correction, total = sum + y;
    correction = total - sum - y;
    sum = total;
  }
  double value() const {
    expect(std::isfinite(sum), "Nonfinite polynomial contraction");
    return sum;
  }
};
struct Factor {
  double weight, coefficients[4];
};
struct Moment {
  int start;
  std::vector<Factor> factors;
  double squared(const double *samples) const {
    CompensatedSum result;
    for (const Factor &f : factors) {
      CompensatedSum dot;
      for (int m = 0; m < 4; ++m)
        dot.add(f.coefficients[m] * samples[m]);
      const double x = dot.value();
      result.add(f.weight * x * x);
    }
    return result.value();
  }
};
std::vector<Moment> moments;
std::vector<double> samples;
void bindMoments(napi_env env, napi_value value) {
  napi_typedarray_type type;
  size_t length;
  void *data;
  valid(napi_get_typedarray_info(env, value, &type, &length, &data, nullptr, nullptr));
  expect(data && type == napi_float64_array,
         "Native cell requires binary64 polynomial coefficients");
  const double *row = static_cast<double *>(data);
  size_t position = 0;
  auto read = [&]() {
    expect(position < length && std::isfinite(row[position]), "Invalid mass factor table");
    return row[position++];
  };
  moments.resize(nz);
  samples.resize(3 * nw);
  for (auto &moment : moments) {
    moment.start = integer(read());
    const int count = integer(read());
    expect(moment.start + 4 <= nw && count > 0 && count <= 4, "Invalid polynomial mass window");
    moment.factors.resize(count);
    for (auto &factor : moment.factors) {
      factor.weight = read();
      for (double &coefficient : factor.coefficients)
        coefficient = read();
    }
  }
  expect(position == length, "Unused mass factors in the cell");
}
napi_value measure(napi_env env) {
  double *uf = samples.data(), *vf = uf + nw, *wf = vf + nw;
  CompensatedSum kinetic, volume;
  double advectiveRate = 0;
  for (int i = 0; i < nr; i++)
    for (int k = 0; k < nth; k++) {
      const double depth = H[ie(i, k)];
      expect(std::isfinite(depth) && depth > 0 && hcolU[ie(i, k)] > 0 && hcolU[ie(i + 1, k)] > 0 &&
                 hcolV[ie(i, k)] > 0 && hcolV[ie(i, k + 1)] > 0,
             "Invalid polynomial column height");
      uf[0] = vf[0] = 0;
      wf[0] = w[iw(i, k, 0)];
      for (int j = 1; j <= nz; j++) {
        const double z = sf[j] * depth;
        uf[j] = 0.5 * (colValueAtZ(u, FAMU, i, k, z, j, 1, 0) +
                       colValueAtZ(u, FAMU, i + 1, k, z, j, 1, 0));
        vf[j] = 0.5 * (colValueAtZ(v, FAMV, i, k, z, j, 1, 0) +
                       colValueAtZ(v, FAMV, i, k + 1, z, j, 1, 0));
        wf[j] = w[iw(i, k, j)];
      }
      for (int j = 0; j < nz; j++) {
        const auto &plan = moments[j];
        const int start = plan.start;
        const double speed2 =
            plan.squared(uf + start) + plan.squared(vf + start) + plan.squared(wf + start);
        const double length = depth * dsc[j], dV = rc[i] * drc[i] * dth * length;
        expect(speed2 >= 0 && std::isfinite(speed2), "Invalid polynomial velocity norm");
        const double speedBound = 4 * std::sqrt(speed2);
        const double rate = speedBound * (1 / drc[i] + 1 / (rc[i] * dth) + 1 / length);
        expect(std::isfinite(rate), "Invalid polynomial advection rate");
        advectiveRate = std::max(advectiveRate, rate);
        kinetic.add(0.5 * rho * dV * speed2);
        volume.add(dV);
      }
    }
  napi_value result;
  valid(napi_create_object(env, &result));
  set(env, result, "kinetic", scalar(env, kinetic.value()));
  set(env, result, "volume", scalar(env, volume.value()));
  set(env, result, "advectiveRate", scalar(env, advectiveRate));
  return result;
}

viscous::Grid fields() {
  return {nr,
          nth,
          nz,
          R,
          dth,
          rf,
          sf,
          rc,
          sc,
          drc,
          rx,
          rbU,
          sbW,
          polynomialTable,
          polynomialHash,
          polynomialHashSize,
          polynomialRows,
          u,
          v,
          w,
          Hx,
          Hxr,
          Hxt,
          hcolU,
          hcolV,
          hcolW,
          fsr,
          fst,
          fsz,
          lapU,
          lapV,
          lapW};
}
enum class Phase { Empty, Allocated, Ready, Begun, Viscous, Closed };
Phase phase = Phase::Empty;
double stepSize;
enum class Action { Open, Commit, Refresh, Measure, Begin, Viscosity, Finish, Close };
template <Action op> napi_value call(napi_env env, napi_callback_info info) {
  try {
    size_t argc = 2;
    napi_value args[2], result;
    valid(napi_get_cb_info(env, info, &argc, args, nullptr, nullptr));
    if constexpr (op == Action::Close) {
      if (phase != Phase::Closed) {
        phase = Phase::Closed;
        viscous::close();
      }
      return nullptr;
    }
    check();
    if constexpr (op == Action::Open) {
      expect(phase == Phase::Empty && argc == 1,
             "One native cell per simulation process is required");
      auto get = [&](const char *name) { return number(env, property(env, args[0], name)); };
      expect(get("pinned") == 1, "The native cell requires a pinned contact line");
      const int r = integer(get("nr")), a = integer(get("nth")), z = integer(get("nz"));
      expect(r >= 4 && a >= 12 && a % 2 == 0 && z >= 4 && r <= 250000 / a / z,
             "Invalid live three-dimensional grid");
      cell3d_init(r, a, z, 1, get("R"), get("h"), get("rho"), get("nu"), get("gamma"), get("g"),
                  get("dth"));
      check();
      cell3d_polynomialAllocate(integer(get("stencilRows")));
      cell3d_transportAllocate(integer(get("transportRows")));
      check();
      napi_value arrays;
      valid(napi_create_object(env, &result));
      valid(napi_create_array(env, &arrays));
      for (int i = 0; cell3d_ptr(i); i++)
        valid(napi_set_element(env, arrays, i, view(env, cell3d_ptr(i), cell3d_len(i))));
      set(env, result, "arrays", arrays);
      set(env, result, "polynomialData",
          view(env, polynomialTable, polynomialRows * POLYNOMIAL_STRIDE));
      set(env, result, "transportData",
          view(env, transportTable, transportRows * TRANSPORT_STRIDE));
      phase = Phase::Allocated;
      return result;
    }
    if constexpr (op == Action::Commit) {
      expect(phase == Phase::Allocated && argc == 1, "Cell tables are not ready for commit");
      bindMoments(env, args[0]);
      cell3d_polynomialCommit();
      cell3d_transportCommit();
      cell3d_buildFamilies();
      check();
      viscous::open(fields());
      phase = Phase::Ready;
      return nullptr;
    }
    if constexpr (op == Action::Viscosity) {
      expect(phase == Phase::Begun, "Viscosity requires the current surface pressure");
      cell3d_refreshSurfaceFluxes();
      check();
      viscous::compute(fields());
      phase = Phase::Viscous;
      return nullptr;
    }
    if constexpr (op == Action::Finish) {
      expect(phase == Phase::Viscous, "Momentum requires complete viscous stresses");
      cell3d_stepFinish(stepSize);
      check();
      expect(std::isfinite(cgResidual) && cgResidual >= 0 && cgResidual < 1e-11,
             "Pressure projection did not converge");
      valid(napi_create_object(env, &result));
      set(env, result, "cgIters", scalar(env, cgIters));
      set(env, result, "cgResidual", scalar(env, cgResidual));
      phase = Phase::Ready;
      return result;
    }
    expect(phase == Phase::Ready, "Native cell is not ready");
    if constexpr (op == Action::Measure)
      return measure(env);
    if constexpr (op == Action::Begin) {
      expect(argc == 2, "Time step and effective gravity are required");
      stepSize = number(env, args[0]);
      cell3d_setGravity(number(env, args[1]));
      cell3d_stepBegin(stepSize);
      phase = Phase::Begun;
    }
    if constexpr (op == Action::Refresh)
      cell3d_refreshMetric();
    check();
    return nullptr;
  } catch (const std::exception &e) {
    napi_throw_error(env, nullptr, e.what());
    return nullptr;
  }
}
napi_value init(napi_env env, napi_value exports) {
  try {
    const auto name = viscous::device();
    napi_value device;
    valid(napi_create_string_utf8(env, name.c_str(), name.size(), &device));
    set(env, exports, "device", device);
  } catch (const std::exception &error) {
    napi_throw_error(env, nullptr, error.what());
    return nullptr;
  }
  napi_property_descriptor methods[] = {
      {"open", nullptr, call<Action::Open>, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"commit", nullptr, call<Action::Commit>, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"refresh", nullptr, call<Action::Refresh>, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"measure", nullptr, call<Action::Measure>, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"begin", nullptr, call<Action::Begin>, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"viscosity", nullptr, call<Action::Viscosity>, nullptr, nullptr, nullptr, napi_default,
       nullptr},
      {"finish", nullptr, call<Action::Finish>, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"close", nullptr, call<Action::Close>, nullptr, nullptr, nullptr, napi_default, nullptr}};
  if (napi_define_properties(env, exports, std::size(methods), methods) != napi_ok) {
    napi_throw_error(env, nullptr, "Cannot initialize native free-surface solver");
    return nullptr;
  }
  return exports;
}
}
NAPI_MODULE(faraday_native, init)
