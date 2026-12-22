#pragma once

#ifdef __CUDACC__
#define FLOW __device__
#else
#define FLOW
#endif

struct CellTransport {
  int nr, nth, nz, nw;
  double dth;
  const double *rf, *sf, *rc, *drc, *dsc, *drf, *dsf;
  const double *u, *v, *w, *om, *H, *Hr, *Hth, *Ht;
  const double *transportTable;
  double *advU, *advV, *advW;
  int transportReady;
  int &lastError, &errI, &errK;
  static constexpr int TRANSPORT_STRIDE = 35;
  FLOW static void reject() {
#ifdef __CUDACC__
    __trap();
#else
    __builtin_trap();
#endif
  }
  FLOW static bool finiteValue(double v) {
#ifdef __CUDACC__
    return isfinite(v);
#else
    return __builtin_isfinite(v);
#endif
  }
  FLOW int kw(int k) { return ((k % nth) + nth) % nth; }
  FLOW int iu(int i, int k, int j) { return (i * nth + kw(k)) * nz + j; }
  FLOW int iv(int i, int k, int j) { return (i * nth + kw(k)) * nz + j; }
  FLOW int iw(int i, int k, int j) { return (i * nth + kw(k)) * nw + j; }
  FLOW int ie(int i, int k) { return i * nth + kw(k); }
  FLOW double fluxR(int i, int k, int b) {
    return dth * dsc[b] * rf[i] * Hr[i * nth + kw(k)] * u[iu(i, k, b)];
  }
  FLOW double fluxTh(int i, int k, int b) {
    return drc[i] * dsc[b] * Hth[i * nth + kw(k)] * v[iv(i, k, b)];
  }
  FLOW double fluxSabs(int i, int k, int b) { return rc[i] * drc[i] * dth * om[iw(i, k, b)]; }
  FLOW double fluxSmesh(int i, int k, int b) { return rc[i] * drc[i] * dth * sf[b] * Ht[ie(i, k)]; }
  FLOW double fluxS(int i, int k, int b) { return fluxSabs(i, k, b) - fluxSmesh(i, k, b); }
  FLOW double transportQ(int component, int axis, int i, int k, int b, int face) {
    if (axis == 0) {
      if (component == 0)
        return 0.5 * (fluxR(face, k, b) + fluxR(face + 1, k, b));
      if (component == 1)
        return 0.5 * (fluxR(face, k - 1, b) + fluxR(face, k, b));
      return 0.5 * (fluxR(face, k, b - 1) + (b == nz ? 0.0 : fluxR(face, k, b)));
    }
    if (axis == 1) {
      if (component == 0)
        return 0.5 * (fluxTh(i - 1, face, b) + fluxTh(i, face, b));
      if (component == 1)
        return 0.5 * (fluxTh(i, face - 1, b) + fluxTh(i, face, b));
      return 0.5 * (fluxTh(i, face, b - 1) + (b == nz ? 0.0 : fluxTh(i, face, b)));
    }
    if (component == 0)
      return 0.5 * (fluxS(i - 1, k, face) + fluxS(i, k, face));
    if (component == 1)
      return 0.5 * (fluxS(i, k - 1, face) + fluxS(i, k, face));
    return face == nz ? fluxS(i, k, nz) : 0.5 * (fluxS(i, k, face) + fluxS(i, k, face + 1));
  }
  FLOW double transportSample(int component, int axis, int i, int k, int b, int coordinate) {
    if (axis == 0)
      i = coordinate;
    else if (axis == 1)
      k = coordinate;
    else
      b = coordinate;
    return component == 0 ? u[iu(i, k, b)] : component == 1 ? v[iv(i, k, b)] : w[iw(i, k, b)];
  }
  FLOW void transportAccumulate(double value, double &sum, double &correction) {
    if (!finiteValue(value)) {
      lastError = 17;
      reject();
    }
    const double y = value - correction, total = sum + y;
    correction = (total - sum) - y;
    sum = total;
  }
  FLOW double cell3d_transportFace(int component, int axis, int i, int k, int b, int face) {
    if (lastError)
      reject();
    if (!transportReady) {
      lastError = 16;
      reject();
    }
    if (component < 0 || component > 2 || axis < 0 || axis > 2 || i < 0 ||
        i > (component == 0 ? nr : nr - 1) || b < (component == 2 ? 1 : 0) ||
        b > (component == 2 ? nz : nz - 1)) {
      lastError = 17;
      errI = component;
      errK = axis;
      reject();
    }
    if ((axis != 0 && component == 0 && (i == 0 || i == nr)) ||
        (axis == 0 && (face < 0 || face > (component == 0 ? nr - 1 : nr))) ||
        (axis == 2 && (face < 0 || face > nz))) {
      lastError = 17;
      errI = i;
      errK = face;
      reject();
    }
    if ((axis == 0 && component != 0 && (face == 0 || face == nr)) ||
        (axis == 2 && ((component != 2 && (face == 0 || face == nz)) || (component == 2 && face == nz))))
      return 0.0;
    int row;
    if (axis == 0)
      row = (component == 0 ? 0 : nr) + face;
    else if (axis == 1)
      row = 2 * nr + 1;
    else
      row = (component == 2 ? 2 * nr + nz + 3 : 2 * nr + 2) + face;
    const double *entry = transportTable + row * TRANSPORT_STRIDE;
    const int fieldStart = (int)entry[2];
    double fields[4];
    for (int j = 0; j < 4; j++) {
      fields[j] = transportSample(component, axis, i, k, b, fieldStart + j + (axis == 1 ? face : 0));
      if (!finiteValue(fields[j])) {
        lastError = 17;
        errI = row;
        errK = j;
        reject();
      }
    }
    const double anchor = fields[1] == fields[2] ? fields[1] : 0.5 * fields[1] + 0.5 * fields[2];
    const double target = transportQ(component, axis, i, k, b, face);
    double sum = target * anchor, correction = 0.0;
    if (!finiteValue(sum)) {
      lastError = 17;
      errI = row;
      reject();
    }
    for (int half = 0; half < 2; half++) {
      const int qstart = (int)entry[half] + (axis == 1 ? face : 0);
      const double *weights = entry + 3 + 16 * half;
      for (int j = 0; j < 4; j++) {
        const double q = transportQ(component, axis, i, k, b, qstart + j);
        if (!finiteValue(q)) {
          lastError = 17;
          errI = row;
          errK = j;
          reject();
        }
        for (int m = 0; m < 4; m++)
          transportAccumulate((weights[4 * j + m] * q) * (fields[m] - anchor), sum, correction);
      }
    }
    if (!finiteValue(sum)) {
      lastError = 17;
      errI = row;
      reject();
    }
    return sum;
  }
  FLOW double cell3d_transportMomentum(int component, int i, int k, int b) {
    if (lastError)
      reject();
    if (!transportReady) {
      lastError = 16;
      reject();
    }
    if (component < 0 || component > 2 || i < (component == 0 ? 1 : 0) || i >= nr ||
        b < (component == 2 ? 1 : 0) || b > (component == 2 ? nz : nz - 1)) {
      lastError = 17;
      errI = component;
      errK = i;
      reject();
    }
    const double value = transportSample(component, 0, i, k, b, i);
    if (!finiteValue(value)) {
      lastError = 17;
      reject();
    }
    double fields[4], coefficients[4], errors[4];
    double result = 0.0, roundoff = 0.0;
    for (int axis = 0; axis < 3; axis++) {
      const int location = axis == 0 ? i : axis == 1 ? k : b;
      const int staggered = axis == 0 ? component == 0 : axis == 2 ? component == 2 : 0;
      const int shift = staggered ? 1 : 2;
      const int nf = axis == 0   ? nr + (component == 0 ? 1 : 0)
                     : axis == 2 ? nz + (component == 2 ? 1 : 0)
                                 : nth;
      const int nq = axis == 0 ? nr + (component == 0 ? 0 : 1) : nz + 1;
      const int first = axis == 1 ? location - 1 : location <= 3 ? 0 : location - 3 + shift;
      const int last = axis == 1 ? location + 2 : location >= nf - 4 ? nq - 1 : location + shift;
      const int faceLow = staggered ? location - 1 : location, faceHigh = faceLow + 1;
      for (int face = first; face <= last; face++) {
        if ((axis == 0 && component != 0 && (face == 0 || face == nr)) ||
            (axis == 2 && (component == 2 ? face == nz : face == 0 || face == nz)))
          continue;
        const int row = axis == 0        ? (component == 0 ? face : nr + face)
                        : axis == 1      ? 2 * nr + 1
                        : component == 2 ? 2 * nr + nz + 3 + face
                                         : 2 * nr + 2 + face;
        const double *entry = transportTable + row * TRANSPORT_STRIDE;
        const double firstField = entry[2] + (axis == 1 ? face : 0);
        const int fieldStart = (int)firstField, slot = location - fieldStart;
        if (firstField != (double)fieldStart || slot < 0 || slot >= 4) {
          lastError = 17;
          errI = row;
          errK = slot;
          reject();
        }
        for (int m = 0; m < 4; m++) {
          fields[m] = transportSample(component, axis, i, k, b, fieldStart + m);
          if (!finiteValue(fields[m])) {
            lastError = 17;
            errI = row;
            errK = m;
            reject();
          }
          coefficients[m] = 0.0;
          errors[m] = 0.0;
        }
        const double target = transportQ(component, axis, i, k, b, face);
        const double anchor = fields[1] == fields[2] ? fields[1] : 0.5 * fields[1] + 0.5 * fields[2];
        double flux = target * anchor, fluxError = 0.0;
        for (int half = 0; half < 2; half++) {
          const int start = (int)entry[half] + (axis == 1 ? face : 0);
          for (int j = 0; j < 4; j++) {
            const double q = transportQ(component, axis, i, k, b, start + j);
            if (!finiteValue(q)) {
              lastError = 17;
              errI = row;
              errK = j;
              reject();
            }
            for (int m = 0; m < 4; m++) {
              const double coefficient = entry[3 + 16 * half + 4 * j + m] * q;
              const double cy = coefficient - errors[m], ct = coefficients[m] + cy;
              errors[m] = (ct - coefficients[m]) - cy;
              coefficients[m] = ct;
              const double fy = coefficient * (fields[m] - anchor) - fluxError, ft = flux + fy;
              fluxError = (ft - flux) - fy;
              flux = ft;
            }
          }
        }
        const double defect =
            target - ((coefficients[0] + coefficients[1]) + coefficients[2] + coefficients[3]);
        coefficients[1] += 0.5 * defect;
        coefficients[2] += 0.5 * defect;
        const int left = staggered ? face : face - 1, right = left + 1;
        if (face == faceLow)
          transportAccumulate(0.5 * (flux + target * value), result, roundoff);
        if (face == faceHigh)
          transportAccumulate(-0.5 * (flux + target * value), result, roundoff);
        const double rightValue = transportSample(component, axis, i, k, b, right),
                     leftValue = transportSample(component, axis, i, k, b, left);
        if (!finiteValue(rightValue) || !finiteValue(leftValue)) {
          lastError = 17;
          errI = row;
          reject();
        }
        transportAccumulate(-0.5 * coefficients[slot] * (rightValue - leftValue), result, roundoff);
      }
    }
    if (!finiteValue(result)) {
      lastError = 17;
      reject();
    }
    return result;
  }
  FLOW void transportU(int i, int k, int b) {
    const double Hf = Hr[i * nth + kw(k)];
    const int c = iu(i, k, b);
    const double V = rf[i] * drf[i] * dth * Hf * dsc[b];
    const double QmLo = 0.5 * (fluxSmesh(i - 1, k, b) + fluxSmesh(i, k, b));
    const double QmHi = 0.5 * (fluxSmesh(i - 1, k, b + 1) + fluxSmesh(i, k, b + 1));
    const double momentum = cell3d_transportMomentum(0, i, k, b);
    advU[c] = (momentum - u[c] * (QmHi - QmLo)) / V;
    if (!finiteValue(advU[c])) {
      lastError = 17;
      errI = 0;
      errK = c;
      reject();
    }
  }
  FLOW void transportV(int i, int k, int b) {
    const double Hf = Hth[i * nth + kw(k)];
    const int c = iv(i, k, b);
    const double V = rc[i] * drc[i] * dth * Hf * dsc[b];
    const double QmLo = 0.5 * (fluxSmesh(i, k - 1, b) + fluxSmesh(i, k, b));
    const double QmHi = 0.5 * (fluxSmesh(i, k - 1, b + 1) + fluxSmesh(i, k, b + 1));
    const double momentum = cell3d_transportMomentum(1, i, k, b);
    advV[c] = (momentum - v[c] * (QmHi - QmLo)) / V;
    if (!finiteValue(advV[c])) {
      lastError = 17;
      errI = 1;
      errK = c;
      reject();
    }
  }
  FLOW void transportW(int i, int k, int b) {
    const double Hc = H[ie(i, k)];
    const int c = iw(i, k, b);
    const double V = rc[i] * drc[i] * dth * Hc * dsf[b];
    const double QmLo = 0.5 * (fluxSmesh(i, k, b - 1) + fluxSmesh(i, k, b));
    const double QmHi =
        b == nz ? fluxSmesh(i, k, nz) : 0.5 * (fluxSmesh(i, k, b) + fluxSmesh(i, k, b + 1));
    const double momentum = cell3d_transportMomentum(2, i, k, b);
    advW[c] = (momentum - w[c] * (QmHi - QmLo)) / V;
    if (!finiteValue(advW[c])) {
      lastError = 17;
      errI = 2;
      errK = c;
      reject();
    }
  }
  FLOW void curvatureU(int i, int k, int b) {
    const double Hf = Hr[i * nth + kw(k)];
    const double vA = 0.5 * (v[iv(i - 1, k, b)] + v[iv(i - 1, k + 1, b)]);
    const double GvA = vA * vA / rc[i - 1];
    const double vB = 0.5 * (v[iv(i, k, b)] + v[iv(i, k + 1, b)]);
    const double GvB = vB * vB / rc[i];
    const double VA = rc[i - 1] * drc[i - 1] * dth * H[ie(i - 1, k)] * dsc[b];
    const double VB = rc[i] * drc[i] * dth * H[ie(i, k)] * dsc[b];
    advU[iu(i, k, b)] += 0.5 * (VA * GvA + VB * GvB) / (rf[i] * drf[i] * dth * Hf * dsc[b]);
  }
  FLOW void curvatureV(int i, int k, int b) {
    const double Hf = Hth[i * nth + kw(k)];
    const double uA = 0.5 * (u[iu(i, k - 1, b)] + u[iu(i + 1, k - 1, b)]);
    const double vA = 0.5 * (v[iv(i, k - 1, b)] + v[iv(i, k, b)]);
    const double PuA = uA * vA / rc[i];
    const double uB = 0.5 * (u[iu(i, k, b)] + u[iu(i + 1, k, b)]);
    const double vB = 0.5 * (v[iv(i, k, b)] + v[iv(i, k + 1, b)]);
    const double PuB = uB * vB / rc[i];
    const double VA = rc[i] * drc[i] * dth * H[ie(i, k - 1)] * dsc[b];
    const double VB = rc[i] * drc[i] * dth * H[ie(i, k)] * dsc[b];
    advV[iv(i, k, b)] -= 0.5 * (VA * PuA + VB * PuB) / (rc[i] * drc[i] * dth * Hf * dsc[b]);
  }
};
#undef FLOW
