export function verifyAdvectionConvergence(FaradayCell3D, CELL, ok, advect) {
  const KZ = 470;
  const A1 = 0.031,
    B1 = 0.023,
    C1 = 7e-4;
  const field = (S) => {
    const R = S.R,
      h = S.h;
    const P = (r) => r * r * (R - r),
      Pp = (r) => 2 * R * r - 3 * r * r,
      Ppp = (r) => 2 * R - 6 * r;
    const Qf = (r) => r * (R - r),
      Qp = (r) => R - 2 * r,
      Qpp = () => -2;
    const W = (r) => R - r,
      Wp = () => -1;
    const Sf = (z) => Math.sin(KZ * z + 0.3),
      Sp = (z) => KZ * Math.cos(KZ * z + 0.3);
    const S2 = (z) => Math.cos(KZ * z) + 0.5,
      S2p = (z) => -KZ * Math.sin(KZ * z);
    const Tf = (z) => (z / h) * (z / h) * Math.sin(KZ * z);
    const Tp = (z) => ((2 * z) / (h * h)) * Math.sin(KZ * z) + (z / h) * (z / h) * KZ * Math.cos(KZ * z);
    const Tpp = (z) =>
      (2 / (h * h)) * Math.sin(KZ * z) +
      ((4 * z * KZ) / (h * h)) * Math.cos(KZ * z) -
      (z / h) * (z / h) * KZ * KZ * Math.sin(KZ * z);
    return {
      ur: (r, t, z) => -2 * A1 * Qf(r) * Math.sin(2 * t) * Sf(z) - C1 * W(r) * Math.sin(t) * S2(z),
      ut: (r, t, z) =>
        B1 * P(r) * Math.cos(t) * Tp(z) -
        A1 * Pp(r) * Math.cos(2 * t) * Sf(z) -
        C1 * Qp(r) * Math.cos(t) * S2(z),
      uz: (r, t, z) => B1 * Qf(r) * Math.sin(t) * Tf(z),
      dur_r: (r, t, z) => -2 * A1 * Qp(r) * Math.sin(2 * t) * Sf(z) - C1 * Wp(r) * Math.sin(t) * S2(z),
      dur_t: (r, t, z) => -4 * A1 * Qf(r) * Math.cos(2 * t) * Sf(z) - C1 * W(r) * Math.cos(t) * S2(z),
      dur_z: (r, t, z) => -2 * A1 * Qf(r) * Math.sin(2 * t) * Sp(z) - C1 * W(r) * Math.sin(t) * S2p(z),
      dut_r: (r, t, z) =>
        B1 * Pp(r) * Math.cos(t) * Tp(z) -
        A1 * Ppp(r) * Math.cos(2 * t) * Sf(z) -
        C1 * Qpp(r) * Math.cos(t) * S2(z),
      dut_t: (r, t, z) =>
        -B1 * P(r) * Math.sin(t) * Tp(z) +
        2 * A1 * Pp(r) * Math.sin(2 * t) * Sf(z) +
        C1 * Qp(r) * Math.sin(t) * S2(z),
      dut_z: (r, t, z) =>
        B1 * P(r) * Math.cos(t) * Tpp(z) -
        A1 * Pp(r) * Math.cos(2 * t) * Sp(z) -
        C1 * Qp(r) * Math.cos(t) * S2p(z),
      duz_r: (r, t, z) => B1 * Qp(r) * Math.sin(t) * Tf(z),
      duz_t: (r, t, z) => B1 * Qf(r) * Math.cos(t) * Tf(z),
      duz_z: (r, t, z) => B1 * Qf(r) * Math.sin(t) * Tp(z),
    };
  };
  const target = (F, r, t, z) => {
    const ur = F.ur(r, t, z),
      ut = F.ut(r, t, z),
      uz = F.uz(r, t, z);
    return {
      r: -(ur * F.dur_r(r, t, z) + (ut / r) * F.dur_t(r, t, z) + uz * F.dur_z(r, t, z)) + (ut * ut) / r,
      t: -(ur * F.dut_r(r, t, z) + (ut / r) * F.dut_t(r, t, z) + uz * F.dut_z(r, t, z)) - (ur * ut) / r,
      z: -(ur * F.duz_r(r, t, z) + (ut / r) * F.duz_t(r, t, z) + uz * F.duz_z(r, t, z)),
    };
  };
  const build = (nr, nth, nz, amp) => {
    const S = new FaradayCell3D({ nr: nr, nth: nth, nz: nz, ...CELL, contact: 'free' });
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++) {
        const x = S.rc[i] / S.R,
          th = (k + 0.5) * S.dth;
        S.eta[S.ie(i, k)] = amp * S.h * (x * x * Math.cos(2 * th) + 0.5 * x * Math.sin(th + 0.4));
      }
    S.refreshMetric();
    S.Ht.fill(0);
    const F = field(S),
      H = (r, th) => S.Hat(r, th).H;
    for (let i = 0; i <= nr; i++)
      for (let k = 0; k < nth; k++) {
        const th = (k + 0.5) * S.dth,
          r = S.rf[i];
        for (let b = 0; b < nz; b++) S.u[S.iu(i, k, b)] = F.ur(r, th, S.sc[b] * H(r, th));
      }
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++) {
        const th = k * S.dth,
          r = S.rc[i];
        for (let b = 0; b < nz; b++) S.v[S.iv(i, k, b)] = F.ut(r, th, S.sc[b] * H(r, th));
      }
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++) {
        const th = (k + 0.5) * S.dth,
          r = S.rc[i];
        for (let b = 0; b <= nz; b++) S.w[S.iw(i, k, b)] = F.uz(r, th, S.sf[b] * H(r, th));
      }
    S.omegaFromW();
    return { S: S, F: F, H: H };
  };
  {
    const { S: S, F: F } = build(16, 24, 16, 0.3);
    let worst = 0,
      scale = 0;
    for (let n = 0; n < 400; n++) {
      const r = S.R * (0.08 + (0.85 * ((n * 37) % 101)) / 101);
      const t = (2 * Math.PI * ((n * 53) % 97)) / 97;
      const z = S.h * (0.05 + (0.9 * ((n * 29) % 89)) / 89);
      const d = F.ur(r, t, z) / r + F.dur_r(r, t, z) + F.dut_t(r, t, z) / r + F.duz_z(r, t, z);
      worst = Math.max(worst, Math.abs(d));
      scale = Math.max(
        scale,
        Math.abs(F.dur_r(r, t, z)) + Math.abs(F.dut_t(r, t, z) / r) + Math.abs(F.duz_z(r, t, z)),
      );
    }
    ok(
      worst < 1e-13 * scale,
      'the test field is divergence free in closed form, so the hand derivatives it ' +
        'is compared against are the right ones',
      `largest |div u| ${worst.toExponential(3)} against ${scale.toExponential(3)} of ` + `terms`,
    );
  }
  const errorOn = (nr, nth, nz, amp, rLoFrac) => {
    const { S: S, F: F, H: H } = build(nr, nth, nz, amp);
    const AU = new Float64Array(S.NU),
      AV = new Float64Array(S.NV),
      AW = new Float64Array(S.NW);
    advect(S, AU, AV, AW);
    const rLo = rLoFrac * S.R;
    let nu = 0,
      du = 0,
      nv = 0,
      dv = 0,
      nw = 0,
      dw = 0;
    for (let i = 2; i < nr; i++) {
      if (S.rf[i] < rLo) continue;
      for (let k = 0; k < nth; k++)
        for (let b = 1; b < nz - 1; b++) {
          const th = (k + 0.5) * S.dth,
            r = S.rf[i],
            z = S.sc[b] * H(r, th);
          const want = target(F, r, th, z).r,
            e = AU[S.iu(i, k, b)] - want;
          nu += e * e;
          du += want * want;
        }
    }
    for (let i = 1; i < nr; i++) {
      if (S.rc[i] < rLo) continue;
      for (let k = 0; k < nth; k++)
        for (let b = 1; b < nz - 1; b++) {
          const th = k * S.dth,
            r = S.rc[i],
            z = S.sc[b] * H(r, th);
          const want = target(F, r, th, z).t,
            e = AV[S.iv(i, k, b)] - want;
          nv += e * e;
          dv += want * want;
        }
    }
    for (let i = 1; i < nr; i++) {
      if (S.rc[i] < rLo) continue;
      for (let k = 0; k < nth; k++)
        for (let b = 1; b < nz - 1; b++) {
          const th = (k + 0.5) * S.dth,
            r = S.rc[i],
            z = S.sf[b] * H(r, th);
          const want = target(F, r, th, z).z,
            e = AW[S.iw(i, k, b)] - want;
          nw += e * e;
          dw += want * want;
        }
    }
    return { u: Math.sqrt(nu / du), v: Math.sqrt(nv / dv), w: Math.sqrt(nw / dw) };
  };
  const name = { u: 'radial', v: 'azimuthal', w: 'vertical' };
  for (const amp of [0, 0.2, 0.4]) {
    const a = errorOn(16, 24, 16, amp, 0.25),
      b = errorOn(32, 48, 32, amp, 0.25);
    const a0 = errorOn(16, 24, 16, amp, 0),
      b0 = errorOn(32, 48, 32, amp, 0);
    const o = (c) => Math.log(a[c] / b[c]) / Math.log(2);
    const o0 = (c) => Math.log(a0[c] / b0[c]) / Math.log(2);
    console.log(
      `       eta/h = ${amp}: outside r/R = 0.25, order radial ${o('u').toFixed(2)}, ` +
        `azimuthal ${o('v').toFixed(2)}, vertical ${o('w').toFixed(2)}; including the ` +
        `axis cells ${o0('u').toFixed(2)}, ${o0('v').toFixed(2)}, ${o0('w').toFixed(2)}`,
    );
    for (const c of ['u', 'v', 'w']) {
      ok(
        o(c) > 1.8,
        `eta/h = ${amp}: the ${name[c]} component is second order outside the axis cells`,
        `${a[c].toExponential(3)} -> ${b[c].toExponential(3)}, order ${o(c).toFixed(3)}`,
      );
      ok(
        o0(c) > 1,
        `eta/h = ${amp}: and the ${name[c]} component still converges with them in`,
        `${a0[c].toExponential(3)} -> ${b0[c].toExponential(3)}, order ` + `${o0(c).toFixed(3)}`,
      );
    }
  }
}
