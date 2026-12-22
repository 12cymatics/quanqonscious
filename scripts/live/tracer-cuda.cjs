'use strict';

const cuda = require('./tracer-cuda.node');

function requireState(valid, reason) {
  if (!valid) throw new RangeError(reason);
}

function checkObservation(o, cloud) {
  requireState(
    o &&
      typeof o.surfaceAt === 'function' &&
      typeof o.velocityAt === 'function' &&
      typeof o.snapshot === 'function',
    'CUDA tracers require the full Cell3D observation.',
  );
  requireState(
    Number.isFinite(o.R) && o.R > 0 && o.R === cloud.R,
    'Tracer and fluid radii differ.',
  );
  requireState(Number.isFinite(o.time) && o.time >= 0, 'Invalid fluid observation time.');
  requireState(
    Number.isSafeInteger(o.generation) && o.generation >= 0 && o.generation === cloud.generation,
    'Tracer observations belong to a different solver generation.',
  );
}

function checkCloud(cloud) {
  requireState(
    Number.isSafeInteger(cloud.count) &&
      cloud.count > 0 &&
      cloud._coordinates instanceof Float64Array &&
      cloud._coordinates.length === 3 * cloud.count &&
      cloud._next instanceof Float64Array &&
      cloud._next.length === 3 * cloud.count &&
      cloud._coordinates !== cloud._next,
    'Invalid tracer coordinate storage.',
  );
  for (const name of ['absolutePositionTolerance', 'relativeTolerance', 'absoluteSigmaTolerance']) {
    requireState(Number.isFinite(cloud[name]) && cloud[name] > 0, 'Invalid tracer ' + name);
  }
  requireState(
    Number.isSafeInteger(cloud.maxRefinements) && cloud.maxRefinements >= 0,
    'Invalid tracer refinement limit.',
  );
}

function stencils(nodes) {
  const result = new Float64Array((nodes.length - 3) * 9);
  for (let i = 0; i < nodes.length - 3; i++) {
    const a = nodes[i],
      b = nodes[i + 1],
      c = nodes[i + 2],
      e = nodes[i + 3];
    result.set(
      [a, b, c, 1 / (b - a), 1 / (c - b), 1 / (e - c), 1 / (c - a), 1 / (e - b), 1 / (e - a)],
      i * 9,
    );
  }
  return result;
}

function pack(parts) {
  const data = new Float64Array(parts.reduce((n, a) => n + a.length, 0));
  let start = 0;
  for (const part of parts) {
    data.set(part, start);
    start += part.length;
  }
  return data;
}

function layout(d) {
  const { nr, nth, nz, rc, rf, sc, sf, R, h } = d;
  const dth = (2 * Math.PI) / nth;
  const angles = new Float64Array(2 * nth);
  const extended = new Float64Array(nr + 2);
  extended[0] = -rc[0];
  extended.set(rc, 1);
  extended[nr + 1] = R;
  const vertical = new Float64Array(nz + 1);
  vertical.set(sc, 1);
  for (let k = 0; k < nth; k++) {
    const theta = (k + 0.5) * dth;
    angles[2 * k] = Math.cos(theta);
    angles[2 * k + 1] = Math.sin(theta);
  }
  const fixed = pack([rc, rf, extended, vertical, sf, stencils(vertical), stencils(sf), angles]);

  function axis(field, output, offset) {
    let m0 = 0,
      m1 = 0,
      gx = 0,
      gy = 0;
    for (let k = 0; k < nth; k++) {
      const v = field[k];
      m0 += v / nth;
      m1 += field[nth + k] / nth;
      gx += (2 * v * angles[2 * k]) / (nth * rc[0]);
      gy += (2 * v * angles[2 * k + 1]) / (nth * rc[0]);
    }
    const r0 = rc[0],
      r1 = rc[1];
    output[offset] = (r1 * r1 * m0 - r0 * r0 * m1) / (r1 * r1 - r0 * r0);
    output[offset + 1] = gx;
    output[offset + 2] = gy;
  }

  function heights(radii, offset) {
    const left = new Int32Array(radii.length);
    const fraction = new Float64Array(radii.length);
    const column = new Int32Array(nth);
    const weight = new Float64Array(nth);
    for (let i = 0, a = 0; i < radii.length; i++) {
      while (a < nr && extended[a + 1] <= radii[i]) a++;
      left[i] = a;
      fraction[i] = (radii[i] - extended[a]) / (extended[a + 1] - extended[a]);
    }
    for (let k = 0; k < nth; k++) {
      const t = ((k + offset) * dth) / dth - 0.5;
      column[k] = Math.floor(t);
      weight[k] = t - column[k];
    }
    const at = (ring, k, eta) => {
      if (ring === 0) return eta[(((k + nth / 2) % nth) + nth) % nth];
      if (ring === nr + 1 && d.contact === 'pinned') return 0;
      const row = ring === nr + 1 ? nr - 1 : ring - 1;
      return eta[row * nth + (((k % nth) + nth) % nth)];
    };
    return (eta, out, start) => {
      for (let i = 0; i < radii.length; i++) {
        const a = left[i],
          f = fraction[i];
        for (let j = 0; j < nth; j++) {
          const k = column[j],
            g = weight[j];
          const e =
            (1 - f) * ((1 - g) * at(a, k, eta) + g * at(a, k + 1, eta)) +
            f * ((1 - g) * at(a + 1, k, eta) + g * at(a + 1, k + 1, eta));
          const H = h + e;
          requireState(Number.isFinite(H) && H > 0, 'Invalid staggered tracer column height.');
          out[start++] = H;
        }
      }
      return start;
    };
  }

  const hu = heights(rf, 0.5),
    hv = heights(rc, 0),
    hw = heights(rc, 0.5);
  const area = nr * nth;
  const fields = new Float64Array(
    2 * area + (nr + 1) * nth * nz + area * nz + area * (nz + 1) + 3 * area + nth + 6,
  );
  function encode(snapshot) {
    requireState(
      snapshot.format === 'cell3d-observation-v1' &&
        snapshot.nr === nr &&
        snapshot.nth === nth &&
        snapshot.nz === nz &&
        snapshot.h === h &&
        snapshot.R === R &&
        snapshot.contact === d.contact &&
        snapshot.generation === d.generation,
      'Tracer geometry changed during a CUDA session.',
    );
    for (const key of ['rc', 'rf', 'sc', 'sf']) {
      const nodes = snapshot[key],
        original = d[key];
      requireState(nodes.length === original.length, 'Tracer grid size changed.');
      for (let j = 0; j < nodes.length; j++)
        requireState(nodes[j] === original[j], 'Tracer grid changed.');
    }
    let p = 0;
    for (const key of ['eta', 'Ht', 'u', 'v', 'w']) {
      const a = snapshot[key];
      requireState(
        a instanceof Float64Array && a.length === d[key].length,
        'Invalid tracer field ' + key,
      );
      fields.set(a, p);
      p += a.length;
    }
    p = hu(snapshot.eta, fields, p);
    p = hv(snapshot.eta, fields, p);
    p = hw(snapshot.eta, fields, p);
    requireState(p + 6 === fields.length, 'Invalid tracer snapshot layout.');
    axis(snapshot.eta, fields, p);
    axis(snapshot.Ht, fields, p + 3);
    return fields;
  }
  return { fixed, encode, dth };
}

function open(cloud, observation) {
  checkCloud(cloud);
  checkObservation(observation, cloud);
  requireState(cloud.time === observation.time, 'Tracer and initial fluid physical times differ.');
  const first = observation.snapshot();
  const { nr, nth, nz, R, h, contact } = first;
  requireState(contact === 'pinned' || contact === 'free', 'Unknown contact boundary.');
  const { fixed, encode, dth } = layout(first);
  const { count, maxRefinements } = cloud;
  const stats = new Float64Array(4);
  const device = cuda.open({
    nr,
    nth,
    nz,
    R,
    h,
    dth,
    count,
    maxRefinements,
    pinned: Number(contact === 'pinned'),
    fixed,
    fields: encode(first),
  });
  let current = observation;
  return Object.freeze({
    device,
    step(particles, old, next, dt) {
      requireState(current !== null, 'Tracer CUDA session is closed.');
      checkCloud(particles);
      checkObservation(old, particles);
      checkObservation(next, particles);
      requireState(
        particles === cloud && cloud.count === count && cloud.maxRefinements === maxRefinements,
        'Tracer configuration changed during a CUDA session.',
      );
      requireState(Number.isFinite(dt) && dt > 0, 'Invalid physical time step for CUDA tracers.');
      requireState(
        old.time === particles.time && old.time === current.time,
        'Tracer and old fluid physical times differ.',
      );
      const elapsed = next.time - old.time;
      const roundoff = 64 * Number.EPSILON * Math.max(Math.abs(old.time), Math.abs(next.time), dt);
      requireState(
        elapsed > 0 && Math.abs(elapsed - dt) <= roundoff,
        'Tracer dt does not match the fluid observation interval.',
      );
      const previous = old === current ? null : encode(old.snapshot()).slice();
      cuda.step({
        previous,
        fields: encode(next.snapshot()),
        coordinates: particles._coordinates,
        target: particles._next,
        stats,
        elapsed,
        rtol: particles.relativeTolerance,
        atol: particles.absolutePositionTolerance,
        stol: particles.absoluteSigmaTolerance,
      });
      const oldCoordinates = particles._coordinates;
      particles._coordinates = particles._next;
      particles._next = oldCoordinates;
      particles.time = next.time;
      particles._lastStep = Object.freeze({
        evaluations: stats[0],
        acceptedSubsteps: stats[1],
        refinements: stats[2],
        maxAcceptedError: stats[3],
        physicalDt: elapsed,
        method: 'Cash-Karp RK5(4)',
        temporalField: 'linear between every fluid step',
      });
      current = next;
      return particles;
    },
    close() {
      if (current === null) return;
      current = null;
      cuda.close();
    },
  });
}

module.exports = Object.freeze({ open });
