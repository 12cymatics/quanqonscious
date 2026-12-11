'use strict';

/*
 * Surface-constrained granular DEM for the nonlinear Faraday cell.
 *
 * This is deliberately separate from the NS integrator. The fluid solver supplies
 * the instantaneous free-surface geometry and horizontal surface velocity. The
 * grains then evolve with their own inertia, fluid drag, projected effective
 * gravity, dissipative contact impulses, Coulomb friction and a pinned circular
 * wall. No grain position is copied from a fluid tracer.
 *
 * Model scope: depth-averaged 2-D grains constrained to a single-valued liquid
 * graph surface. Spherical silica-like grains and Stokes drag are explicit
 * defaults because the UI does not yet expose grain material/size inputs.
 */
(function(root){
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
  const MODEL = '2-D surface-constrained discrete-element model (DEM): Stokes drag to NS surface velocity, projected effective gravity, dissipative grain collisions and Coulomb friction';

  function sampleSurfaceSlope(vessel, r, theta, out){
    const nr = vessel.nr, nth = vessel.nth, rx = vessel.rx, dth = vessel.dth;
    let lo = 0, hi = nr;
    while (lo < hi){
      const mid = (lo + hi) >> 1;
      if (rx[mid + 1] < r) lo = mid + 1; else hi = mid;
    }
    const a = lo, r0 = rx[a], r1 = rx[a + 1];
    const fr = (r - r0)/(r1 - r0);
    const tt = theta/dth - 0.5, kb = Math.floor(tt), ft = tt - kb;
    const k0 = vessel.kw(kb), k1 = vessel.kw(kb + 1);
    const lerp = A => (1 - fr)*((1 - ft)*A[a*nth + k0] + ft*A[a*nth + k1])
                    + fr*((1 - ft)*A[(a + 1)*nth + k0] + ft*A[(a + 1)*nth + k1]);
    out.Hr = lerp(vessel.Exr);
    out.Hth = lerp(vessel.Ext);
    return out;
  }

  class FaradayGranularBed {
    constructor(){
      this.count = 0;
      this.vx = new Float64Array(0);
      this.vy = new Float64Array(0);
      this.head = new Int32Array(0);
      this.next = new Int32Array(0);
      this.uv = new Float64Array(2);
      this.slope = { Hr: 0, Hth: 0 };
      this.time = 0;
      this.substeps = 0;
      this.collisions = 0;
      this.diameterM = 0;
      this.diameterPx = 0;
      this.relaxationTime = 0;
      this.initialized = false;
      this.cellSize = 1;
      this.cells = 0;
    }

    reset(px, py, time = 0){
      if (!(px && py && px.length === py.length && px.length > 0))
        throw new TypeError('granular bed requires matching, nonempty particle coordinate arrays.');
      if (!Number.isFinite(time) || time < 0)
        throw new TypeError('granular bed reset time must be finite and non-negative.');
      this.count = px.length;
      this.vx = new Float64Array(this.count);
      this.vy = new Float64Array(this.count);
      this.next = new Int32Array(this.count);
      this.time = time;
      this.substeps = 0;
      this.collisions = 0;
      this.diameterM = 0;
      this.diameterPx = 0;
      this.relaxationTime = 0;
      this.initialized = true;
    }

    metadata(){
      return {
        model: MODEL,
        count: this.count,
        grainDiameterM: this.diameterM,
        particleDensityKgM3: 2500,
        projectedAreaFraction: 0.36,
        fluidDrag: 'Stokes relaxation toward the NS free-surface horizontal velocity',
        surfaceForce: 'tangential projection of the NS solver effective gravity',
        grainContact: 'equal-mass dissipative hard-disc impulses with Coulomb tangential friction',
        wall: 'pinned circular boundary with restitution and tangential damping',
        physicalTimeS: this.time,
        integratedSubsteps: this.substeps,
        contactEvents: this.collisions
      };
    }

    advance(time, vessel, px, py, geometry){
      if (!this.initialized) this.reset(px, py, 0);
      if (px.length !== this.count || py.length !== this.count)
        throw new RangeError('granular particle arrays changed size without resetting the bed.');
      if (!Number.isFinite(time) || time < this.time)
        throw new RangeError('granular bed time must be finite and monotone.');
      const delta = time - this.time;
      if (delta <= 0) return this.metadata();

      const R = vessel.R;
      const center = geometry.center;
      const pxPerM = geometry.pxPerM;
      const wallRadius = geometry.wallRadius;
      const canvasSize = geometry.canvasSize;
      if (!(R > 0 && pxPerM > 0 && wallRadius > 0 && canvasSize > 0))
        throw new RangeError('granular bed received invalid cell-to-pixel geometry.');
      if (!vessel._sux || !vessel._suy
          || vessel._sux.length !== vessel.nr*vessel.nth
          || vessel._suy.length !== vessel.nr*vessel.nth)
        throw new Error('granular bed requires the current NS surface-velocity field.');

      // The default projected area fraction is a declared rendering/physical
      // assumption, not a measured grain size. It sets a plausible diameter for
      // the existing 60k-grain layer and is reported in metadata.
      const areaFraction = 0.36;
      const particleDiameter = 2*R*Math.sqrt(areaFraction/this.count);
      const diameterPx = particleDiameter*pxPerM;
      const mu = vessel.rho*vessel.nu;
      if (!(mu > 0 && Number.isFinite(mu)))
        throw new RangeError('granular Stokes drag requires positive liquid dynamic viscosity.');
      const particleDensity = 2500; // kg m^-3, silica-like default
      const tau = clamp(particleDensity*particleDiameter*particleDiameter/(18*mu), 5e-5, 2e-2);
      this.diameterM = particleDiameter;
      this.diameterPx = diameterPx;
      this.relaxationTime = tau;
      this._ensureContactGrid(canvasSize, diameterPx);

      const omega = Math.abs(vessel.omegaD || 0);
      const driveLimit = omega > 0 ? (2*Math.PI/omega)/48 : 1e-3;
      const maxStep = Math.max(1e-7, Math.min(tau*0.22, driveLimit, 2.5e-4));
      const nSteps = Math.max(1, Math.min(512, Math.ceil(delta/maxStep)));
      const h = delta/nSteps;
      let contacts = 0;
      const velocity = this.uv;
      const maxSpeed = 0.25*pxPerM; // conservative cap against missed contacts on a coarse display step

      for (let s = 0; s < nSteps; s++){
        const t = this.time + (s + 1)*h;
        const gEff = vessel.g + vessel.accel*Math.cos(vessel.omegaD*t);
        for (let p = 0; p < this.count; p++){
          let x = px[p], y = py[p];
          let dx = (x - center)/pxPerM, dy = (y - center)/pxPerM;
          let r = Math.hypot(dx, dy);
          if (r >= R*0.999999){
            const keep = R*0.999999/Math.max(r, 1e-30);
            dx *= keep; dy *= keep; r = Math.hypot(dx, dy);
            x = center + dx*pxPerM; y = center + dy*pxPerM;
          }
          const theta = Math.atan2(dy, dx);
          const slope = sampleSurfaceSlope(vessel, r, theta, this.slope);
          const c = Math.cos(theta), sn = Math.sin(theta);
          const gx = slope.Hr*c - (r > 1e-12 ? slope.Hth/r : 0)*sn;
          const gy = slope.Hr*sn + (r > 1e-12 ? slope.Hth/r : 0)*c;
          vessel.surfaceVelocityAtXY(dx, dy, velocity);

          // Gravity/vertical drive is projected into the tangent plane of z=eta(x,y,t).
          // The denominator is the graph metric; its horizontal force points downhill.
          const metric = 1 + gx*gx + gy*gy;
          const ax = -gEff*gx/metric*pxPerM
                   + (velocity[0]*pxPerM - this.vx[p])/tau;
          const ay = -gEff*gy/metric*pxPerM
                   + (velocity[1]*pxPerM - this.vy[p])/tau;
          let vx = this.vx[p] + ax*h;
          let vy = this.vy[p] + ay*h;
          const speed = Math.hypot(vx, vy);
          if (speed > maxSpeed){ const q = maxSpeed/speed; vx *= q; vy *= q; }
          x += vx*h; y += vy*h;

          let rx = x - center, ry = y - center;
          const radial = Math.hypot(rx, ry);
          if (radial > wallRadius){
            const nx = rx/radial, ny = ry/radial;
            x = center + nx*wallRadius; y = center + ny*wallRadius;
            const vn = vx*nx + vy*ny;
            if (vn > 0){
              vx -= 1.15*vn*nx;
              vy -= 1.15*vn*ny;
              const vt = vx*nx + vy*ny;
              vx = 0.82*(vx - vt*nx) + vt*nx;
              vy = 0.82*(vy - vt*ny) + vt*ny;
            }
          }
          px[p] = x; py[p] = y;
          this.vx[p] = vx; this.vy[p] = vy;
        }
        contacts += this._resolveContacts(px, py, center, wallRadius, diameterPx, h);
      }

      this.time = time;
      this.substeps += nSteps;
      this.collisions += contacts;
      return this.metadata();
    }

    _ensureContactGrid(canvasSize, diameterPx){
      const cellSize = Math.max(0.5, diameterPx);
      const cells = Math.ceil(canvasSize/cellSize) + 1;
      if (cells === this.cells && Math.abs(cellSize - this.cellSize) < 1e-12) return;
      this.cellSize = cellSize;
      this.cells = cells;
      this.head = new Int32Array(cells*cells);
    }

    _resolveContacts(px, py, center, wallRadius, diameter, dt){
      const cells = this.cells, size = this.cellSize, head = this.head, next = this.next;
      head.fill(-1);
      for (let p = 0; p < this.count; p++){
        const cx = clamp(Math.floor(px[p]/size), 0, cells - 1);
        const cy = clamp(Math.floor(py[p]/size), 0, cells - 1);
        const c = cy*cells + cx;
        next[p] = head[c];
        head[c] = p;
      }

      let events = 0;
      const d2 = diameter*diameter;
      const restitution = 0.18;
      const friction = 0.38;
      for (let p = 0; p < this.count; p++){
        const cx = clamp(Math.floor(px[p]/size), 0, cells - 1);
        const cy = clamp(Math.floor(py[p]/size), 0, cells - 1);
        for (let oy = -1; oy <= 1; oy++){
          const yy = cy + oy;
          if (yy < 0 || yy >= cells) continue;
          for (let ox = -1; ox <= 1; ox++){
            const xx = cx + ox;
            if (xx < 0 || xx >= cells) continue;
            for (let q = head[yy*cells + xx]; q !== -1; q = next[q]){
              if (q <= p) continue;
              let dx = px[p] - px[q], dy = py[p] - py[q];
              const dist2 = dx*dx + dy*dy;
              if (!(dist2 < d2)) continue;
              let dist = Math.sqrt(dist2);
              if (dist < 1e-12){
                const angle = ((p*73856093 ^ q*19349663) >>> 0)/4294967296*Math.PI*2;
                dx = Math.cos(angle); dy = Math.sin(angle); dist = 1;
              }
              const nx = dx/dist, ny = dy/dist;
              const overlap = diameter - dist;
              const correction = 0.505*overlap;
              px[p] += correction*nx; py[p] += correction*ny;
              px[q] -= correction*nx; py[q] -= correction*ny;

              const rvx = this.vx[p] - this.vx[q];
              const rvy = this.vy[p] - this.vy[q];
              const vn = rvx*nx + rvy*ny;
              if (vn < 0){
                const jn = -(1 + restitution)*vn*0.5;
                const tx = -ny, ty = nx;
                const vt = rvx*tx + rvy*ty;
                const jt = clamp(-0.5*vt, -friction*jn, friction*jn);
                const ix = jn*nx + jt*tx, iy = jn*ny + jt*ty;
                this.vx[p] += ix; this.vy[p] += iy;
                this.vx[q] -= ix; this.vy[q] -= iy;
              }
              events++;
            }
          }
        }
        const rx = px[p] - center, ry = py[p] - center;
        const rr = Math.hypot(rx, ry);
        if (rr > wallRadius){
          const nx = rx/rr, ny = ry/rr;
          px[p] = center + nx*wallRadius; py[p] = center + ny*wallRadius;
          const vn = this.vx[p]*nx + this.vy[p]*ny;
          if (vn > 0){
            this.vx[p] -= 1.15*vn*nx;
            this.vy[p] -= 1.15*vn*ny;
          }
        }
      }
      return events;
    }
  }

  root.FARADAY_GRANULAR = { FaradayGranularBed, MODEL };
})(typeof globalThis === 'undefined' ? this : globalThis);
