#pragma once
#include <string>

namespace viscous {
struct Grid {
  int nr, nth, nz;
  double R, dth;
  const double *rf, *sf, *rc, *sc, *drc, *rx, *rbU, *sbW, *polynomialTable, *polynomialHash;
  int polynomialHashSize, polynomialRows;
  const double *u, *v, *w, *Hx, *Hxr, *Hxt, *hcolU, *hcolV, *hcolW, *fsr, *fst, *fsz;
  double *lapU, *lapV, *lapW;
};

std::string device();
void open(const Grid &);
void compute(const Grid &);
void close();
}
