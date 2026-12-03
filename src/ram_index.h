/*

   Location of the departure cell p(i) for the RAM advection scheme.  Included
   by ram_compute_ustar.c, ram_advect.c, and ram_advect_cons.c, so that the CPU
   and CUDA paths share one set of bracketing and integration primitives.

   ----------------------------------------------------------------------------
   What p(i) is

   The method paper defines p(i) by a bracketing property (its Eq. 21):

       xmin(p)  <=  phistar  <  xmin(p+1)

   and gives a fast way to evaluate it (Eqs. 24 and 29) through the cumulative
   mesh-density function u:

       p(i) = int( u(phistar) * N )

   The second form is an optimisation, not the definition.  It is exact only if
   the mesh nodes are exact roots of u, which floating point cannot guarantee:
   u*N rounds, and p can land on the wrong side of a face.  Near the periodic
   boundary this made the scheme drop a whole cell from the remap integral.

   RAM_LOCATE uses the fast form as a candidate and then enforces the defining
   inequality.  With the mesh built from absolute targets (mesh.c) the
   correction is at most one cell, so the optimisation is retained.

   ----------------------------------------------------------------------------
   Preconditions

     (a) phistar lies in the half-open folded domain [XMIN, XMAX);
     (b) xmin(0) == XMIN and xmin(size_x) == XMAX exactly;
     (c) xmin is strictly increasing.

   Then the bracketing index exists, is unique and lies in [0, size_x-1].  The
   bounds in the while loops are never reached; they only keep the index in
   range if a precondition is violated.

   ----------------------------------------------------------------------------
   Scope

   The candidate comes from u, so RAM remains tied to a mesh generated from a
   mesh-density function (Spacing N) or to a uniform one (Lin / Log).  An
   arbitrary mesh (Spacing F) would need a mesh-agnostic search, e.g. a binary
   search over xmin.  Until then RAM + Spacing F is rejected in main.c.

*/

/* p        : (int)  output index, in [0, size_x-1]
   phi      : (real) departure coordinate, folded into [XMIN, XMAX)
   ucand    : (real) u(phi), the normalised cumulative mesh density in [0,1]
   size_x   : (int)  number of azimuthal zones */

#define RAM_LOCATE(p, phi, ucand, size_x)                                     \
  do {                                                                        \
    const real _ram_phi = (phi);                                              \
    (p) = (int) ((ucand)*(size_x));                                           \
    /* phi < XMAX, so u rounding up to 1 means the last cell, not cell 0.   */ \
    if ((p) >= (size_x)) (p) = (size_x)-1;                                    \
    if ((p) <  0)        (p) = 0;                                             \
    /* Enforce the definition, Eq. (21).                                    */ \
    while ((p) > 0 && _ram_phi < xmin(p))                    (p)--;           \
    while ((p) < (size_x)-1 && _ram_phi >= xmin((p)+1))      (p)++;           \
  } while (0)

/* Scalar and consistent remap integrals over a sub-cell [a, b] (with
   xa = a - xmed, xb = b - xmed, dx = b - a, dx_cell = xmin(m+1) - xmin(m))
   and over a full cell of width dxm.
   - RAM_SCALAR_SUBCELL_INT integrates f(x) = f_c + s*(x - xmed).
   - RAM_CONS_SUBCELL_INT integrates rho(x)*q_tilde(x) where
       q_tilde = q - (1/12) * s_rho * s_q * dx_cell^2 / rho
     so that the full-cell integral equals rho*q*dx_cell = f*dx_cell exactly
     (machine-precision conservation of F) while keeping q_tilde(x) within the
     neighboring cell bounds (with tvd_fac = 1.5 on DivRho).
   Factoring out dx avoids xb^3 - xa^3 cancellation on narrow sub-cells. */
#define RAM_SCALAR_SUBCELL_INT(out, idx, dx, xa, xb, f, slopes)               \
  do {                                                                        \
    const real _dx = (dx);                                                    \
    const real _s1 = (xb) + (xa);                                             \
    (out) = _dx * ((f)[idx] + 0.5*(slopes)[idx]*_s1);                         \
  } while (0)

#define RAM_CONS_SUBCELL_INT(out, idx, dx, dx_cell, xa, xb, f, rho, s_rho, q, s_q) \
  do {                                                                        \
    const real _rho = (rho)[idx];                                             \
    if (_rho > 0.0) {                                                         \
      const real _dx  = (dx);                                                 \
      const real _dxc = (dx_cell);                                            \
      const real _xa  = (xa);                                                 \
      const real _xb  = (xb);                                                 \
      const real _sr  = (s_rho)[idx];                                         \
      const real _sq  = (s_q)[idx];                                           \
      const real _s1  = _xb + _xa;                                            \
      const real _s2  = _xb*_xb + _xb*_xa + _xa*_xa;                          \
      const real _qt  = (q)[idx] - (1.0/12.0)*_sr*_sq*_dxc*_dxc/_rho;         \
      (out) = _dx * ((f)[idx]                                                 \
                     + 0.5*(_rho*_sq + _qt*_sr)*_s1                           \
                     + _sr*_sq*((1.0/3.0)*_s2 - (1.0/12.0)*_dxc*_dxc));       \
    } else {                                                                  \
      (out) = 0.0;                                                            \
    }                                                                         \
  } while (0)

#define RAM_WHOLE_INT(idx, dxm, f) ((f)[idx]*(dxm))
