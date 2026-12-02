/*

   Location of the departure cell p(i) for the RAM advection scheme.  Included
   by both ram_advect.c and ram_advect_lin.c, so that the CPU and CUDA paths and
   the non-uniform and uniform variants share one implementation.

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
