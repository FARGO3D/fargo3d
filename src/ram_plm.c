//<FLAGS>
//#define __GPU
//#define __NOPROTO
//<\FLAGS>

//<INCLUDES>
#include "fargo3d.h"
//<\INCLUDES>

void RamSlopes_cpu(int use_centroid, Field *Q, Field *S){

//<USER_DEFINED>
  INPUT(Q);
  OUTPUT(S);
  if (use_centroid) {
    INPUT(Density);
    INPUT(DensStar);
  }
//<\USER_DEFINED>
    
//<EXTERNAL>
  real* slope = S->field_cpu;
  real* q     = Q->field_cpu;
  real* rho   = Density->field_cpu;
  real* s_rho = DensStar->field_cpu;
  int pitch  = Pitch_cpu;
  int stride = Stride_cpu;
  int size_x = XIP; 
  int size_y = Ny+2*NGHY;
  int size_z = Nz+2*NGHZ;
//<\EXTERNAL>

//<INTERNAL>
  int i;
  int j;
  int k;
  int ll;
  int llxm;
  int llxp;
  real dqm;
  real dqp;
  real rawm;
  real rawp;
  real s_max;
  real dxmed;
  real dxmedp;
  real cB;
  real cF;
  real dx_i;
  real tvd_fac;
  real delta;
//<\INTERNAL>

//<CONSTANT>
  // real Sxi(Nx+2*NGHX);
//<\CONSTANT>

//<MAIN_LOOP>

  i = j = k = 0;

#ifdef Z
  for (k=0; k<size_z; k++) {
#endif
#ifdef Y
    for (j=0; j<size_y; j++) {
#endif
#ifdef X
      for (i=XIM; i<size_x; i++) {	
#endif
//<#>
	ll = l;
	llxm = lxm;
	llxp = lxp;

	dx_i   = Sxi(i);
	dxmed  = 0.5*( dx_i + Sxi(ixm) );
	dxmedp = 0.5*( Sxi(ixp) + dx_i );
	cB     = 2.0 * dxmed  / dx_i;
	cF     = 2.0 * dxmedp / dx_i;

	rawm = q[ll]-q[llxm];
	rawp = q[llxp]-q[ll];
	dqm  = rawm/dxmed;
	dqp  = rawp/dxmedp;
#ifndef DONOR
	tvd_fac = 2.0;
	if (use_centroid && rho[ll] > 0.0) {
	  delta = fabs(s_rho[ll]) * dx_i / (6.0 * rho[ll]);
	  if (delta > (1.0/3.0)) delta = 1.0/3.0;
	  tvd_fac = 2.0 / (1.0 + delta);
	}
	s_max = tvd_fac * min2(fabs(rawm), fabs(rawp)) / dx_i;
	NONUNIFORM_VL_SLOPE(slope[ll], dqm, dqp, cB, cF, s_max);
#else
	slope[ll] = 0.0;
#endif
//<\#>
#ifdef X
      }
#endif
#ifdef Y
    }
#endif
#ifdef Z
  }
#endif

//<\MAIN_LOOP>
}
