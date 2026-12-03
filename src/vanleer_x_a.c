//<FLAGS>
//#define __GPU
//#define __NOPROTO
//<\FLAGS>

//<INCLUDES>
#include "fargo3d.h"
//<\INCLUDES>

void VanLeerX_a_cpu(Field *Q){

//<USER_DEFINED>
  INPUT(Q);
  OUTPUT(Slope);
//<\USER_DEFINED>
    
//<EXTERNAL>
  real* slope = Slope->field_cpu;
  real* q = Q->field_cpu;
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
  real dx_i;
  real inv_dxm;
  real inv_dxp;
  real cB;
  real cF;
//<\INTERNAL>

//<CONSTANT>
// real xmin(Nx+2*NGHX+1);
// real ymin(Ny+2*NGHY+1);
// real zmin(Nz+2*NGHZ+1);
// real InvDiffXmed(Nx+2*NGHX);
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
	
	dx_i    = zone_size_x(i,j,k);
	inv_dxm = Inv_zone_size_xmed(i,j,k);
	inv_dxp = Inv_zone_size_xmed(ixp,j,k);
	rawm = q[ll]-q[llxm];
	rawp = q[llxp]-q[ll];
	dqm  = rawm * inv_dxm;
	dqp  = rawp * inv_dxp;

#ifndef DONOR
	cB    = 2.0 / (dx_i * inv_dxm);
	cF    = 2.0 / (dx_i * inv_dxp);
	s_max = 2.0 * min2(fabs(rawm), fabs(rawp)) / dx_i;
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
