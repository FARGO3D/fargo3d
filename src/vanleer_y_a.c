//<FLAGS>
//#define __GPU
//#define __NOPROTO
//<\FLAGS>

//<INCLUDES>
#include "fargo3d.h"
//<\INCLUDES>

void VanLeerY_a_cpu(Field *Q){
  
//<USER_DEFINED>
  INPUT(Q);
  OUTPUT(Slope);
//<\USER_DEFINED>

//<EXTERNAL>
  real* q = Q->field_cpu;
  real* slope = Slope->field_cpu;
  int pitch  = Pitch_cpu;
  int stride = Stride_cpu;
  int size_x = Nx+2*NGHX;
  int size_y = Ny+2*NGHY-1;
  int size_z = Nz+2*NGHZ;
//<\EXTERNAL>

//<INTERNAL>
  int i;
  int j;
  int k;
  real dqm;
  real dqp;
  real rawm;
  real rawp;
  real s_max;
  real dy_j;
  real dym;
  real dyp;
  real cB;
  real cF;
  int ll;
  int llym;
  int llyp;
//<\INTERNAL>

//<CONSTANT>
// real ymin(Ny+2*NGHY+1);
//<\CONSTANT>


//<MAIN_LOOP>

  i = j = k = 0;

#ifdef Z
  for (k=0; k<size_z; k++) {
#endif
#ifdef Y
    for (j=1; j<size_y; j++) {
#endif
#ifdef X
      for (i=0; i<size_x; i++) {
#endif
//<#>
	ll = l;
	llym = lym;
	llyp = lyp;

	dy_j = zone_size_y(j,k);
	dym  = ymed(j)-ymed(j-1);
	dyp  = ymed(j+1)-ymed(j);
	rawm = q[ll]-q[llym];
	rawp = q[llyp]-q[ll];
	dqm  = rawm / dym;
	dqp  = rawp / dyp;
#ifndef DONOR
	cB    = 2.0 * dym / dy_j;
	cF    = 2.0 * dyp / dy_j;
	s_max = 2.0 * min2(fabs(rawm), fabs(rawp)) / dy_j;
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
