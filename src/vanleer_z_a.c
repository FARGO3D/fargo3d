//<FLAGS>
//#define __GPU
//#define __NOPROTO
//<\FLAGS>

//<INCLUDES>
#include "fargo3d.h"
//<\INCLUDES>

void VanLeerZ_a_cpu(Field *Q){
  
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
  int size_y = Ny+2*NGHY;
  int size_z = Nz+2*NGHZ-1;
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
  real dz_k;
  real dzm;
  real dzp;
  real dzk_raw;
  real cB;
  real cF;
  int ll;
  int llzm;
  int llzp;
//<\INTERNAL>

//<CONSTANT>
// real ymin(Ny+2*NGHY+1);
// real zmin(Nz+2*NGHZ+1);
//<\CONSTANT>


//<MAIN_LOOP>

  i = j = k = 0;

#ifdef Z
  for (k=1; k<size_z; k++) {
#endif
#ifdef Y
    for (j=0; j<size_y; j++) {
#endif
#ifdef X
      for (i=0; i<size_x; i++) {
#endif
//<#>
	ll = l;
	llzm = lzm;
	llzp = lzp;

	dz_k    = zone_size_z(j,k);
	dzk_raw = zmin(k+1)-zmin(k);
	dzm     = zmed(k)-zmed(k-1);
	dzp     = zmed(k+1)-zmed(k);
	rawm    = q[ll]-q[llzm];
	rawp    = q[llzp]-q[ll];
#ifdef SPHERICAL
	dqm = rawm/(ymed(j)*dzm);
	dqp = rawp/(ymed(j)*dzp);
#else
	dqm = rawm/dzm;
	dqp = rawp/dzp;
#endif
#ifndef DONOR
	cB    = 2.0 * dzm / dzk_raw;
	cF    = 2.0 * dzp / dzk_raw;
	s_max = 2.0 * min2(fabs(rawm), fabs(rawp)) / dz_k;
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
