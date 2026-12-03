#include "fargo3d.h"

void cfl_b(){
  real step;
  int i,j,k;

  Min[FluidIndex] = reduction_full_MIN(DensStar, NGHY, Ny+NGHY, NGHZ, Nz+NGHZ);

#ifdef X
    real* vxmed = VxMed->field_cpu;
    real shearlimit;

#ifndef STANDARD
    INPUT2D (VxMed);
    i = j = k = 0;
#ifdef Z
    for (k=NGHZ; k<Nz+NGHZ; k++) {
#endif
#ifdef Y
      for (j=NGHY; j<Ny+NGHY; j++) {
#endif
#ifdef CARTESIAN
	shearlimit = CFL*Mindx / fabs(vxmed[l2D]-vxmed[l2D+1]);
#endif
#ifdef CYLINDRICAL
	shearlimit = CFL*Mindx / fabs(vxmed[l2D]/Ymed(j)-vxmed[l2D+1]/Ymed(j+1));
#endif
#ifdef SPHERICAL
	shearlimit = CFL*Mindx*sin(Zmed(k)) / fabs(vxmed[l2D]/Ymed(j)-vxmed[l2D+1]/Ymed(j+1));
#endif
	if (!(shearlimit > 0.0)) {
	  Min[FluidIndex] = 0.0;
	} else if (shearlimit < Min[FluidIndex]) {
	  Min[FluidIndex] = shearlimit;
	}
#ifdef Y
      }
#endif
#ifdef Z
    }
#endif
#endif
#endif


}
