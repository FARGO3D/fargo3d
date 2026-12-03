//<FLAGS>
//#define __GPU
//#define __NOPROTO
//<\FLAGS>

//<INCLUDES>
#include "fargo3d.h"
#include "ram_index.h"
//<\INCLUDES>
   
void RamComputeUstar_cpu(real dt) {
  
//<USER_DEFINED>
  INPUT2D(VxMed);
  OUTPUT(UStarmin);
  OUTPUT(PhiStarmin);
//<\USER_DEFINED>

//<EXTERNAL>
  real* vxmed      = VxMed->field_cpu;
  real* ustarmin   = UStarmin->field_cpu;
  real* phistarmin = PhiStarmin->field_cpu;
  int pitch   = Pitch_cpu;
  int stride  = Stride_cpu;
  int size_x  = Nx+2*NGHX;
  int size_y  = Ny+2*NGHY;
  int size_z  = Nz+2*NGHZ;
  int pitch2d = Pitch2D;
  real xmc0   = Xmc0;
  real xmc1   = Xmc1;
  real xmc2   = Xmc2;
  real xmc3   = Xmc3;
  real xmc4   = Xmc4;
  real xma    = XMA;
  real xmb    = XMB;
  real xmc    = XMC;
  real x_mesh_I = X_mesh_I;
  real _xmin = XMIN;
  real _xmax = XMAX;
  int is_lin = (toupper(*SPACING) == 'L');
//<\EXTERNAL>

//<INTERNAL>
  int i;
  int j;
  int k;
  int ll;
  int ll2D;
  int p;
  real phi;
  real ucand;
//<\INTERNAL>

//<CONSTANT>
// real xmin(Nx+2*NGHX+1);
// real ymin(Ny+2*NGHY+1);
// real zmin(Nz+2*NGHZ+1);
//<\CONSTANT>

//<MAIN_LOOP>

  i = j = k = 0;

#ifdef Z
  for (k = 0; k < size_z; k++) {
#endif 
#ifdef Y
    for (j = 0; j < size_y; j++) {
#endif
#ifdef X
      for (i = 0; i < size_x; i++) {
#endif
//<#>
	ll = l;
	ll2D = l2D;

	// vx is a linear velocity: the angular shift divides by the cylindrical
	// radius, which is ymed(j)*sin(zmed(k)) in SPHERICAL (as in momenta_x.c).
#ifdef CARTESIAN
	phi = xmin(i) - vxmed[ll2D]*dt;
#endif
#ifdef CYLINDRICAL
	phi = xmin(i) - vxmed[ll2D]*dt/ymed(j);
#endif
#ifdef SPHERICAL
	phi = xmin(i) - vxmed[ll2D]*dt/(ymed(j)*sin(zmed(k)));
#endif

	// Periodicity.  The folded domain is half-open, [_xmin,_xmax), since
	// _xmax is identified with _xmin.  Admitting _xmax gave u = 1 and an
	// index one past the end of Xmed/Xmin.
	while(phi < _xmin) {
	  phi += (_xmax-_xmin);
	}
	while(phi >= _xmax) {
	  phi -= (_xmax-_xmin);
	}
	if (phi < _xmin) phi = _xmin;

	ucand = is_lin ? ((phi - _xmin)/(_xmax - _xmin)) : UX(phi);
	RAM_LOCATE(p, phi, ucand, size_x);
	phistarmin[ll] = phi;
	ustarmin[ll] = (real)p;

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
