//<FLAGS>
//#define __GPU
//<\FLAGS>

//<INCLUDES>
#include "fargo3d.h"
#include "ram_index.h"
//<\INCLUDES>

void AdvectRAMCons_cpu(real dt, Field *F) {

//<USER_DEFINED>
  INPUT(F);
  OUTPUT(F);
  INPUT(Density);
  INPUT(DensStar);
  INPUT(DivRho);
  INPUT(Slope);
  INPUT(UStarmin);
  INPUT(PhiStarmin);
  DRAFT(Pressure);
//<\USER_DEFINED>

//<EXTERNAL>
  real* f          = F->field_cpu;
  real* rho        = Density->field_cpu;
  real* s_rho      = DensStar->field_cpu;
  real* q          = DivRho->field_cpu;
  real* s_q        = Slope->field_cpu;
  real* ustarmin   = UStarmin->field_cpu;
  real* phistarmin = PhiStarmin->field_cpu;
  real* aux        = Pressure->field_cpu;
  int pitch   = Pitch_cpu;
  int pitch2d = Pitch2D;
  int stride  = Stride_cpu;
  int size_x  = Nx+2*NGHX;
  int size_y  = Ny+2*NGHY;
  int size_z  = Nz+2*NGHZ;
//<\EXTERNAL>

//<INTERNAL>
  int i;
  int j;
  int k;
  int ll;
  int llxp;
  int m;
  int id_star;
  int id_starp;
  int l_star;
  int l_starp;
  int umin_total;
  int n;
  real deltax;
  real deltax0;
  real deltax1;
  real deltax2;
  real deltax3;
  real deltax4;
  real acc;
  real term;
  real dxm;
//<\INTERNAL>

//<CONSTANT>
//  real xmin(Nx+2*NGHX+1);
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
      for (i=0; i<size_x; i++ ) {
#endif
//<#>
      ll = l;
      llxp = lxp;

      id_star  = (int) ustarmin[ll];   //p(i)
      id_starp = (int) ustarmin[llxp]; //p(i+1)

      l_star   = id_star  + j*pitch + k*stride;
      l_starp  = id_starp + j*pitch + k*stride;

      umin_total  = (id_starp-id_star);
      while(umin_total < 0) umin_total += size_x;

      if(umin_total == 0){
        deltax0 = ( phistarmin[llxp]-phistarmin[ll]);
        deltax1 = ( phistarmin[llxp]-xmed(id_star) );
        deltax2 = 0.0;
        deltax3 = 0.0;
        deltax4 = 0.0;
      }
      else{
        deltax0 = ( xmin(id_star+1)-phistarmin[ll] );
        deltax1 = ( xmin(id_star+1)-xmed(id_star)  );
        deltax2 = ( phistarmin[llxp]-xmin(id_starp) );
        deltax3 = ( phistarmin[llxp]-xmed(id_starp) );
        deltax4 = ( xmin(id_starp) -xmed(id_starp) );
      }

      deltax = phistarmin[ll]-xmed(id_star);

      RAM_CONS_SUBCELL_INT(acc, l_star, deltax0,
                           xmin(id_star+1)-xmin(id_star),
                           deltax, deltax1, f, rho, s_rho, q, s_q);
      if (umin_total > 0) {
        RAM_CONS_SUBCELL_INT(term, l_starp, deltax2,
                             xmin(id_starp+1)-xmin(id_starp),
                             deltax4, deltax3, f, rho, s_rho, q, s_q);
        acc += term;
      }

      /* Whole cells strictly between p(i) and p(i+1), middle term of Eq. (22).
         The sum must be cyclic across the periodic boundary where p(i+1) < p(i). */
      for (n = 1; n < umin_total; n++) {
        m = id_star + n;
        if (m >= size_x) m -= size_x;
        dxm = xmin(m+1) - xmin(m);
        acc += RAM_WHOLE_INT(m+j*pitch+k*stride, dxm, f);
      }

      aux[ll] = acc / (xmin(i+1)-xmin(i));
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
//<LAST_BLOCK>
#ifdef __GPU
  Dev2Dev3D(F,Pressure);
#else
  memcpy(f, aux, sizeof(real)*size_x*size_y*size_z);
#endif
//<\LAST_BLOCK>
}
