//<FLAGS>
//#define __GPU
//<\FLAGS>

//<INCLUDES>
#include "fargo3d.h"
#include "ram_index.h"
//<\INCLUDES>

void AdvectRAMlin_cpu(real dt, Field *F) {

//<USER_DEFINED>
  INPUT(Slope);
  INPUT(F);
  INPUT(Density);
  INPUT(DivRho);
  INPUT(DensStar);
  INPUT(PhiStarmin);
  DRAFT(Pressure);
//<\USER_DEFINED>

//<EXTERNAL>
  real* f        = F->field_cpu;
  real* slopes   = Slope->field_cpu;
  real* rho      = Density->field_cpu;
  real* q        = DivRho->field_cpu;
  real* s_rho    = DensStar->field_cpu;
  real* phistarmin = PhiStarmin->field_cpu;
  real* aux   = Pressure->field_cpu;
  int pitch  = Pitch_cpu;
  int pitch2d  = Pitch2D;
  int stride = Stride_cpu;
  int size_x = Nx+2*NGHX;
  int size_y = Ny+2*NGHY;
  int size_z = Nz+2*NGHZ;
  real _xmax = XMAX;
  real _xmin = XMIN;
  int is_rho = (F == Density);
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
      

      RAM_LOCATE(id_star,  phistarmin[ll],
                 (phistarmin[ll]  -_xmin)/(_xmax-_xmin), size_x); //p(i)
      RAM_LOCATE(id_starp, phistarmin[llxp],
                 (phistarmin[llxp]-_xmin)/(_xmax-_xmin), size_x); //p(i+1)
      

      l_star   = id_star  + j*pitch + k*stride;
      l_starp  = id_starp + j*pitch + k*stride;
      
      umin_total  = (id_starp-id_star);
      while(umin_total < 0) umin_total += size_x;

      if(umin_total == 0){
	      deltax0  = ( phistarmin[llxp]-phistarmin[ll]);
	      deltax1  = ( phistarmin[llxp]-xmed(id_star) );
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

      deltax  = phistarmin[ll]-xmed(id_star);

      acc = RAM_SUBCELL_INT(is_rho, l_star, deltax0,
                            xmin(id_star+1)-xmin(id_star),
                            deltax, deltax1, f, slopes, rho, q, s_rho);
      if (umin_total > 0) {
        acc += RAM_SUBCELL_INT(is_rho, l_starp, deltax2,
                               xmin(id_starp+1)-xmin(id_starp),
                               deltax4, deltax3, f, slopes, rho, q, s_rho);
      }

      /* Whole cells strictly between p(i) and p(i+1), middle term of Eq. (22).
         The sum must be cyclic: across the periodic boundary p(i+1) < p(i),
         and the original loop was empty, dropping these cells.  umin_total is
         already the cyclic count, giving umin_total-1 whole cells. */
      for (n = 1; n < umin_total; n++) {
        m = id_star + n;
        if (m >= size_x) m -= size_x;
        dxm = xmin(m+1) - xmin(m);
        acc += RAM_WHOLE_INT(is_rho, m+j*pitch+k*stride, dxm,
                             f, slopes, rho, q, s_rho);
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
