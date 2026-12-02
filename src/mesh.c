#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include "fargo3d.h"

real x_mesh_I;
real y_mesh_I;

real fx(real x) {
  return x/x_mesh_I;
}

real gx_p(real x) {
  return 0.5*(2.0+XMC)*x/x_mesh_I - XMC*(XMB-XMA)/(2.0*M_PI*x_mesh_I)*sin(M_PI*(XMA+x)/(XMA-XMB));
}

real gx_m(real x) {
  return 0.5*(2.0+XMC)*x/x_mesh_I - XMC*(XMB-XMA)/(2.0*M_PI*x_mesh_I)*sin(M_PI*(x-XMA)/(XMA-XMB));
}

real hx(real x) {
  return (1.0+XMC)*fx(x);
}

real ux(real x) { //Integral of \psi

  // 
  if( XMA>XMB ) prs_error("Error! XMA>XMB\n");
  if( XMB>fabs(XMAX) || XMB>fabs(XMIN) ) prs_error("Error! XMB outside domain \n");

  x_mesh_I = (XMAX-XMIN) + XMC*(XMA + XMB);  
  if ( x <= -XMB              ) return fx   (x) - fx   (XMIN)             ;
  if ( x >  -XMB && x <= -XMA ) return gx_p (x) - gx_p (-XMB) + ux(-XMB) ; 
  if ( x >  -XMA && x <=  XMA ) return hx   (x) - hx   (-XMA) + ux(-XMA) ;
  if ( x >   XMA && x <=  XMB ) return gx_m (x) - gx_m ( XMA) + ux( XMA) ;
  if ( x >   XMB              ) return fx   (x) - fx   ( XMB) + ux( XMB) ;
  return 0.0; //default return
}

void compute_ux_constants(){
  /* x_mesh_I is otherwise only set inside ux().  This function now runs
     before any ux() call, so set it explicitly (this also removes a
     dependence on the evaluation order of "-gx_p(-XMB) + ux(-XMB)"). */
  x_mesh_I = (XMAX-XMIN) + XMC*(XMA + XMB);
  Xmc0 = - fx   (XMIN)             ;
  Xmc1 = - gx_p (-XMB) + ux(-XMB) ; 
  Xmc2 = - hx   (-XMA) + ux(-XMA) ;
  Xmc3 = - gx_m ( XMA) + ux( XMA) ;
  Xmc4 = - fx   ( XMB) + ux( XMB) ;
  X_mesh_I  = (XMAX-XMIN) + XMC*(XMA + XMB);
}

real psi_x(real x) { //Mesh density function
  x_mesh_I = (XMAX-XMIN) + XMC*(XMA + XMB);  
  if      (fabs(x) <= XMA)                    return (1+XMC)/x_mesh_I;
  else if (fabs(x)  > XMA && fabs(x) < XMB)   return (1+XMC*pow(cos(M_PI*(fabs(x)-XMA)/(2*(XMB-XMA))),2))/x_mesh_I;
  else                                        return  1/x_mesh_I;
}

real fy(real y) {
  return log(y)/y_mesh_I;
}

real gy_p(real y) {
  return log(y)/y_mesh_I + 0.5*YMC*y/y_mesh_I - YMC*(YMB-YMA)/(2.0*M_PI*y_mesh_I)*sin(M_PI*(YMA+(y-YMY0))/(YMA-YMB));
}

real gy_m(real y) {
  return log(y)/y_mesh_I + 0.5*YMC*y/y_mesh_I - YMC*(YMB-YMA)/(2.0*M_PI*y_mesh_I)*sin(M_PI*(-YMA+(y-YMY0))/(YMA-YMB));
}

real hy(real y) {
  return (log(y) + YMC*y)/y_mesh_I;
}

real uy(real y) { //Integral of \psi

  if( YMA>YMB ) prs_error("Error! YMA>YMB\n");
  if( (YMB+YMY0)> YMAX || (YMY0-YMB)< YMIN ) prs_error("Error! YMY0-YMB or YMY0+YMB outside domain \n");

  y_mesh_I = log(YMAX/YMIN) + YMC*(YMA + YMB); 
  
  if ( y <= YMY0-YMB                    ) return fy   (y) - fy   (YMIN)                     ;
  if ( y >  YMY0-YMB && y <= YMY0-YMA   ) return gy_p (y) - gy_p (YMY0-YMB) + uy(YMY0-YMB) ; 
  if ( y >  YMY0-YMA && y <= YMY0+YMA   ) return hy   (y) - hy   (YMY0-YMA) + uy(YMY0-YMA) ;
  if ( y >  YMY0+YMA && y <= YMY0+YMB   ) return gy_m (y) - gy_m (YMY0+YMA) + uy(YMY0+YMA) ;
  if ( y >  YMY0+YMB                    ) return fy   (y) - fy   (YMY0+YMB) + uy(YMY0+YMB) ;  
  return 0.0; //default return
}

real psi_y(real y) { //Mesh density function
  y_mesh_I = log(YMAX/YMIN) + YMC*(YMA + YMB);
  if      (fabs(y-YMY0) <= YMA)                   return (1/y+YMC)/y_mesh_I;
  else if (fabs(y-YMY0) > YMA && fabs(y-YMY0) < YMB)   return (1/y+YMC*pow(cos(M_PI*(fabs(y-YMY0)-YMA)/(2*(YMB-YMA))),2))/y_mesh_I;
  else                                            return 1/y/y_mesh_I;
}


/* ==========================================================================
 * Index map and mesh-node construction.
 *
 * RAM finds the departure cell p(i) by inverting the cumulative mesh-density
 * function u(x) (method paper, Eqs. 26-29), using the UX() macro in define.h.
 * The mesh nodes must be the roots of that same expression: a different
 * (even algebraically identical) evaluation of u disagrees at roundoff level,
 * and (int)(UX(Xmin[i])*Nx) stops being i.
 *
 * ux_indexmap() binds the local names expected by define.h's UX() macro
 * and evaluates UX() directly from the same constants.
 * ========================================================================*/
real ux_indexmap(real x) {
  /* Local names as in the <EXTERNAL> block of ram_compute_ustar.c, so that
     UX()/FX()/GX_P()/GX_M()/HX() expand identically. */
  const real xmc0 = Xmc0;
  const real xmc1 = Xmc1;
  const real xmc2 = Xmc2;
  const real xmc3 = Xmc3;
  const real xmc4 = Xmc4;
  const real xma = XMA;
  const real xmb = XMB;
  const real xmc = XMC;
  const real x_mesh_I = X_mesh_I;
  return UX(x);
}

/* Smallest representable x in [a,b] with u(x) >= target.
 *
 * Replaces the chained bisect() (target u(previous_node) + du), whose error
 * accumulated along the mesh, so that the mesh did not close on XMAX.  With an
 * absolute target each node is found independently.  Bisection runs to the
 * last representable bit; "smallest x with u(x) >= target" makes truncation
 * of u*N land on the intended index. */
real bisect_abs(real a, real b, real target, real (*u)(real)) {
  real c, ua, ub;
  if (a > b) prs_error("Error! bisect_abs called with a>b\n");
  ua = u(a);
  ub = u(b);
  if (!(ua <= target && target <= ub))
    prs_error("Error! bisect_abs target out of bracket [u(a), u(b)]\n");
  if (ua == target) return a;
  for (;;) {
    c = 0.5*(a + b);
    if (c <= a || c >= b) break;   /* a and b are adjacent doubles */
    if (u(c) < target) a = c;
    else               b = c;
  }
  return b;
}

/* Azimuthal node i, i = 0 .. Nx+2*NGHX.  The end points are exact, so the
 * mesh closes and a departure point folded into [XMIN,XMAX) always lies in a
 * real cell. */
real xmin_node(int i, int ntot) {
  if (i <= 0)     return XMIN;
  if (i >= ntot)  return XMAX;
  return bisect_abs(XMIN, XMAX, (real)i/(real)ntot, ux_indexmap);
}

/* Radial node, indexed globally: j_global = NGHY is YMIN, NY+NGHY is YMAX.
 * Ghost nodes (targets outside [0,1]) use the same inversion, since uy is
 * monotone beyond the domain as well; expand [a,b] until target is bracketed. */
real ymin_node(int j_global) {
  real target, a, b;
  if (j_global == NGHY)      return YMIN;
  if (j_global == NY+NGHY)   return YMAX;
  target = (real)(j_global-NGHY)/(real)NY;
  a = YMIN;
  b = YMAX;
  while (uy(a) > target) {
    a *= 0.5;
    if (!(a > 0.0))
      prs_error("Error! ymin_node failed to bracket lower ghost target\n");
  }
  while (uy(b) < target) {
    b *= 1.5;
    if (!isfinite(b))
      prs_error("Error! ymin_node failed to bracket upper ghost target\n");
  }
  return bisect_abs(a, b, target, uy);
}
