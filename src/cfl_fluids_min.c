#include "fargo3d.h"

void CflFluidsMin() {
  int i;
  real step = 1e30;
  real min;

  for (i=0;i<NFLUIDS;i++) {
    /* "step > Min[i]" is false for NaN; the negated test takes NaN. */
    if (!(step <= Min[i]))
      step = Min[i];
  }
  
  /* Diagnostics before the collective reduction: do not exit on a single
     rank before MPI_Allreduce() or healthy ranks can deadlock in
     MPI_Finalize(). Map invalid local steps to 0.0 so MPI_MIN propagates
     them deterministically to all ranks. */
  if (!(step > 0.0)) {
    fprintf(stderr,
            "Error!!!--> Invalid CFL step on rank %d: local dt = %g.\n"
            "The hydrodynamic state is invalid (non-finite or non-positive "
            "timestep; NaN cells are mapped to 0 in cfl.c/cfl_b.c); this "
            "indicates corrupted fields rather than a merely restrictive "
            "CFL condition.\n", CPU_Rank, (double)step);
    fflush(stderr);
    step = 0.0;
  } else if (step <= SMALLTIME) {
    fprintf(stderr,
            "Error!!!--> Null dt on rank %d: local CFL step = %g "
            "(<= SMALLTIME = %g).\n",
            CPU_Rank, (double)step, (double)SMALLTIME);
    fflush(stderr);
  }

#ifdef FLOAT
  MPI_Allreduce(&step, &StepTime, 1, MPI_FLOAT, MPI_MIN, MPI_COMM_WORLD);
#else
  MPI_Allreduce(&step, &StepTime, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
#endif
  /* Negated test, so that a NaN StepTime is caught. */
  if (!(StepTime > SMALLTIME)) {
    masterprint("Error!!!--> Null dt\n");
    prs_exit(1);
  }
}
