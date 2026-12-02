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
  
  /* Check the local step before the reduction: MPI_MIN on NaN is not
     specified by the MPI standard, so a NaN may not survive the Allreduce. */
  if (!(step > SMALLTIME)) {
    fprintf(stderr,
            "Error!!!--> Null dt on rank %d: local CFL step = %g.\n"
            "The hydrodynamic state is invalid (non-finite or non-positive "
            "timestep); this indicates corrupted fields rather than a merely "
            "restrictive CFL condition.\n", CPU_Rank, (double)step);
    fflush(stderr);
    prs_exit(1);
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
