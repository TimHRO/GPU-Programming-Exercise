#ifdef _OPENMP
#include <omp.h>
#else
#error "OpenMP support required"
#endif
#include <iostream>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

int main(int argc, char **argv) {
  int N = 100000;
  if (argc > 1)
    N = atoi(argv[1]);

  std::cout << "Running with N: " << N << std::endl;

  std::vector<double> x(N);
  std::vector<double> y(N);

  for (int i = 0; i < N; i++) {
    x[i] = 1.0;
    y[i] = 2.0;
  }

  double *px = x.data();
  double *py = y.data();
  double result = 0.0;

#pragma omp target enter data map(to : px[0 : N], py[0 : N])
  {
  }

  int num_runs = 7;
  std::vector<double> times;
  times.reserve(num_runs);

  for (int run = 0; run < num_runs; run++) {
    double start = omp_get_wtime();
    result = 0.0;

    // target map needed to perform recution on device, not on host
#pragma omp target teams distribute parallel for simd map(                     \
        to : px[0 : N], py[0 : N]) map(tofrom : result) reduction(+ : result)
    for (int i = 0; i < N; i++) {
      result += px[i] * py[i];
    }

    double elapsed = omp_get_wtime() - start;
    std::cout << elapsed << std::endl;
    times.push_back(elapsed);
  }

  double average_time = 0.;
  for (int i = num_runs - 1; i > 0; i--)
    average_time += times[i];
  average_time /= (num_runs - 1);

  std::cout << "\nKernel time: " << average_time << std::endl;

#pragma omp target update from(result)
  {
  }

  std::cout << "Dot product result: " << result << std::endl;

#pragma omp target exit data map(release : px[0 : N], py[0 : N])
  {
  }

  return 0;
}
