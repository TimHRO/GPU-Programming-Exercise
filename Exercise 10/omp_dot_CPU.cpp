#ifdef _OPENMP
#include <omp.h>
#else
#error "OpenMP support required"
#endif
#include <iostream>
#include <vector>

int main(int argc, char **argv) {
  int N = 100000;
  if (argc > 1)
    N = atoi(argv[1]);

  std::vector<double> x(N, 1.0);
  std::vector<double> y(N, 2.0);
  double result = 0.0;

  int num_runs = 7;
  std::vector<double> times;
  times.reserve(num_runs);

  for (int run = 0; run < num_runs; run++) {
    double start = omp_get_wtime();
    result = 0.0;

#pragma omp parallel for reduction(+ : result)
    for (int i = 0; i < N; i++) {
      result += x[i] * y[i];
    }

    double elapsed = omp_get_wtime() - start;
    std::cout << elapsed << std::endl;
    times.push_back(elapsed);
  }

  double average_time = 0.0;
  for (int i = num_runs - 1; i > 0; i--)
    average_time += times[i];
  average_time /= (num_runs - 1);

  std::cout << "\nKernel time: " << average_time << " seconds" << std::endl;
  std::cout << "Dot product result: " << result << std::endl;

  return 0;
}
