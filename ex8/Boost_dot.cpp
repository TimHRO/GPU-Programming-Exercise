#include "timer.hpp"
#include <boost/numeric/ublas/io.hpp>
#include <boost/numeric/ublas/vector.hpp>
#include <stdio.h>

using namespace boost::numeric::ublas;

int main(int argc, char **argv) {

  Timer timer;

  // default N
  int N = 100000;

  // Parse command line arguments
  int N_provided = 0;
  if (argc > 1)
    N_provided = atoi(argv[1]);
  if (N_provided > 0)
    N = N_provided;

  printf("Running with N: %d\n", N);
  vector<double> x(N);
  vector<double> y(N);

  for (size_t i = 0; i < N; i++) {
    x(i) = 2.0;
    y(i) = 1.0;
  }

  double warm_up_val = inner_prod(x + y, x - y);
  timer.reset();
  double val = inner_prod(x + y, x - y);

  std::cout << "Elapsed: " << timer.get() << std::endl;

  std::cout << "Dot product result: " << val << std::endl;
  return 0;
}
