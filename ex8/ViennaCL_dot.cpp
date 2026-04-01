#include <iostream>
#include <timer.hpp>

#define VIENNACL_WITH_CUDA
#include <viennacl/linalg/inner_prod.hpp>
#include <viennacl/scalar.hpp>
#include <viennacl/vector.hpp>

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

  viennacl::vector<double> x = viennacl::scalar_vector<double>(N, 2.0);
  viennacl::vector<double> y = viennacl::scalar_vector<double>(N, 1.0);

  double warm_up_val = viennacl::linalg::inner_prod(x + y, x - y);

  timer.reset();

  double val = viennacl::linalg::inner_prod(x + y, x - y);

  std::cout << "Elapsed: " << timer.get() << std::endl;

  std::cout << "Dot product result: " << val << std::endl;
  return 0;
}