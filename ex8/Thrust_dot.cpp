#include <iostream>
#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/transform_reduce.h>
#include <timer.hpp>

// using namespace thrust;
struct plus_minus_product {
  __host__ __device__ double
  operator()(const thrust::tuple<double, double> &t) const {
    double x = thrust::get<0>(t);
    double y = thrust::get<1>(t);
    return (x + y) * (x - y);
  }
};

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

  thrust::device_vector<double> x(N, 2.0);
  thrust::device_vector<double> y(N, 1.0);

  auto begin =
      thrust::make_zip_iterator(thrust::make_tuple(x.begin(), y.begin()));
  auto end = thrust::make_zip_iterator(thrust::make_tuple(x.end(), y.end()));

  double warm_up_val = thrust::transform_reduce(
      begin, end, plus_minus_product(), 0.0, thrust::plus<double>());

  timer.reset();

  double val = thrust::transform_reduce(begin, end, plus_minus_product(), 0.0,
                                        thrust::plus<double>());

  std::cout << "Elapsed: " << timer.get() << std::endl;

  std::cout << "Dot product result: " << val << std::endl;
}