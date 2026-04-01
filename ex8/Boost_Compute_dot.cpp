// #include "timer.hpp"
#define CL_TARGET_OPENCL_VERSION 120
#define CL_MINIMUM_OPENCL_VERSION 120

#include <boost/compute.hpp>
#include <boost/compute/lambda.hpp>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "timer.hpp"

// namespace compute = boost::compute;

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

  using boost::compute::lambda::_1;
  using boost::compute::lambda::_2;

  std::vector<double> h_x(N, 2.0);
  std::vector<double> h_y(N, 1.0);

  // get default device and setup context
  boost::compute::device device = boost::compute::system::default_device();
  boost::compute::context context(device);
  boost::compute::command_queue queue(context, device);

  std::cout << "Device: " << device.name() << std::endl;

  // create vectors on device
  boost::compute::vector<int> d_x(h_x.begin(), h_x.end(), queue);
  boost::compute::vector<int> d_y(h_y.begin(), h_y.end(), queue);
  boost::compute::vector<int> d_tmp(N, context);

  auto term = ((_1 + _2) * (_1 - _2));

  // warmup
  boost::compute::transform(d_x.begin(), d_x.end(), d_y.begin(), d_tmp.begin(),
                            term, queue);

  queue.finish();

  double warm_up_val =
      boost::compute::accumulate(d_tmp.begin(), d_tmp.end(), 0, queue);

  queue.finish();

  timer.reset();

  boost::compute::transform(d_x.begin(), d_x.end(), d_y.begin(), d_tmp.begin(),
                            term, queue);

  queue.finish();

  double val = boost::compute::accumulate(d_tmp.begin(), d_tmp.end(), 0, queue);

  queue.finish();

  // std::cout << " DO smth" << std::endl;

  std::cout << "Elapsed: " << timer.get() << std::endl;
  std::cout << "Dot product result: " << val << std::endl;

  return 0;
}
