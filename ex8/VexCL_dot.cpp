#include <iostream>
#include <timer.hpp>
#include <vexcl/vexcl.hpp>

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

  vex::Context ctx(vex::Filter::GPU && vex::Filter::DoublePrecision);
  std::cout << ctx << std::endl;

  vex::vector<double> x(ctx, N);
  vex::vector<double> y(ctx, N);

  x = 2.0;
  y = 1.0;

  double warmp_up_val = vex::Reductor<double, vex::SUM>(ctx)((x + y) * (x - y));

  timer.reset();

  double val = vex::Reductor<double, vex::SUM>(ctx)((x + y) * (x - y));

  std::cout << "Elapsed: " << timer.get() << std::endl;

  std::cout << "Dot product result: " << val << std::endl;
  return 0;
}
