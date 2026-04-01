#include "timer.hpp"
//#include <cuda_errchk.hpp>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

//
// Data container for simulation input
//
typedef struct {

  size_t population_size; // Number of people to simulate

  //// Configuration
  int pushback_threshold; // Number of fake news believers required for
                          // mainstream pushback
  int starting_fakenews; // Number of people believing in fake news at the start
                         // of the year
  double recovery_rate;  // Rate of a person giving up on fake news and becoming
                         // reasonable again

  // for each day:
  int *contacts_per_day; // number of other persons met each day to whom the
                         // fake news may be passed on
  double *transmission_probability; // how likely it is to pass on the fake news
                                    // to another person

} SimInput_t;

//
// Constructor for the simulation input structure
//
void init_input(SimInput_t *input) {
  input->population_size =
      8916845; // Austria's population in 2020 according to Statistik Austria

  input->pushback_threshold =
      20000; // as soon as we have 20k fake news believers, the general public
             // starts to push back
  input->starting_fakenews = 10;
  input->recovery_rate = 0.01;

  input->contacts_per_day = (int *)malloc(sizeof(int) * 365);
  input->transmission_probability = (double *)malloc(sizeof(double) * 365);
  for (int day = 0; day < 365; ++day) {
    input->contacts_per_day[day] =
        2; // arbitrary assumption of six possible transmission contacts per
           // person per day, all year
    input->transmission_probability[day] =
        0.1; // 10 percent chance of convincing a contact of fake news
  }
}

//
// Destructor
//
void deinit_input(SimInput_t *input) {
  free(input->contacts_per_day);
  free(input->transmission_probability);
}

//
// Data container for simulation output
//
typedef struct {
  // for each day:
  int *active_fakenews_believers; // number of people currently believing in
                                  // fake news

  // for each person:
  double *fakenews_belief_strength; // 0 if completely fake-news absent, 1 if
                                    // fully believing in fake news. A person is
                                    // considered to be fake news convinced if
                                    // this number is larger than 0.5 (i.e. more
                                    // belief than doubt)

} SimOutput_t;

//
// Initializes the output data structure (values to zero, allocate arrays)
//
void init_output(SimOutput_t *output, int population_size) {
  output->active_fakenews_believers = (int *)malloc(sizeof(int) * 365);
  for (int day = 0; day < 365; ++day) {
    output->active_fakenews_believers[day] = 0;
  }

  output->fakenews_belief_strength =
      (double *)malloc(sizeof(double) * population_size);

  for (int i = 0; i < population_size; ++i) {
    output->fakenews_belief_strength[i] = 0;
  }
}

void deinit_output(SimOutput_t *output) {
  free(output->active_fakenews_believers);
  free(output->fakenews_belief_strength);
}

//
// Step 1: determine number of infections and recoveries
//
__global__ void count_infected_kernel(const double *strength, int *count,
                                      int N) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N && strength[i] > 0.5)
    atomicAdd(count, 1);
}

__global__ void update_population_kernel(double *strength,
                                         const double *rand_pool, int N,
                                         double recovery,
                                         double trans_probability,
                                         int contacts) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N)
    return;

  strength[i] -= recovery;
  if (strength[i] > 0.5) {
    for (int j = 0; j < contacts; ++j) {
      double r1 = rand_pool[i * contacts * 2 + j * 2];
      if (r1 < trans_probability) {
        double r2 = rand_pool[i * contacts * 2 + j * 2 + 1];
        int other = (int)(r2 * N);
        strength[other] = 1.0;
      }
    }
  } // if currently infected
}

void run_simulation(const SimInput_t *input, SimOutput_t *output) {
  size_t pop_size_in_bytes = input->population_size * sizeof(double);
  double *d_strength;
  int *d_daily_count;
  double *d_rand_pool;

  cudaMalloc(&d_strength, pop_size_in_bytes);
  cudaMalloc(&d_daily_count, sizeof(int));

  int max_contacts = 0;
  for (int d = 0; d < 365; ++d)
    if (input->contacts_per_day[d] > max_contacts)
      max_contacts = input->contacts_per_day[d];
  size_t rand_size = input->population_size * max_contacts * 2;
  cudaMalloc(&d_rand_pool, rand_size * sizeof(double));
  double *h_rand_pool = (double *)malloc(rand_size * sizeof(double));

  //
  // Init data. For simplicity we set the first few people to 'fake news
  // spreaders'
  //
  for (int i = 0; i < input->population_size; ++i)
    output->fakenews_belief_strength[i] =
        (i < input->starting_fakenews) ? 1 : 0;

  // copy believers to device
  cudaMemcpy(d_strength, output->fakenews_belief_strength, pop_size_in_bytes,
             cudaMemcpyHostToDevice);

  int num_threads = 256;
  // make shure to have enough thread_blocks
  int num_blocks = (input->population_size + num_threads - 1) / num_threads;
  int num_infected_max = 0;

  for (int day = 0; day < 365; ++day) {
    int h_daily_count = 0;
    cudaMemset(d_daily_count, 0, sizeof(int));

    count_infected_kernel<<<num_blocks, num_threads>>>(
        d_strength, d_daily_count, input->population_size);
    cudaMemcpy(&h_daily_count, d_daily_count, sizeof(int),
               cudaMemcpyDeviceToHost);

    //
    // Step 2: Determine whether there is a pushback towards fake news
    //
    output->active_fakenews_believers[day] = h_daily_count;
    if (h_daily_count > num_infected_max)
      num_infected_max = h_daily_count;
    int is_pushback = (h_daily_count > input->pushback_threshold);

    char pushback[] = " [PUSHBACK]";
    char normal[] = "";
    printf("Day %d%s: %d active fake news believers\n", day,
           is_pushback ? pushback : normal, h_daily_count);
    if (h_daily_count == 0) {
      printf("Fake news pandemic ended on Day %d\n", day);
      break;
    }

    //
    // Step 3: determine today's transmission and recovery probability
    //
    double trans_prob = input->transmission_probability[day];
    double rec_rate = input->recovery_rate;
    if (is_pushback) {
      trans_prob /= 5.0;
      rec_rate *= 5.0;
    }

    //
    // Step 4: pass on fake news within population (including recovery)
    //
    int current_contacts = input->contacts_per_day[day];
    for (size_t r = 0; r < input->population_size * current_contacts * 2; ++r)
      h_rand_pool[r] = (double)rand() / (double)RAND_MAX;

    cudaMemcpy(d_rand_pool, h_rand_pool,
               input->population_size * current_contacts * 2 * sizeof(double),
               cudaMemcpyHostToDevice);

    update_population_kernel<<<num_blocks, num_threads>>>(
        d_strength, d_rand_pool, input->population_size, rec_rate, trans_prob,
        current_contacts);
  }

  cudaMemcpy(output->fakenews_belief_strength, d_strength, pop_size_in_bytes,
             cudaMemcpyDeviceToHost);
  cudaFree(d_strength);
  cudaFree(d_daily_count);
  cudaFree(d_rand_pool);
  free(h_rand_pool);
}

int main(int argc, char **argv) {
  SimInput_t input;
  SimOutput_t output;
  init_input(&input);
  init_output(&output, input.population_size);
  Timer timer;
  srand(0);
  timer.reset();
  run_simulation(&input, &output);
  printf("Simulation time: %g\n", timer.get());
  deinit_input(&input);
  deinit_output(&output);
  return EXIT_SUCCESS;
}
