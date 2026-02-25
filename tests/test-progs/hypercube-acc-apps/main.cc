/***************************************************************************/
/*                    HyperCube Accelerator Test Program                   */
/***************************************************************************/
/* Description:
/* - This file contains the test program for the HyperCube accelerator,
/*   which compares the output of the HyperCube accelerator with
/*   the baseline CPU implementation.
/*
/* Project Details:
/* - Institution : KAIST - SEED Lab
/* - Project     : HyperCube Gem5 Model
/* - Version     : 1.0.0
/* - Python      : >= 3.9
/* - Author      : Dalta Imam Maulana
/* - Created     : February 16, 2026
/*
/***************************************************************************/

/**************************** Include Libraries ****************************/
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <tuple>

#include "cli_util.hh"
#include "cpu_baseline.hh"
#include "cpu_mapper.hh"
#include "cpu_util.hh"

/************************* Static Memory Management ************************/
// Define memory region and size
#define MEM_BASE_ADDR 0x40001000
#define MEM_TOTAL_SIZE 0x3ffff000
#define ALIGN_SIZE 0x40

// Declare static memory pointer
char *static_ptr;

// Define static memory allocation function
void
*staticAlloc(size_t bytes)
{
  // Allocate memory if there is enough space
  if (static_ptr + bytes < (char *) MEM_BASE_ADDR + MEM_TOTAL_SIZE)
  {
    // Store the current pointer value to return later (lower bound)
    char *aux_ptr = static_ptr;

    // Align the static pointer to the defined alignment size
    size_t offset = (bytes / ALIGN_SIZE) * ALIGN_SIZE;
    if (bytes > offset)
      offset += ALIGN_SIZE;

    // Move the static pointer forward by the aligned offset (upper bound)
    static_ptr += offset;

    // Return the original pointer value for the allocated memory
    return aux_ptr;
  }

  // Otherwise, return null pointer
  return NULL;
}

// Define static memory free function (no-op for static memory)
void
staticFree(void *ptr)
{
  // No operation needed for static memory management
  return;
}

/***************** HyperCube Accelerator Device Management *****************/
// Define HyperCube accelerator control register base address
#define HYPERCUBE_ACC_CTRL_ADDR 0x40000000

// Define operation codes for the HyperCube accelerator
typedef enum Opcode_
{
  MATMUL = 0, // Matrix multiplication operation
  MATMUL_ACC = 1, // Matrix multiplication with accumulation operation
  CONV_2D = 2, // 2D convolution operation
  DW_CONV_2D = 3 // Depthwise 2D convolution operation
} Opcode;

// Define function to call HyperCube with given operands and opcode
void
callHyperCubeAcc(
  float *op_a, // Pointer to operand A matrix
  float *op_b, // Pointer to operand B matrix
  float *op_out, // Pointer to output matrix
  unsigned int op_a_h, // Height of operand A matrix
  unsigned int op_a_w, // Width of operand A matrix
  unsigned int op_b_h, // Height of operand B matrix
  unsigned int op_b_w, // Width of operand B matrix
  unsigned int op_out_h, // Height of output matrix
  unsigned int op_out_w, // Width of output matrix
  Opcode opcode) // Operation code for the accelerator
{
  // Get pointer to HyperCube accelerator control register
  uint64_t *hypercube_acc_ctrl = (uint64_t *) HYPERCUBE_ACC_CTRL_ADDR;

  // Write operand A address to control register
  hypercube_acc_ctrl[0] = (uint64_t) op_a;
  // Write operand B address to control register
  hypercube_acc_ctrl[1] = (uint64_t) op_b;
  // Write output address to control register
  hypercube_acc_ctrl[2] = (uint64_t) op_out;
  // Write operand A height to control register
  hypercube_acc_ctrl[3] = (uint64_t) op_a_h;
  // Write operand A width to control register
  hypercube_acc_ctrl[4] = (uint64_t) op_a_w;
  // Write operand B height to control register
  hypercube_acc_ctrl[5] = (uint64_t) op_b_h;
  // Write operand B width to control register
  hypercube_acc_ctrl[6] = (uint64_t) op_b_w;
  // Write output height to control register
  hypercube_acc_ctrl[7] = (uint64_t) op_out_h;
  // Write output width to control register
  hypercube_acc_ctrl[8] = (uint64_t) op_out_w;
  // Write operation code to control register
  hypercube_acc_ctrl[9] = (uint64_t) opcode;

  // Write start signal to control register to trigger the accelerator
  hypercube_acc_ctrl[10] = (uint64_t) 0x1;

  // Wait for the accelerator to finish by polling the status register
  while (!hypercube_acc_ctrl[11]);
}

/************** Matrix Multiplication Function Implementation **************/
bool
compMatmul(
  unsigned int mat_a_h,
  unsigned int mat_a_w,
  unsigned int mat_b_h,
  unsigned int mat_b_w,
  std::tuple<int, int, int> cube_shape,
  std::string cube_op_mode,
  bool print_matrices=false)
{
  // Declare operand matrices
  // Original operand matrices
  std::vector<std::vector<float>> mat_a;
  std::vector<std::vector<float>> mat_b;
  std::vector<std::vector<float>> mat_out_cpu;
  std::vector<std::vector<float>> mat_out_acc;
  // Padded operand matrices
  std::vector<std::vector<float>> pad_mat_a;
  std::vector<std::vector<float>> pad_mat_b;
  std::vector<std::vector<float>> pad_mat_out_cpu;
  std::vector<std::vector<float>> pad_mat_out_acc;

  // Initialize operand matrices with random values
  initRandMatrix(mat_a, mat_a_h, mat_a_w);
  initRandMatrix(mat_b, mat_b_h, mat_b_w);
  // Initialize output matrix with 0 values
  initMatrix(mat_out_cpu, mat_a_h, mat_b_w, 0.0f);
  // Initialize accelerator output with same values for accumulation
  mat_out_acc = mat_out_cpu;

  // Initialize CPU matmul mapper
  CpuMatMulMapper cpu_matmul_mapper(cube_shape, cube_op_mode, "inner", 0, 0);

  // Pad operand matrices
  cpu_matmul_mapper.padInputMatrix(mat_a, mat_b, pad_mat_a, pad_mat_b);
  // Get padded operand shapes
  int pad_mat_a_h, pad_mat_a_w, pad_mat_b_h, pad_mat_b_w;
  std::tie(pad_mat_a_h, pad_mat_a_w) =
    cpu_matmul_mapper.getMatrixShape(pad_mat_a);
  std::tie(pad_mat_b_h, pad_mat_b_w) =
    cpu_matmul_mapper.getMatrixShape(pad_mat_b);

  // Pad output matrices
  cpu_matmul_mapper.padOutputMatrix(
    pad_mat_a, pad_mat_b, mat_out_cpu, pad_mat_out_cpu);
  cpu_matmul_mapper.padOutputMatrix(
    pad_mat_a, pad_mat_b, mat_out_acc, pad_mat_out_acc);
  // Get padded output shapes
  int pad_mat_out_h, pad_mat_out_w;
  std::tie(pad_mat_out_h, pad_mat_out_w) =
    cpu_matmul_mapper.getMatrixShape(pad_mat_out_acc);

  // Allocate memory for output matrices
  float *mat_a_buff =
    (float *) staticAlloc(pad_mat_a_h * pad_mat_a_w * sizeof(float));
  float *mat_b_buff =
    (float *) staticAlloc(pad_mat_b_h * pad_mat_b_w * sizeof(float));
  float *mat_out_acc_buff =
    (float *) staticAlloc(pad_mat_out_h * pad_mat_out_w * sizeof(float));

  // Copy operand matrices to flat buffers for accelerator input
  matrixToBuffer(pad_mat_a, mat_a_buff, pad_mat_a_h, pad_mat_a_w);
  matrixToBuffer(pad_mat_b, mat_b_buff, pad_mat_b_h, pad_mat_b_w);
  matrixToBuffer(
    pad_mat_out_acc, mat_out_acc_buff, pad_mat_out_h, pad_mat_out_w);

  // Perform matrix multiplication on CPU for baseline output
  baseMatmulAcc(pad_mat_a, pad_mat_b, pad_mat_out_cpu);

  // Call HyperCube accelerator for matrix multiplication
  callHyperCubeAcc(
    mat_a_buff, mat_b_buff, mat_out_acc_buff,
    pad_mat_a_h, pad_mat_a_w,
    pad_mat_b_h, pad_mat_b_w,
    pad_mat_out_h, pad_mat_out_w,
    MATMUL);

  // Convert accelerator output from flat buffer to 2D matrix format
  pad_mat_out_acc = bufferToMatrix(
    mat_out_acc_buff, pad_mat_out_h, pad_mat_out_w);

  // Compare the output from HyperCube accelerator with CPU baseline output
  bool status = compareMatrices(pad_mat_out_cpu, pad_mat_out_acc);

  // Print input and output matrices if enabled
  if (print_matrices)
  {
    printf("Matrix A:\n");
    printMatrix2D(pad_mat_a, pad_mat_a_h, pad_mat_a_w);
    printf("Matrix B:\n");
    printMatrix2D(pad_mat_b, pad_mat_b_h, pad_mat_b_w);
    printf("CPU Output Matrix:\n");
    printMatrix2D(pad_mat_out_cpu, pad_mat_out_h, pad_mat_out_w);
    printf("Accelerator Output Matrix:\n");
    printMatrix2D(pad_mat_out_acc, pad_mat_out_h, pad_mat_out_w);
  }

  // Free allocated buffers
  staticFree(mat_a_buff);
  staticFree(mat_b_buff);
  staticFree(mat_out_acc_buff);

  // Return the comparison status (true if outputs match, false otherwise)
  return status;
}

/***** Matrix Multiplication With Accumulation Function Implementation *****/
bool
compMatmulAcc(
  unsigned int mat_a_h,
  unsigned int mat_a_w,
  unsigned int mat_b_h,
  unsigned int mat_b_w,
  std::tuple<int, int, int> cube_shape,
  std::string cube_op_mode,
  bool print_matrices=false)
{
  // Declare operand matrices
  // Original operand matrices
  std::vector<std::vector<float>> mat_a;
  std::vector<std::vector<float>> mat_b;
  std::vector<std::vector<float>> mat_out_cpu;
  std::vector<std::vector<float>> mat_out_acc;
  // Padded operand matrices
  std::vector<std::vector<float>> pad_mat_a;
  std::vector<std::vector<float>> pad_mat_b;
  std::vector<std::vector<float>> pad_mat_out_cpu;
  std::vector<std::vector<float>> pad_mat_out_acc;

  // Initialize operand matrices with random values
  initRandMatrix(mat_a, mat_a_h, mat_a_w);
  initRandMatrix(mat_b, mat_b_h, mat_b_w);
  initRandMatrix(mat_out_cpu, mat_a_h, mat_b_w);
  // Initialize accelerator output with same values for accumulation
  mat_out_acc = mat_out_cpu;

  // Initialize CPU matmul mapper
  CpuMatMulMapper cpu_matmul_mapper(cube_shape, cube_op_mode, "inner", 0, 0);

  // Pad operand matrices
  cpu_matmul_mapper.padInputMatrix(mat_a, mat_b, pad_mat_a, pad_mat_b);
  // Get padded operand shapes
  int pad_mat_a_h, pad_mat_a_w, pad_mat_b_h, pad_mat_b_w;
  std::tie(pad_mat_a_h, pad_mat_a_w) =
    cpu_matmul_mapper.getMatrixShape(pad_mat_a);
  std::tie(pad_mat_b_h, pad_mat_b_w) =
    cpu_matmul_mapper.getMatrixShape(pad_mat_b);

  // Pad output matrices
  cpu_matmul_mapper.padOutputMatrix(
    pad_mat_a, pad_mat_b, mat_out_cpu, pad_mat_out_cpu);
  cpu_matmul_mapper.padOutputMatrix(
    pad_mat_a, pad_mat_b, mat_out_acc, pad_mat_out_acc);
  // Get padded output shapes
  int pad_mat_out_h, pad_mat_out_w;
  std::tie(pad_mat_out_h, pad_mat_out_w) =
    cpu_matmul_mapper.getMatrixShape(pad_mat_out_acc);

  // Allocate memory for output matrices
  float *mat_a_buff =
    (float *) staticAlloc(pad_mat_a_h * pad_mat_a_w * sizeof(float));
  float *mat_b_buff =
    (float *) staticAlloc(pad_mat_b_h * pad_mat_b_w * sizeof(float));
  float *mat_out_acc_buff =
    (float *) staticAlloc(pad_mat_out_h * pad_mat_out_w * sizeof(float));

  // Copy operand matrices to flat buffers for accelerator input
  matrixToBuffer(pad_mat_a, mat_a_buff, pad_mat_a_h, pad_mat_a_w);
  matrixToBuffer(pad_mat_b, mat_b_buff, pad_mat_b_h, pad_mat_b_w);
  matrixToBuffer(
    pad_mat_out_acc, mat_out_acc_buff, pad_mat_out_h, pad_mat_out_w);

  // Perform matrix multiplication on CPU for baseline output
  baseMatmulAcc(pad_mat_a, pad_mat_b, pad_mat_out_cpu);

  // Call HyperCube accelerator for matrix multiplication
  callHyperCubeAcc(
    mat_a_buff, mat_b_buff, mat_out_acc_buff,
    pad_mat_a_h, pad_mat_a_w,
    pad_mat_b_h, pad_mat_b_w,
    pad_mat_out_h, pad_mat_out_w,
    MATMUL_ACC);

  // Convert accelerator output from flat buffer to 2D matrix format
  pad_mat_out_acc = bufferToMatrix(
    mat_out_acc_buff, pad_mat_out_h, pad_mat_out_w);

  // Compare the output from HyperCube accelerator with CPU baseline output
  bool status = compareMatrices(pad_mat_out_cpu, pad_mat_out_acc);

  // Print input and output matrices if enabled
  if (print_matrices)
  {
    printf("Matrix A:\n");
    printMatrix2D(pad_mat_a, pad_mat_a_h, pad_mat_a_w);
    printf("Matrix B:\n");
    printMatrix2D(pad_mat_b, pad_mat_b_h, pad_mat_b_w);
    printf("CPU Output Matrix:\n");
    printMatrix2D(pad_mat_out_cpu, pad_mat_out_h, pad_mat_out_w);
    printf("Accelerator Output Matrix:\n");
    printMatrix2D(pad_mat_out_acc, pad_mat_out_h, pad_mat_out_w);
  }

  // Free allocated buffers
  staticFree(mat_a_buff);
  staticFree(mat_b_buff);
  staticFree(mat_out_acc_buff);

  // Return the comparison status (true if outputs match, false otherwise)
  return status;
}

/****************************** Main Function ******************************/
int
main (int argc, char *argv[])
{
  // Initialize static memory pointer
  static_ptr = (char *) MEM_BASE_ADDR;

  // Declare variables for storing command line arguments
  CLIArgs cli_args;
  // Parse command line arguments
  cli_args = parseCLIArgs(argc, argv);

  // Get HyperCube configuration from parsed CLI arguments
  std::tuple<int, int, int> cube_shape = cli_args.cube_shape;
  std::string cube_op_mode = cli_args.cube_op_mode;

  // Set workload matrix dimensions
  unsigned int mat_a_h = 4, mat_a_w = 6;
  unsigned int mat_b_h = 6, mat_b_w = 8;

  // Run test suite for HyperCube accelerator
  printf("\n");
  printf("======================= Test Results =========================\n");
  // Print HyperCube configuration
  printf("HyperCube configuration: \n");
  printf("  - Shape: (%d,%d,%d)\n  - Operation mode: %s\n",
    std::get<0>(cube_shape), std::get<1>(cube_shape), std::get<2>(cube_shape),
    cube_op_mode.c_str());

  // Matrix multiplication test
  bool matmul_status = compMatmul(
    mat_a_h, mat_a_w, mat_b_h, mat_b_w, cube_shape, cube_op_mode, false);
  printf("Matrix multiplication test: \n");
  printf("  - Workload: C = A(%u,%u) x B(%u,%u)\n",
    mat_a_h, mat_a_w, mat_b_h, mat_b_w);
  printf("  - Status: %s\n", matmul_status ? "PASS" : "FAIL");

  // Matrix multiplication with accumulation test
  bool matmul_acc_status = compMatmulAcc(
    mat_a_h, mat_a_w, mat_b_h, mat_b_w, cube_shape, cube_op_mode, false);
  printf("Matrix multiplication with accumulation test: \n");
  printf("  - Workload: C += A(%u,%u) x B(%u,%u)\n",
    mat_a_h, mat_a_w, mat_b_h, mat_b_w);
  printf("  - Status: %s\n", matmul_acc_status ? "PASS" : "FAIL");
  printf("==============================================================\n");
  printf("\n");

  return 0;
}
