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
  OpDtype *mat_a, // Pointer to operand A matrix
  OpDtype *mat_b, // Pointer to operand B matrix
  OpDtype *mat_out, // Pointer to output matrix
  Matrix2dShape mat_a_shape, // Shape of operand A matrix
  Matrix2dShape mat_b_shape, // Shape of operand B matrix
  Matrix2dShape mat_out_shape, // Shape of output matrix
  Opcode opcode) // Operation code for the accelerator
{
  // Get pointer to HyperCube accelerator control register
  uint64_t *hypercube_acc_ctrl = (uint64_t *) HYPERCUBE_ACC_CTRL_ADDR;

  // Write operand A address to control register
  hypercube_acc_ctrl[0] = (uint64_t) mat_a;
  // Write operand B address to control register
  hypercube_acc_ctrl[1] = (uint64_t) mat_b;
  // Write output address to control register
  hypercube_acc_ctrl[2] = (uint64_t) mat_out;
  // Write operand A channels to control register (1 for matmul)
  hypercube_acc_ctrl[3] = 1;
  // Write operand A height to control register
  hypercube_acc_ctrl[4] = (uint64_t) mat_a_shape.h;
  // Write operand A width to control register
  hypercube_acc_ctrl[5] = (uint64_t) mat_a_shape.w;
  // Write operand B channels to control register (1 for matmul)
  hypercube_acc_ctrl[6] = 1;
  // Write operand B height to control register
  hypercube_acc_ctrl[7] = (uint64_t) mat_b_shape.h;
  // Write operand B width to control register
  hypercube_acc_ctrl[8] = (uint64_t) mat_b_shape.w;
  // Write output channels to control register (1 for matmul)
  hypercube_acc_ctrl[9] = 1;
  // Write output height to control register
  hypercube_acc_ctrl[10] = (uint64_t) mat_out_shape.h;
  // Write output width to control register
  hypercube_acc_ctrl[11] = (uint64_t) mat_out_shape.w;
  // Write operation code to control register
  hypercube_acc_ctrl[12] = (uint64_t) opcode;

  // Write start signal to control register to trigger the accelerator
  hypercube_acc_ctrl[13] = (uint64_t) 0x1;

  // Wait for the accelerator to finish by polling the status register
  while (!hypercube_acc_ctrl[14]);
}

// Define function to call HyperCube with given operands and opcode
void
callHyperCubeAcc(
  OpDtype *mat_a, // Pointer to operand A matrix
  OpDtype *mat_b, // Pointer to operand B matrix
  OpDtype *mat_out, // Pointer to output matrix
  Tensor3dShape mat_a_shape, // Shape of operand A matrix
  Tensor3dShape mat_b_shape, // Shape of operand B matrix
  Tensor3dShape mat_out_shape, // Shape of output matrix
  Opcode opcode) // Operation code for the accelerator
{
  // Get pointer to HyperCube accelerator control register
  uint64_t *hypercube_acc_ctrl = (uint64_t *) HYPERCUBE_ACC_CTRL_ADDR;

  // Write operand A address to control register
  hypercube_acc_ctrl[0] = (uint64_t) mat_a;
  // Write operand B address to control register
  hypercube_acc_ctrl[1] = (uint64_t) mat_b;
  // Write output address to control register
  hypercube_acc_ctrl[2] = (uint64_t) mat_out;
  // Write operand A channels to control register
  hypercube_acc_ctrl[3] = (uint64_t) mat_a_shape.c;
  // Write operand A height to control register
  hypercube_acc_ctrl[4] = (uint64_t) mat_a_shape.h;
  // Write operand A width to control register
  hypercube_acc_ctrl[5] = (uint64_t) mat_a_shape.w;
  // Write operand B channels to control register
  hypercube_acc_ctrl[6] = (uint64_t) mat_b_shape.c;
  // Write operand B height to control register
  hypercube_acc_ctrl[7] = (uint64_t) mat_b_shape.h;
  // Write operand B width to control register
  hypercube_acc_ctrl[8] = (uint64_t) mat_b_shape.w;
  // Write output channels to control register
  hypercube_acc_ctrl[9] = (uint64_t) mat_out_shape.c;
  // Write output height to control register
  hypercube_acc_ctrl[10] = (uint64_t) mat_out_shape.h;
  // Write output width to control register
  hypercube_acc_ctrl[11] = (uint64_t) mat_out_shape.w;
  // Write operation code to control register
  hypercube_acc_ctrl[12] = (uint64_t) opcode;

  // Write start signal to control register to trigger the accelerator
  hypercube_acc_ctrl[13] = (uint64_t) 0x1;

  // Wait for the accelerator to finish by polling the status register
  while (!hypercube_acc_ctrl[14]);
}

/************** Matrix Multiplication Function Implementation **************/
Result<>
compMatmul(
  Matrix2dShape mat_a_shape,
  Matrix2dShape mat_b_shape,
  std::tuple<int, int, int> cube_shape,
  std::string cube_op_mode,
  std::string tiling_scheme,
  bool print_matrices=false)
{
  // Declare operand matrices
  // Original operand matrices
  Matrix2d mat_a;
  Matrix2d mat_b;
  Matrix2d mat_out_cpu;
  Matrix2d mat_out_acc;
  // Padded operand matrices
  Matrix2d pad_mat_a;
  Matrix2d pad_mat_b;
  Matrix2d pad_mat_out_cpu;
  Matrix2d pad_mat_out_acc;

  // Initialize operand matrices with random values
  CALL_FUNC(
    initRandMatrix2d(mat_a, mat_a_shape),
    nullptr);
  CALL_FUNC(
    initRandMatrix2d(mat_b, mat_b_shape),
    nullptr);
  // Initialize output matrix with 0 values
  Matrix2dShape mat_out_shape = {mat_a_shape.h, mat_b_shape.w};
  CALL_FUNC(
    initMatrix2d(mat_out_cpu, mat_out_shape, 0.0f),
    nullptr);
  CALL_FUNC(
    initMatrix2d(mat_out_acc, mat_out_shape, 0.0f),
    nullptr);

  // Initialize CPU matmul mapper
  CpuMatMulMapper cpu_matmul_mapper(cube_shape, cube_op_mode, tiling_scheme);

  // Pad matrices
  CALL_FUNC(
    cpu_matmul_mapper.padInputMatrix(mat_a, mat_b, pad_mat_a, pad_mat_b),
    nullptr);
  CALL_FUNC(
    cpu_matmul_mapper.padOutputMatrix(
      pad_mat_a, pad_mat_b, mat_out_cpu, pad_mat_out_cpu),
    nullptr);
  CALL_FUNC(
    cpu_matmul_mapper.padOutputMatrix(
      pad_mat_a, pad_mat_b, mat_out_acc, pad_mat_out_acc),
    nullptr);

  // Get padded matrix shapes
  Matrix2dShape pad_mat_a_shape, pad_mat_b_shape, pad_mat_out_shape;
  CALL_FUNC(
    cpu_matmul_mapper.getMatrix2dShape(pad_mat_a),
    &pad_mat_a_shape);
  CALL_FUNC(
    cpu_matmul_mapper.getMatrix2dShape(pad_mat_b),
    &pad_mat_b_shape);
  CALL_FUNC(
    cpu_matmul_mapper.getMatrix2dShape(pad_mat_out_acc),
    &pad_mat_out_shape);

  // Validate input and output matrices
  // Need to check both original and padded matrix shapes.
  // Original shapes checking ensures the actual workload dimensions are valid.
  // While padded shapes checking ensures the correctness of the padding.
  CALL_FUNC(
    checkMatmulOps(mat_a_shape, mat_b_shape, mat_out_shape),
    nullptr);
  CALL_FUNC(
    checkMatmulOps(pad_mat_a_shape, pad_mat_b_shape, pad_mat_out_shape),
    nullptr);

  // Allocate memory for output matrices
  OpDtype *pad_mat_a_buff =
    (OpDtype *) staticAlloc(
      pad_mat_a_shape.h * pad_mat_a_shape.w * sizeof(OpDtype));
  OpDtype *pad_mat_b_buff =
    (OpDtype *) staticAlloc(
      pad_mat_b_shape.h * pad_mat_b_shape.w * sizeof(OpDtype));
  OpDtype *pad_mat_out_acc_buff =
    (OpDtype *) staticAlloc(
      pad_mat_out_shape.h * pad_mat_out_shape.w * sizeof(OpDtype));

  // Copy operand matrices to flat buffers for accelerator input
  CALL_FUNC(
    matrix2dToBuffer(pad_mat_a, pad_mat_a_buff, pad_mat_a_shape),
    nullptr);
  CALL_FUNC(
    matrix2dToBuffer(pad_mat_b, pad_mat_b_buff, pad_mat_b_shape),
    nullptr);
  CALL_FUNC(
    matrix2dToBuffer(pad_mat_out_acc, pad_mat_out_acc_buff, pad_mat_out_shape),
    nullptr);

  // Perform matrix multiplication on CPU for baseline output
  auto start_sw = GET_TICKS;
  baseMatmul(
    pad_mat_a, pad_mat_b, pad_mat_out_cpu,
    pad_mat_a_shape, pad_mat_b_shape, pad_mat_out_shape);
  auto sw_time = GET_ELAPS(start_sw, GET_TICKS);

  // Call HyperCube accelerator for matrix multiplication
  auto hw_start = GET_TICKS;
  callHyperCubeAcc(
    pad_mat_a_buff, pad_mat_b_buff, pad_mat_out_acc_buff,
    pad_mat_a_shape, pad_mat_b_shape, pad_mat_out_shape,
    MATMUL);
  auto hw_time = GET_ELAPS(hw_start, GET_TICKS);

  // Convert accelerator output from flat buffer to 2D matrix format
  CALL_FUNC(
    bufferToMatrix2d(pad_mat_out_acc_buff, pad_mat_out_acc, pad_mat_out_shape),
    nullptr);

  // Compare the output from HyperCube accelerator with CPU baseline output
  CALL_FUNC(
    compareMatrices2d(pad_mat_out_cpu, pad_mat_out_acc),
    nullptr);

  // Print input and output matrices if enabled
  if (print_matrices)
  {
    printf("Matrix A (%d, %d):\n",
      pad_mat_a_shape.h, pad_mat_a_shape.w);
    printMatrix2d(pad_mat_a, pad_mat_a_shape);
    printf("Matrix B (%d, %d):\n",
      pad_mat_b_shape.h, pad_mat_b_shape.w);
    printMatrix2d(pad_mat_b, pad_mat_b_shape);
    printf("Output Matrix - CPU (%d, %d):\n",
      pad_mat_out_shape.h, pad_mat_out_shape.w);
    printMatrix2d(pad_mat_out_cpu, pad_mat_out_shape);
    printf("Output Matrix - Accelerator (%d, %d):\n",
      pad_mat_out_shape.h, pad_mat_out_shape.w);
    printMatrix2d(pad_mat_out_acc, pad_mat_out_shape);
  }

  // Free allocated buffers
  staticFree(pad_mat_a_buff);
  staticFree(pad_mat_b_buff);
  staticFree(pad_mat_out_acc_buff);

  // Print the execution times for CPU and accelerator
  printf("[Matmul] CPU Time: %lu us\n", sw_time);
  printf("[Matmul] Accelerator Time: %lu us\n", hw_time);

  // Return the comparison status (true if outputs match, false otherwise)
  return Result<>::Ok();
}

/***** Matrix Multiplication With Accumulation Function Implementation *****/
Result<>
compMatmulAcc(
  Matrix2dShape mat_a_shape,
  Matrix2dShape mat_b_shape,
  std::tuple<int, int, int> cube_shape,
  std::string cube_op_mode,
  std::string tiling_scheme,
  bool print_matrices=false)
{
  // Declare operand matrices
  // Original operand matrices
  Matrix2d mat_a;
  Matrix2d mat_b;
  Matrix2d mat_out_cpu;
  Matrix2d mat_out_acc;
  // Padded operand matrices
  Matrix2d pad_mat_a;
  Matrix2d pad_mat_b;
  Matrix2d pad_mat_out_cpu;
  Matrix2d pad_mat_out_acc;

  // Initialize operand matrices with random values
  CALL_FUNC(
    initRandMatrix2d(mat_a, mat_a_shape),
    nullptr);
  CALL_FUNC(
    initRandMatrix2d(mat_b, mat_b_shape),
    nullptr);
  // Initialize output matrix with random values for accumulation
  Matrix2dShape mat_out_shape = {mat_a_shape.h, mat_b_shape.w};
  CALL_FUNC(
    initRandMatrix2d(mat_out_cpu, mat_out_shape),
    nullptr);
  // Initialize accelerator output with same values for accumulation
  mat_out_acc = mat_out_cpu;

  // Initialize CPU matmul mapper
  CpuMatMulMapper cpu_matmul_mapper(cube_shape, cube_op_mode, tiling_scheme);

  // Pad matrices
  CALL_FUNC(
    cpu_matmul_mapper.padInputMatrix(mat_a, mat_b, pad_mat_a, pad_mat_b),
    nullptr);
  CALL_FUNC(
    cpu_matmul_mapper.padOutputMatrix(
      pad_mat_a, pad_mat_b, mat_out_cpu, pad_mat_out_cpu),
    nullptr);
  CALL_FUNC(
    cpu_matmul_mapper.padOutputMatrix(
      pad_mat_a, pad_mat_b, mat_out_acc, pad_mat_out_acc),
    nullptr);

  // Get padded operand shapes
  Matrix2dShape pad_mat_a_shape, pad_mat_b_shape, pad_mat_out_shape;
  CALL_FUNC(
    cpu_matmul_mapper.getMatrix2dShape(pad_mat_a),
    &pad_mat_a_shape);
  CALL_FUNC(
    cpu_matmul_mapper.getMatrix2dShape(pad_mat_b),
    &pad_mat_b_shape);
  CALL_FUNC(
    cpu_matmul_mapper.getMatrix2dShape(pad_mat_out_acc),
    &pad_mat_out_shape);

  // Validate input and output matrices
  // Need to check both original and padded matrix shapes.
  // Original shapes checking ensures the actual workload dimensions are valid.
  // While padded shapes checking ensures the correctness of the padding.
  CALL_FUNC(
    checkMatmulOps(mat_a_shape, mat_b_shape, mat_out_shape),
    nullptr);
  CALL_FUNC(
    checkMatmulOps(pad_mat_a_shape, pad_mat_b_shape, pad_mat_out_shape),
    nullptr);

  // Allocate memory for output matrices
  OpDtype *pad_mat_a_buff =
    (OpDtype *) staticAlloc(
      pad_mat_a_shape.h * pad_mat_a_shape.w * sizeof(OpDtype));
  OpDtype *pad_mat_b_buff =
    (OpDtype *) staticAlloc(
      pad_mat_b_shape.h * pad_mat_b_shape.w * sizeof(OpDtype));
  OpDtype *pad_mat_out_acc_buff =
    (OpDtype *) staticAlloc(
      pad_mat_out_shape.h * pad_mat_out_shape.w * sizeof(OpDtype));

  // Copy operand matrices to flat buffers for accelerator input
  CALL_FUNC(
    matrix2dToBuffer(pad_mat_a, pad_mat_a_buff, pad_mat_a_shape),
    nullptr);
  CALL_FUNC(
    matrix2dToBuffer(pad_mat_b, pad_mat_b_buff, pad_mat_b_shape),
    nullptr);
  CALL_FUNC(
    matrix2dToBuffer(
      pad_mat_out_acc, pad_mat_out_acc_buff, pad_mat_out_shape),
      nullptr);

  // Perform matrix multiplication on CPU for baseline output
  auto start_sw = GET_TICKS;
  baseMatmulAcc(
    pad_mat_a, pad_mat_b, pad_mat_out_cpu,
    pad_mat_a_shape, pad_mat_b_shape, pad_mat_out_shape);
  auto sw_time = GET_ELAPS(start_sw, GET_TICKS);

  // Call HyperCube accelerator for matrix multiplication
  auto hw_start = GET_TICKS;
  callHyperCubeAcc(
    pad_mat_a_buff, pad_mat_b_buff, pad_mat_out_acc_buff,
    pad_mat_a_shape, pad_mat_b_shape, pad_mat_out_shape,
    MATMUL_ACC);
  auto hw_time = GET_ELAPS(hw_start, GET_TICKS);

  // Convert accelerator output from flat buffer to 2D matrix format
  CALL_FUNC(
    bufferToMatrix2d(
      pad_mat_out_acc_buff, pad_mat_out_acc, pad_mat_out_shape),
      nullptr);

  // Compare the output from HyperCube accelerator with CPU baseline output
  CALL_FUNC(
    compareMatrices2d(pad_mat_out_cpu, pad_mat_out_acc),
    nullptr);

  // Print input and output matrices if enabled
  if (print_matrices)
  {
    printf("Matrix A (%d, %d):\n",
      pad_mat_a_shape.h, pad_mat_a_shape.w);
    printMatrix2d(pad_mat_a, pad_mat_a_shape);
    printf("Matrix B (%d, %d):\n",
      pad_mat_b_shape.h, pad_mat_b_shape.w);
    printMatrix2d(pad_mat_b, pad_mat_b_shape);
    printf("Output Matrix - CPU (%d, %d):\n",
      pad_mat_out_shape.h, pad_mat_out_shape.w);
    printMatrix2d(pad_mat_out_cpu, pad_mat_out_shape);
    printf("Output Matrix - Accelerator (%d, %d):\n",
      pad_mat_out_shape.h, pad_mat_out_shape.w);
    printMatrix2d(pad_mat_out_acc, pad_mat_out_shape);
  }

  // Free allocated buffers
  staticFree(pad_mat_a_buff);
  staticFree(pad_mat_b_buff);
  staticFree(pad_mat_out_acc_buff);

  // Print the execution times for CPU and accelerator
  printf("[Matmul Acc] CPU Time: %lu us\n", sw_time);
  printf("[Matmul Acc] Accelerator Time: %lu us\n", hw_time);

  // Return status (true if outputs match, false otherwise)
  return Result<>::Ok();
}

/*************** Convolution 2D GEMM Function Implementation ***************/
Result<>
compConv2dGemmAcc(
  Tensor3dShape ifmap_shape,
  Tensor4dShape kernel_shape,
  int stride,
  int padding,
  std::tuple<int, int, int> cube_shape,
  std::string cube_op_mode,
  std::string tiling_scheme,
  bool print_matrices=false)
{
  // Declare operand tensors
  // Original operand tensors
  Tensor3d ifmap;
  Tensor4d kernel;
  Tensor3d ofmap_cpu;
  Tensor3d ofmap_acc;
  // Padded operand tensors
  Tensor3d pad_ifmap;

  // Declare matrices for conv2d input and output
  // Original matrices
  Tensor3d mat_ifmap;
  Tensor3d mat_kernel;
  Tensor3d mat_ofmap_cpu;
  Tensor3d mat_ofmap_acc;
  // Padded matrices
  Tensor3d pad_mat_ifmap;
  Tensor3d pad_mat_kernel;
  Tensor3d pad_mat_ofmap_cpu;
  Tensor3d pad_mat_ofmap_acc;

  // Initialize input tensors with random values
  CALL_FUNC(
    initRandTensor3d(ifmap, ifmap_shape),
    nullptr);
  CALL_FUNC(
    initRandTensor4d(kernel, kernel_shape),
    nullptr);

  // Initialize cpu conv2d mapper
  CpuConv2dMapper cpu_conv2d_mapper(
     cube_shape, cube_op_mode, tiling_scheme, stride, padding);

  // Pad ifmap tensor
  CALL_FUNC(
    cpu_conv2d_mapper.padConv2dIfmap(ifmap, pad_ifmap),
    nullptr);

  // Get padded ifmap and ofmap shape
  Tensor3dShape pad_ifmap_shape, ofmap_shape;
  // Padded ifmap
  CALL_FUNC(
    cpu_conv2d_mapper.getTensor3dShape(pad_ifmap),
    &pad_ifmap_shape);
  // Ofmap
  ofmap_shape.c = kernel_shape.oc;
  ofmap_shape.h = ((pad_ifmap_shape.h - kernel_shape.h + stride) / stride);
  ofmap_shape.w = ((pad_ifmap_shape.w - kernel_shape.w + stride) / stride);

  // Initialize ofmap tensors with 0 values
  CALL_FUNC(
    initTensor3d(ofmap_cpu, ofmap_shape, 0),
    nullptr);
  CALL_FUNC(
    initTensor3d(ofmap_acc, ofmap_shape, 0),
    nullptr);

  // Convert conv2d ifmap and kernel tensors to GEMM form
  CALL_FUNC(
    cpu_conv2d_mapper.conv2dInputToMat(
      pad_ifmap, kernel, mat_ifmap, mat_kernel),
    nullptr);

  // Get original operand (GEMM form) shapes
  // Inputs
  Tensor3dShape mat_ifmap_shape, mat_kernel_shape, mat_ofmap_shape;
  CALL_FUNC(
    cpu_conv2d_mapper.getTensor3dShape(mat_ifmap),
    &mat_ifmap_shape);
  CALL_FUNC(
    cpu_conv2d_mapper.getTensor3dShape(mat_kernel),
    &mat_kernel_shape);
  // Output
  mat_ofmap_shape.c = mat_ifmap_shape.c;
  mat_ofmap_shape.h = mat_kernel_shape.h;
  mat_ofmap_shape.w = mat_ifmap_shape.w;

  // Initialize ofmap (GEMM form) with 0 values
  CALL_FUNC(
    initTensor3d(mat_ofmap_cpu, mat_ofmap_shape, 0),
    nullptr);
  CALL_FUNC(
    initTensor3d(mat_ofmap_acc, mat_ofmap_shape, 0),
    nullptr);

  // Pad operand (GEMM form) tensors
  CALL_FUNC(
    cpu_conv2d_mapper.padInputTensor(
      mat_ifmap, mat_kernel, pad_mat_ifmap, pad_mat_kernel),
    nullptr);
  CALL_FUNC(
    cpu_conv2d_mapper.padOutputTensor(
      pad_mat_ifmap, pad_mat_kernel, mat_ofmap_cpu, pad_mat_ofmap_cpu),
    nullptr);
  CALL_FUNC(
    cpu_conv2d_mapper.padOutputTensor(
      pad_mat_ifmap, pad_mat_kernel, mat_ofmap_acc, pad_mat_ofmap_acc),
    nullptr);

  // Get padded operand (GEMM form) shapes
  // Inputs
  Tensor3dShape pad_mat_ifmap_shape, pad_mat_kernel_shape, pad_mat_ofmap_shape;
  CALL_FUNC(
    cpu_conv2d_mapper.getTensor3dShape(pad_mat_ifmap),
    &pad_mat_ifmap_shape);
  CALL_FUNC(
    cpu_conv2d_mapper.getTensor3dShape(pad_mat_kernel),
    &pad_mat_kernel_shape);
  // Output
  CALL_FUNC(
    cpu_conv2d_mapper.getTensor3dShape(pad_mat_ofmap_acc),
    &pad_mat_ofmap_shape);

  // Validate input and output matrices
  // Need to check both original and padded matrix shapes.
  // Original shapes checking ensures the actual workload dimensions are valid.
  // While padded shapes checking ensures the correctness of the padding.
  CALL_FUNC(
    checkConv2dGemmOps(mat_kernel_shape, mat_ifmap_shape, mat_ofmap_shape),
    nullptr);
  CALL_FUNC(
    checkConv2dGemmOps(pad_mat_kernel_shape, pad_mat_ifmap_shape,
      pad_mat_ofmap_shape),
    nullptr);

  // Allocate memory for operand matrices
  OpDtype *pad_mat_ifmap_buff = (OpDtype *) staticAlloc(
    pad_mat_ifmap_shape.c * pad_mat_ifmap_shape.h * pad_mat_ifmap_shape.w *
      sizeof(OpDtype));
  OpDtype *pad_mat_kernel_buff = (OpDtype *) staticAlloc(
    pad_mat_kernel_shape.c * pad_mat_kernel_shape.h * pad_mat_kernel_shape.w
      * sizeof(OpDtype));
  OpDtype *pad_mat_ofmap_acc_buff = (OpDtype *) staticAlloc(
    pad_mat_ofmap_shape.c * pad_mat_ofmap_shape.h * pad_mat_ofmap_shape.w *
      sizeof(OpDtype));

  // Copy operand matrices to flat buffers for accelerator input
  CALL_FUNC(
    tensor3dToBuffer(pad_mat_ifmap, pad_mat_ifmap_buff, pad_mat_ifmap_shape),
    nullptr);
  CALL_FUNC(
    tensor3dToBuffer(pad_mat_kernel, pad_mat_kernel_buff,
      pad_mat_kernel_shape), nullptr);

  // Perform convolution 2D on CPU for baseline output
  auto start_sw = GET_TICKS;
  baseConv2dGemm(
    pad_mat_ifmap, pad_mat_kernel, pad_mat_ofmap_cpu,
    pad_mat_ifmap_shape, pad_mat_kernel_shape, pad_mat_ofmap_shape);
  auto sw_time = GET_ELAPS(start_sw, GET_TICKS);

  // Call HyperCube accelerator for matrix multiplication
  auto hw_start = GET_TICKS;
  callHyperCubeAcc(
    pad_mat_ifmap_buff, pad_mat_kernel_buff, pad_mat_ofmap_acc_buff,
    pad_mat_ifmap_shape, pad_mat_kernel_shape, pad_mat_ofmap_shape,
    CONV_2D);
  auto hw_time = GET_ELAPS(hw_start, GET_TICKS);

  // Convert accelerator output from flat buffer to 2D matrix format
  CALL_FUNC(
    bufferToTensor3d(
      pad_mat_ofmap_acc_buff, pad_mat_ofmap_acc, pad_mat_ofmap_shape),
    nullptr);

  // Postprocess the output
  CALL_FUNC(
    cpu_conv2d_mapper.postprocessGemmOfmap(
      pad_mat_ofmap_cpu, ofmap_cpu, mat_ofmap_shape, ofmap_shape),
    nullptr);
  CALL_FUNC(
    cpu_conv2d_mapper.postprocessGemmOfmap(
      pad_mat_ofmap_acc, ofmap_acc, mat_ofmap_shape, ofmap_shape),
    nullptr);

  // Compare the output from HyperCube accelerator with CPU baseline output
  CALL_FUNC(
    compareTensors3d(ofmap_cpu, ofmap_acc),
  nullptr);

  // Print operand tensors if enabled
  if (print_matrices)
  {
    // Ifmap
    Tensor3dShape pad_ifmap_shape;
    pad_ifmap_shape.c = pad_ifmap.size();
    pad_ifmap_shape.h = pad_ifmap[0].size();
    pad_ifmap_shape.w = pad_ifmap[0][0].size();
    printf("Ifmap tensor (%d, %d, %d):\n",
      pad_ifmap_shape.c, pad_ifmap_shape.h, pad_ifmap_shape.w);
    printTensor3d(pad_ifmap, pad_ifmap_shape);
    printf("\n");
    // Kernel
    printf("Kernel tensor (%d, %d, %d, %d):\n",
      kernel_shape.oc, kernel_shape.ic, kernel_shape.h, kernel_shape.w);
    printTensor4d(kernel, kernel_shape);
    printf("\n");
    // Ofmap - CPU
    printf("Ofmap tensor - CPU (%d, %d, %d):\n",
      ofmap_shape.c, ofmap_shape.h, ofmap_shape.w);
    printTensor3d(ofmap_cpu, ofmap_shape);
    printf("\n");
    // Ofmap - Accelerator
    printf("Ofmap tensor - Accelerator (%d, %d, %d):\n",
      ofmap_shape.c, ofmap_shape.h, ofmap_shape.w);
    printTensor3d(ofmap_acc, ofmap_shape);
    printf("\n");
    // FIXME: Debug print
    printf("Ifmap matrix (%d, %d, %d):\n",
      pad_mat_ifmap_shape.c, pad_mat_ifmap_shape.h, pad_mat_ifmap_shape.w);
    printf("Kernel matrix (%d, %d, %d):\n",
      pad_mat_kernel_shape.c, pad_mat_kernel_shape.h, pad_mat_kernel_shape.w);
    printf("Ofmap matrix - CPU (%d, %d, %d):\n",
      pad_mat_ofmap_shape.c, pad_mat_ofmap_shape.h, pad_mat_ofmap_shape.w);
    printf("Ofmap matrix - Accelerator (%d, %d, %d):\n",
      pad_mat_ofmap_shape.c, pad_mat_ofmap_shape.h, pad_mat_ofmap_shape.w);
  }

  // Free allocated buffers
  staticFree(pad_mat_ifmap_buff);
  staticFree(pad_mat_kernel_buff);
  staticFree(pad_mat_ofmap_acc_buff);

  // Print the execution times for CPU and accelerator
  printf("[Conv2d GEMM] CPU Time: %lu us\n", sw_time);
  printf("[Conv2d GEMM] Accelerator Time: %lu us\n", hw_time);

  // Return status (true if outputs match, false otherwise)
  return Result<>::Ok();
}

/****************** Convolution 2D Function Implementation *****************/
Result<>
compConv2dAcc(
  Tensor3dShape ifmap_shape,
  Tensor4dShape kernel_shape,
  int stride,
  int padding,
  std::tuple<int, int, int> cube_shape,
  std::string cube_op_mode,
  std::string tiling_scheme,
  bool print_matrices=false)
{
  // Declare operand tensors
  // Original operand tensors
  Tensor3d ifmap;
  Tensor4d kernel;
  Tensor3d ofmap_cpu;
  Tensor3d ofmap_acc;
  // Padded operand tensors
  Tensor3d pad_ifmap;

  // Declare matrices for conv2d input and output
  // Original matrices
  Tensor3d mat_ifmap;
  Tensor3d mat_kernel;
  Tensor3d mat_ofmap_acc;
  // Padded matrices
  Tensor3d pad_mat_ifmap;
  Tensor3d pad_mat_kernel;
  Tensor3d pad_mat_ofmap_acc;

  // Initialize input tensors with random values
  CALL_FUNC(
    initRandTensor3d(ifmap, ifmap_shape),
    nullptr);
  CALL_FUNC(
    initRandTensor4d(kernel, kernel_shape),
    nullptr);

  // Initialize cpu conv2d mapper
  CpuConv2dMapper cpu_conv2d_mapper(
     cube_shape, cube_op_mode, tiling_scheme, stride, padding);

  // Pad ifmap tensor
  CALL_FUNC(
    cpu_conv2d_mapper.padConv2dIfmap(ifmap, pad_ifmap),
    nullptr);

  // Get padded ifmap and ofmap shape
  Tensor3dShape pad_ifmap_shape, ofmap_shape;
  // Padded ifmap
  CALL_FUNC(
    cpu_conv2d_mapper.getTensor3dShape(pad_ifmap),
    &pad_ifmap_shape);
  // Ofmap
  ofmap_shape.c = kernel_shape.oc;
  ofmap_shape.h = ((pad_ifmap_shape.h - kernel_shape.h + stride) / stride);
  ofmap_shape.w = ((pad_ifmap_shape.w - kernel_shape.w + stride) / stride);

  // Initialize ofmap tensors with 0 values
  CALL_FUNC(
    initTensor3d(ofmap_cpu, ofmap_shape, 0),
    nullptr);
  CALL_FUNC(
    initTensor3d(ofmap_acc, ofmap_shape, 0),
    nullptr);

  // Convert conv2d ifmap and kernel tensors to GEMM form
  CALL_FUNC(
    cpu_conv2d_mapper.conv2dInputToMat(
      pad_ifmap, kernel, mat_ifmap, mat_kernel),
    nullptr);

  // Get original operand (GEMM form) shapes
  // Inputs
  Tensor3dShape mat_ifmap_shape, mat_kernel_shape, mat_ofmap_shape;
  CALL_FUNC(
    cpu_conv2d_mapper.getTensor3dShape(mat_ifmap),
    &mat_ifmap_shape);
  CALL_FUNC(
    cpu_conv2d_mapper.getTensor3dShape(mat_kernel),
    &mat_kernel_shape);
  // Output
  mat_ofmap_shape.c = mat_ifmap_shape.c;
  mat_ofmap_shape.h = mat_kernel_shape.h;
  mat_ofmap_shape.w = mat_ifmap_shape.w;

  // Initialize ofmap (GEMM form) with 0 values
  CALL_FUNC(
    initTensor3d(mat_ofmap_acc, mat_ofmap_shape, 0),
    nullptr);

  // Pad operand (GEMM form) tensors
  CALL_FUNC(
    cpu_conv2d_mapper.padInputTensor(
      mat_ifmap, mat_kernel, pad_mat_ifmap, pad_mat_kernel),
    nullptr);
  CALL_FUNC(
    cpu_conv2d_mapper.padOutputTensor(
      pad_mat_ifmap, pad_mat_kernel, mat_ofmap_acc, pad_mat_ofmap_acc),
    nullptr);

  // Get padded operand (GEMM form) shapes
  // Inputs
  Tensor3dShape pad_mat_ifmap_shape, pad_mat_kernel_shape, pad_mat_ofmap_shape;
  CALL_FUNC(
    cpu_conv2d_mapper.getTensor3dShape(pad_mat_ifmap),
    &pad_mat_ifmap_shape);
  CALL_FUNC(
    cpu_conv2d_mapper.getTensor3dShape(pad_mat_kernel),
    &pad_mat_kernel_shape);
  // Output
  CALL_FUNC(
    cpu_conv2d_mapper.getTensor3dShape(pad_mat_ofmap_acc),
    &pad_mat_ofmap_shape);

  // Validate input and output matrices
  // Need to check both original and padded matrix shapes.
  // Original shapes checking ensures the actual workload dimensions are valid.
  // While padded shapes checking ensures the correctness of the padding.
  CALL_FUNC(
    checkConv2dGemmOps(mat_kernel_shape, mat_ifmap_shape, mat_ofmap_shape),
    nullptr);
  CALL_FUNC(
    checkConv2dGemmOps(pad_mat_kernel_shape, pad_mat_ifmap_shape,
      pad_mat_ofmap_shape),
    nullptr);

  // Allocate memory for operand matrices
  OpDtype *pad_mat_ifmap_buff = (OpDtype *) staticAlloc(
    pad_mat_ifmap_shape.c * pad_mat_ifmap_shape.h * pad_mat_ifmap_shape.w *
      sizeof(OpDtype));
  OpDtype *pad_mat_kernel_buff = (OpDtype *) staticAlloc(
    pad_mat_kernel_shape.c * pad_mat_kernel_shape.h * pad_mat_kernel_shape.w
      * sizeof(OpDtype));
  OpDtype *pad_mat_ofmap_acc_buff = (OpDtype *) staticAlloc(
    pad_mat_ofmap_shape.c * pad_mat_ofmap_shape.h * pad_mat_ofmap_shape.w *
      sizeof(OpDtype));

  // Copy operand matrices to flat buffers for accelerator input
  CALL_FUNC(
    tensor3dToBuffer(pad_mat_ifmap, pad_mat_ifmap_buff, pad_mat_ifmap_shape),
    nullptr);
  CALL_FUNC(
    tensor3dToBuffer(pad_mat_kernel, pad_mat_kernel_buff,
      pad_mat_kernel_shape), nullptr);

  // Perform convolution 2D on CPU for baseline output
  auto start_sw = GET_TICKS;
  baseConv2d(
    pad_ifmap, kernel, ofmap_cpu,
    pad_ifmap_shape, kernel_shape, ofmap_shape,
    stride);
  auto sw_time = GET_ELAPS(start_sw, GET_TICKS);

  // Call HyperCube accelerator for matrix multiplication
  auto hw_start = GET_TICKS;
  callHyperCubeAcc(
    pad_mat_ifmap_buff, pad_mat_kernel_buff, pad_mat_ofmap_acc_buff,
    pad_mat_ifmap_shape, pad_mat_kernel_shape, pad_mat_ofmap_shape,
    CONV_2D);
  auto hw_time = GET_ELAPS(hw_start, GET_TICKS);

  // Convert accelerator output from flat buffer to 2D matrix format
  CALL_FUNC(
    bufferToTensor3d(
      pad_mat_ofmap_acc_buff, pad_mat_ofmap_acc, pad_mat_ofmap_shape),
    nullptr);


  // Postprocess the output
  CALL_FUNC(
    cpu_conv2d_mapper.postprocessGemmOfmap(
      pad_mat_ofmap_acc, ofmap_acc, mat_ofmap_shape, ofmap_shape),
    nullptr);

  // Compare the output from HyperCube accelerator with CPU baseline output
  CALL_FUNC(
    compareTensors3d(ofmap_cpu, ofmap_acc),
  nullptr);

  // Print operand tensors if enabled
  if (print_matrices)
  {
    // Ifmap
    Tensor3dShape pad_ifmap_shape;
    pad_ifmap_shape.c = pad_ifmap.size();
    pad_ifmap_shape.h = pad_ifmap[0].size();
    pad_ifmap_shape.w = pad_ifmap[0][0].size();
    printf("Ifmap tensor (%d, %d, %d):\n",
      pad_ifmap_shape.c, pad_ifmap_shape.h, pad_ifmap_shape.w);
    printTensor3d(pad_ifmap, pad_ifmap_shape);
    printf("\n");
    // Kernel
    printf("Kernel tensor (%d, %d, %d, %d):\n",
      kernel_shape.oc, kernel_shape.ic, kernel_shape.h, kernel_shape.w);
    printTensor4d(kernel, kernel_shape);
    printf("\n");
    // Ofmap - CPU
    printf("Ofmap tensor - CPU (%d, %d, %d):\n",
      ofmap_shape.c, ofmap_shape.h, ofmap_shape.w);
    printTensor3d(ofmap_cpu, ofmap_shape);
    printf("\n");
    // Ofmap - Accelerator
    printf("Ofmap tensor - Accelerator (%d, %d, %d):\n",
      ofmap_shape.c, ofmap_shape.h, ofmap_shape.w);
    printTensor3d(ofmap_acc, ofmap_shape);
    printf("\n");
  }

  // Free allocated buffers
  staticFree(pad_mat_ifmap_buff);
  staticFree(pad_mat_kernel_buff);
  staticFree(pad_mat_ofmap_acc_buff);

  // Print the execution times for CPU and accelerator
  printf("[Conv2d] CPU Time: %lu us\n", sw_time);
  printf("[Conv2d] Accelerator Time: %lu us\n", hw_time);

  // Return status (true if outputs match, false otherwise)
  return Result<>::Ok();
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
  std::string tiling_scheme = cli_args.tiling_scheme;

  // Configure workloads
  // Matrix multiplication workloads
  Matrix2dShape mat_a_shape = {10, 12};
  Matrix2dShape mat_b_shape = {12, 14};
  // Convolution 2D workloads
  // Tensor3dShape ifmap_shape = {17, 19, 19};
  // Tensor4dShape kernel_shape = {3, 17, 3, 3};
  Tensor3dShape ifmap_shape = {3, 5, 5};
  Tensor4dShape kernel_shape = {2, 3, 3, 3};
  int stride = 2;
  int padding = 3;

  // Run test suite for HyperCube accelerator
  bool debug_print = false;
  printf("\n======================= Test Results =========================\n");
  // Print HyperCube configuration
  printf("HyperCube configuration: \n");
  printf("  - Shape: (%d,%d,%d)\n  - Op mode: %s\n  - Tiling : %s\n\n",
    std::get<0>(cube_shape), std::get<1>(cube_shape), std::get<2>(cube_shape),
    cube_op_mode.c_str(), tiling_scheme.c_str());

  // Matrix multiplication test
  Result<> matmul_res = compMatmul(
    mat_a_shape, mat_b_shape,
    cube_shape, cube_op_mode, tiling_scheme,
    debug_print);
  bool matmul_status = matmul_res.ok;
  printf("Matrix multiplication test: \n");
  printf("  - Workload: C = A(%u,%u) x B(%u,%u)\n",
    mat_a_shape.h, mat_a_shape.w, mat_b_shape.h, mat_b_shape.w);
  printf("  - Status  : %s\n\n", matmul_status ? "PASS" : "FAIL");

  // Matrix multiplication with accumulation test
  Result<> matmul_acc_res = compMatmulAcc(
    mat_a_shape, mat_b_shape,
    cube_shape, cube_op_mode, tiling_scheme,
    debug_print);
  bool matmul_acc_status = matmul_acc_res.ok;
  printf("Matrix multiplication with accumulation test: \n");
  printf("  - Workload: C += A(%u,%u) x B(%u,%u)\n",
    mat_a_shape.h, mat_a_shape.w, mat_b_shape.h, mat_b_shape.w);
  printf("  - Status  : %s\n\n", matmul_acc_status ? "PASS" : "FAIL");

  // Convolution 2D test
  Result<> conv2d_res = compConv2dAcc(
    ifmap_shape, kernel_shape, stride, padding,
    cube_shape, cube_op_mode, tiling_scheme,
    debug_print);
  bool conv2d_status = conv2d_res.ok;
  printf("Convolution 2D test: \n");
  printf("  - Workload: ifmap(%u,%u,%u), kernel(%u,%u,%u,%u)\n",
    ifmap_shape.c, ifmap_shape.h, ifmap_shape.w,
      kernel_shape.oc, kernel_shape.ic, kernel_shape.h, kernel_shape.w);
  printf("              stride=%d, padding=%d\n", stride, padding);
  printf("  - Status  : %s\n\n", conv2d_status ? "PASS" : "FAIL");

  // Convolution 2D (GEMM) test
  Result<> conv2d_gemm_res = compConv2dGemmAcc(
    ifmap_shape, kernel_shape, stride, padding,
    cube_shape, cube_op_mode, tiling_scheme,
    debug_print);
  bool conv2d_gemm_status = conv2d_gemm_res.ok;
  printf("Convolution 2D (GEMM) test: \n");
  printf("  - Workload: ifmap(%u,%u,%u), kernel(%u,%u,%u,%u)\n",
    ifmap_shape.c, ifmap_shape.h, ifmap_shape.w,
      kernel_shape.oc, kernel_shape.ic, kernel_shape.h, kernel_shape.w);
  printf("              stride=%d, padding=%d\n", stride, padding);
  printf("  - Status  : %s\n", conv2d_gemm_status ? "PASS" : "FAIL");
  printf("==============================================================\n");
  printf("\n");

  return 0;
}
