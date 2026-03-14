/***************************************************************************/
/*                      Utility Functions Header File                      */
/***************************************************************************/
/* Description:
/* - This header file contains declaration of the helper / utility functions
/*   used in the HyperCube accelerator test programs.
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

#ifndef CPU_UTIL_HH
#define CPU_UTIL_HH

/**************************** Include Libraries ****************************/
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "cpu_types.hh"

/************** General Macro And Helper Function Declarations *************/
// Macro to get current time in finest granularity for performance measurement
#define GET_TICKS std::chrono::high_resolution_clock::now()

// Macro to calculate elapsed time in microseconds between two time points
#define GET_ELAPS(A, B) std::chrono::duration_cast<std::chrono::nanoseconds> \
  (B - A).count() / 1000

// Macro used for every function calls which enables error handling
#define CALL_FUNC(expr, out_ptr) \
  do {                                                                        \
    auto _res = (expr);                                                       \
    if (!handleResult(std::move(_res), (out_ptr))) {                         \
      return {false, std::move(_res.msg), {}};                               \
    }                                                                         \
  } while (0)

/**
 * Helper function to handle Result<T> return type from functions.
 * This function checks if the result is an error and prints the error message
 * or if it is ok, it sets the output value to the output pointer.
 * @param r The Result<T> object returned from a function.
 * @param out Pointer to the output variable to be set if the result is ok.
 * @return True if the result is ok, false if it is an error.
 */
template <typename T> static bool
handleResult(Result<T>&& res, T* out)
{
  // Case 1: If the result is an error, print the error and return false
  if (!res.ok)
  {
    printf("Error: %s", res.msg.c_str());
    return false;
  }
  // If not an error and output pointer is provided, set the output value
  if (out)
  {
    *out = std::move(res.value);
  }
  // Return true if the result is ok
  return true;
}

/**
 * Helper function to handle Result<T> return type from functions.
 * This function checks if the result is an error and prints the error message
 * or if it is ok.
 * @param r The Result<T> object returned from a function.
 * @return True if the result is ok, false if it is an error.
 */
template <typename T> static bool
handleResult(Result<T>&& res, std::nullptr_t)
{
  // Case 1: If the result is an error, print the error and return false
  if (!res.ok)
  {
    printf("Error: %s", res.msg.c_str());
    return false;
  }
  // Return true if the result is ok
  return true;
}

/******************* Matrix Related Function Declarations ******************/
/**
 * Helper function to convert flat buffer (interface with memory) to
 * 2D matrix format (interface with compute cell)
 * @param buff_1d Pointer to the flat buffer.
 * @param mat_2d The 2D matrix to be populated with buffer values.
 * @param mat_shape Shape of the matrix.
 */
Result<>
bufferToMatrix2d(
  const OpDtype *buff_1d,
  Matrix2d &mat_2d,
  Matrix2dShape mat_shape);
/**
 * Helper function to convert 2D matrix (interface with compute cell)
 * to flat buffer format (interface with memory)
 * @param mat_2d The 2D matrix to be converted.
 * @param buff_1d Pointer to the output flat buffer.
 * @param mat_shape Shape of the matrix.
 * @return Flat 1D buffer.
 */
Result<>
matrix2dToBuffer(
  const Matrix2d &mat_2d,
  OpDtype *buff_1d,
  Matrix2dShape mat_shape);

/**
 * Initializes a random matrix of given dimensions with values in the
 * specified range.
 * @param mat Input matrix.
 * @param mat_shape Shape of the matrix.
 * @param min_val Minimum value for random initialization (inclusive).
 * @param max_val Maximum value for random initialization (exclusive).
 */
Result<>
initRandMatrix2d(
  Matrix2d &mat,
  Matrix2dShape mat_shape,
  float min_val = 0.0f,
  float max_val = 100.0f);

/**
 * Initializes a matrix of given dimensions with specified value.
 * @param mat Input matrix.
 * @param mat_shape Shape of the matrix.
 * @param init_val Value to initialize all elements with.
 */
Result<>
initMatrix2d(
  Matrix2d &mat,
  Matrix2dShape mat_shape,
  float init_val = 100.0f);

/**
 * Helper function to compare two matrices with a given tolerance
 * for floating-point comparison.
 * @param mat_a Pointer to the first flat buffer.
 * @param mat_b Pointer to the second flat buffer.
 * @param eps Epsilon value for tolerance in comparison.
 * @return True if matrices are equal within tolerance, false otherwise.
 */
Result<>
compareMatrices2d(
  const Matrix2d &mat_a,
  const Matrix2d &mat_b,
  float eps = 1e-5f);

/**
 * Helper function to print a 2D matrix to the console.
 * @param mat Input matrix.
 * @param mat_shape Shape of the matrix.
 */
void
printMatrix2d(
  const Matrix2d &mat,
  Matrix2dShape mat_shape);

/*************** Convolution 2D Related Function Declarations **************/
/**
 * Helper function to convert flat buffer (interface with memory) to
 * 3D tensor format (interface with compute cell)
 * @param buff_1d Pointer to the flat buffer.
 * @param tensor_3d The 3D tensor to be populated with buffer values.
 * @param tensor_shape Shape of the tensor.
 */
Result<>
bufferToTensor3d(
  const OpDtype *buff_1d,
  Tensor3d &tensor_3d,
  Tensor3dShape tensor_shape);

/**
 * Helper function to convert 3D tensor (interface with compute cell)
 * to flat buffer format (interface with memory)
 * @param tensor_3d The 3D tensor to be converted.
 * @param buff_1d Pointer to the output flat buffer.
 * @param tensor_shape Shape of the tensor.
 * @return Flat 1D buffer.
 */
Result<>
tensor3dToBuffer(
  const Tensor3d &tensor_3d,
  OpDtype *buff_1d,
  Tensor3dShape tensor_shape);

/**
 * Initializes a 3D tensor of given dimensions with specified value.
 * @param tensor_3d Input tensor.
 * @param tensor_shape Shape of the tensor.
 * @param init_val Value to initialize all elements with.
 */
Result<>
initTensor3d(
  Tensor3d &tensor_3d,
  Tensor3dShape tensor_shape,
  float init_val = 100.0f);

/**
 * Initializes a 3D tensor of given dimensions with random value.
 * @param tensor_3d Input tensor.
 * @param tensor_shape Shape of the tensor.
 * @param min_val Minimum value for random initialization (inclusive).
 * @param max_val Maximum value for random initialization (exclusive).
 */
Result<>
initRandTensor3d(
  Tensor3d &tensor_3d,
  Tensor3dShape tensor_shape,
  float min_val = 0.0f,
  float max_val = 100.0f);

/**
 * Initializes a 4D tensor of given dimensions with specified value.
 * @param tensor_4d Input tensor.
 * @param tensor_shape Shape of the tensor.
 * @param init_val Value to initialize all elements with.
 */
Result<>
initTensor4d(
  Tensor4d &tensor_4d,
  Tensor4dShape tensor_shape,
  float init_val = 100.0f);

/**
 * Initializes a 4D tensor of given dimensions with random value.
 * @param tensor_4d Input tensor.
 * @param tensor_shape Shape of the tensor.
 * @param min_val Minimum value for random initialization (inclusive).
 * @param max_val Maximum value for random initialization (exclusive).
 */
Result<>
initRandTensor4d(
  Tensor4d &tensor_4d,
  Tensor4dShape tensor_shape,
  float min_val = 0.0f,
  float max_val = 100.0f);

/**
 * Initializes a random ifmap of given dimensions with values in the
 * specified range.
 * @param ifmap Input ifmap.
 * @param ifmap_shape Shape of the ifmap.
 * @param min_val Minimum value for random initialization (inclusive).
 * @param max_val Maximum value for random initialization (exclusive).
 */
Result<>
initRandIfmap(
  Tensor3d &ifmap,
  Tensor3dShape ifmap_shape,
  float min_val = 0.0f,
  float max_val = 100.0f);

/**
 * Initializes an ifmap of given dimensions with specified value.
 * @param ifmap Input ifmap.
 * @param ifmap_shape Shape of the ifmap.
 * @param init_val Value to initialize all elements with.
 */
Result<>
initIfmap(
  Tensor3d &ifmap,
  Tensor3dShape ifmap_shape,
  float init_val = 100.0f);

/**
 * Initializes a random kernel of given dimensions with values in the
 * specified range.
 * @param kernel Input kernel.
 * @param kernel_shape Shape of the kernel.
 * @param min_val Minimum value for random initialization (inclusive).
 * @param max_val Maximum value for random initialization (exclusive).
 */
Result<>
initRandKernel(
  Tensor4d &kernel,
  Tensor4dShape kernel_shape,
  float min_val = 0.0f,
  float max_val = 100.0f);

/**
 * Initializes a kernel of given dimensions with specified value.
 * @param kernel Input kernel.
 * @param kernel_shape Shape of the kernel.
 * @param init_val Value to initialize all elements with.
 */
Result<>
initKernel(
  Tensor4d &kernel,
  Tensor4dShape kernel_shape,
  float init_val = 100.0f);

/**
 * Helper function to compare two tensors with a given tolerance
 * for floating-point comparison.
 * @param tensor_a Pointer to the first tensor.
 * @param tensor_b Pointer to the second tensor.
 * @param eps Epsilon value for tolerance in comparison.
 * @return True if tensors are equal within tolerance, false otherwise.
 */
Result<>
compareTensors3d(
  const Tensor3d &tensor_a,
  const Tensor3d &tensor_b,
  float eps = 1e-5f);

/**
 * Helper function to print a 3D tensor to the console.
 * @param tensor Input tensor.
 * @param tensor_shape Shape of the tensor.
 */
void
printTensor3d(
  const Tensor3d &tensor,
  Tensor3dShape tensor_shape);

/**
 * Helper function to print a 4D tensor to the console.
 * @param tensor Input tensor.
 * @param tensor_shape Shape of the tensor.
 */
void
printTensor4d(
  const Tensor4d &tensor,
  Tensor4dShape tensor_shape);

#endif // CPU_UTIL_HH
