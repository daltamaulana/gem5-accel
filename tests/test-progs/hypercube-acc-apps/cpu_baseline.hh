/***************************************************************************/
/*                           Baseline Header File                          */
/***************************************************************************/
/* Description:
/* - This header file contains declaration of the baseline functions
/*   for the matrix multiplication, 2D convolution, and 2D depthwise
/*   convolution operations used as reference for the HyperCube accelerator.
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

#ifndef __CPU_BASELINE_H__
#define __CPU_BASELINE_H__

/**************************** Include Libraries ****************************/
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <tuple>
#include <vector>

#include "cpu_types.hh"
#include "cpu_util.hh"

/************************** Function Declarations **************************/
/**
  * Validates the input and output matrices for matrix multiplication
  * operations. This function checks for null or empty matrices, as well as
  * shape compatibility for matrix multiplication.
  * @param mat_a_shape Shape of input matrix A.
  * @param mat_b_shape Shape of input matrix B.
  * @param mat_out_shape Shape of output matrix.
  */
Result<>
checkMatmulOps(
  Matrix2dShape mat_a_shape,
  Matrix2dShape mat_b_shape,
  Matrix2dShape mat_out_shape);

/**
  * Validates the input and output tensors for GEMM operations.
  * operations. This function checks for null or empty tensors, as well as
  * shape compatibility for matrix multiplication.
  * @param mat_a_shape Shape of input matrix A.
  * @param mat_b_shape Shape of input matrix B.
  * @param mat_out_shape Shape of output matrix.
  */
Result<>
checkTensorGemmOps(
  Tensor3dShape mat_a_shape,
  Tensor3dShape mat_b_shape,
  Tensor3dShape mat_out_shape);

/**
  * Computes matrix multiplication of mat_a and mat_b, storing the result
  * in mat_out. This function assumes the input and output matrices are
  * already initialized and validated.
  * @param mat_a Input matrix A.
  * @param mat_b Input matrix B.
  * @param mat_out Output matrix.
  * @param mat_a_shape Shape of input matrix A.
  * @param mat_b_shape Shape of input matrix B.
  * @param mat_out_shape Shape of output matrix.
  */
void
baseMatmul(
  const Matrix2d &mat_a,
  const Matrix2d &mat_b,
  Matrix2d &mat_out,
  Matrix2dShape mat_a_shape,
  Matrix2dShape mat_b_shape,
  Matrix2dShape mat_out_shape);

/**
  * Computes matrix multiplication of mat_a and mat_b, after that accumulates
  * the result in mat_out. This function assumes the input and output matrices
  * are already initialized and validated.
  * @param mat_a Input matrix A.
  * @param mat_b Input matrix B.
  * @param mat_out Output matrix.
  * @param mat_a_shape Shape of input matrix A.
  * @param mat_b_shape Shape of input matrix B.
  * @param mat_out_shape Shape of output matrix.
  */
void
baseMatmulAcc(
  const Matrix2d &mat_a,
  const Matrix2d &mat_b,
  Matrix2d &mat_out,
  Matrix2dShape mat_a_shape,
  Matrix2dShape mat_b_shape,
  Matrix2dShape mat_out_shape);

/**
  * Computes 2D convolution of ifmap and kernel, storing the result in ofmap.
  * This function assumes the convolution is computed using the direct
  * convolution approach and also assumes the input and output tensors are
  * already initialized and validated.
  * @param ifmap Ifmap in tensor form.
  * @param kernel Kernel in tensor form.
  * @param ofmap Ofmap in tensor form.
  * @param ifmap_shape Shape of ifmap tensor.
  * @param kernel_shape Shape of kernel tensor.
  * @param ofmap_shape Shape of ofmap tensor.
  * @param stride Stride for convolution.
  */
void
baseConv2d(
  const Tensor3d &ifmap,
  const Tensor4d &kernel,
  Tensor3d &ofmap,
  Tensor3dShape ifmap_shape,
  Tensor4dShape kernel_shape,
  Tensor3dShape ofmap_shape,
  int stride = 1);

/**
  * Validates the input and output tensors for 2D convolution operations based
  * on the GEMM approach. This function checks for null or empty tensors,
  * as well as shape compatibility.
  * @param mat_ifmap_shape Shape of ifmap tensor.
  * @param mat_kernel_shape Shape of kernel tensor.
  * @param mat_ofmap_shape Shape of ofmap tensor.
  */
Result<>
checkConv2dGemmOps(
  Tensor3dShape mat_ifmap_shape,
  Tensor3dShape mat_kernel_shape,
  Tensor3dShape mat_ofmap_shape);

/**
  * Computes 2D convolution of ifmap and kernel, storing the result in ofmap.
  * This computation assumes the convolution is implemented using the im2col
  * and gemm approach. The matrix multiplication is performed with mat_kernel
  * as the first operand and mat_ifmap as the second operand. This function
  * also assumes the input and output tensors are already initialized and
  * validated.
  * @param mat_ifmap Ifmap in matrix form (second matrix).
  * @param mat_kernel Kernel in matrix form (first matrix).
  * @param mat_ofmap Ofmap in matrix form.
  * @param mat_ifmap_shape Shape of ifmap matrix.
  * @param mat_kernel_shape Shape of kernel matrix.
  * @param mat_ofmap_shape Shape of ofmap matrix.
  */
void
baseConv2dGemm(
  const Tensor3d &mat_ifmap,
  const Tensor3d &mat_kernel,
  Tensor3d &mat_ofmap,
  Tensor3dShape mat_ifmap_shape,
  Tensor3dShape mat_kernel_shape,
  Tensor3dShape mat_ofmap_shape);

#endif // __CPU_BASELINE_H__
