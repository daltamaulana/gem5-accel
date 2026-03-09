/***************************************************************************/
/*                     CPU Baseline Implementation File                    */
/***************************************************************************/
/* Description:
/* - This file contains implementation of the baseline functions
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

/**************************** Include Libraries ****************************/
#include "cpu_baseline.hh"
#include "cpu_util.hh"

/************** Check Matrix Multiplication Operands Function **************/
Result<>
checkMatmulOps(
  Matrix2dShape mat_a_shape,
  Matrix2dShape mat_b_shape,
  Matrix2dShape mat_out_shape)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Check for null or empty matrices
  // Matrix A
  if ((mat_a_shape.h == 0) || (mat_a_shape.w == 0))
  {

    err_msg = "[" + func_name + "] Input matrix A is null or empty!\n";
    return Result<>::Err(err_msg);
  }
  // Matrix B
  if ((mat_b_shape.h == 0) || (mat_b_shape.w == 0))
  {
    err_msg = "[" + func_name + "] Input matrix B is null or empty!\n";
    return Result<>::Err(err_msg);
  }
  // Output matrix
  if ((mat_out_shape.h == 0) || (mat_out_shape.w == 0))
  {
    err_msg = "[" + func_name + "] Output matrix is null or empty!\n";
    return Result<>::Err(err_msg);
  }

  // Check for shape compatibility for matrix multiplication
  // Input shape
  if (mat_a_shape.w != mat_b_shape.h)
  {
    err_msg = "[" + func_name + "] Incompatible matrix dimensions" +
      " for matrix multiplication!\n";
    return Result<>::Err(err_msg);
  }
  // Output shape
  if ((mat_out_shape.h != mat_a_shape.h) ||
      (mat_out_shape.w != mat_b_shape.w))
  {
    err_msg = "[" + func_name + "] Output matrix dimensions do not match" +
      " expected size!\n";
    return Result<>::Err(err_msg);
  }

  // If all checks pass, return true
  return Result<>::Ok();
}

/********************** Matrix Multiplication Function *********************/
void baseMatmul(
  const Matrix2d &mat_a,
  const Matrix2d &mat_b,
  Matrix2d &mat_out,
  Matrix2dShape mat_a_shape,
  Matrix2dShape mat_b_shape,
  Matrix2dShape mat_out_shape)
{
  // Perform matrix multiplication
  for (int h = 0; h < mat_out_shape.h; h++)
  {
    for (int w = 0; w < mat_out_shape.w; w++)
    {
      float sum = 0;
      for (int k = 0; k < mat_a_shape.w; k++)
      {
        sum += mat_a[h][k] * mat_b[k][w];
      }
      mat_out[h][w] = sum;
    }
  }
}

/************* Matrix Multiplication With Accumulation Function ************/
void baseMatmulAcc(
  const Matrix2d &mat_a,
  const Matrix2d &mat_b,
  Matrix2d &mat_out,
  Matrix2dShape mat_a_shape,
  Matrix2dShape mat_b_shape,
  Matrix2dShape mat_out_shape)
{
  // Perform matrix multiplication with accumulation
  for (int h = 0; h < mat_out_shape.h; h++)
  {
    for (int w = 0; w < mat_out_shape.w; w++)
    {
      float sum = 0;
      for (int k = 0; k < mat_a_shape.w; k++)
      {
        sum += mat_a[h][k] * mat_b[k][w];
      }
      mat_out[h][w] += sum;
    }
  }
}

/************************* 2D Convolution Function *************************/
// void
// baseConv2d(
//   const Tensor3d &ifmap,
//   const Tensor4d &kernel,
//   Tensor3d &ofmap,
//   int stride = 1)
// {

// }

/************* Check 2D Convolution With GEMM Operands Function ************/
Result<>
checkConv2dGemmOps(
  Tensor3dShape mat_ifmap_shape,
  Tensor3dShape mat_kernel_shape,
  Tensor3dShape mat_ofmap_shape)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Check for null or empty matrices
  // Matrix ifmap
  if ((mat_ifmap_shape.c == 0) || (mat_ifmap_shape.h == 0) ||
      (mat_ifmap_shape.w == 0))
  {
    err_msg = "[" + func_name + "] Input matrix ifmap is null or empty!\n";
    return Result<>::Err(err_msg);
  }
  // Matrix kernel
  if ((mat_kernel_shape.c == 0) || (mat_kernel_shape.h == 0) ||
      (mat_kernel_shape.w == 0))
  {
    err_msg = "[" + func_name + "] Input matrix kernel is null or empty!\n";
    return Result<>::Err(err_msg);
  }
  // Output matrix
  if ((mat_ofmap_shape.c == 0) || (mat_ofmap_shape.h == 0) ||
      (mat_ofmap_shape.w == 0))
  {
    err_msg = "[" + func_name + "] Output matrix is null or empty!\n";
    return Result<>::Err(err_msg);
  }

  // Check for shape compatibility for matrix multiplication
  // Input shape
  if ((mat_ifmap_shape.c != mat_kernel_shape.c) ||
      (mat_ifmap_shape.w != mat_kernel_shape.h))
  {
    err_msg = "[" + func_name + "] Incompatible matrix dimensions" +
      " for matrix multiplication!\n";
    return Result<>::Err(err_msg);
  }
  // Output shape
  if ((mat_ofmap_shape.h != mat_ifmap_shape.h) ||
      (mat_ofmap_shape.w != mat_kernel_shape.w))
  {
    err_msg = "[" + func_name + "] Output matrix dimensions do not match" +
      " expected size!\n";
    return Result<>::Err(err_msg);
  }

  // If all checks pass, return true
  return Result<>::Ok();
}

/******************** 2D Convolution With GEMM Function ********************/
void
baseConv2dGemm(
  const Tensor3d &mat_ifmap,
  const Tensor3d &mat_kernel,
  Tensor3d &mat_ofmap,
  Tensor3dShape mat_ifmap_shape,
  Tensor3dShape mat_kernel_shape,
  Tensor3dShape mat_ofmap_shape)
{
  // Perform matrix multiplication per channel between kernel and ifmap
  for (int c = 0; c < mat_ofmap_shape.c; c++)
  {
    // Declare temporary matrix to hold output channel
    Matrix2d mat_ofmap_channel;

    // Perform matrix multiplication with accumulation
    for (int h = 0; h < mat_ofmap_shape.h; h++)
    {
      for (int w = 0; w < mat_ofmap_shape.w; w++)
      {
        float sum = 0;
        for (int k = 0; k < mat_kernel_shape.w; k++)
        {
          sum += mat_kernel[c][h][k] * mat_ifmap[c][k][w];
        }
        mat_ofmap_channel[h][w] += sum;
      }
    }

    // Store output channel in output tensor
    mat_ofmap.push_back(mat_ofmap_channel);
  }
}
