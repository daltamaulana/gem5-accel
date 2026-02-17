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

/********************** Matrix Multiplication Function *********************/
void baseMatmul(
  const std::vector<std::vector<float>> &mat_a,
  const std::vector<std::vector<float>> &mat_b,
  std::vector<std::vector<float>> &mat_out)
{
  // Get matrix dimensions
  int mat_a_h = mat_a.size();
  int mat_a_w = mat_a[0].size();
  int mat_b_h = mat_b.size();
  int mat_b_w = mat_b[0].size();
  int out_h = mat_out.size();
  int out_w = mat_out[0].size();

  // Validate input matrices
  if (mat_a.empty() || mat_b.empty() || (mat_a_w != mat_b_h))
  {
    throw std::invalid_argument("Incompatible matrix dimensions!\n");
  }
  // Validate output matrix
  if ((mat_out.size() != mat_a_h) || (mat_out[0].size() != mat_b_w))
  {
    throw std::invalid_argument(
      "Output matrix dimensions do not match expected size!\n");
  }

  // Perform matrix multiplication
  for (int h = 0; h < out_h; h++)
  {
    for (int w = 0; w < out_w; w++)
    {
      float sum = 0.0f;
      for (int k = 0; k < mat_a_w; k++)
      {
        sum += mat_a[h][k] * mat_b[k][w];
      }
      mat_out[h][w] = sum;
    }
  }
}

/************* Matrix Multiplication With Accumulation Function ************/
void baseMatmulAcc(
  const std::vector<std::vector<float>> &mat_a,
  const std::vector<std::vector<float>> &mat_b,
  std::vector<std::vector<float>> &mat_out)
{
  // Get matrix dimensions
  int mat_a_h = mat_a.size();
  int mat_a_w = mat_a[0].size();
  int mat_b_h = mat_b.size();
  int mat_b_w = mat_b[0].size();
  int out_h = mat_out.size();
  int out_w = mat_out[0].size();

  // Validate input matrices
  if (mat_a.empty() || mat_b.empty() || mat_a_w != mat_b_h)
  {
    throw std::invalid_argument("Incompatible matrix dimensions!\n");
  }
  // Validate output matrix
  if ((mat_out.size() != mat_a_h) || (mat_out[0].size() != mat_b_w))
  {
    throw std::invalid_argument(
      "Output matrix dimensions do not match expected size!\n");
  }

  // Perform matrix multiplication with accumulation
  for (int h = 0; h < out_h; h++)
  {
    for (int w = 0; w < out_w; w++)
    {
      float sum = 0;
      for (int k = 0; k < mat_a_w; k++)
      {
        sum += mat_a[h][k] * mat_b[k][w];
      }
      mat_out[h][w] += sum;
    }
  }
}
