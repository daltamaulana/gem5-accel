/***************************************************************************/
/*                     Utility Functions Implementation                    */
/***************************************************************************/
/* Description:
/* - This file contains implementation of the helper / utility functions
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

/**************************** Include Libraries ****************************/
#include "cpu_util.hh"

/************************ Buffer To Matrix Function ************************/
std::vector<std::vector<float>>
bufferToMatrix(const float *buff_1d, int mat_h, int mat_w)
{
  // Validate input pointer
  if (!buff_1d)
  {
    throw std::invalid_argument("Input buffer pointer is null!\n");
  }

  // Prepare 2D matrix container
  std::vector<std::vector<float>> mat_2d;
  // Resize the first dimension to the matrix height
  mat_2d.resize(mat_h);

  // Convert row-major flat matrix to 2D matrix
  for (int h = 0; h < mat_h; h++)
  {
    // Resize the second dimension to the matrix width
    mat_2d[h].resize(mat_w);
    // Populate the 2D matrix with values from the flat buffer
    for (int w = 0; w < mat_w; w++)
    {
      mat_2d[h][w] = buff_1d[(h * mat_w) + w];
    }
  }

  // Return converted 2D matrix
  return mat_2d;
}

/************************ Matrix To Buffer Function ************************/
void
matrixToBuffer(
  const std::vector<std::vector<float>> &mat_2d,
  float *buff_1d,
  int mat_h,
  int mat_w)
{
  // Validate output pointer
  if (!buff_1d)
  {
    throw std::invalid_argument("Output buffer pointer is null!\n");
  }

  // Validate matrix height dimension
  if (mat_2d.size() != mat_h)
  {
    throw std::invalid_argument("Output matrix height mismatch!\n");
  }

  // Convert 2D matrix to row-major flat matrix
  for (int h = 0; h < mat_h; h++)
  {
    // Validate matrix width dimension
    if (mat_2d[h].size() != mat_w)
    {
      throw std::invalid_argument(
        "Output matrix width mismatch in row " + std::to_string(h) + "!\n");
    }
    // Populate the flat buffer with values from the 2D matrix
    for (int w = 0; w < mat_w; w++)
    {
      buff_1d[(h * mat_w) + w] = mat_2d[h][w];
    }
  }
}

/******************** Initialize Random Matrix Function ********************/
void
initRandMatrix(
  std::vector<std::vector<float>> &mat,
  int mat_h,
  int mat_w,
  float min_val,
  float max_val)
{
  // Validate matrix dimensions
  if (mat_h <= 0 || mat_w <= 0)
  {
    throw std::invalid_argument(
      "Matrix dimensions must be greater than zero!\n");
  }

  // Validate value range
  if (min_val >= max_val)
  {
    throw std::invalid_argument(
      "Minimum value must be less than maximum value!\n");
  }

  // Resize the first dimension to the matrix height
  mat.resize(mat_h);
  for (int h = 0; h < mat_h; h++)
  {
    // Resize the second dimension to the matrix width
    mat[h].resize(mat_w);
    // Populate the matrix with random values in the specified range
    for (int w = 0; w < mat_w; w++)
    {
      // Generate random float
      float rand_val = min_val + (float) (rand() % (int)(max_val - min_val));
      mat[h][w] = rand_val;
    }
  }
}

/************************ Initialize Matrix Function ***********************/
void
initMatrix(
  std::vector<std::vector<float>> &mat,
  int mat_h,
  int mat_w,
  float init_val)
{
  // Validate matrix dimensions
  if (mat_h <= 0 || mat_w <= 0)
  {
    throw std::invalid_argument(
      "Matrix dimensions must be greater than zero!\n");
  }

  // Resize the first dimension to the matrix height
  mat.resize(mat_h);
  for (int h = 0; h < mat_h; h++)
  {
    // Resize the second dimension to the matrix width
    mat[h].resize(mat_w);
    // Populate the matrix with the specified initialization value
    for (int w = 0; w < mat_w; w++)
    {
      mat[h][w] = init_val;
    }
  }
}

/************************ Compare Matrices Function ************************/
bool
compareMatrices(
  const std::vector<std::vector<float>> &mat_a,
  const std::vector<std::vector<float>> &mat_b,
  float eps)
{
  // Validate matrix dimensions
  if ((mat_a.size() != mat_b.size()) || (mat_a[0].size() != mat_b[0].size()))
  {
    throw std::invalid_argument(
      "Matrix dimensions must match for comparison!\n");
  }

  // Compare matrices element-wise with given tolerance
  for (size_t i = 0; i < mat_a.size(); i++)
  {
    for (size_t j = 0; j < mat_a[0].size(); j++)
    {
      // If absolute difference exceeds epsilon, matrices are not equal
      // return false
      if (std::abs(mat_a[i][j] - mat_b[i][j]) > eps)
      {
        return false;
      }
    }
  }

  // Otherwise, matrices are equal within tolerance, return true
  return true;
}

/************************** Print Matrix Function **************************/
void
printMatrix2D(
  const std::vector<std::vector<float>> &mat,
  int mat_h,
  int mat_w)
{
  for (int h = 0; h < mat_h; h++)
  {
    std::cout << "[ ";
    for (int w = 0; w < mat_w; w++)
    {
      std::cout << mat[h][w] << " ";
    }
    std::cout << "]" << std::endl;
  }
}
