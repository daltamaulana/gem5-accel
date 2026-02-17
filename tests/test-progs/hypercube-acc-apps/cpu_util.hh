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

#ifndef __CPU_UTIL_H__
#define __CPU_UTIL_H__

/**************************** Include Libraries ****************************/
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

/************************** Function Declarations **************************/
/**
 * Helper function to convert flat buffer (interface with memory) to
 * 2D matrix format (interface with compute cell)
 * @param buff_1d Pointer to the flat buffer.
 * @param mat_h Height of the matrix.
 * @param mat_w Width of the matrix.
 * @return The converted 2D matrix.
 */
std::vector<std::vector<float>>
bufferToMatrix(const float *buff_1d, int mat_h, int mat_w);

/**
 * Helper function to convert 2D matrix (interface with compute cell)
 * to flat buffer format (interface with memory)
 * @param mat_2d The 2D matrix to be converted.
 * @param buff_1d Pointer to the output flat buffer.
 * @param mat_h Height of the matrix.
 * @param mat_w Width of the matrix.
 * @return Flat 1D buffer.
 */
void
matrixToBuffer(
  const std::vector<std::vector<float>> &mat_2d,
  float *buff_1d,
  int mat_h,
  int mat_w);

/**
 * Initializes a random matrix of given dimensions with values in the
 * specified range.
 * @param mat Input matrix.
 * @param mat_h Height of the matrix.
 * @param mat_w Width of the matrix.
 * @param min_val Minimum value for random initialization (inclusive).
 * @param max_val Maximum value for random initialization (exclusive).
 */
void
initRandMatrix(
  std::vector<std::vector<float>> &mat,
  int mat_h,
  int mat_w,
  float min_val = 0.0f,
  float max_val = 100.0f);

/**
 * Initializes a matrix of given dimensions with specified value.
 * @param mat Input matrix.
 * @param mat_h Height of the matrix.
 * @param mat_w Width of the matrix.
 * @param init_val Value to initialize all elements with.
 */
void
initMatrix(
  std::vector<std::vector<float>> &mat,
  int mat_h,
  int mat_w,
  float init_val = 100.0f);

/**
 * Helper function to compare two matrices with a given tolerance
 * for floating-point comparison.
 * @param mat_a Pointer to the first flat buffer.
 * @param mat_b Pointer to the second flat buffer.
 * @param eps Epsilon value for tolerance in comparison.
 * @return True if matrices are equal within tolerance, false otherwise.
 */
bool
compareMatrices(
  const std::vector<std::vector<float>> &mat_a,
  const std::vector<std::vector<float>> &mat_b,
  float eps = 1e-5f);

/**
 * Helper function to print a 2D matrix to the console.
 * @param mat Input matrix.
 * @param mat_h Height of the matrix.
 * @param mat_w Width of the matrix.
 */
void
printMatrix2D(
  const std::vector<std::vector<float>> &mat,
  int mat_h,
  int mat_w);

#endif // __CPU_UTIL_H__
