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
#include <tuple>
#include <vector>

/************************** Function Declarations **************************/
/**
  * Computes matrix multiplication of mat_a and mat_b, storing the result
  * in mat_out.
  * @param mat_a Input matrix A.
  * @param mat_b Input matrix B.
  * @param mat_out Output matrix.
  */
void baseMatmul(
  const std::vector<std::vector<float>> &mat_a,
  const std::vector<std::vector<float>> &mat_b,
  std::vector<std::vector<float>> &mat_out);

/**
  * Computes matrix multiplication of mat_a and mat_b, after that accumulates
  * the result in mat_out.
  * @param mat_a Input matrix A.
  * @param mat_b Input matrix B.
  * @param mat_out Output matrix.
  */
void baseMatmulAcc(
  const std::vector<std::vector<float>> &mat_a,
  const std::vector<std::vector<float>> &mat_b,
  std::vector<std::vector<float>> &mat_out);

#endif // __CPU_BASELINE_H__
