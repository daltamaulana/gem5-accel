/***************************************************************************/
/*                   HyperCube Mapper Implementation File                  */
/***************************************************************************/
/* Description:                                                            */
/* - This file contains implementation of the HyperCube mapper classes,    */
/*   which are responsible for mapping arbitrary operations                */
/*   (matmul, conv2d, etc.) to the HyperCube accelerator's compute units.  */
/*                                                                         */
/* Project Details:                                                        */
/* - Institution : KAIST - SEED Lab                                        */
/* - Project     : HyperCube Gem5 Model                                    */
/* - Version     : 1.0.0                                                   */
/* - Python      : >= 3.9                                                  */
/* - Author      : Dalta Imam Maulana                                      */
/* - Created     : February 28, 2026                                       */
/*                                                                         */
/***************************************************************************/

/**************************** Include Libraries ****************************/
#include "hypercube_acc/hypercube_mapper.hh"

#include <cmath>

#include "base/logging.hh"

namespace gem5
{
  /********************* Find Closest Divisor Function *********************/
  int
  findClosestDivisor(int a, int b)
  {
    // Validate input values should be positive integers
    if (a <= 0 || b <= 0)
    {
      panic("findClosestDivisor received non-positive integer input!\n");
    }

    // Case 1: if a is less than b
    if (a <= b)
    {
      return a;
    }

    // Case 2: if a is greater than b
    int closest = b;
    while (closest > 0)
    {
      if (a % closest == 0)
      {
        return closest;
      }
      closest--;
    }

    // Otherwise, return 1 which divides all integers
    return 1;
  }

  /******************* Find Closest Divisor Pair Function ******************/
  std::tuple<int, int>
  findClosestDivisorPair(int a, int b, int c)
  {
    // Validate input values should be positive integers
    if (a <= 0 || b <= 0 || c <= 0)
    {
      panic("findClosestDivisorPair received non-positive integer input!\n");
    }

    // Declare local variables
    std::vector<std::tuple<int, int>> candidates;
    int max_divisor = int(sqrt(c));

    // Find all divisor pairs of c
    for (int d = 1; d <= max_divisor; d++)
    {
      if (c % d == 0)
      {
        int e = c / d;
        // Case 1: if d divides a and e divides b, add (d, e) to candidates
        if (a % d == 0 && b % e == 0)
        {
          candidates.emplace_back(d, e);
        }
        // Case 2: if e divides a and d divides b, add (e, d) to candidates
        if (a % e == 0 && b % d == 0)
        {
          candidates.emplace_back(e, d);
        }
      }
    }

    // Panic if no valid divisor pair is found
    if (candidates.empty())
    {
      panic("No valid divisor pair found for a=%d, b=%d, c=%d\n", a, b, c);
    }

    // Find the pair (d, e) with minimum |d - e|, and if tie, minimum d
    std::tuple<int, int> best_pair = candidates[0];
    int min_diff = abs(std::get<0>(best_pair) - std::get<1>(best_pair));
    for (size_t i = 0; i < candidates.size(); i++)
    {
      int d = std::get<0>(candidates[i]);
      int e = std::get<1>(candidates[i]);
      int diff = abs(d - e);
      if ((diff < min_diff) ||
        (diff == min_diff && d < std::get<0>(best_pair)))
      {
        best_pair = candidates[i];
        min_diff = diff;
      }
    }

    // Return the best pair found
    return best_pair;
  }

  /********************* Calculate Sub Blocks Function *********************/
  std::tuple<int, int>
  calculateSubBlocks(int num_blocks, int num_groups)
  {
    // Validate input values should be positive integers
    if (num_blocks <= 0 || num_groups <= 0)
    {
      panic("calculateSubBlocks received non-positive integer input!\n");
    }

    // Declare local variables
    int sub_blocks;
    int actual_groups;

    // Case 1: if num_blocks is greater than or equal to actual_groups
    if (num_blocks >= num_groups)
    {
      // Set actual_groups to num_groups
      actual_groups = num_groups;
      // Calculate number of sub-blocks per group
      sub_blocks = num_blocks / actual_groups;

      // Check if num_blocks is divisible by actual_groups
      if (num_blocks % actual_groups != 0)
      {
        // Increment actual groups by 1 until num blocks is divisible
        while (num_blocks % actual_groups != 0)
        {
          actual_groups++;
        }
        // Recalculate sub-blocks with the new actual groups
        sub_blocks = num_blocks / actual_groups;
      }
    }
    // Case 2: if num_blocks is less than actual_groups
    else
    {
      // Set actual_groups to num_blocks and sub_blocks to 1
      actual_groups = num_blocks;
      sub_blocks = 1;
    }

    // Return the calculated sub-blocks and actual groups as a tuple
    return std::make_tuple(sub_blocks, actual_groups);
  }

  /******************** AccBaseMapper Class Constructor ********************/
  AccBaseMapper::AccBaseMapper(
    const std::tuple<int, int, int> &cube_shape,
    const std::string &cube_op_mode,
    const std::string &tiling_scheme)
    : cubeShape(cube_shape), cubeOpMode(cube_op_mode),
      tilingScheme(tiling_scheme)
  {
  }

  /**************** AccMatMulMapper Get Current Tile Method ****************/
  std::tuple<MatTileBounds, MatTileBounds, MatTileBounds>
  AccBaseMapper::getTileIdx(
    const AccMapperPlan &plan,
    const std::tuple<int, int, int, int, int, int> &loopIdx)
  {
    // Declare variables for tile bounds
    MatTileBounds mat_a_tile, mat_b_tile, mat_out_tile;

    // Get cube shape
    int cube_x = std::get<0>(cubeShape);
    int cube_y = std::get<1>(cubeShape);
    int cube_z = std::get<2>(cubeShape);

    // Get loop indices
    int i_idx, j_idx, k_idx, l_idx, m_idx, n_idx;
    std::tie(i_idx, j_idx, k_idx, l_idx, m_idx, n_idx) = loopIdx;

    // Get loop bounds
    int h_bound, i_bound, j_bound, k_bound, l_bound, m_bound, n_bound;
    std::tie(
      h_bound, i_bound, j_bound, k_bound, l_bound, m_bound, n_bound) =
      plan.loopBounds;

    // Compute current iteration
    int curr_iter;
    curr_iter = (i_idx * j_bound * k_bound * l_bound * m_bound * n_bound) +
                (j_idx * k_bound * l_bound * m_bound * n_bound) +
                (k_idx * l_bound * m_bound * n_bound) +
                (l_idx * m_bound * n_bound) +
                (m_idx * n_bound) +
                (n_idx);

    // Calculate tile indices based on operating mode and tiling scheme
    // Case 1: "vi" mode
    // Mat A (weight): YZ, Mat B (input): ZX, Mat Out: YX plane
    if (cubeOpMode == "vi")
    {
      // Case 1.1: "inner" tiling scheme
      if (tilingScheme == "inner")
      {
        // Get the number of iterations to produce single output sub-block
        int single_sub_block_iter = n_bound;
        // Get the number of iterations to produce single row of sub-block
        int single_sub_row_iter = m_bound * single_sub_block_iter;

        // Calculate matrix A tile bounds
        // Row bounds (start, end)
        mat_a_tile.rowStart = (((curr_iter / single_sub_row_iter) % l_bound)
          * cube_y) + ((i_idx * l_bound) * cube_y);
        mat_a_tile.rowEnd = ((((curr_iter / single_sub_row_iter) % l_bound)
          + 1) * cube_y) + ((i_idx * l_bound) * cube_y);
        // Col bounds (start, end)
        mat_a_tile.colStart = ((curr_iter % single_sub_block_iter) * cube_z)
          + ((k_idx * n_bound) * cube_z);
        mat_a_tile.colEnd = (((curr_iter % single_sub_block_iter) + 1)
          * cube_z) + ((k_idx * n_bound) * cube_z);

        // Calculate matrix B tile bounds
        // Row bounds (start, end)
        mat_b_tile.rowStart = ((curr_iter % single_sub_block_iter)
          * cube_z) + ((k_idx * n_bound) * cube_z);
        mat_b_tile.rowEnd = (((curr_iter % single_sub_block_iter) + 1)
          * cube_z) + ((k_idx * n_bound) * cube_z);
        // Col bounds (start, end)
        mat_b_tile.colStart = (((curr_iter % single_sub_row_iter)
          / single_sub_block_iter) * cube_x) + ((j_idx * m_bound) * cube_x);
        mat_b_tile.colEnd = ((((curr_iter % single_sub_row_iter)
          / single_sub_block_iter) + 1) * cube_x) + ((j_idx * m_bound)
            * cube_x);

        // Calculate matrix output tile bounds
        // Row bounds (start, end)
        mat_out_tile.rowStart = (((curr_iter / single_sub_row_iter) % l_bound)
          * cube_y) + ((i_idx * l_bound) * cube_y);
        mat_out_tile.rowEnd = ((((curr_iter / single_sub_row_iter) % l_bound)
          + 1) * cube_y) + ((i_idx * l_bound) * cube_y);
        // Col bounds (start, end)
        mat_out_tile.colStart = (((curr_iter % single_sub_row_iter)
          / single_sub_block_iter) * cube_x) + ((j_idx * m_bound) * cube_x);
        mat_out_tile.colEnd = ((((curr_iter % single_sub_row_iter)
          / single_sub_block_iter) + 1) * cube_x) + ((j_idx * m_bound)
            * cube_x);
      }

      // Case 1.2: "outer" tiling scheme
      else if (tilingScheme == "outer")
      {
        // Get number of cycles to produce single row of partial output block
        int partial_sub_row_iter = n_bound;
        // Get number of cycles to produce full partial output block
        int partial_sub_full_iter = m_bound * partial_sub_row_iter;

        // Calculate matrix A tile bounds
        // Row bounds (start, end)
        mat_a_tile.rowStart = (((curr_iter % partial_sub_full_iter)
          / partial_sub_row_iter) * cube_y) + ((j_idx * m_bound) * cube_y);
        mat_a_tile.rowEnd = ((((curr_iter % partial_sub_full_iter)
          / partial_sub_row_iter) + 1) * cube_y) + ((j_idx * m_bound)
            * cube_y);
        // Col bounds (start, end)
        mat_a_tile.colStart = (((curr_iter / partial_sub_full_iter) % l_bound)
          * cube_z) + ((i_idx * l_bound) * cube_z);
        mat_a_tile.colEnd = ((((curr_iter / partial_sub_full_iter) % l_bound)
          + 1) * cube_z) + ((i_idx * l_bound) * cube_z);

        // Calculate matrix B tile bounds
        // Row bounds (start, end)
        mat_b_tile.rowStart = (((curr_iter / partial_sub_full_iter) % l_bound)
          * cube_z) + ((i_idx * l_bound) * cube_z);
        mat_b_tile.rowEnd = ((((curr_iter / partial_sub_full_iter) % l_bound)
          + 1) * cube_z) + ((i_idx * l_bound) * cube_z);
        // Col bounds (start, end)
        mat_b_tile.colStart = ((curr_iter % partial_sub_row_iter) * cube_x)
          + ((k_idx * n_bound) * cube_x);
        mat_b_tile.colEnd = (((curr_iter % partial_sub_row_iter) + 1) * cube_x)
          + ((k_idx * n_bound) * cube_x);
        // Calculate matrix output tile bounds
        // Row bounds (start, end)
        mat_out_tile.rowStart = (((curr_iter % partial_sub_full_iter)
          / partial_sub_row_iter) * cube_y) + ((j_idx * m_bound) * cube_y);
        mat_out_tile.rowEnd = ((((curr_iter % partial_sub_full_iter)
          / partial_sub_row_iter) + 1) * cube_y) + ((j_idx * m_bound)
            * cube_y);
        // Col bounds (start, end)
        mat_out_tile.colStart = ((curr_iter % partial_sub_row_iter) * cube_x)
          + ((k_idx * n_bound) * cube_x);
        mat_out_tile.colEnd = (((curr_iter % partial_sub_row_iter) + 1)
          * cube_x) + ((k_idx * n_bound) * cube_x);
      }

      // Case 1.3: "row-wise" tiling scheme
      else
      {
        // Get number of cycles to produce single row of partial output block
        int partial_sub_row_iter = n_bound;
        // Get number of cycles to produce single row of full output block
        int full_sub_row_iter = m_bound * partial_sub_row_iter;

        // Calculate matrix A tile bounds
        // Row bounds (start, end)
        mat_a_tile.rowStart = (((curr_iter / full_sub_row_iter) % l_bound)
          * cube_y) + ((i_idx * l_bound) * cube_y);
        mat_a_tile.rowEnd = ((((curr_iter / full_sub_row_iter) % l_bound) + 1)
          * cube_y) + ((i_idx * l_bound) * cube_y);
        // Col bounds (start, end)
        mat_a_tile.colStart = (((curr_iter % full_sub_row_iter)
          / partial_sub_row_iter) * cube_z) + ((j_idx * m_bound) * cube_z);
        mat_a_tile.colEnd = ((((curr_iter % full_sub_row_iter)
          / partial_sub_row_iter) + 1) * cube_z) + ((j_idx * m_bound)
            * cube_z);

        // Calculate matrix B tile bounds
        // Row bounds (start, end)
        mat_b_tile.rowStart = (((curr_iter % full_sub_row_iter)
          / partial_sub_row_iter) * cube_z) + ((j_idx * m_bound) * cube_z);
        mat_b_tile.rowEnd = ((((curr_iter % full_sub_row_iter)
          / partial_sub_row_iter) + 1) * cube_z) + ((j_idx * m_bound)
            * cube_z);
        // Col bounds (start, end)
        mat_b_tile.colStart = ((curr_iter % partial_sub_row_iter) * cube_x)
          + ((k_idx * n_bound) * cube_x);
        mat_b_tile.colEnd = (((curr_iter % partial_sub_row_iter) + 1) * cube_x)
          + ((k_idx * n_bound) * cube_x);
        // Calculate matrix output tile bounds
        // Row bounds (start, end)
        mat_out_tile.rowStart = (((curr_iter / full_sub_row_iter) % l_bound)
          * cube_y) + ((i_idx * l_bound) * cube_y);
        mat_out_tile.rowEnd = ((((curr_iter / full_sub_row_iter) % l_bound)
          + 1) * cube_y) + ((i_idx * l_bound) * cube_y);
        // Col bounds (start, end)
        mat_out_tile.colStart = ((curr_iter % partial_sub_row_iter) * cube_x)
          + ((k_idx * n_bound) * cube_x);
        mat_out_tile.colEnd = (((curr_iter % partial_sub_row_iter) + 1)
          * cube_x) + ((k_idx * n_bound) * cube_x);
      }
    }

    // Case 2: "vw" mode
    // Mat A (weight): ZX, Mat B (input): XY, Mat Out: ZY plane
    else if (cubeOpMode == "vw")
    {
      // Case 2.1: "inner" tiling scheme
      if (tilingScheme == "inner")
      {
        // Get number of cycles to produce single sub-block of output block
        int single_sub_block_iter = n_bound;
        // Get the number of cycles to produce single row of sub-block
        int single_sub_row_iter = m_bound * single_sub_block_iter;

        // Calculate matrix A tile bounds
        // Row bounds (start, end)
        mat_a_tile.rowStart = (((curr_iter / single_sub_row_iter) % l_bound)
          * cube_z) + ((i_idx * l_bound) * cube_z);
        mat_a_tile.rowEnd = ((((curr_iter / single_sub_row_iter) % l_bound)
          + 1) * cube_z) + ((i_idx * l_bound) * cube_z);
        // Col bounds (start, end)
        mat_a_tile.colStart = ((curr_iter % single_sub_block_iter) * cube_x)
          + ((k_idx * n_bound) * cube_x);
        mat_a_tile.colEnd = (((curr_iter % single_sub_block_iter) + 1)
          * cube_x) + ((k_idx * n_bound) * cube_x);

        // Calculate matrix B tile bounds
        // Row bounds (start, end)
        mat_b_tile.rowStart = ((curr_iter % single_sub_block_iter) * cube_x)
          + ((k_idx * n_bound) * cube_x);
        mat_b_tile.rowEnd = (((curr_iter % single_sub_block_iter) + 1)
          * cube_x) + ((k_idx * n_bound) * cube_x);
        // Col bounds (start, end)
        mat_b_tile.colStart = (((curr_iter % single_sub_row_iter)
          / single_sub_block_iter) * cube_y) + ((j_idx * m_bound) * cube_y);
        mat_b_tile.colEnd = ((((curr_iter % single_sub_row_iter)
          / single_sub_block_iter) + 1) * cube_y) + ((j_idx * m_bound)
            * cube_y);
        // Calculate matrix output tile bounds
        // Row bounds (start, end)
        mat_out_tile.rowStart = (((curr_iter / single_sub_row_iter) % l_bound)
          * cube_z) + ((i_idx * l_bound) * cube_z);
        mat_out_tile.rowEnd = ((((curr_iter / single_sub_row_iter) % l_bound)
          + 1) * cube_z) + ((i_idx * l_bound) * cube_z);
        // Col bounds (start, end)
        mat_out_tile.colStart = (((curr_iter % single_sub_row_iter)
          / single_sub_block_iter) * cube_y) + ((j_idx * m_bound) * cube_y);
        mat_out_tile.colEnd = ((((curr_iter % single_sub_row_iter)
          / single_sub_block_iter) + 1) * cube_y) + ((j_idx * m_bound)
            * cube_y);
      }

      // Case 2.2: "outer" tiling scheme
      else if (tilingScheme == "outer")
      {
        // Get number of cycles to produce single row of partial output block
        int partial_sub_row_iter = n_bound;
        // Get number of cycles to produce full partial output block
        int partial_sub_full_iter = m_bound * partial_sub_row_iter;

        // Calculate matrix A tile bounds
        // Row bounds (start, end)
        mat_a_tile.rowStart = (((curr_iter % partial_sub_full_iter)
          / partial_sub_row_iter) * cube_z) + ((j_idx * m_bound) * cube_z);
        mat_a_tile.rowEnd = ((((curr_iter % partial_sub_full_iter)
          / partial_sub_row_iter) + 1) * cube_z) + ((j_idx * m_bound)
            * cube_z);
        // Col bounds (start, end)
        mat_a_tile.colStart = (((curr_iter / partial_sub_full_iter) % l_bound)
          * cube_x) + ((i_idx * l_bound) * cube_x);
        mat_a_tile.colEnd = ((((curr_iter / partial_sub_full_iter) % l_bound)
          + 1) * cube_x) + ((i_idx * l_bound) * cube_x);

        // Calculate matrix B tile bounds
        // Row bounds (start, end)
        mat_b_tile.rowStart = (((curr_iter / partial_sub_full_iter) % l_bound)
          * cube_x) + ((i_idx * l_bound) * cube_x);
        mat_b_tile.rowEnd = ((((curr_iter / partial_sub_full_iter) % l_bound)
          + 1) * cube_x) + ((i_idx * l_bound) * cube_x);
        // Col bounds (start, end)
        mat_b_tile.colStart = ((curr_iter % partial_sub_row_iter) * cube_y)
          + ((k_idx * n_bound) * cube_y);
        mat_b_tile.colEnd = (((curr_iter % partial_sub_row_iter) + 1) * cube_y)
          + ((k_idx * n_bound) * cube_y);
        // Calculate matrix output tile bounds
        // Row bounds (start, end)
        mat_out_tile.rowStart = (((curr_iter % partial_sub_full_iter)
          / partial_sub_row_iter) * cube_z) + ((j_idx * m_bound) * cube_z);
        mat_out_tile.rowEnd = ((((curr_iter % partial_sub_full_iter)
          / partial_sub_row_iter) + 1) * cube_z) + ((j_idx * m_bound)
            * cube_z);
        // Col bounds (start, end)
        mat_out_tile.colStart = ((curr_iter % partial_sub_row_iter) * cube_y)
          + ((k_idx * n_bound) * cube_y);
        mat_out_tile.colEnd = (((curr_iter % partial_sub_row_iter) + 1)
          * cube_y) + ((k_idx * n_bound) * cube_y);
      }

      // Case 2.3: "row-wise" tiling scheme
      else
      {
        // Get number of cycles to produce single row of partial output block
        int partial_sub_row_iter = n_bound;
        // Get number of cycles to produce single row of full output block
        int full_sub_row_iter = m_bound * partial_sub_row_iter;

        // Calculate matrix A tile bounds
        // Row bounds (start, end)
        mat_a_tile.rowStart = (((curr_iter / full_sub_row_iter) % l_bound)
          * cube_z) + ((i_idx * l_bound) * cube_z);
        mat_a_tile.rowEnd = ((((curr_iter / full_sub_row_iter) % l_bound) + 1)
          * cube_z) + ((i_idx * l_bound) * cube_z);
        // Col bounds (start, end)
        mat_a_tile.colStart = (((curr_iter % full_sub_row_iter)
          / partial_sub_row_iter) * cube_x) + ((j_idx * m_bound) * cube_x);
        mat_a_tile.colEnd = ((((curr_iter % full_sub_row_iter)
          / partial_sub_row_iter) + 1) * cube_x) + ((j_idx * m_bound)
            * cube_x);

        // Calculate matrix B tile bounds
        // Row bounds (start, end)
        mat_b_tile.rowStart = (((curr_iter % full_sub_row_iter)
          / partial_sub_row_iter) * cube_x) + ((j_idx * m_bound) * cube_x);
        mat_b_tile.rowEnd = ((((curr_iter % full_sub_row_iter)
          / partial_sub_row_iter) + 1) * cube_x) + ((j_idx * m_bound)
            * cube_x);
        // Col bounds (start, end)
        mat_b_tile.colStart = ((curr_iter % partial_sub_row_iter) * cube_y)
          + ((k_idx * n_bound) * cube_y);
        mat_b_tile.colEnd = (((curr_iter % partial_sub_row_iter) + 1) * cube_y)
          + ((k_idx * n_bound) * cube_y);
        // Calculate matrix output tile bounds
        // Row bounds (start, end)
        mat_out_tile.rowStart = (((curr_iter / full_sub_row_iter) % l_bound)
          * cube_z) + ((i_idx * l_bound) * cube_z);
        mat_out_tile.rowEnd = ((((curr_iter / full_sub_row_iter) % l_bound)
          + 1) * cube_z) + ((i_idx * l_bound) * cube_z);
        // Col bounds (start, end)
        mat_out_tile.colStart = ((curr_iter % partial_sub_row_iter) * cube_y)
          + ((k_idx * n_bound) * cube_y);
        mat_out_tile.colEnd = (((curr_iter % partial_sub_row_iter) + 1)
          * cube_y) + ((k_idx * n_bound) * cube_y);
      }
    }

    // Case 3: "vo" mode
    // Mat A (weight): ZY, Mat B (input): YX, Mat Out: ZX plane
    else
    {
      // Case 3.1: "inner" tiling scheme
      if (tilingScheme == "inner")
      {
        // Get number of cycles to produce single sub-block of output block
        int single_sub_block_iter = n_bound;
        // Get the number of cycles to produce single row of sub-block
        int single_sub_row_iter = m_bound * single_sub_block_iter;

        // Calculate matrix A tile bounds
        // Row bounds (start, end)
        mat_a_tile.rowStart = (((curr_iter / single_sub_row_iter) % l_bound)
          * cube_z) + ((i_idx * l_bound) * cube_z);
        mat_a_tile.rowEnd = ((((curr_iter / single_sub_row_iter) % l_bound)
          + 1) * cube_z) + ((i_idx * l_bound) * cube_z);
        // Col bounds (start, end)
        mat_a_tile.colStart = ((curr_iter % single_sub_block_iter) * cube_y)
          + ((k_idx * n_bound) * cube_y);
        mat_a_tile.colEnd = (((curr_iter % single_sub_block_iter) + 1)
          * cube_y) + ((k_idx * n_bound) * cube_y);

        // Calculate matrix B tile bounds
        // Row bounds (start, end)
        mat_b_tile.rowStart = ((curr_iter % single_sub_block_iter) * cube_y)
          + ((k_idx * n_bound) * cube_y);
        mat_b_tile.rowEnd = (((curr_iter % single_sub_block_iter) + 1)
          * cube_y) + ((k_idx * n_bound) * cube_y);
        // Col bounds (start, end)
        mat_b_tile.colStart = (((curr_iter % single_sub_row_iter)
          / single_sub_block_iter) * cube_x) + ((j_idx * m_bound) * cube_x);
        mat_b_tile.colEnd = ((((curr_iter % single_sub_row_iter)
          / single_sub_block_iter) + 1) * cube_x) + ((j_idx * m_bound)
            * cube_x);
        // Calculate matrix output tile bounds
        // Row bounds (start, end)
        mat_out_tile.rowStart = (((curr_iter / single_sub_row_iter) % l_bound)
          * cube_z) + ((i_idx * l_bound) * cube_z);
        mat_out_tile.rowEnd = ((((curr_iter / single_sub_row_iter) % l_bound)
          + 1) * cube_z) + ((i_idx * l_bound) * cube_z);
        // Col bounds (start, end)
        mat_out_tile.colStart = (((curr_iter % single_sub_row_iter)
          / single_sub_block_iter) * cube_x) + ((j_idx * m_bound) * cube_x);
        mat_out_tile.colEnd = ((((curr_iter % single_sub_row_iter)
          / single_sub_block_iter) + 1) * cube_x) + ((j_idx * m_bound)
            * cube_x);
      }

      // Case 3.2: "outer" tiling scheme
      else if (tilingScheme == "outer")
      {
        // Get number of cycles to produce single row of partial output block
        int partial_sub_row_iter = n_bound;
        // Get number of cycles to produce full partial output block
        int partial_sub_full_iter = m_bound * partial_sub_row_iter;

        // Calculate matrix A tile bounds
        // Row bounds (start, end)
        mat_a_tile.rowStart = (((curr_iter % partial_sub_full_iter)
          / partial_sub_row_iter) * cube_z) + ((j_idx * m_bound) * cube_z);
        mat_a_tile.rowEnd = ((((curr_iter % partial_sub_full_iter)
          / partial_sub_row_iter) + 1) * cube_z) + ((j_idx * m_bound)
            * cube_z);
        // Col bounds (start, end)
        mat_a_tile.colStart = (((curr_iter / partial_sub_full_iter) % l_bound)
          * cube_y) + ((i_idx * l_bound) * cube_y);
        mat_a_tile.colEnd = ((((curr_iter / partial_sub_full_iter) % l_bound)
          + 1) * cube_y) + ((i_idx * l_bound) * cube_y);

        // Calculate matrix B tile bounds
        // Row bounds (start, end)
        mat_b_tile.rowStart = (((curr_iter / partial_sub_full_iter) % l_bound)
          * cube_y) + ((i_idx * l_bound) * cube_y);
        mat_b_tile.rowEnd = ((((curr_iter / partial_sub_full_iter) % l_bound)
          + 1) * cube_y) + ((i_idx * l_bound) * cube_y);
        // Col bounds (start, end)
        mat_b_tile.colStart = ((curr_iter % partial_sub_row_iter) * cube_x)
          + ((k_idx * n_bound) * cube_x);
        mat_b_tile.colEnd = (((curr_iter % partial_sub_row_iter) + 1) * cube_x)
          + ((k_idx * n_bound) * cube_x);
        // Calculate matrix output tile bounds
        // Row bounds (start, end)
        mat_out_tile.rowStart = (((curr_iter % partial_sub_full_iter)
          / partial_sub_row_iter) * cube_z) + ((j_idx * m_bound) * cube_z);
        mat_out_tile.rowEnd = ((((curr_iter % partial_sub_full_iter)
          / partial_sub_row_iter) + 1) * cube_z) + ((j_idx * m_bound)
            * cube_z);
        // Col bounds (start, end)
        mat_out_tile.colStart = ((curr_iter % partial_sub_row_iter) * cube_x)
          + ((k_idx * n_bound) * cube_x);
        mat_out_tile.colEnd = (((curr_iter % partial_sub_row_iter) + 1)
          * cube_x) + ((k_idx * n_bound) * cube_x);
      }

      // Case 3.3: "row-wise" tiling scheme
      else
      {
        // Get number of cycles to produce single row of partial output block
        int partial_sub_row_iter = n_bound;
        // Get number of cycles to produce single row of full output block
        int full_sub_row_iter = m_bound * partial_sub_row_iter;

        // Calculate matrix A tile bounds
        // Row bounds (start, end)
        mat_a_tile.rowStart = (((curr_iter / full_sub_row_iter) % l_bound)
          * cube_z) + ((i_idx * l_bound) * cube_z);
        mat_a_tile.rowEnd = ((((curr_iter / full_sub_row_iter) % l_bound) + 1)
          * cube_z) + ((i_idx * l_bound) * cube_z);
        // Col bounds (start, end)
        mat_a_tile.colStart = (((curr_iter % full_sub_row_iter)
          / partial_sub_row_iter) * cube_y) + ((j_idx * m_bound) * cube_y);
        mat_a_tile.colEnd = ((((curr_iter % full_sub_row_iter)
          / partial_sub_row_iter) + 1) * cube_y) + ((j_idx * m_bound)
            * cube_y);

        // Calculate matrix B tile bounds
        // Row bounds (start, end)
        mat_b_tile.rowStart = (((curr_iter % full_sub_row_iter)
          / partial_sub_row_iter) * cube_y) + ((j_idx * m_bound) * cube_y);
        mat_b_tile.rowEnd = ((((curr_iter % full_sub_row_iter)
          / partial_sub_row_iter) + 1) * cube_y) + ((j_idx * m_bound)
            * cube_y);
        // Col bounds (start, end)
        mat_b_tile.colStart = ((curr_iter % partial_sub_row_iter) * cube_x)
          + ((k_idx * n_bound) * cube_x);
        mat_b_tile.colEnd = (((curr_iter % partial_sub_row_iter) + 1) * cube_x)
          + ((k_idx * n_bound) * cube_x);
        // Calculate matrix output tile bounds
        // Row bounds (start, end)
        mat_out_tile.rowStart = (((curr_iter / full_sub_row_iter) % l_bound)
          * cube_z) + ((i_idx * l_bound) * cube_z);
        mat_out_tile.rowEnd = ((((curr_iter / full_sub_row_iter) % l_bound)
          + 1) * cube_z) + ((i_idx * l_bound) * cube_z);
        // Col bounds (start, end)
        mat_out_tile.colStart = ((curr_iter % partial_sub_row_iter) * cube_x)
          + ((k_idx * n_bound) * cube_x);
        mat_out_tile.colEnd = (((curr_iter % partial_sub_row_iter) + 1)
          * cube_x) + ((k_idx * n_bound) * cube_x);
      }
    }

    // Return the calculated tile bounds as a tuple
    return std::make_tuple(mat_a_tile, mat_b_tile, mat_out_tile);
  }

  /****************** AccMatMulMapper Get Tile Data Method *****************/
  Matrix2d
  AccBaseMapper::getTileData(
    const Matrix2d &mat,
    const MatTileBounds &tile_bounds)
  {
    // Declare local variable for the tile data
    Matrix2d tile_data;

    // Extract tile data from the input matrix based on tile bounds
    for (int i = tile_bounds.rowStart; i < tile_bounds.rowEnd; ++i)
    {
      // Declare local variable for the current row of tile data
      std::vector<float> row_data;
      // Iterate through the columns of the tile and extract data
      for (int j = tile_bounds.colStart; j < tile_bounds.colEnd; ++j)
      {
        row_data.push_back(mat[i][j]);
      }
      // Append the extracted row data to the tile data
      tile_data.push_back(row_data);
    }

    // Return the extracted tile data
    return tile_data;
  }

  /**************** AccMatMulMapper Update Tile Data Method ****************/
  void
  AccBaseMapper::updateTileData(
    Matrix2d &mat,
    const MatTileBounds &tile_bounds,
    const Matrix2d &tile_data)
  {
    // Get tile bounds
    int row_start = tile_bounds.rowStart;
    int row_end = tile_bounds.rowEnd;
    int col_start = tile_bounds.colStart;
    int col_end = tile_bounds.colEnd;

    // Update the matrix with the new tile data
    for (int i = row_start; i < row_end; ++i)
    {
      for (int j = col_start; j < col_end; ++j)
      {
        mat[i][j] = tile_data[i - row_start][j - col_start];
      }
    }
  }

  /******************* AccMatMulMapper Class Constructor *******************/
  AccMatMulMapper::AccMatMulMapper(
    const std::tuple<int, int, int> &cube_shape,
    const std::string &cube_op_mode,
    const std::string &tiling_scheme)
    : AccBaseMapper(cube_shape, cube_op_mode, tiling_scheme)
  {
  }

  /******************* AccMatMulMapper Create Plan Method ******************/
  AccMapperPlan
  AccMatMulMapper::createOpPlan(
    Matrix2dShape mat_a_shape,
    Matrix2dShape mat_b_shape,
    std::tuple<int, int, int> num_groups)
  {
    // Declare variables for the mapping plan
    AccMapperPlan plan;

    // Get cube shape
    int cube_x, cube_y, cube_z;
    std::tie(cube_x, cube_y, cube_z) = getCubeShape();
    // Get cube operation mode
    std::string cube_op_mode = getCubeOpMode();
    // Get tiling scheme
    std::string tiling_scheme = getTilingScheme();

    // Calculate tiled matrix multiplication parameters based on cube_op_mode
    // Case 1: "vi" mode
    if (cube_op_mode == "vi")
    {
      // Calculate number of blocks
      plan.rowBlocks = mat_a_shape.h / cube_y;
      plan.colBlocks = mat_b_shape.w / cube_x;
      plan.innerBlocks = mat_a_shape.w / cube_z;

      // Set initial group values
      plan.rowGroups = std::get<1>(num_groups);
      plan.colGroups = std::get<0>(num_groups);
      plan.innerGroups = std::get<2>(num_groups);

      // Calculate number of sub-blocks and update group values
      std::tie(plan.rowSubBlocks, plan.rowGroups) =
        calculateSubBlocks(plan.rowBlocks, plan.rowGroups);
      std::tie(plan.colSubBlocks, plan.colGroups) =
        calculateSubBlocks(plan.colBlocks, plan.colGroups);
      std::tie(plan.innerSubBlocks, plan.innerGroups) =
        calculateSubBlocks(plan.innerBlocks, plan.innerGroups);
    }
    // Case 2: "vw" mode
    else if (cube_op_mode == "vw")
    {
      // Calculate number of blocks
      plan.rowBlocks = mat_a_shape.h / cube_z;
      plan.colBlocks = mat_b_shape.w / cube_y;
      plan.innerBlocks = mat_a_shape.w / cube_x;

      // Set initial group values
      plan.rowGroups = std::get<2>(num_groups);
      plan.colGroups = std::get<1>(num_groups);
      plan.innerGroups = std::get<0>(num_groups);

      // Calculate number of sub-blocks and update group values
      std::tie(plan.rowSubBlocks, plan.rowGroups) =
        calculateSubBlocks(plan.rowBlocks, plan.rowGroups);
      std::tie(plan.colSubBlocks, plan.colGroups) =
        calculateSubBlocks(plan.colBlocks, plan.colGroups);
      std::tie(plan.innerSubBlocks, plan.innerGroups) =
        calculateSubBlocks(plan.innerBlocks, plan.innerGroups);
    }
    // Case 3: "vo" mode
    else
    {
      // Calculate number of blocks
      plan.rowBlocks = mat_a_shape.h / cube_z;
      plan.colBlocks = mat_b_shape.w / cube_x;
      plan.innerBlocks = mat_a_shape.w / cube_y;

      // Set initial group values
      plan.rowGroups = std::get<2>(num_groups);
      plan.colGroups = std::get<0>(num_groups);
      plan.innerGroups = std::get<1>(num_groups);

      // Calculate number of sub-blocks and update group values
      std::tie(plan.rowSubBlocks, plan.rowGroups) =
        calculateSubBlocks(plan.rowBlocks, plan.rowGroups);
      std::tie(plan.colSubBlocks, plan.colGroups) =
        calculateSubBlocks(plan.colBlocks, plan.colGroups);
      std::tie(plan.innerSubBlocks, plan.innerGroups) =
        calculateSubBlocks(plan.innerBlocks, plan.innerGroups);
    }

    // Set loop bounds based on tiling scheme
    // Case 1: "inner" tiling scheme
    if (tiling_scheme == "inner")
    {
      plan.loopBounds = std::make_tuple(
        1, plan.rowGroups, plan.colGroups, plan.innerGroups,
        plan.rowSubBlocks, plan.colSubBlocks, plan.innerSubBlocks);
    }
    // Case 2: "outer" tiling scheme
    else if (tiling_scheme == "outer")
    {
      plan.loopBounds = std::make_tuple(
        1, plan.innerGroups, plan.rowGroups, plan.colGroups,
        plan.innerSubBlocks, plan.rowSubBlocks, plan.colSubBlocks);
    }
    // Case 3: "row-wise" tiling scheme
    else
    {
      plan.loopBounds = std::make_tuple(
        1, plan.rowGroups, plan.innerGroups, plan.colGroups,
        plan.rowSubBlocks, plan.innerSubBlocks, plan.colSubBlocks);
    }

    // Return the constructed mapping plan
    return plan;
  }

  /******************* AccConv2dMapper Class Constructor *******************/
  AccConv2dMapper::AccConv2dMapper(
    const std::tuple<int, int, int> &cube_shape,
    const std::string &cube_op_mode,
    const std::string &tiling_scheme)
    : AccBaseMapper(cube_shape, cube_op_mode, tiling_scheme)
  {
  }

  /******************* AccConv2dMapper Create Plan Method ******************/
  AccMapperPlan
  AccConv2dMapper::createOpPlan(
    Tensor3dShape mat_ifmap_shape,
    Tensor3dShape mat_kernel_shape,
    Tensor3dShape mat_ofmap_shape,
    std::tuple<int, int, int> num_groups)
  {
    // Declare variables for the mapping plan
    AccMapperPlan plan;

    // Get cube shape
    int cube_x, cube_y, cube_z;
    std::tie(cube_x, cube_y, cube_z) = getCubeShape();
    // Get cube operation mode
    std::string cube_op_mode = getCubeOpMode();
    // Get tiling scheme
    std::string tiling_scheme = getTilingScheme();

    // Calculate tiled matrix multiplication parameters based on cube_op_mode
    // Case 1: "vi" mode
    if (cube_op_mode == "vi")
    {
      // Calculate number of blocks
      plan.rowBlocks = mat_kernel_shape.h / cube_y;
      plan.colBlocks = mat_ifmap_shape.w / cube_x;
      plan.innerBlocks = mat_kernel_shape.w / cube_z;

      // Set initial group values
      plan.rowGroups = std::get<1>(num_groups);
      plan.colGroups = std::get<0>(num_groups);
      plan.innerGroups = std::get<2>(num_groups);

      // Calculate number of sub-blocks and update group values
      std::tie(plan.rowSubBlocks, plan.rowGroups) =
        calculateSubBlocks(plan.rowBlocks, plan.rowGroups);
      std::tie(plan.colSubBlocks, plan.colGroups) =
        calculateSubBlocks(plan.colBlocks, plan.colGroups);
      std::tie(plan.innerSubBlocks, plan.innerGroups) =
        calculateSubBlocks(plan.innerBlocks, plan.innerGroups);
    }
    // Case 2: "vw" mode
    else if (cube_op_mode == "vw")
    {
      // Calculate number of blocks
      plan.rowBlocks = mat_kernel_shape.h / cube_z;
      plan.colBlocks = mat_ifmap_shape.w / cube_y;
      plan.innerBlocks = mat_kernel_shape.w / cube_x;

      // Set initial group values
      plan.rowGroups = std::get<2>(num_groups);
      plan.colGroups = std::get<1>(num_groups);
      plan.innerGroups = std::get<0>(num_groups);

      // Calculate number of sub-blocks and update group values
      std::tie(plan.rowSubBlocks, plan.rowGroups) =
        calculateSubBlocks(plan.rowBlocks, plan.rowGroups);
      std::tie(plan.colSubBlocks, plan.colGroups) =
        calculateSubBlocks(plan.colBlocks, plan.colGroups);
      std::tie(plan.innerSubBlocks, plan.innerGroups) =
        calculateSubBlocks(plan.innerBlocks, plan.innerGroups);
    }
    // Case 3: "vo" mode
    else
    {
      // Calculate number of blocks
      plan.rowBlocks = mat_kernel_shape.h / cube_z;
      plan.colBlocks = mat_ifmap_shape.w / cube_x;
      plan.innerBlocks = mat_kernel_shape.w / cube_y;

      // Set initial group values
      plan.rowGroups = std::get<2>(num_groups);
      plan.colGroups = std::get<0>(num_groups);
      plan.innerGroups = std::get<1>(num_groups);

      // Calculate number of sub-blocks and update group values
      std::tie(plan.rowSubBlocks, plan.rowGroups) =
        calculateSubBlocks(plan.rowBlocks, plan.rowGroups);
      std::tie(plan.colSubBlocks, plan.colGroups) =
        calculateSubBlocks(plan.colBlocks, plan.colGroups);
      std::tie(plan.innerSubBlocks, plan.innerGroups) =
        calculateSubBlocks(plan.innerBlocks, plan.innerGroups);
    }

    // Set loop bounds based on tiling scheme
    // Get number of partial sums matrix
    int partial_res_iter = mat_ofmap_shape.c;
    // Case 1: "inner" tiling scheme
    if (tiling_scheme == "inner")
    {
      plan.loopBounds = std::make_tuple(
        partial_res_iter, plan.rowGroups, plan.colGroups, plan.innerGroups,
        plan.rowSubBlocks, plan.colSubBlocks, plan.innerSubBlocks);
    }
    // Case 2: "outer" tiling scheme
    else if (tiling_scheme == "outer")
    {
      plan.loopBounds = std::make_tuple(
        partial_res_iter, plan.innerGroups, plan.rowGroups, plan.colGroups,
        plan.innerSubBlocks, plan.rowSubBlocks, plan.colSubBlocks);
    }
    // Case 3: "row-wise" tiling scheme
    else
    {
      plan.loopBounds = std::make_tuple(
        partial_res_iter, plan.rowGroups, plan.innerGroups, plan.colGroups,
        plan.rowSubBlocks, plan.innerSubBlocks, plan.colSubBlocks);
    }

    // Return the constructed mapping plan
    return plan;
  }
} // namespace gem5
