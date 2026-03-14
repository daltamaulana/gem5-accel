/***************************************************************************/
/*                       HyperCube Mapper Header File                      */
/***************************************************************************/
/* Description:                                                            */
/* - This header file defines the HyperCube mapper classes, which is       */
/*   responsible for mapping arbitrary operations (matmul, conv2d, etc.)   */
/*   to the HyperCube accelerator's compute units.                         */
/*                                                                         */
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

#ifndef __HYPERCUBE_MAPPER_HH__
#define __HYPERCUBE_MAPPER_HH__

/**************************** Include Libraries ****************************/
#include <string>
#include <tuple>
#include <vector>

#include "hypercube_acc/hypercube_types.hh"

namespace gem5
{
  /********************** Helper Function Declarations *********************/
  /**
  * Helper function to find the number c which is closest to b and
  * exactly divides a. If two numbers are equally close, the smaller one
  * is returned.
  * @param a The number to be divided.
  * @param b The target divisor.
  * @return The closest divisor of a to b.
  */
  int
  findClosestDivisor(int a, int b);

  /**
  * Find the pair (d, e) such that:
  * - d * e = c
  * - either (d divides a and e divides b) or (d divides b and e divides a)
  * - |d - e| is minimized
  * - if multiple pairs satisfy the above conditions, the pair with the
  *   smaller value of d is returned.
  * @param a First number.
  * @param b Second number.
  * @param c The product of d and e.
  * @return The pair (d, e) satisfying the conditions.
  */
  std::tuple<int, int>
  findClosestDivisorPair(int a, int b, int c);

  /**
  * Calculates the number of sub-blocks and groups for a given number
  * total number of blocks/tiles which depends on the matrix sizes and cube
  * dimensions, and the desired number of groups to divide the blocks into.
  * @param num_blocks Total number of matrix blocks/tiles.
  * @param num_groups Desired number of groups to divide the blocks into.
  * @return Pair (num_sub_blocks, num_groups) where num_sub_blocks
  *         is the number of blocks per group.
  */
  std::tuple<int, int>
  calculateSubBlocks(int num_blocks, int num_groups);

  /************************* Type Alias Declaration ************************/
  // Type alias for loop indices in tiled matrix multiplication
  typedef std::tuple<int, int, int, int, int, int, int> loopIndices;

  /*************************** Struct Declaration **************************/
  /**
  * Struct to hold the configuration for mapping operations to the
  * HyperCube accelerator.
  */
  typedef struct
  {
    // Number of sub-blocks group
    int rowGroups = 0;
    int colGroups = 0;
    int innerGroups = 0;
    // Number of matrix blocks / tiles
    int rowBlocks = 0;
    int colBlocks = 0;
    int innerBlocks = 0;
    // Number of sub-blocks per group
    int rowSubBlocks = 0;
    int colSubBlocks = 0;
    int innerSubBlocks = 0;
    // Tiled matrix multiplication loop bounds
    loopIndices loopBounds;
  } AccMapperPlan;

  /**
  * Struct to hold start and end indices for a tile of matrices.
  */
  typedef struct
  {
    // Row index
    int rowStart;
    int rowEnd;
    //!SECTION
    int colStart;
    int colEnd;
  } MatTileBounds;

  /******************** AccBaseMapper Class Declaration ********************/
  class AccBaseMapper
  {
    /******************* AccBaseMapper Private Attributes ******************/
    private:
      // Accelerator configuration
      std::tuple<int, int, int> cubeShape;
      std::string cubeOpMode;
      std::string tilingScheme;

    /****************** AccBaseMapper Protected Attributes *****************/
    protected:
      /**
      * Gets cube shape as (x, y, z).
      */
      std::tuple<int, int, int>
      getCubeShape() const { return cubeShape; }

      /**
      * Gets cube operation mode ("vi", "vw", or "vo").
      */
      const std::string&
      getCubeOpMode() const { return cubeOpMode; }

      /**
      * Gets tiling scheme ("inner", "outer", or "row-wise").
      */
      const std::string&
      getTilingScheme() const { return tilingScheme; }

    /******************* AccBaseMapper Public Attributes *******************/
    public:
      /**
      * Constructs mapper with cube configuration and mapping options.
      * @param cube_shape Cube shape (x, y, z).
      * @param cube_op_mode Cube operation mode ("vi", "vw", or "vo").
      * @param tiling_scheme Tiling scheme name.
      */
      AccBaseMapper(
        const std::tuple<int, int, int> &cube_shape,
        const std::string &cube_op_mode,
        const std::string &tiling_scheme);

      /**
      * Compute the tile indices for the current iteration of the tiled matrix
      * multiplication loop based on the mapping plan and loop indices.
      * This method translates the loop indices into concrete matrix tile
      * bounds for matrices A, B, and the output matrix.
      * @param plan The mapping plan
      * @param loopIdx The current loop indices as (i, j, k, l, m, n).
      * @return The tile bounds for matrices A, B, and output
      */
      std::tuple<MatTileBounds, MatTileBounds, MatTileBounds>
      getTileIdx(
        const AccMapperPlan &plan,
        const std::tuple<int, int, int, int, int, int> &loopIdx);

      /**
      * Get the tile data for a given matrix based on the tile bounds
      * calculated from getTileIdx.
      * @param mat The input matrix from which to extract the tile.
      * @param tile_bounds The tile bounds for the matrix.
      * @return The tile data as a 2D vector of floats.
      */
      Matrix2d
      getTileData(
        const Matrix2d &mat,
        const MatTileBounds &tile_bounds);

      /**
      * Update the tile data for a given matrix based on the tile bounds
      * and new tile data.
      * @param mat The input matrix to be updated.
      * @param tile_bounds The tile bounds for the matrix.
      * @param tile_data The new tile data to be written to the matrix.
      */
      void
      updateTileData(
        Matrix2d &mat,
        const MatTileBounds &tile_bounds,
        const Matrix2d &tile_data);
  };

  /******************* AccMatMulMapper Class Declaration *******************/
  class AccMatMulMapper : public AccBaseMapper
  {
    /****************** AccMatMulMapper Public Attributes ******************/
    public:
      /**
      * Constructs mapper with cube configuration and mapping options.
      * @param cube_shape Cube shape (x, y, z).
      * @param cube_op_mode Cube operation mode ("vi", "vw", or "vo").
      * @param tiling_scheme Tiling scheme name.
      */
      AccMatMulMapper(
        const std::tuple<int, int, int> &cube_shape,
        const std::string &cube_op_mode,
        const std::string &tiling_scheme);

      /**
      * Create a mapping plan for matrix multiplication based on the
      * input matrix shapes, cube configuration, tiling scheme,
      * and number of groups. This method calculates the loop bounds for
      * mapping matrix multiplication with arbitrary matrix sizes to the
      * HyperCube compute units.
      * @param mat_a_shape Shape of matrix A as (h, w).
      * @param mat_b_shape Shape of matrix B as (h, w).
      * @param num_groups Desired number of groups to divide the blocks into.
      * @return  Mapping plan for matrix multiplication.
      */
      AccMapperPlan
      createOpPlan(
        Matrix2dShape mat_a_shape,
        Matrix2dShape mat_b_shape,
        std::tuple<int, int, int> num_groups);
  };

  /******************* AccConv2dMapper Class Declaration *******************/
  class AccConv2dMapper : public AccBaseMapper
  {
    /****************** AccMatMulMapper Public Attributes ******************/
    public:
      /**
      * Constructs mapper with cube configuration and mapping options.
      * @param cube_shape Cube shape (x, y, z).
      * @param cube_op_mode Cube operation mode ("vi", "vw", or "vo").
      * @param tiling_scheme Tiling scheme name.
      */
      AccConv2dMapper(
        const std::tuple<int, int, int> &cube_shape,
        const std::string &cube_op_mode,
        const std::string &tiling_scheme);

      /**
      * Create a mapping plan for GEMM-based 2D convolution based on the
      * operand matrices shapes, cube configuration, tiling scheme,
      * and number of groups. This method calculates the loop bounds for
      * mapping matrix multiplication with arbitrary matrix sizes to the
      * HyperCube compute units.
      * @param mat_ifmap_shape Shape of ifmap matrix as (c, h, w).
      * @param mat_kernel_shape Shape of kernel matrix as (c, h, w).
      * @param mat_ofmap_shape Shape of ofmap matrix as (c, h, w).
      * @param num_groups Desired number of groups to divide the blocks into.
      * @return  Mapping plan for matrix multiplication.
      */
      AccMapperPlan
      createOpPlan(
        Tensor3dShape mat_ifmap_shape,
        Tensor3dShape mat_kernel_shape,
        Tensor3dShape mat_ofmap_shape,
        std::tuple<int, int, int> num_groups);
  };
}

#endif // __HYPERCUBE_MAPPER_HH__
