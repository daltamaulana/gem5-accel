/***************************************************************************/
/*                     HyperCube CPU Mapper Header File                    */
/***************************************************************************/
/* Description:
/* - This mapper is intended to run on the CPU side (test-progs) to match
/*   the behavior of the Python BaseMapper used in the original HyperCube
/*   simulator.
/*
/* Project Details:
/* - Institution : KAIST - SEED Lab
/* - Project     : HyperCube Gem5 Model
/* - Version     : 1.0.0
/* - Python      : >= 3.9
/* - Author      : Dalta Imam Maulana
/* - Created     : February 4, 2026
/*
/***************************************************************************/

#ifndef CPU_MAPPER_HH
#define CPU_MAPPER_HH

/**************************** Include Libraries ****************************/
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

/******************* CPU Matmul Mapper Class Declaration *******************/
class CpuMatMulMapper
{
  /****************** CPU MatMul Mapper Private Attributes *****************/
  private:
    // Cube shape (x, y, z)
    std::tuple<int, int, int> cubeShape;
    // Cube operating mode (vi, vw, vo)
    std::string cubeOpMode;
    // Tiling scheme (inner, outer, row-wise)
    std::string tilingScheme;
    // Stride
    int stride;
    // Padding
    int padding;

    /**
     * Returns pad size needed to make mat_dim divisible by cube_dim.
     * @param mat_dim Matrix dimension (rows or cols).
     * @param cube_dim Target cube dimension.
     */
    int
    getPadSize(int mat_dim, int cube_dim);

    /**
     * Computes A/B row and column pad sizes from current cube mode and shape.
     * @param mat_a Input matrix A.
     * @param mat_b Input matrix B.
     * @param pad_a_rows Output pad rows for A.
     * @param pad_a_cols Output pad cols for A.
     * @param pad_b_rows Output pad rows for B.
     * @param pad_b_cols Output pad cols for B.
     */
    void
    getInputPadSizes(
      const std::vector<std::vector<float>> &mat_a,
      const std::vector<std::vector<float>> &mat_b,
      int &pad_a_rows,
      int &pad_a_cols,
      int &pad_b_rows,
      int &pad_b_cols);

    /**
     * Creates a padded copy of a matrix.
     * @param mat Input matrix.
     * @param pad_rows Number of rows to append.
     * @param pad_cols Number of cols to append.
     * @param padder Fill value for padded cells.
     * @param padded_mat Output padded matrix.
     */
    void
    padMatrix(
      const std::vector<std::vector<float>> &mat,
      int pad_rows,
      int pad_cols,
      float padder,
      std::vector<std::vector<float>> &padded_mat);

    /**
     * Creates a padded copy of a mask matrix.
     * @param mask Input mask matrix.
     * @param pad_rows Number of rows to append.
     * @param pad_cols Number of cols to append.
     * @param padder Fill value for padded cells.
     * @param padded_mask Output padded mask matrix.
     */
    void
    padMask(
      const std::vector<std::vector<float>> &mask,
      int pad_rows,
      int pad_cols,
      float padder,
      std::vector<std::vector<float>> &padded_mask);

  /****************** CPU MatMul Mapper Public Attributes ******************/
  public:
    /**
     * Constructs mapper with cube configuration and mapping options.
     * @param cube_shape Cube shape (x, y, z).
     * @param cube_op_mode Cube operation mode ("vi", "vw", or "vo").
     * @param tiling_scheme Tiling scheme name.
     * @param stride Stride value.
     * @param padding Padding value.
     */
    CpuMatMulMapper(
      const std::tuple<int, int, int> &cube_shape,
      const std::string &cube_op_mode,
      const std::string &tiling_scheme,
      int stride,
      int padding);

    /** Destroys the mapper. */
    ~CpuMatMulMapper();

    /**
     * Returns matrix shape as (rows, cols).
     * @param mat Input matrix.
     */
    std::tuple<int, int>
    getMatrixShape(const std::vector<std::vector<float>> &mat);

    /**
     * Pads input matrices A and B based on cube mode rules.
     * @param mat_a Input matrix A.
     * @param mat_b Input matrix B.
     * @param padded_mat_a Output padded matrix A.
     * @param padded_mat_b Output padded matrix B.
     * @param mat_padder Fill value for padded cells.
     */
    void
    padInputMatrix(
      const std::vector<std::vector<float>> &mat_a,
      const std::vector<std::vector<float>> &mat_b,
      std::vector<std::vector<float>> &padded_mat_a,
      std::vector<std::vector<float>> &padded_mat_b,
      float mat_padder = 0.0f);

    /**
     * Pads input matrices and their masks using the same computed pad sizes.
     * @param mat_a Input matrix A.
     * @param mat_b Input matrix B.
     * @param mask_a Input mask A.
     * @param mask_b Input mask B.
     * @param padded_mat_a Output padded matrix A.
     * @param padded_mat_b Output padded matrix B.
     * @param padded_mask_a Output padded mask A.
     * @param padded_mask_b Output padded mask B.
     * @param mat_padder Fill value for matrix padding.
     * @param mask_padder Fill value for mask padding.
     */
    void
    padInputMatrix(
      const std::vector<std::vector<float>> &mat_a,
      const std::vector<std::vector<float>> &mat_b,
      const std::vector<std::vector<float>> &mask_a,
      const std::vector<std::vector<float>> &mask_b,
      std::vector<std::vector<float>> &padded_mat_a,
      std::vector<std::vector<float>> &padded_mat_b,
      std::vector<std::vector<float>> &padded_mask_a,
      std::vector<std::vector<float>> &padded_mask_b,
      float mat_padder = 0.0f,
      float mask_padder = 0.0f);

    /**
     * Pads output matrix to the shape implied by padded A and B.
     * @param padded_mat_a Padded input matrix A.
     * @param padded_mat_b Padded input matrix B.
     * @param mat_out Output matrix before padding.
     * @param padded_mat_out Output padded matrix.
     * @param mat_padder Fill value for padded cells.
     */
    void
    padOutputMatrix(
      const std::vector<std::vector<float>> &padded_mat_a,
      const std::vector<std::vector<float>> &padded_mat_b,
      const std::vector<std::vector<float>> &mat_out,
      std::vector<std::vector<float>> &padded_mat_out,
      float mat_padder = 0.0f);

    /**
     * Pads output matrix and mask to the shape implied by padded A and B.
     * @param padded_mat_a Padded input matrix A.
     * @param padded_mat_b Padded input matrix B.
     * @param mat_out Output matrix before padding.
     * @param mask_out Output mask before padding.
     * @param padded_mat_out Output padded matrix.
     * @param padded_mask_out Output padded mask.
     * @param mat_padder Fill value for matrix padding.
     * @param mask_padder Fill value for mask padding.
     */
    void
    padOutputMatrix(
      const std::vector<std::vector<float>> &padded_mat_a,
      const std::vector<std::vector<float>> &padded_mat_b,
      const std::vector<std::vector<float>> &mat_out,
      const std::vector<std::vector<float>> &mask_out,
      std::vector<std::vector<float>> &padded_mat_out,
      std::vector<std::vector<float>> &padded_mask_out,
      float mat_padder = 0.0f,
      float mask_padder = 0.0f);
};

#endif // CPU_MAPPER_HH
