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

#include "cpu_types.hh"
#include "cpu_util.hh"

/******************** CPU Base Mapper Class Declaration ********************/
class CpuBaseMapper
{
  /******************* CPU Base Mapper Private Attributes ******************/
  private:
    // Cube shape (x, y, z)
    std::tuple<int, int, int> cubeShape;
    // Cube operating mode (vi, vw, vo)
    std::string cubeOpMode;
    // Tiling scheme (inner, outer, row-wise)
    std::string tilingScheme;

  /****************** CPU Base Mapper Protected Attributes *****************/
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

    /**
     * Returns pad size needed to make mat_dim divisible by cube_dim.
     * @param mat_dim Matrix dimension (height or width).
     * @param cube_dim Target cube dimension.
     */
    Result<int>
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
    Result<>
    getInputPadSizes(
      const Matrix2d &mat_a,
      const Matrix2d &mat_b,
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
    Result<>
    padMatrix(
      const Matrix2d &mat,
      int pad_rows,
      int pad_cols,
      float padder,
      Matrix2d &padded_mat);

    /**
     * Creates a padded copy of a mask matrix.
     * @param mask Input mask matrix.
     * @param pad_rows Number of rows to append.
     * @param pad_cols Number of cols to append.
     * @param padder Fill value for padded cells.
     * @param padded_mask Output padded mask matrix.
     */
    Result<>
    padMask(
      const Matrix2d &mask,
      int pad_rows,
      int pad_cols,
      float padder,
      Matrix2d &padded_mask);

  /******************* CPU Base Mapper Public Attributes *******************/
  public:
    /**
     * Constructs mapper with cube configuration and mapping options.
     * @param cube_shape Cube shape (x, y, z).
     * @param cube_op_mode Cube operation mode ("vi", "vw", or "vo").
     * @param tiling_scheme Tiling scheme name.
     */
    CpuBaseMapper(
      const std::tuple<int, int, int> &cube_shape,
      const std::string &cube_op_mode,
      const std::string &tiling_scheme);

    /** Destroys the mapper. */
    virtual
    ~CpuBaseMapper() = default;

    /**
     * Returns matrix shape as (height, width).
     * @param mat Input matrix.
     */
    Result<Matrix2dShape>
    getMatrix2dShape(const Matrix2d &mat);

    /**
     * Returns tensor 3d shape as (channel, height, width).
     * @param tensor Input tensor.
     */
    Result<Tensor3dShape>
    getTensor3dShape(const Tensor3d &tensor);

    /**
     * Returns tensor 4d shape as (out channel, in channel, height, width).
     * @param tensor Input tensor.
     */
    Result<Tensor4dShape>
    getTensor4dShape(const Tensor4d &tensor);

    /**
     * Pads input matrices A and B to be divisible by cube dimensions.
     * @param mat_a Input matrix A.
     * @param mat_b Input matrix B.
     * @param padded_mat_a Output padded matrix A.
     * @param padded_mat_b Output padded matrix B.
     * @param mat_padder Fill value for padded cells.
     */
    Result<>
    padInputMatrix(
      const Matrix2d &mat_a,
      const Matrix2d &mat_b,
      Matrix2d &padded_mat_a,
      Matrix2d &padded_mat_b,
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
    Result<>
    padInputMatrix(
      const Matrix2d &mat_a,
      const Matrix2d &mat_b,
      const Matrix2d &mask_a,
      const Matrix2d &mask_b,
      Matrix2d &padded_mat_a,
      Matrix2d &padded_mat_b,
      Matrix2d &padded_mask_a,
      Matrix2d &padded_mask_b,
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
    Result<>
    padOutputMatrix(
      const Matrix2d &padded_mat_a,
      const Matrix2d &padded_mat_b,
      const Matrix2d &mat_out,
      Matrix2d &padded_mat_out,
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
    Result<>
    padOutputMatrix(
      const Matrix2d &padded_mat_a,
      const Matrix2d &padded_mat_b,
      const Matrix2d &mat_out,
      const Matrix2d &mask_out,
      Matrix2d &padded_mat_out,
      Matrix2d &padded_mask_out,
      float mat_padder = 0.0f,
      float mask_padder = 0.0f);
};

/******************* CPU Matmul Mapper Class Declaration *******************/
class CpuMatMulMapper : public CpuBaseMapper
{
  /****************** CPU MatMul Mapper Public Attributes ******************/
  public:
    /**
     * Constructs mapper with cube configuration and mapping options.
     * @param cube_shape Cube shape (x, y, z).
     * @param cube_op_mode Cube operation mode ("vi", "vw", or "vo").
     * @param tiling_scheme Tiling scheme name.
     */
    CpuMatMulMapper(
      const std::tuple<int, int, int> &cube_shape,
      const std::string &cube_op_mode,
      const std::string &tiling_scheme);

    /** Destroys the mapper. */
    ~CpuMatMulMapper() override = default;
};

/******************* CPU Conv2d Mapper Class Declaration *******************/
class CpuConv2dMapper : public CpuBaseMapper
{
  /****************** CPU Conv2d Mapper Private Attributes *****************/
  private:
    // Stride value for convolution
    int stride;
    // Padding size for convolution
    int padding;
    // Type of transformation to apply to convolution input matrices
    std::string matrixTransform;

  /****************** CPU Conv2d Mapper Public Attributes ******************/
  public:
    /**
     * Constructs mapper with cube configuration and mapping options.
     * @param cube_shape Cube shape (x, y, z).
     * @param cube_op_mode Cube operation mode ("vi", "vw", or "vo").
     * @param tiling_scheme Tiling scheme name.
     * @param stride Stride value.
     * @param padding Padding value.
     * @param matrix_transform Matrix transformation type.
     */
    CpuConv2dMapper(
      const std::tuple<int, int, int> &cube_shape,
      const std::string &cube_op_mode,
      const std::string &tiling_scheme,
      int stride,
      int padding,
      const std::string &matrix_transform = "conv-k-pq-crs");

    /** Destroys the mapper. */
    ~CpuConv2dMapper() override = default;

    /**
     * Pads convolution 2D input feature map (ifmap)
     * @param ifmap Input feature map.
     * @param padded_ifmap Padded input feature map.
     * @param ifmap_padder Fill value for padded ifmap.
     */
    Result<>
    padConv2dIfmap(
      const Tensor3d &ifmap,
      Tensor3d &padded_ifmap,
      float ifmap_padder = 0.0f);

    /**
     * Converts convolution 2D input feature map and kernel to matrices form
     * @param ifmap Input feature map (padded).
     * @param kernel Input kernel.
     * @param mat_ifmap Input feature map in matrix form.
     * @param mat_kernel Input kernel in matrix form.
     */
    Result<>
    conv2dInputToMat(
      const Tensor3d &ifmap,
      const Tensor4d &kernel,
      Tensor3d &mat_ifmap,
      Tensor3d &mat_kernel);

    /**
     * Converts convolution 2D input feature map and kernel to matrices form
     * @param ifmap Input feature map (padded).
     * @param kernel Input kernel.
     * @param mask_ifmap Input feature map mask.
     * @param mask_kernel Input kernel mask.
     * @param mat_ifmap Input feature map in matrix form.
     * @param mat_kernel Input kernel in matrix form.
     * @param mat_mask_ifmap Input feature map mask in matrix form.
     * @param mat_mask_kernel Input kernel mask in matrix form.
     */
    Result<>
    conv2dInputToMat(
      const Tensor3d &ifmap,
      const Tensor4d &kernel,
      const Tensor3d &mask_ifmap,
      const Tensor4d &mask_kernel,
      Tensor3d &mat_ifmap,
      Tensor3d &mat_kernel,
      Tensor3d &mat_mask_ifmap,
      Tensor3d &mat_mask_kernel);

    /**
     * Converts convolution 2D output feature map and kernel to matrices form
     * @param ifmap Input feature map.
     * @param kernel Input kernel.
     * @param ofmap Output feature map.
     * @param mat_ofmap Output feature map in matrix form.
     */
    Result<>
    conv2dOutputToMat(
      const Tensor3d &ifmap,
      const Tensor4d &kernel,
      const Tensor4d &ofmap,
      Tensor3d &mat_ofmap);

    /**
     * Postprocess convolution 2D (GEMM)output feature map from matrix form
     * back to original form by removing any padding and reshaping it.
     * @param padded_mat_ofmap Ofmap in matrix form with padding (acc).
     * @param ofmap Ofmap in original form.
     * @param mat_ofmap_shape Ofmap shape without padding (acc) in matrix form.
     * @param ofmap_shape Ofmap shape in original form.
     */
    Result<>
    postprocessGemmOfmap(
      const Tensor3d &padded_mat_ofmap,
      Tensor3d &ofmap,
      Tensor3dShape mat_ofmap_shape,
      Tensor3dShape ofmap_shape);

    /**
     * Pads input tensors (ifmap and kernel matrices) to be divisible
     * by the cube dimensions.
     * @param mat_ifmap Ifmap in tensor form.
     * @param mat_kernel Kernel in tensor form.
     * @param padded_mat_ifmap Padded ifmap.
     * @param padded_mat_kernel Padded kernel.
     * @param mat_padder Fill value for padded cells.
     */
    Result<>
    padInputTensor(
      const Tensor3d &mat_ifmap,
      const Tensor3d &mat_kernel,
      Tensor3d &padded_mat_ifmap,
      Tensor3d &padded_mat_kernel,
      float mat_padder = 0.0f);

    /**
     * Pads input tensors and their masks using the same computed pad sizes.
     * @param mat_ifmap Ifmap in tensor form.
     * @param mat_kernel Kernel in tensor form.
     * @param mask_ifmap Mask ifmap in tensor form.
     * @param mask_kernel Mask kernel in tensor form.
     * @param padded_mat_ifmap Padded ifmap.
     * @param padded_mat_kernel Padded kernel.
     * @param padded_mask_ifmap Padded mask ifmap.
     * @param padded_mask_kernel Padded mask kernel.
     * @param mat_padder Fill value for matrix padding.
     * @param mask_padder Fill value for mask padding.
     */
    Result<>
    padInputTensor(
      const Tensor3d &mat_ifmap,
      const Tensor3d &mat_kernel,
      const Tensor3d &mask_ifmap,
      const Tensor3d &mask_kernel,
      Tensor3d &padded_mat_ifmap,
      Tensor3d &padded_mat_kernel,
      Tensor3d &padded_mask_ifmap,
      Tensor3d &padded_mask_kernel,
      float mat_padder = 0.0f,
      float mask_padder = 0.0f);

    /**
     * Pads output tensor (GEMM form) to the shape implied
     * by padded ifmap and kernel.
     * @param padded_mat_ifmap Padded ifmap matrix.
     * @param padded_mat_kernel Padded kernel matrix.
     * @param mat_ofmap Ofmap matrix before padding.
     * @param padded_mat_ofmap Ofmap padded matrix.
     * @param mat_padder Fill value for padded cells.
     */
    Result<>
    padOutputTensor(
      const Tensor3d &padded_mat_ifmap,
      const Tensor3d &padded_mat_kernel,
      const Tensor3d &mat_ofmap,
      Tensor3d &padded_mat_ofmap,
      float mat_padder = 0.0f);

    /**
     * Pads output tensor (GEMM form) to the shape implied
     * by padded ifmap and kernel.
     * @param padded_mat_ifmap Padded ifmap matrix.
     * @param padded_mat_kernel Padded input matrix B.
     * @param mat_ofmap Output matrix before padding.
     * @param mask_ofmap Output mask before padding.
     * @param padded_mat_ofmap Output padded matrix.
     * @param padded_mask_ofmap Output padded mask.
     * @param mat_padder Fill value for matrix padding.
     * @param mask_padder Fill value for mask padding.
     */
    Result<>
    padOutputTensor(
      const Tensor3d &padded_mat_ifmap,
      const Tensor3d &padded_mat_kernel,
      const Tensor3d &mat_ofmap,
      const Tensor3d &mask_ofmap,
      Tensor3d &padded_mat_ofmap,
      Tensor3d &padded_mask_ofmap,
      float mat_padder = 0.0f,
      float mask_padder = 0.0f);
};

#endif // CPU_MAPPER_HH
