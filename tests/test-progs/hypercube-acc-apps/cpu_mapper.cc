/***************************************************************************/
/*                 HyperCube CPU Mapper Implementation File                */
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
/***************************************************************************/

/**************************** Include Libraries ****************************/
#include <unordered_set>

#include "cpu_mapper.hh"

/*********************** CPU Base Mapper Constructor ***********************/
CpuBaseMapper::CpuBaseMapper(
  const std::tuple<int, int, int> &cube_shape,
  const std::string &cube_op_mode,
  const std::string &tiling_scheme)
  : cubeShape(cube_shape), cubeOpMode(cube_op_mode),
    tilingScheme(tiling_scheme)
{
}

/************************* Get Matrix Shape Method *************************/
Result<Matrix2dShape>
CpuBaseMapper::getMatrix2dShape(
  const Matrix2d &mat)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Get matrix height and validate it is greater than zero
  Matrix2dShape mat_shape;
  mat_shape.h = mat.size();
  if (mat_shape.h == 0)
  {
    err_msg = "[" + func_name + "] matrix must have at least one row!\n";
    return Result<Matrix2dShape>::Err(err_msg);
  }
  // Get matrix width and validate it is greater than zero
  mat_shape.w = mat[0].size();
  if (mat_shape.w == 0)
  {
    err_msg = "[" + func_name + "] matrix must have at least one column!\n";
    return Result<Matrix2dShape>::Err(err_msg);
  }

  // Return matrix shape
  return Result<Matrix2dShape>::Ok(mat_shape);
}

/************************ Get Tensor 3d Shape Method ***********************/
Result<Tensor3dShape>
CpuBaseMapper::getTensor3dShape(
  const Tensor3d &tensor)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Declare local variable for tensor shape
  Tensor3dShape tensor_shape;

  // Get number of channels and validate it is greater than zero
  tensor_shape.c = tensor.size();
  if (tensor_shape.c == 0)
  {
    err_msg = "[" + func_name + "] tensor channel dimension must be > 0!\n";
    return Result<Tensor3dShape>::Err(err_msg);
  }
  // Get height and validate it is greater than zero
  tensor_shape.h = tensor[0].size();
  if (tensor_shape.h == 0)
  {
    err_msg = "[" + func_name + "] tensor height must be > 0!\n";
    return Result<Tensor3dShape>::Err(err_msg);
  }
  // Get width and validate it is greater than zero
  tensor_shape.w = tensor[0][0].size();
  if (tensor_shape.w == 0)
  {
    err_msg = "[" + func_name + "] tensor width must be > 0!\n";
    return Result<Tensor3dShape>::Err(err_msg);
  }

  // Return tensor shape
  return Result<Tensor3dShape>::Ok(tensor_shape);
}

/************************ Get Tensor 4d Shape Method ***********************/
Result<Tensor4dShape>
CpuBaseMapper::getTensor4dShape(
  const Tensor4d &tensor)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Declare local variable for tensor shape
  Tensor4dShape tensor_shape;

  // Get number of output channels and validate it is greater than zero
  tensor_shape.oc = tensor.size();
  if (tensor_shape.oc == 0)
  {
    err_msg = "[" + func_name + "] tensor output channel must be > 0!\n";
    return Result<Tensor4dShape>::Err(err_msg);
  }
  // Get number of input channels and validate it is greater than zero
  tensor_shape.ic = tensor[0].size();
  if (tensor_shape.ic == 0)
  {
    err_msg = "[" + func_name + "] tensor input channel must be > 0!\n";
    return Result<Tensor4dShape>::Err(err_msg);
  }
  // Get height and validate it is greater than zero
  tensor_shape.h = tensor[0][0].size();
  if (tensor_shape.h == 0)
  {
    err_msg = "[" + func_name + "] tensor height must be > 0!\n";
    return Result<Tensor4dShape>::Err(err_msg);
  }
  // Get width and validate it is greater than zero
  tensor_shape.w = tensor[0][0][0].size();
  if (tensor_shape.w == 0)
  {
    err_msg = "[" + func_name + "] tensor width must be > 0!\n";
    return Result<Tensor4dShape>::Err(err_msg);
  }

  // Return tensor shape
  return Result<Tensor4dShape>::Ok(tensor_shape);
}

/*************************** Get Pad Size Method ***************************/
Result<int>
CpuBaseMapper::getPadSize(int mat_dim, int cube_dim)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Validate cube dimension
  if (cube_dim <= 0)
  {
    err_msg = "[" + func_name + "] cube dimension must be greater than 0!\n";
    return Result<int>::Err(err_msg);
  }

  // Calculate padding needed to make mat_dim divisible by cube_dim
  int pad = 0;
  if (mat_dim % cube_dim != 0)
    pad = cube_dim - (mat_dim % cube_dim);

  // Return calculated pad size
  return Result<int>::Ok(pad);
}

/************************ Get Input Pad Sizes Method ***********************/
Result<>
CpuBaseMapper::getInputPadSizes(
  const Matrix2d &mat_a,
  const Matrix2d &mat_b,
  int &pad_a_h,
  int &pad_a_w,
  int &pad_b_h,
  int &pad_b_w)
{
  // Cube dimensions (x, y, z).
  int x_dim, y_dim, z_dim;
  std::tie(x_dim, y_dim, z_dim) = cubeShape;

  // Matrix A/B shapes.
  Matrix2dShape mat_a_shape, mat_b_shape;
  CALL_FUNC(getMatrix2dShape(mat_a), &mat_a_shape);
  CALL_FUNC(getMatrix2dShape(mat_b), &mat_b_shape);

  // Mode-specific axis mapping.
  if (cubeOpMode == "vi") {
    // Input A: rows -> Y, cols -> Z
    CALL_FUNC(getPadSize(mat_a_shape.h, y_dim), &pad_a_h);
    CALL_FUNC(getPadSize(mat_a_shape.w, z_dim), &pad_a_w);
    // Input B: rows -> Z, cols -> X
    CALL_FUNC(getPadSize(mat_b_shape.h, z_dim), &pad_b_h);
    CALL_FUNC(getPadSize(mat_b_shape.w, x_dim), &pad_b_w);
  } else if (cubeOpMode == "vw") {
    // Input A: rows -> Z, cols -> X
    CALL_FUNC(getPadSize(mat_a_shape.h, z_dim), &pad_a_h);
    CALL_FUNC(getPadSize(mat_a_shape.w, x_dim), &pad_a_w);
    // Input B: rows -> X, cols -> Y
    CALL_FUNC(getPadSize(mat_b_shape.h, x_dim), &pad_b_h);
    CALL_FUNC(getPadSize(mat_b_shape.w, y_dim), &pad_b_w);
  } else {
    // Input A: rows -> Z, cols -> Y
    CALL_FUNC(getPadSize(mat_a_shape.h, z_dim), &pad_a_h);
    CALL_FUNC(getPadSize(mat_a_shape.w, y_dim), &pad_a_w);
    // Input B: rows -> Y, cols -> X
    CALL_FUNC(getPadSize(mat_b_shape.h, y_dim), &pad_b_h);
    CALL_FUNC(getPadSize(mat_b_shape.w, x_dim), &pad_b_w);
  }

  // Return success
  return Result<>::Ok();
}

/***************************** PadMatrix Method ****************************/
Result<>
CpuBaseMapper::padMatrix(
  const Matrix2d &mat,
  int pad_h,
  int pad_w,
  float padder,
  Matrix2d &padded_mat)
{
  // Get matrix shape
  Matrix2dShape mat_shape;
  CALL_FUNC(getMatrix2dShape(mat), &mat_shape);

  // Calculate shape of padded matrix
  int padded_h = mat_shape.h + pad_h;
  int padded_w = mat_shape.w + pad_w;

  // Initialize padded matrix with padder values
  padded_mat.assign(padded_h, Vector1d(padded_w, padder));
  // Copy original matrix values to the padded matrix
  for (int r = 0; r < mat_shape.h; ++r) {
    for (int c = 0; c < mat_shape.w; ++c) {
      padded_mat[r][c] = mat[r][c];
    }
  }

  // Return success
  return Result<>::Ok();
}

/****************************** PadMask Method *****************************/
Result<>
CpuBaseMapper::padMask(
  const Matrix2d &mask,
  int pad_h,
  int pad_w,
  float padder,
  Matrix2d &padded_mask)
{
  // Reuse matrix padding logic for masks.
  CALL_FUNC(padMatrix(mask, pad_h, pad_w, padder, padded_mask), nullptr);

  // Return success
  return Result<>::Ok();
}

/******************* PadInputMatrix Without Masks Method *******************/
Result<>
CpuBaseMapper::padInputMatrix(
  const Matrix2d &mat_a,
  const Matrix2d &mat_b,
  Matrix2d &padded_mat_a,
  Matrix2d &padded_mat_b,
  float mat_padder)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Get matrix shapes
  Matrix2dShape mat_a_shape, mat_b_shape;
  CALL_FUNC(getMatrix2dShape(mat_a), &mat_a_shape);
  CALL_FUNC(getMatrix2dShape(mat_b), &mat_b_shape);

  // Validate matrix dimensions are greater than zero
  // Operand matrices
  if (mat_a_shape.h <= 0 || mat_a_shape.w <= 0 ||
      mat_b_shape.h <= 0 || mat_b_shape.w <= 0)
  {
    err_msg = "[" + func_name + "] input matrix dimensions must be greater" +
      " than zero!\n";
    return Result<>::Err(err_msg);
  }

  // Get pad sizes for matrices A and B
  int pad_a_h, pad_a_w, pad_b_h, pad_b_w;
  CALL_FUNC(
    getInputPadSizes(mat_a, mat_b, pad_a_h, pad_a_w, pad_b_h, pad_b_w),
    nullptr);

  // Pad matrices A and B using the calculated pad sizes and padder value
  CALL_FUNC(
    padMatrix(mat_a, pad_a_h, pad_a_w, mat_padder, padded_mat_a),
    nullptr);
  CALL_FUNC(
    padMatrix(mat_b, pad_b_h, pad_b_w, mat_padder, padded_mat_b),
    nullptr);

  // Return success
  return Result<>::Ok();
}

/********************* PadInputMatrix With Masks Method ********************/
Result<>
CpuBaseMapper::padInputMatrix(
  const Matrix2d &mat_a,
  const Matrix2d &mat_b,
  const Matrix2d &mask_a,
  const Matrix2d &mask_b,
  Matrix2d &padded_mat_a,
  Matrix2d &padded_mat_b,
  Matrix2d &padded_mask_a,
  Matrix2d &padded_mask_b,
  float mat_padder,
  float mask_padder)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Get matrix shapes
  Matrix2dShape mat_a_shape, mat_b_shape;
  CALL_FUNC(getMatrix2dShape(mat_a), &mat_a_shape);
  CALL_FUNC(getMatrix2dShape(mat_b), &mat_b_shape);

  // Get mask shapes
  Matrix2dShape mask_a_shape, mask_b_shape;
  CALL_FUNC(getMatrix2dShape(mask_a), &mask_a_shape);
  CALL_FUNC(getMatrix2dShape(mask_b), &mask_b_shape);

  // Validate matrix dimensions are greater than zero
  // Operand matrices
  if (mat_a_shape.h <= 0 || mat_a_shape.w <= 0 ||
      mat_b_shape.h <= 0 || mat_b_shape.w <= 0)
  {
    err_msg = "[" + func_name + "] input matrix dimensions must be greater" +
      " than zero!\n";
    return Result<>::Err(err_msg);
  }
  // Mask matrices
  if (mask_a_shape.h <= 0 || mask_a_shape.w <= 0 ||
      mask_b_shape.h <= 0 || mask_b_shape.w <= 0)
  {
    err_msg = "[" + func_name + "] input mask matrix dimensions must be " +
      " greater than zero!\n";
    return Result<>::Err(err_msg);
  }

  // Get pad sizes for matrices A and B
  int pad_a_h, pad_a_w, pad_b_h, pad_b_w;
  CALL_FUNC(getInputPadSizes(
    mat_a, mat_b, pad_a_h, pad_a_w, pad_b_h, pad_b_w),
    nullptr);

  // Pad matrices A and B using the calculated pad sizes and padder value
  CALL_FUNC(
    padMatrix(mat_a, pad_a_h, pad_a_w, mat_padder, padded_mat_a),
    nullptr);
  CALL_FUNC(
    padMatrix(mat_b, pad_b_h, pad_b_w, mat_padder, padded_mat_b),
    nullptr);

  // Pad masks A and B using the calculated pad sizes and padder value
  CALL_FUNC(
    padMask(mask_a, pad_a_h, pad_a_w, mask_padder, padded_mask_a),
    nullptr);
  CALL_FUNC(
    padMask(mask_b, pad_b_h, pad_b_w, mask_padder, padded_mask_b),
    nullptr);

  // Return success
  return Result<>::Ok();
}

/******************* PadOutputMatrix Without Mask Method *******************/
Result<>
CpuBaseMapper::padOutputMatrix(
  const Matrix2d &padded_mat_a,
  const Matrix2d &padded_mat_b,
  const Matrix2d &mat_out,
  Matrix2d &padded_mat_out,
  float mat_padder)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Get padded input matrix shapes
  Matrix2dShape padded_a_shape, padded_b_shape;
  CALL_FUNC(getMatrix2dShape(padded_mat_a), &padded_a_shape);
  CALL_FUNC(getMatrix2dShape(padded_mat_b), &padded_b_shape);

  // Verify that each matrix has at least 1 channel, height, and width
  // Ifmap and kernel
  if ((padded_a_shape.h == 0) || (padded_a_shape.w == 0) ||
      (padded_b_shape.h == 0) || (padded_b_shape.w == 0))
  {
    err_msg = "[" + func_name + "] input matrix dimensions must be greater" +
      " than zero!\n";
    return Result<>::Err(err_msg);
  }

  // Get output matrix shape
  Matrix2dShape out_shape;
  CALL_FUNC(getMatrix2dShape(mat_out), &out_shape);

  // Verify that ofmap matrix has at least 1 channel, height, and width
  // Also verify that the ofmap matrix dimension is smaller than or equal to
  // the padded ifmap and kernel dimensions
  if ((out_shape.h == 0) || (out_shape.w == 0))
  {
    err_msg = "[" + func_name + "] output matrix dimensions must be greater" +
      " than zero!\n";
    return Result<>::Err(err_msg);
  }
  if ((out_shape.h > padded_a_shape.h) ||
      (out_shape.w > padded_b_shape.w))
  {
    err_msg = "[" + func_name + "] output matrix dimensions must be smaller " +
      "than or equal to padded input matrix dimensions!\n";
    return Result<>::Err(err_msg);
  }

  // Additional rows/cols needed on output.
  int pad_rows = padded_a_shape.h - out_shape.h;
  int pad_cols = padded_b_shape.w - out_shape.w;
  CALL_FUNC(
    padMatrix(mat_out, pad_rows, pad_cols, mat_padder, padded_mat_out),
    nullptr);

  // Return success
  return Result<>::Ok();
}

/******************** Pad OutputMatrix With Mask Method ********************/
Result<>
CpuBaseMapper::padOutputMatrix(
  const Matrix2d &padded_mat_a,
  const Matrix2d &padded_mat_b,
  const Matrix2d &mat_out,
  const Matrix2d &mask_out,
  Matrix2d &padded_mat_out,
  Matrix2d &padded_mask_out,
  float mat_padder,
  float mask_padder)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Shapes of padded inputs.
  Matrix2dShape padded_a_shape, padded_b_shape;
  CALL_FUNC(getMatrix2dShape(padded_mat_a), &padded_a_shape);
  CALL_FUNC(getMatrix2dShape(padded_mat_b), &padded_b_shape);

  // Verify that each matrix has at least 1 channel, height, and width
  // Ifmap and kernel
  if ((padded_a_shape.h == 0) || (padded_a_shape.w == 0) ||
      (padded_b_shape.h == 0) || (padded_b_shape.w == 0))
  {
    err_msg = "[" + func_name + "] input matrix dimensions must be greater" +
      " than zero!\n";
    return Result<>::Err(err_msg);
  }

 // Get output matrix shape
  Matrix2dShape out_shape, mask_out_shape;
  CALL_FUNC(getMatrix2dShape(mat_out), &out_shape);
  CALL_FUNC(getMatrix2dShape(mask_out), &mask_out_shape);

  // Verify that ofmap matrix has at least 1 channel, height, and width
  // Also verify that the ofmap matrix dimension is smaller than or equal to
  // the padded ifmap and kernel dimensions
  // Ofmap matrix
  if ((out_shape.h == 0) || (out_shape.w == 0))
  {
    err_msg = "[" + func_name + "] output matrix dimensions must be greater" +
      " than zero!\n";
    return Result<>::Err(err_msg);
  }
  if ((out_shape.h > padded_a_shape.h) ||
      (out_shape.w > padded_b_shape.w))
  {
    err_msg = "[" + func_name + "] output matrix dimensions must be smaller " +
      "than or equal to padded input matrix dimensions!\n";
    return Result<>::Err(err_msg);
  }
  // Mask ofmap matrix
  if ((mask_out_shape.h == 0) || (mask_out_shape.w == 0))
  {
    err_msg = "[" + func_name + "] output mask dimensions must be greater" +
      " than zero!\n";
    return Result<>::Err(err_msg);
  }
  if ((mask_out_shape.h > padded_a_shape.h) ||
      (mask_out_shape.w > padded_b_shape.w))
  {
    err_msg = "[" + func_name + "] output mask dimensions must be smaller " +
      "than or equal to padded input matrix dimensions!\n";
    return Result<>::Err(err_msg);
  }

  // Additional rows/cols needed on output.
  int pad_rows = padded_a_shape.h - out_shape.h;
  int pad_cols = padded_b_shape.w - out_shape.w;
  CALL_FUNC(
    padMatrix(mat_out, pad_rows, pad_cols, mat_padder, padded_mat_out),
    nullptr);
  CALL_FUNC(
    padMask(mask_out, pad_rows, pad_cols, mask_padder, padded_mask_out),
    nullptr);

  // Return success
  return Result<>::Ok();
}

/********************** CPU MatMul Mapper Constructor **********************/
CpuMatMulMapper::CpuMatMulMapper(
  const std::tuple<int, int, int> &cube_shape,
  const std::string &cube_op_mode,
  const std::string &tiling_scheme)
  : CpuBaseMapper(cube_shape, cube_op_mode, tiling_scheme)
{
}

/********************** CPU Conv2d Mapper Constructor **********************/
CpuConv2dMapper::CpuConv2dMapper(
  const std::tuple<int, int, int> &cube_shape,
  const std::string &cube_op_mode,
  const std::string &tiling_scheme,
  int stride,
  int padding,
  const std::string &matrix_transform)
  : CpuBaseMapper(cube_shape, cube_op_mode, tiling_scheme), stride(stride),
    padding(padding)
{
  // Define valid matrix transformation types
  std::unordered_set<std::string> valid_transforms = {
    "conv-k-pq-c", "conv-k-pq-cr", "conv-k-pq-cs", "conv-k-pq-crs",
    "conv-ks-pq-cr", "conv-kr-pq-cs", "conv-krs-pq-c"};
  // Validate that the provided matrix transformation type is supported
  if (valid_transforms.find(matrix_transform) == valid_transforms.end()) {
    throw std::invalid_argument("unsupported matrix transformation type");
  }
  // Assign the matrix transformation type to the class attribute
  this->matrixTransform = matrix_transform;
}

/************************* Pad Conv2d Ifmap Method *************************/
Result<>
CpuConv2dMapper::padConv2dIfmap(
  const Tensor3d &ifmap,
  Tensor3d &padded_ifmap,
  float ifmap_padder)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Get ifmap dimensions
  // Channel
  int ifmap_c = ifmap.size();
  if (ifmap_c == 0)
  {
    err_msg = "[" + func_name + "] ifmap channel dimension must be > 0!\n";
    return Result<>::Err(err_msg);
  }
  // Height
  int ifmap_h = ifmap[0].size();
  if (ifmap_h == 0)
  {
    err_msg = "[" + func_name + "] ifmap height must be > 0!\n";
    return Result<>::Err(err_msg);
  }
  // Width
  int ifmap_w = ifmap[0][0].size();
  if (ifmap_w == 0)
  {
    err_msg = "[" + func_name + "] ifmap width must be > 0!\n";
    return Result<>::Err(err_msg);
  }

  // Compute padded ifmap dimensions
  int padded_h = ifmap_h + (2 * padding);
  int padded_w = ifmap_w + (2 * padding);

  // Declare padded ifmap and initialize with padder value
  padded_ifmap.assign(
    ifmap_c,
    Matrix2d(
      padded_h, Vector1d(padded_w, ifmap_padder)));

  // Copy original ifmap values into correct locations in padded ifmap
  for (int c = 0; c < ifmap_c; ++c) {
    for (int h = padding; h < (padded_h - padding); ++h) {
      for (int w = padding; w < (padded_w - padding); ++w) {
        padded_ifmap[c][h][w] = ifmap[c][h - padding][w - padding];
      }
    }
  }

  // Return success
  return Result<>::Ok();
}

/*************** Conv2d Input To Matrix Without Masks Method ***************/
Result<>
CpuConv2dMapper::conv2dInputToMat(
  const Tensor3d &ifmap,
  const Tensor4d &kernel,
  Tensor3d &mat_ifmap,
  Tensor3d &mat_kernel)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Get ifmap dimensions
  // Channel
  int ifmap_c = ifmap.size();
  if (ifmap_c == 0)
  {
    err_msg = "[" + func_name + "] ifmap channel must be > 0!\n";
    return Result<>::Err(err_msg);
  }
  // Height
  int ifmap_h = ifmap[0].size();
  if (ifmap_h == 0)
  {
    err_msg = "[" + func_name + "] ifmap height must be > 0!\n";
    return Result<>::Err(err_msg);
  }
  // Width
  int ifmap_w = ifmap[0][0].size();
  if (ifmap_w == 0)
  {
    err_msg = "[" + func_name + "] ifmap width must be > 0!\n";
    return Result<>::Err(err_msg);
  }

  // Get kernel dimensions
  // Output channel
  int kernel_oc = kernel.size();
  if (kernel_oc == 0)
  {
    err_msg = "[" + func_name + "] kernel output channel must be > 0!\n";
    return Result<>::Err(err_msg);
  }
  // Input channel
  int kernel_ic = kernel[0].size();
  if (kernel_ic == 0)
  {
    err_msg = "[" + func_name + "] kernel input channel must be > 0!\n";
    return Result<>::Err(err_msg);
  }
  // Height
  int kernel_h = kernel[0][0].size();
  if (kernel_h == 0)
  {
    err_msg = "[" + func_name + "] kernel height must be > 0!\n";
    return Result<>::Err(err_msg);
  }
  // Width
  int kernel_w = kernel[0][0][0].size();
  if (kernel_w == 0)
  {
    err_msg = "[" + func_name + "] kernel width must be > 0!\n";
    return Result<>::Err(err_msg);
  }

  // Verify that kernel input channel matches ifmap channel
  if (kernel_ic != ifmap_c)
  {
    err_msg = "[" + func_name + "] kernel input channel must match ifmap " +
      "channel!\n";
    return Result<>::Err(err_msg);
  }

  // Calculate ofmap dimensions
  // Channel
  int ofmap_c = kernel_oc;
  // Height
  int ofmap_h = ((ifmap_h - kernel_h + stride) / stride);
  // Width
  int ofmap_w = ((ifmap_w - kernel_w + stride) / stride);

  // Local variables for index calculations
  int ifmap_c_idx, ifmap_h_idx, ifmap_w_idx;
  int kernel_oc_idx, kernel_ic_idx, kernel_h_idx, kernel_w_idx;

  // Transform input data to matrix form based on transformation type
  // Case 1: conv-k-pq-c
  if (matrixTransform == "conv-k-pq-c")
  {
    // Calculate mat_ifmap dimensions
    int mat_ifmap_c = kernel_h * kernel_w;
    int mat_ifmap_h = ifmap_c;
    int mat_ifmap_w = ofmap_h * ofmap_w;

    // Calculate mat_kernel dimensions
    int mat_kernel_c = kernel_h * kernel_w;
    int mat_kernel_h = ofmap_c;
    int mat_kernel_w = ifmap_c;

    // Initialize mat_ifmap and mat_kernel with zeroes
    mat_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Fill mat_ifmap with correct ifmap values
    for (int c = 0; c < mat_ifmap_c; ++c)
    {
      for (int h = 0; h < mat_ifmap_h; ++h)
      {
        for (int w = 0; w < mat_ifmap_w; ++w)
        {
          // Calculate ifmap indices
          ifmap_c_idx = h;
          ifmap_h_idx = ((w / ofmap_w) * stride) + (c / kernel_w);
          ifmap_w_idx = ((w % ofmap_w) * stride) + (c % kernel_w);

          // Copy ifmap value to correct location in mat_ifmap
          mat_ifmap[c][h][w] = ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];
        }
      }
    }

    // Fill mat_kernel with correct kernel values
    for (int c = 0; c < mat_kernel_c; ++c)
    {
      for (int h = 0; h < mat_kernel_h; ++h)
      {
        for (int w = 0; w < mat_kernel_w; ++w)
        {
          // Calculate kernel indices
          kernel_oc_idx = h;
          kernel_ic_idx = w;
          kernel_h_idx = c / kernel_w;
          kernel_w_idx = c % kernel_w;

          // Copy kernel value to correct location in mat_kernel
          mat_kernel[c][h][w] =
            kernel[kernel_oc_idx][kernel_ic_idx][kernel_h_idx][kernel_w_idx];
        }
      }
    }
  }
  // Case 2: conv-k-pq-cr
  else if (matrixTransform == "conv-k-pq-cr")
  {
    // Calculate mat_ifmap dimensions
    int mat_ifmap_c = kernel_h;
    int mat_ifmap_h = ifmap_c * kernel_w;
    int mat_ifmap_w = ofmap_h * ofmap_w;

    // Calculate mat_kernel dimensions
    int mat_kernel_c = kernel_h;
    int mat_kernel_h = ofmap_c;
    int mat_kernel_w = ifmap_c * kernel_w;

    // Initialize mat_ifmap and mat_kernel with zeroes
    mat_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Fill mat_ifmap with correct ifmap values
    for (int c = 0; c < mat_ifmap_c; ++c)
    {
      for (int h = 0; h < mat_ifmap_h; ++h)
      {
        for (int w = 0; w < mat_ifmap_w; ++w)
        {
          // Calculate ifmap indices
          ifmap_c_idx = h % ifmap_c;
          ifmap_h_idx = ((w / ofmap_w) * stride) + c;
          ifmap_w_idx = ((w % ofmap_w) * stride) + (h / ifmap_c);

          // Copy ifmap value to correct location in mat_ifmap
          mat_ifmap[c][h][w] = ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];
        }
      }
    }

    // Fill mat_kernel with correct kernel values
    for (int c = 0; c < mat_kernel_c; ++c)
    {
      for (int h = 0; h < mat_kernel_h; ++h)
      {
        for (int w = 0; w < mat_kernel_w; ++w)
        {
          // Calculate kernel indices
          kernel_oc_idx = h;
          kernel_ic_idx = w % kernel_ic;
          kernel_h_idx = c;
          kernel_w_idx = w / kernel_ic;

          // Copy kernel value to correct location in mat_kernel
          mat_kernel[c][h][w] =
            kernel[kernel_oc_idx][kernel_ic_idx][kernel_h_idx][kernel_w_idx];
        }
      }
    }
  }
  // Case 3: conv-k-pq-cs
  else if (matrixTransform == "conv-k-pq-cs")
  {
    // Calculate mat_ifmap dimensions
    int mat_ifmap_c = kernel_w;
    int mat_ifmap_h = ifmap_c * kernel_h;
    int mat_ifmap_w = ofmap_h * ofmap_w;

    // Calculate mat_kernel dimensions
    int mat_kernel_c = kernel_w;
    int mat_kernel_h = ofmap_c;
    int mat_kernel_w = ifmap_c * kernel_h;

    // Initialize mat_ifmap and mat_kernel with zeroes
    mat_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Fill mat_ifmap with correct ifmap values
    for (int c = 0; c < mat_ifmap_c; ++c)
    {
      for (int h = 0; h < mat_ifmap_h; ++h)
      {
        for (int w = 0; w < mat_ifmap_w; ++w)
        {
          // Calculate ifmap indices
          ifmap_c_idx = h % ifmap_c;
          ifmap_h_idx = ((w / ofmap_w) * stride) + (h / ifmap_c);
          ifmap_w_idx = ((w % ofmap_w) * stride) + c;

          // Copy ifmap value to correct location in mat_ifmap
          mat_ifmap[c][h][w] = ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];
        }
      }
    }

    // Fill mat_kernel with correct kernel values
    for (int c = 0; c < mat_kernel_c; ++c)
    {
      for (int h = 0; h < mat_kernel_h; ++h)
      {
        for (int w = 0; w < mat_kernel_w; ++w)
        {
          // Calculate kernel indices
          kernel_oc_idx = h;
          kernel_ic_idx = w % kernel_ic;
          kernel_h_idx = w / kernel_ic;
          kernel_w_idx = c;

          // Copy kernel value to correct location in mat_kernel
          mat_kernel[c][h][w] =
            kernel[kernel_oc_idx][kernel_ic_idx][kernel_h_idx][kernel_w_idx];
        }
      }
    }
  }
  // Case 4: conv-k-pq-crs
  else if (matrixTransform == "conv-k-pq-crs")
  {
    // Calculate mat_ifmap dimensions
    int mat_ifmap_c = 1;
    int mat_ifmap_h = ifmap_c * kernel_h * kernel_w;
    int mat_ifmap_w = ofmap_h * ofmap_w;

    // Calculate mat_kernel dimensions
    int mat_kernel_c = 1;
    int mat_kernel_h = ofmap_c;
    int mat_kernel_w = ifmap_c * kernel_h * kernel_w;

    // Initialize mat_ifmap and mat_kernel with zeroes
    mat_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Fill mat_ifmap with correct ifmap values
    for (int c = 0; c < mat_ifmap_c; ++c)
    {
      for (int h = 0; h < mat_ifmap_h; ++h)
      {
        for (int w = 0; w < mat_ifmap_w; ++w)
        {
          // Calculate ifmap indices
          ifmap_c_idx = h / (kernel_h * kernel_w);
          ifmap_h_idx = ((w / ofmap_w) * stride) +
            ((h % (kernel_h * kernel_w)) / kernel_w);
          ifmap_w_idx = ((w % ofmap_w) * stride) +
            ((h % (kernel_h * kernel_w)) % kernel_w);

          // Copy ifmap value to correct location in mat_ifmap
          mat_ifmap[c][h][w] = ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];
        }
      }
    }

    // Fill mat_kernel with correct kernel values
    for (int c = 0; c < mat_kernel_c; ++c)
    {
      for (int h = 0; h < mat_kernel_h; ++h)
      {
        for (int w = 0; w < mat_kernel_w; ++w)
        {
          // Calculate kernel indices
          kernel_oc_idx = h;
          kernel_ic_idx = (w / (kernel_h * kernel_w));
          kernel_h_idx = (w % (kernel_h * kernel_w)) / kernel_w;
          kernel_w_idx = (w % (kernel_h * kernel_w)) % kernel_w;

          // Copy kernel value to correct location in mat_kernel
          mat_kernel[c][h][w] =
            kernel[kernel_oc_idx][kernel_ic_idx][kernel_h_idx][kernel_w_idx];
        }
      }
    }
  }
  // Case 5: conv-ks-pq-cr
  else if (matrixTransform == "conv-ks-pq-cr")
  {
    // Calculate mat_ifmap dimensions
    int mat_ifmap_c = kernel_h;
    int mat_ifmap_h = ifmap_c;
    int mat_ifmap_w = ifmap_h * ifmap_w;

    // Calculate mat_kernel dimensions
    int mat_kernel_c = kernel_h;
    int mat_kernel_h = ofmap_c * kernel_w;
    int mat_kernel_w = ifmap_c;

    // Initialize mat_ifmap and mat_kernel with zeroes
    mat_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Fill mat_ifmap with correct ifmap values
    for (int c = 0; c < mat_ifmap_c; ++c)
    {
      for (int h = 0; h < mat_ifmap_h; ++h)
      {
        for (int w = 0; w < mat_ifmap_w; ++w)
        {
          // Calculate ifmap indices
          ifmap_c_idx = h;
          ifmap_h_idx = w / ifmap_w;
          ifmap_w_idx = w % ifmap_w;

          // Copy ifmap value to correct location in mat_ifmap
          mat_ifmap[c][h][w] = ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];
        }
      }
    }

    // Fill mat_kernel with correct kernel values
    for (int c = 0; c < mat_kernel_c; ++c)
    {
      for (int h = 0; h < mat_kernel_h; ++h)
      {
        for (int w = 0; w < mat_kernel_w; ++w)
        {
          // Calculate kernel indices
          kernel_oc_idx = h / kernel_w;
          kernel_ic_idx = w;
          kernel_h_idx = c;
          kernel_w_idx = h % kernel_w;

          // Copy kernel value to correct location in mat_kernel
          mat_kernel[c][h][w] =
            kernel[kernel_oc_idx][kernel_ic_idx][kernel_h_idx][kernel_w_idx];
        }
      }
    }
  }
  // Case 6: conv-kr-pq-cs
  else if (matrixTransform == "conv-kr-pq-cs")
  {
    // Calculate mat_ifmap dimensions
    int mat_ifmap_c = kernel_w;
    int mat_ifmap_h = ifmap_c;
    int mat_ifmap_w = ifmap_h * ifmap_w;

    // Calculate mat_kernel dimensions
    int mat_kernel_c = kernel_w;
    int mat_kernel_h = ofmap_c * kernel_h;
    int mat_kernel_w = ifmap_c;

    // Initialize mat_ifmap and mat_kernel with zeroes
    mat_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Fill mat_ifmap with correct ifmap values
    for (int c = 0; c < mat_ifmap_c; ++c)
    {
      for (int h = 0; h < mat_ifmap_h; ++h)
      {
        for (int w = 0; w < mat_ifmap_w; ++w)
        {
          // Calculate ifmap indices
          ifmap_c_idx = h;
          ifmap_h_idx = w / ifmap_w;
          ifmap_w_idx = w % ifmap_w;

          // Copy ifmap value to correct location in mat_ifmap
          mat_ifmap[c][h][w] = ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];
        }
      }
    }

    // Fill mat_kernel with correct kernel values
    for (int c = 0; c < mat_kernel_c; ++c)
    {
      for (int h = 0; h < mat_kernel_h; ++h)
      {
        for (int w = 0; w < mat_kernel_w; ++w)
        {
          // Calculate kernel indices
          kernel_oc_idx = h / kernel_h;
          kernel_ic_idx = w;
          kernel_h_idx = h % kernel_h;
          kernel_w_idx = c;

          // Copy kernel value to correct location in mat_kernel
          mat_kernel[c][h][w] =
            kernel[kernel_oc_idx][kernel_ic_idx][kernel_h_idx][kernel_w_idx];
        }
      }
    }
  }
  // Case 7: conv-krs-pq-c
  else
  {
    // Calculate mat_ifmap dimensions
    int mat_ifmap_c = 1;
    int mat_ifmap_h = ifmap_c;
    int mat_ifmap_w = ifmap_h * ifmap_w;

    // Calculate mat_kernel dimensions
    int mat_kernel_c = 1;
    int mat_kernel_h = ofmap_c * kernel_h * kernel_w;
    int mat_kernel_w = ifmap_c;

    // Initialize mat_ifmap and mat_kernel with zeroes
    mat_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Fill mat_ifmap with correct ifmap values
    for (int c = 0; c < mat_ifmap_c; ++c)
    {
      for (int h = 0; h < mat_ifmap_h; ++h)
      {
        for (int w = 0; w < mat_ifmap_w; ++w)
        {
          // Calculate ifmap indices
          ifmap_c_idx = h;
          ifmap_h_idx = w / ifmap_w;
          ifmap_w_idx = w % ifmap_w;

          // Copy ifmap value to correct location in mat_ifmap
          mat_ifmap[c][h][w] = ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];
        }
      }
    }

    // Fill mat_kernel with correct kernel values
    for (int c = 0; c < mat_kernel_c; ++c)
    {
      for (int h = 0; h < mat_kernel_h; ++h)
      {
        for (int w = 0; w < mat_kernel_w; ++w)
        {
          // Calculate kernel indices
          kernel_oc_idx = h / (kernel_h * kernel_w);
          kernel_ic_idx = w;
          kernel_h_idx = (h % (kernel_h * kernel_w)) / kernel_w;
          kernel_w_idx = (h % (kernel_h * kernel_w)) % kernel_w;

          // Copy kernel value to correct location in mat_kernel
          mat_kernel[c][h][w] =
            kernel[kernel_oc_idx][kernel_ic_idx][kernel_h_idx][kernel_w_idx];
        }
      }
    }
  }

  // Return success
  return Result<>::Ok();
}

/******************* Postprocess Conv2d GEMM Ofmap Method ******************/
Result<>
CpuConv2dMapper::postprocessGemmOfmap(
  const Tensor3d &padded_mat_ofmap,
  Tensor3d &ofmap,
  Tensor3dShape mat_ofmap_shape,
  Tensor3dShape ofmap_shape)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Verify padded ofmap matrix dimensions are valid
  // Channel
  if ((padded_mat_ofmap.size() == 0) ||
      (padded_mat_ofmap.size() < mat_ofmap_shape.c))
  {
    err_msg = "[" + func_name + "] invalid padded ofmap channel dimension!\n";
    return Result<>::Err(err_msg);
  }
  // Height
  if ((padded_mat_ofmap[0].size() == 0) ||
      (padded_mat_ofmap[0].size() < mat_ofmap_shape.h))
  {
    err_msg = "[" + func_name + "] invalid padded ofmap height dimension!\n";
    return Result<>::Err(err_msg);
  }
  // Width
  if ((padded_mat_ofmap[0][0].size() == 0) ||
      (padded_mat_ofmap[0][0].size() < mat_ofmap_shape.w))
  {
    err_msg = "[" + func_name + "] invalid padded ofmap width dimension!\n";
    return Result<>::Err(err_msg);
  }

  // Declare tensor for storing unpadded partial ofmap matrix
  Tensor3d partial_mat_ofmap;
  CALL_FUNC(initTensor3d(partial_mat_ofmap, mat_ofmap_shape, 0), nullptr);

  // Unpad the ofmap matrix
  for (int c = 0; c < mat_ofmap_shape.c; ++c)
  {
    for (int h = 0; h < mat_ofmap_shape.h; ++h)
    {
      for (int w = 0; w < mat_ofmap_shape.w; ++w)
      {
        partial_mat_ofmap[c][h][w] = padded_mat_ofmap[c][h][w];
      }
    }
  }

  // Convert ofmap from matrix form back to tensor form on transformation type
  // Case 1: im2col transformation
  if ((matrixTransform == "conv-k-pq-c") ||
      (matrixTransform == "conv-k-pq-cr") ||
      (matrixTransform == "conv-k-pq-cs") ||
      (matrixTransform == "conv-k-pq-crs"))
  {
    // Initialize matrix for storing accumulated ofmap values
    Matrix2d acc_mat_ofmap;
    Matrix2dShape acc_mat_ofmap_shape = {mat_ofmap_shape.h, mat_ofmap_shape.w};
    CALL_FUNC(initMatrix2d(acc_mat_ofmap, acc_mat_ofmap_shape, 0), nullptr);

    // Perform reduction along the channel
    for (int h = 0; h < mat_ofmap_shape.h; ++h)
    {
      for (int w = 0; w < mat_ofmap_shape.w; ++w)
      {
        for (int c = 0; c < mat_ofmap_shape.c; ++c)
        {
          acc_mat_ofmap[h][w] += partial_mat_ofmap[c][h][w];
        }
      }
    }
    // Convert mat_ofmap to ofmap tensor form
    for (int c = 0; c < ofmap_shape.c; ++c)
    {
      for (int h = 0; h < ofmap_shape.h; ++h)
      {
        for (int w = 0; w < ofmap_shape.w; ++w)
        {
          ofmap[c][h][w] = acc_mat_ofmap[c][(h * ofmap_shape.w) + w];
        }
      }
    }
  }

  // Case 2: kernel-based transformation
  else
  {
    err_msg = "[" + func_name + "] postprocessing for kernel-based " +
      "transformations are not yet implemented!\n";
    return Result<>::Err(err_msg);
  }

  // Return success
  return Result<>::Ok();
}

/***************** Conv2d Input To Matrix With Masks Method ****************/
Result<>
CpuConv2dMapper::conv2dInputToMat(
  const Tensor3d &ifmap,
  const Tensor4d &kernel,
  const Tensor3d &mask_ifmap,
  const Tensor4d &mask_kernel,
  Tensor3d &mat_ifmap,
  Tensor3d &mat_kernel,
  Tensor3d &mat_mask_ifmap,
  Tensor3d &mat_mask_kernel)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Get ifmap dimensions
  // Channel
  int ifmap_c = ifmap.size();
  if (ifmap_c == 0)
  {
    err_msg = "[" + func_name + "] ifmap channel must be > 0!\n";
    return Result<>::Err(err_msg);
  }
  // Height
  int ifmap_h = ifmap[0].size();
  if (ifmap_h == 0)
  {
    err_msg = "[" + func_name + "] ifmap height must be > 0!\n";
    return Result<>::Err(err_msg);
  }
  // Width
  int ifmap_w = ifmap[0][0].size();
  if (ifmap_w == 0)
  {
    err_msg = "[" + func_name + "] ifmap width must be > 0!\n";
    return Result<>::Err(err_msg);
  }

  // Get mask ifmap dimensions
  int mask_ifmap_c = mask_ifmap.size();
  if (mask_ifmap_c != ifmap_c)
  {
    err_msg = "[" + func_name + "] mask_ifmap_c must match ifmap_c!\n";
    return Result<>::Err(err_msg);
  }
  int mask_ifmap_h = mask_ifmap[0].size();
  if (mask_ifmap_h != ifmap_h)
  {
    err_msg = "[" + func_name + "] mask_ifmap_h must match ifmap_h!\n";
    return Result<>::Err(err_msg);
  }
  int mask_ifmap_w = mask_ifmap[0][0].size();
  if (mask_ifmap_w != ifmap_w)
  {
    err_msg = "[" + func_name + "] mask_ifmap_w must match ifmap_w!\n";
    return Result<>::Err(err_msg);
  }

  // Get kernel dimensions
  // Output channel
  int kernel_oc = kernel.size();
  if (kernel_oc == 0)
  {
    err_msg = "[" + func_name + "] kernel output channel must be > 0!\n";
    return Result<>::Err(err_msg);
  }
  // Input channel
  int kernel_ic = kernel[0].size();
  if (kernel_ic == 0)
  {
    err_msg = "[" + func_name + "] kernel input channel must be > 0!\n";
    return Result<>::Err(err_msg);
  }
  // Height
  int kernel_h = kernel[0][0].size();
  if (kernel_h == 0)
  {
    err_msg = "[" + func_name + "] kernel height must be > 0!\n";
    return Result<>::Err(err_msg);
  }
  // Width
  int kernel_w = kernel[0][0][0].size();
  if (kernel_w == 0)
  {
    err_msg = "[" + func_name + "] kernel width must be > 0!\n";
    return Result<>::Err(err_msg);
  }

  // Get mask kernel dimensions
  int mask_kernel_oc = mask_kernel.size();
  if (mask_kernel_oc != kernel_oc)
  {
    err_msg = "[" + func_name + "] mask_kernel_oc must match kernel_oc!\n";
    return Result<>::Err(err_msg);
  }
  int mask_kernel_ic = mask_kernel[0].size();
  if (mask_kernel_ic != kernel_ic)
  {
    err_msg = "[" + func_name + "] mask_kernel_ic must match kernel_ic!\n";
    return Result<>::Err(err_msg);
  }
  int mask_kernel_h = mask_kernel[0][0].size();
  if (mask_kernel_h != kernel_h)
  {
    err_msg = "[" + func_name + "] mask_kernel_h must match kernel_h!\n";
    return Result<>::Err(err_msg);
  }
  int mask_kernel_w = mask_kernel[0][0][0].size();
  if (mask_kernel_w != kernel_w)
  {
    err_msg = "[" + func_name + "] mask_kernel_w must match kernel_w!\n";
    return Result<>::Err(err_msg);
  }

  // Calculate ofmap dimensions
  // Channel
  int ofmap_c = kernel_oc;
  // Height
  int ofmap_h = ((ifmap_h - kernel_h + stride) / stride);
  // Width
  int ofmap_w = ((ifmap_w - kernel_w + stride) / stride);

  // Local variables for index calculations
  int ifmap_c_idx, ifmap_h_idx, ifmap_w_idx;
  int kernel_oc_idx, kernel_ic_idx, kernel_h_idx, kernel_w_idx;

  // Transform input data to matrix form based on transformation type
  // Case 1: conv-k-pq-c
  if (matrixTransform == "conv-k-pq-c")
  {
    // Calculate mat_ifmap dimensions
    int mat_ifmap_c = kernel_h * kernel_w;
    int mat_ifmap_h = ifmap_c;
    int mat_ifmap_w = ofmap_h * ofmap_w;

    // Calculate mat_kernel dimensions
    int mat_kernel_c = kernel_h * kernel_w;
    int mat_kernel_h = ofmap_c;
    int mat_kernel_w = ifmap_c;

    // Initialize mat_ifmap and mat_kernel with zeroes
    mat_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Initialize mat_mask_ifmap and mat_mask_kernel with zeroes
    mat_mask_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_mask_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Fill mat_ifmap with correct ifmap values
    for (int c = 0; c < mat_ifmap_c; ++c)
    {
      for (int h = 0; h < mat_ifmap_h; ++h)
      {
        for (int w = 0; w < mat_ifmap_w; ++w)
        {
          // Calculate ifmap indices
          ifmap_c_idx = h;
          ifmap_h_idx = ((w / ofmap_w) * stride) + (c / kernel_w);
          ifmap_w_idx = ((w % ofmap_w) * stride) + (c % kernel_w);

          // Copy ifmap value to correct location in mat_ifmap
          mat_ifmap[c][h][w] = ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];

          // Copy mask ifmap value to correct location in mat_mask_ifmap
          mat_mask_ifmap[c][h][w] =
            mask_ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];
        }
      }
    }

    // Fill mat_kernel with correct kernel values
    for (int c = 0; c < mat_kernel_c; ++c)
    {
      for (int h = 0; h < mat_kernel_h; ++h)
      {
        for (int w = 0; w < mat_kernel_w; ++w)
        {
          // Calculate kernel indices
          kernel_oc_idx = h;
          kernel_ic_idx = w;
          kernel_h_idx = c / kernel_w;
          kernel_w_idx = c % kernel_w;

          // Copy kernel value to correct location in mat_kernel
          mat_kernel[c][h][w] =
            kernel[kernel_oc_idx][kernel_ic_idx][kernel_h_idx][kernel_w_idx];

          // Copy mask kernel value to correct location in mat_mask_kernel
          mat_mask_kernel[c][h][w] =
            mask_kernel[kernel_oc_idx][kernel_ic_idx]
              [kernel_h_idx][kernel_w_idx];
        }
      }
    }
  }
  // Case 2: conv-k-pq-cr
  else if (matrixTransform == "conv-k-pq-cr")
  {
    // Calculate mat_ifmap dimensions
    int mat_ifmap_c = kernel_h;
    int mat_ifmap_h = ifmap_c * kernel_w;
    int mat_ifmap_w = ofmap_h * ofmap_w;

    // Calculate mat_kernel dimensions
    int mat_kernel_c = kernel_h;
    int mat_kernel_h = ofmap_c;
    int mat_kernel_w = ifmap_c * kernel_w;

    // Initialize mat_ifmap and mat_kernel with zeroes
    mat_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Initialize mat_mask_ifmap and mat_mask_kernel with zeroes
    mat_mask_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_mask_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Fill mat_ifmap with correct ifmap values
    for (int c = 0; c < mat_ifmap_c; ++c)
    {
      for (int h = 0; h < mat_ifmap_h; ++h)
      {
        for (int w = 0; w < mat_ifmap_w; ++w)
        {
          // Calculate ifmap indices
          ifmap_c_idx = h % ifmap_c;
          ifmap_h_idx = ((w / ofmap_w) * stride) + c;
          ifmap_w_idx = ((w % ofmap_w) * stride) + (h / ifmap_c);

          // Copy ifmap value to correct location in mat_ifmap
          mat_ifmap[c][h][w] = ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];

          // Copy mask ifmap value to correct location in mat_mask_ifmap
          mat_mask_ifmap[c][h][w] =
            mask_ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];
        }
      }
    }

    // Fill mat_kernel with correct kernel values
    for (int c = 0; c < mat_kernel_c; ++c)
    {
      for (int h = 0; h < mat_kernel_h; ++h)
      {
        for (int w = 0; w < mat_kernel_w; ++w)
        {
          // Calculate kernel indices
          kernel_oc_idx = h;
          kernel_ic_idx = w % kernel_ic;
          kernel_h_idx = c;
          kernel_w_idx = w / kernel_ic;

          // Copy kernel value to correct location in mat_kernel
          mat_kernel[c][h][w] =
            kernel[kernel_oc_idx][kernel_ic_idx][kernel_h_idx][kernel_w_idx];

          // Copy mask kernel value to correct location in mat_mask_kernel
          mat_mask_kernel[c][h][w] =
            mask_kernel[kernel_oc_idx][kernel_ic_idx]
              [kernel_h_idx][kernel_w_idx];
        }
      }
    }
  }
  // Case 3: conv-k-pq-cs
  else if (matrixTransform == "conv-k-pq-cs")
  {
    // Calculate mat_ifmap dimensions
    int mat_ifmap_c = kernel_w;
    int mat_ifmap_h = ifmap_c * kernel_h;
    int mat_ifmap_w = ofmap_h * ofmap_w;

    // Calculate mat_kernel dimensions
    int mat_kernel_c = kernel_w;
    int mat_kernel_h = ofmap_c;
    int mat_kernel_w = ifmap_c * kernel_h;

    // Initialize mat_ifmap and mat_kernel with zeroes
    mat_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Initialize mat_mask_ifmap and mat_mask_kernel with zeroes
    mat_mask_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_mask_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Fill mat_ifmap with correct ifmap values
    for (int c = 0; c < mat_ifmap_c; ++c)
    {
      for (int h = 0; h < mat_ifmap_h; ++h)
      {
        for (int w = 0; w < mat_ifmap_w; ++w)
        {
          // Calculate ifmap indices
          ifmap_c_idx = h % ifmap_c;
          ifmap_h_idx = ((w / ofmap_w) * stride) + (h / ifmap_c);
          ifmap_w_idx = ((w % ofmap_w) * stride) + c;

          // Copy ifmap value to correct location in mat_ifmap
          mat_ifmap[c][h][w] = ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];

          // Copy mask ifmap value to correct location in mat_mask_ifmap
          mat_mask_ifmap[c][h][w] =
            mask_ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];
        }
      }
    }

    // Fill mat_kernel with correct kernel values
    for (int c = 0; c < mat_kernel_c; ++c)
    {
      for (int h = 0; h < mat_kernel_h; ++h)
      {
        for (int w = 0; w < mat_kernel_w; ++w)
        {
          // Calculate kernel indices
          kernel_oc_idx = h;
          kernel_ic_idx = w % kernel_ic;
          kernel_h_idx = w / kernel_ic;
          kernel_w_idx = c;

          // Copy kernel value to correct location in mat_kernel
          mat_kernel[c][h][w] =
            kernel[kernel_oc_idx][kernel_ic_idx][kernel_h_idx][kernel_w_idx];

          // Copy mask kernel value to correct location in mat_mask_kernel
          mat_mask_kernel[c][h][w] =
            mask_kernel[kernel_oc_idx][kernel_ic_idx]
              [kernel_h_idx][kernel_w_idx];
        }
      }
    }
  }
  // Case 4: conv-k-pq-crs
  else if (matrixTransform == "conv-k-pq-crs")
  {
    // Calculate mat_ifmap dimensions
    int mat_ifmap_c = 1;
    int mat_ifmap_h = ifmap_c * kernel_h * kernel_w;
    int mat_ifmap_w = ofmap_h * ofmap_w;

    // Calculate mat_kernel dimensions
    int mat_kernel_c = 1;
    int mat_kernel_h = ofmap_c;
    int mat_kernel_w = ifmap_c * kernel_h * kernel_w;

    // Initialize mat_ifmap and mat_kernel with zeroes
    mat_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Initialize mat_mask_ifmap and mat_mask_kernel with zeroes
    mat_mask_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_mask_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Fill mat_ifmap with correct ifmap values
    for (int c = 0; c < mat_ifmap_c; ++c)
    {
      for (int h = 0; h < mat_ifmap_h; ++h)
      {
        for (int w = 0; w < mat_ifmap_w; ++w)
        {
          // Calculate ifmap indices
          ifmap_c_idx = h / (kernel_h * kernel_w);
          ifmap_h_idx = ((w / ofmap_w) * stride) +
            ((h % (kernel_h * kernel_w)) / kernel_w);
          ifmap_w_idx = ((w % ofmap_w) * stride) +
            ((h % (kernel_h * kernel_w)) % kernel_w);

          // Copy ifmap value to correct location in mat_ifmap
          mat_ifmap[c][h][w] = ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];

          // Copy mask ifmap value to correct location in mat_mask_ifmap
          mat_mask_ifmap[c][h][w] =
            mask_ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];
        }
      }
    }

    // Fill mat_kernel with correct kernel values
    for (int c = 0; c < mat_kernel_c; ++c)
    {
      for (int h = 0; h < mat_kernel_h; ++h)
      {
        for (int w = 0; w < mat_kernel_w; ++w)
        {
          // Calculate kernel indices
          kernel_oc_idx = h;
          kernel_ic_idx = (w / (kernel_h * kernel_w));
          kernel_h_idx = (w % (kernel_h * kernel_w)) / kernel_w;
          kernel_w_idx = (w % (kernel_h * kernel_w)) % kernel_w;

          // Copy kernel value to correct location in mat_kernel
          mat_kernel[c][h][w] =
            kernel[kernel_oc_idx][kernel_ic_idx][kernel_h_idx][kernel_w_idx];

          // Copy mask kernel value to correct location in mat_mask_kernel
          mat_mask_kernel[c][h][w] =
            mask_kernel[kernel_oc_idx][kernel_ic_idx]
              [kernel_h_idx][kernel_w_idx];
        }
      }
    }
  }
  // Case 5: conv-ks-pq-cr
  else if (matrixTransform == "conv-ks-pq-cr")
  {
    // Calculate mat_ifmap dimensions
    int mat_ifmap_c = kernel_h;
    int mat_ifmap_h = ifmap_c;
    int mat_ifmap_w = ifmap_h * ifmap_w;

    // Calculate mat_kernel dimensions
    int mat_kernel_c = kernel_h;
    int mat_kernel_h = ofmap_c * kernel_w;
    int mat_kernel_w = ifmap_c;

    // Initialize mat_ifmap and mat_kernel with zeroes
    mat_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Initialize mat_mask_ifmap and mat_mask_kernel with zeroes
    mat_mask_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_mask_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Fill mat_ifmap with correct ifmap values
    for (int c = 0; c < mat_ifmap_c; ++c)
    {
      for (int h = 0; h < mat_ifmap_h; ++h)
      {
        for (int w = 0; w < mat_ifmap_w; ++w)
        {
          // Calculate ifmap indices
          ifmap_c_idx = h;
          ifmap_h_idx = w / ifmap_w;
          ifmap_w_idx = w % ifmap_w;

          // Copy ifmap value to correct location in mat_ifmap
          mat_ifmap[c][h][w] = ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];

          // Copy mask ifmap value to correct location in mat_mask_ifmap
          mat_mask_ifmap[c][h][w] =
            mask_ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];
        }
      }
    }

    // Fill mat_kernel with correct kernel values
    for (int c = 0; c < mat_kernel_c; ++c)
    {
      for (int h = 0; h < mat_kernel_h; ++h)
      {
        for (int w = 0; w < mat_kernel_w; ++w)
        {
          // Calculate kernel indices
          kernel_oc_idx = h / kernel_w;
          kernel_ic_idx = w;
          kernel_h_idx = c;
          kernel_w_idx = h % kernel_w;

          // Copy kernel value to correct location in mat_kernel
          mat_kernel[c][h][w] =
            kernel[kernel_oc_idx][kernel_ic_idx][kernel_h_idx][kernel_w_idx];

          // Copy mask kernel value to correct location in mat_mask_kernel
          mat_mask_kernel[c][h][w] =
            mask_kernel[kernel_oc_idx][kernel_ic_idx]
              [kernel_h_idx][kernel_w_idx];
        }
      }
    }
  }
  // Case 6: conv-kr-pq-cs
  else if (matrixTransform == "conv-kr-pq-cs")
  {
    // Calculate mat_ifmap dimensions
    int mat_ifmap_c = kernel_w;
    int mat_ifmap_h = ifmap_c;
    int mat_ifmap_w = ifmap_h * ifmap_w;

    // Calculate mat_kernel dimensions
    int mat_kernel_c = kernel_w;
    int mat_kernel_h = ofmap_c * kernel_h;
    int mat_kernel_w = ifmap_c;

    // Initialize mat_ifmap and mat_kernel with zeroes
    mat_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Initialize mat_mask_ifmap and mat_mask_kernel with zeroes
    mat_mask_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_mask_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Fill mat_ifmap with correct ifmap values
    for (int c = 0; c < mat_ifmap_c; ++c)
    {
      for (int h = 0; h < mat_ifmap_h; ++h)
      {
        for (int w = 0; w < mat_ifmap_w; ++w)
        {
          // Calculate ifmap indices
          ifmap_c_idx = h;
          ifmap_h_idx = w / ifmap_w;
          ifmap_w_idx = w % ifmap_w;

          // Copy ifmap value to correct location in mat_ifmap
          mat_ifmap[c][h][w] = ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];

          // Copy mask ifmap value to correct location in mat_mask_ifmap
          mat_mask_ifmap[c][h][w] =
            mask_ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];
        }
      }
    }

    // Fill mat_kernel with correct kernel values
    for (int c = 0; c < mat_kernel_c; ++c)
    {
      for (int h = 0; h < mat_kernel_h; ++h)
      {
        for (int w = 0; w < mat_kernel_w; ++w)
        {
          // Calculate kernel indices
          kernel_oc_idx = h / kernel_h;
          kernel_ic_idx = w;
          kernel_h_idx = h % kernel_h;
          kernel_w_idx = c;

          // Copy kernel value to correct location in mat_kernel
          mat_kernel[c][h][w] =
            kernel[kernel_oc_idx][kernel_ic_idx][kernel_h_idx][kernel_w_idx];

          // Copy mask kernel value to correct location in mat_mask_kernel
          mat_mask_kernel[c][h][w] =
            mask_kernel[kernel_oc_idx][kernel_ic_idx]
              [kernel_h_idx][kernel_w_idx];
        }
      }
    }
  }
  // Case 7: conv-krs-pq-c
  else
  {
    // Calculate mat_ifmap dimensions
    int mat_ifmap_c = 1;
    int mat_ifmap_h = ifmap_c;
    int mat_ifmap_w = ifmap_h * ifmap_w;

    // Calculate mat_kernel dimensions
    int mat_kernel_c = 1;
    int mat_kernel_h = ofmap_c * kernel_h * kernel_w;
    int mat_kernel_w = ifmap_c;

    // Initialize mat_ifmap and mat_kernel with zeroes
    mat_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Initialize mat_mask_ifmap and mat_mask_kernel with zeroes
    mat_mask_ifmap.assign(
      mat_ifmap_c, Matrix2d(
        mat_ifmap_h, Vector1d(mat_ifmap_w, 0.0f)));
    mat_mask_kernel.assign(
      mat_kernel_c, Matrix2d(
        mat_kernel_h, Vector1d(mat_kernel_w, 0.0f)));

    // Fill mat_ifmap with correct ifmap values
    for (int c = 0; c < mat_ifmap_c; ++c)
    {
      for (int h = 0; h < mat_ifmap_h; ++h)
      {
        for (int w = 0; w < mat_ifmap_w; ++w)
        {
          // Calculate ifmap indices
          ifmap_c_idx = h;
          ifmap_h_idx = w / ifmap_w;
          ifmap_w_idx = w % ifmap_w;

          // Copy ifmap value to correct location in mat_ifmap
          mat_ifmap[c][h][w] = ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];

          // Copy mask ifmap value to correct location in mat_mask_ifmap
          mat_mask_ifmap[c][h][w] =
            mask_ifmap[ifmap_c_idx][ifmap_h_idx][ifmap_w_idx];
        }
      }
    }

    // Fill mat_kernel with correct kernel values
    for (int c = 0; c < mat_kernel_c; ++c)
    {
      for (int h = 0; h < mat_kernel_h; ++h)
      {
        for (int w = 0; w < mat_kernel_w; ++w)
        {
          // Calculate kernel indices
          kernel_oc_idx = h / (kernel_h * kernel_w);
          kernel_ic_idx = w;
          kernel_h_idx = (h % (kernel_h * kernel_w)) / kernel_w;
          kernel_w_idx = (h % (kernel_h * kernel_w)) % kernel_w;

          // Copy kernel value to correct location in mat_kernel
          mat_kernel[c][h][w] =
            kernel[kernel_oc_idx][kernel_ic_idx][kernel_h_idx][kernel_w_idx];

          // Copy mask kernel value to correct location in mat_mask_kernel
          mat_mask_kernel[c][h][w] =
            mask_kernel[kernel_oc_idx][kernel_ic_idx]
              [kernel_h_idx][kernel_w_idx];
        }
      }
    }
  }

  // Return success
  return Result<>::Ok();
}

/************** Conv2d Pad Input Tensors Without Masks Method **************/
Result<>
CpuConv2dMapper::padInputTensor(
  const Tensor3d &mat_ifmap,
  const Tensor3d &mat_kernel,
  Tensor3d &padded_mat_ifmap,
  Tensor3d &padded_mat_kernel,
  float mat_padder)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Get tensor dimensions
  Tensor3dShape mat_ifmap_shape, mat_kernel_shape;
  CALL_FUNC(getTensor3dShape(mat_ifmap), &mat_ifmap_shape);
  CALL_FUNC(getTensor3dShape(mat_kernel), &mat_kernel_shape);

  // Verify that each matrix has at least 1 channel, height, and width
  // Ifmap and kernel
  if ((mat_ifmap_shape.c == 0) || (mat_ifmap_shape.h == 0) ||
      (mat_ifmap_shape.w == 0) || (mat_kernel_shape.c == 0) ||
      (mat_kernel_shape.h == 0) || (mat_kernel_shape.w == 0))
  {
    err_msg = "[" + func_name + "] input matrix dimensions must be greater" +
      " than zero!\n";
    return Result<>::Err(err_msg);
  }

  // Get pad sizes for ifmap and kernel matrices
  int pad_ifmap_h, pad_ifmap_w, pad_kernel_h, pad_kernel_w;
  // Only need to get the pad sizes for the 1st channel
  CALL_FUNC(getInputPadSizes(
    mat_kernel[0], mat_ifmap[0],
    pad_kernel_h, pad_kernel_w, pad_ifmap_h, pad_ifmap_w),
    nullptr);

  // Clear padded matrices in case they contain any data
  padded_mat_ifmap.clear();
  padded_mat_kernel.clear();

  // Declare temporary matrix to hold padded channel
  Matrix2d pad_channel;

  // Iterate through all channels and pad each channel independently
  // Ifmap
  for (int c = 0; c < mat_ifmap_shape.c; ++c)
  {
    // Pad ifmap per channel
    CALL_FUNC(
      padMatrix(
        mat_ifmap[c], pad_ifmap_h, pad_ifmap_w, mat_padder, pad_channel),
      nullptr);
    padded_mat_ifmap.push_back(pad_channel);
  }
  // Kernel
  for (int c = 0; c < mat_kernel_shape.c; ++c)
  {
    // Pad kernel per channel
    CALL_FUNC(
      padMatrix(
        mat_kernel[c], pad_kernel_h, pad_kernel_w, mat_padder, pad_channel),
      nullptr);
    padded_mat_kernel.push_back(pad_channel);
  }

  // Return success
  return Result<>::Ok();
}

/**************** Conv2d Pad Input Tensors With Masks Method ***************/
Result<>
CpuConv2dMapper::padInputTensor(
  const Tensor3d &mat_ifmap,
  const Tensor3d &mat_kernel,
  const Tensor3d &mask_ifmap,
  const Tensor3d &mask_kernel,
  Tensor3d &padded_mat_ifmap,
  Tensor3d &padded_mat_kernel,
  Tensor3d &padded_mask_ifmap,
  Tensor3d &padded_mask_kernel,
  float mat_padder,
  float mask_padder)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Get tensor dimensions
  Tensor3dShape mat_ifmap_shape, mat_kernel_shape;
  CALL_FUNC(getTensor3dShape(mat_ifmap), &mat_ifmap_shape);
  CALL_FUNC(getTensor3dShape(mat_kernel), &mat_kernel_shape);

  // Get mask tensor dimensions
  Tensor3dShape mask_ifmap_shape, mask_kernel_shape;
  CALL_FUNC(getTensor3dShape(mask_ifmap), &mask_ifmap_shape);
  CALL_FUNC(getTensor3dShape(mask_kernel), &mask_kernel_shape);

  // Verify that each matrix has at least 1 channel, height, and width
  // Ifmap and kernel
  if ((mat_ifmap_shape.c == 0) || (mat_ifmap_shape.h == 0) ||
      (mat_ifmap_shape.w == 0) || (mat_kernel_shape.c == 0) ||
      (mat_kernel_shape.h == 0) || (mat_kernel_shape.w == 0))
  {
    err_msg = "[" + func_name + "] input matrix dimensions must be greater" +
      " than zero!\n";
    return Result<>::Err(err_msg);
  }
  // Mask ifmap and mask kernel
  if ((mask_ifmap_shape.c == 0) || (mask_ifmap_shape.h == 0) ||
      (mask_ifmap_shape.w == 0) || (mask_kernel_shape.c == 0) ||
      (mask_kernel_shape.h == 0) || (mask_kernel_shape.w == 0))
  {
    err_msg = "[" + func_name + "] input mask matrix dimensions must be " +
      " greater than zero!\n";
    return Result<>::Err(err_msg);
  }

  // Get pad sizes for ifmap and kernel matrices
  int pad_ifmap_h, pad_ifmap_w, pad_kernel_h, pad_kernel_w;
  // Only need to get the pad sizes for the 1st channel
  CALL_FUNC(getInputPadSizes(
    mat_kernel[0], mat_ifmap[0],
    pad_kernel_h, pad_kernel_w, pad_ifmap_h, pad_ifmap_w),
    nullptr);

  // Clear padded matrices in case they contain any data
  padded_mat_ifmap.clear();
  padded_mat_kernel.clear();
  padded_mask_ifmap.clear();
  padded_mask_kernel.clear();

  // Declare temporary matrix to hold padded channel
  Matrix2d pad_channel;

  // Iterate through all channels and pad each channel independently
  // Ifmap and mask ifmap
  for (int c = 0; c < mat_ifmap_shape.c; ++c)
  {
    // Pad ifmap per channel
    CALL_FUNC(
      padMatrix(
        mat_ifmap[c], pad_ifmap_h, pad_ifmap_w, mat_padder, pad_channel),
      nullptr);
    padded_mat_ifmap.push_back(pad_channel);

    // Pad mask ifmap per channel
    CALL_FUNC(
      padMatrix(
        mask_ifmap[c], pad_ifmap_h, pad_ifmap_w, mask_padder, pad_channel),
      nullptr);
    padded_mask_ifmap.push_back(pad_channel);
  }
  // Kernel and mask kernel
  for (int c = 0; c < mat_kernel_shape.c; ++c)
  {
    // Pad kernel per channel
    CALL_FUNC(
      padMatrix(
        mat_kernel[c], pad_kernel_h, pad_kernel_w, mat_padder, pad_channel),
      nullptr);
    padded_mat_kernel.push_back(pad_channel);

    // Pad mask kernel per channel
    CALL_FUNC(
      padMatrix(
        mask_kernel[c], pad_kernel_h, pad_kernel_w, mask_padder, pad_channel),
      nullptr);
    padded_mask_kernel.push_back(pad_channel);
  }

  // Return success
  return Result<>::Ok();
}

/****************** Pad Output Tensor Without Mask Method ******************/
Result<>
CpuConv2dMapper::padOutputTensor(
  const Tensor3d &padded_mat_ifmap,
  const Tensor3d &padded_mat_kernel,
  const Tensor3d &mat_ofmap,
  Tensor3d &padded_mat_ofmap,
  float mat_padder)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Get padded input tensor dimensions
  Tensor3dShape padded_mat_ifmap_shape, padded_mat_kernel_shape;
  CALL_FUNC(getTensor3dShape(padded_mat_ifmap), &padded_mat_ifmap_shape);
  CALL_FUNC(getTensor3dShape(padded_mat_kernel), &padded_mat_kernel_shape);

  // Verify that each matrix has at least 1 channel, height, and width
  // Ifmap and kernel
  if ((padded_mat_ifmap_shape.c == 0) || (padded_mat_ifmap_shape.h == 0) ||
      (padded_mat_ifmap_shape.w == 0) || (padded_mat_kernel_shape.c == 0) ||
      (padded_mat_kernel_shape.h == 0) || (padded_mat_kernel_shape.w == 0))
  {
    err_msg = "[" + func_name + "] input matrix dimensions must be greater" +
      " than zero!\n";
    return Result<>::Err(err_msg);
  }

  // Get shape of ofmap matrix
  Tensor3dShape mat_ofmap_shape;
  CALL_FUNC(getTensor3dShape(mat_ofmap), &mat_ofmap_shape);

  // Verify that ofmap matrix has at least 1 channel, height, and width
  // Also verify that the ofmap matrix dimension is smaller than or equal to
  // the padded ifmap and kernel dimensions
  if ((mat_ofmap_shape.c == 0) || (mat_ofmap_shape.h == 0) ||
      (mat_ofmap_shape.w == 0))
  {
    err_msg = "[" + func_name + "] output matrix dimensions must be greater" +
      " than zero!\n";
    return Result<>::Err(err_msg);
  }
  if ((mat_ofmap_shape.c > padded_mat_kernel_shape.c) ||
      (mat_ofmap_shape.h > padded_mat_kernel_shape.h) ||
      (mat_ofmap_shape.w > padded_mat_ifmap_shape.w))
  {
    err_msg = "[" + func_name + "] output matrix dimensions must be smaller " +
      "than or equal to padded input matrix dimensions!\n";
    return Result<>::Err(err_msg);
  }

  // Calculate pad sizes for ofmap matrix
  int pad_ofmap_h = padded_mat_kernel_shape.h - mat_ofmap_shape.h;
  int pad_ofmap_w = padded_mat_ifmap_shape.w - mat_ofmap_shape.w;

  // Clear padded ofmap matrix in case it contains any data
  padded_mat_ofmap.clear();

  // Declare temporary matrix to hold padded channel
  Matrix2d pad_channel;

  // Iterate through all channels and pad each channel independently
  // Ifmap
  for (int c = 0; c < mat_ofmap_shape.c; ++c)
  {
    // Pad ifmap per channel
    CALL_FUNC(
      padMatrix(
        mat_ofmap[c], pad_ofmap_h, pad_ofmap_w, mat_padder, pad_channel),
      nullptr);
    padded_mat_ofmap.push_back(pad_channel);
  }

  // Return success
  return Result<>::Ok();
}

/******************** Pad Output Tensor With Mask Method *******************/
Result<>
CpuConv2dMapper::padOutputTensor(
  const Tensor3d &padded_mat_ifmap,
  const Tensor3d &padded_mat_kernel,
  const Tensor3d &mat_ofmap,
  const Tensor3d &mask_ofmap,
  Tensor3d &padded_mat_ofmap,
  Tensor3d &padded_mask_ofmap,
  float mat_padder,
  float mask_padder)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Get padded input tensor dimensions
  Tensor3dShape padded_mat_ifmap_shape, padded_mat_kernel_shape;
  CALL_FUNC(getTensor3dShape(padded_mat_ifmap), &padded_mat_ifmap_shape);
  CALL_FUNC(getTensor3dShape(padded_mat_kernel), &padded_mat_kernel_shape);

  // Verify that each matrix has at least 1 channel, height, and width
  // Ifmap and kernel
  if ((padded_mat_ifmap_shape.c == 0) || (padded_mat_ifmap_shape.h == 0) ||
      (padded_mat_ifmap_shape.w == 0) || (padded_mat_kernel_shape.c == 0) ||
      (padded_mat_kernel_shape.h == 0) || (padded_mat_kernel_shape.w == 0))
  {
    err_msg = "[" + func_name + "] input matrix dimensions must be greater" +
      " than zero!\n";
    return Result<>::Err(err_msg);
  }

  // Get ofmap matrix shape
  Tensor3dShape mat_ofmap_shape;
  CALL_FUNC(getTensor3dShape(mat_ofmap), &mat_ofmap_shape);

  // Get mask ofmap matrix shape
  Tensor3dShape mask_ofmap_shape;
  CALL_FUNC(getTensor3dShape(mask_ofmap), &mask_ofmap_shape);

  // Verify that ofmap matrix has at least 1 channel, height, and width
  // Also verify that the ofmap matrix dimension is smaller than or equal to
  // the padded ifmap and kernel dimensions
  // Ofmap
  if ((mat_ofmap_shape.c == 0) || (mat_ofmap_shape.h == 0) ||
      (mat_ofmap_shape.w == 0))
  {
    err_msg = "[" + func_name + "] output matrix dimensions must be greater" +
      " than zero!\n";
    return Result<>::Err(err_msg);
  }
  if ((mat_ofmap_shape.c > padded_mat_kernel_shape.c) ||
      (mat_ofmap_shape.h > padded_mat_kernel_shape.h) ||
      (mat_ofmap_shape.w > padded_mat_ifmap_shape.w))
  {
    err_msg = "[" + func_name + "] output matrix dimensions must be smaller " +
      "than or equal to padded input matrix dimensions!\n";
    return Result<>::Err(err_msg);
  }
  // Mask ofmap
  if ((mask_ofmap_shape.c == 0) || (mask_ofmap_shape.h == 0) ||
      (mask_ofmap_shape.w == 0))
  {
    err_msg = "[" + func_name + "] mask matrix dimensions must be greater" +
      " than zero!\n";
    return Result<>::Err(err_msg);
  }
  if ((mask_ofmap_shape.c > padded_mat_kernel_shape.c) ||
      (mask_ofmap_shape.h > padded_mat_kernel_shape.h) ||
      (mask_ofmap_shape.w > padded_mat_ifmap_shape.w))
  {
    err_msg = "[" + func_name + "] mask matrix dimensions must be smaller " +
      "than or equal to padded input matrix dimensions!\n";
    return Result<>::Err(err_msg);
  }

  // Calculate pad sizes for ofmap matrix
  int pad_ofmap_h = padded_mat_kernel_shape.h - mat_ofmap_shape.h;
  int pad_ofmap_w = padded_mat_ifmap_shape.w - mat_ofmap_shape.w;

  // Clear padded ofmap and mask ofmap matrices in case they contain any data
  padded_mat_ofmap.clear();
  padded_mask_ofmap.clear();

  // Declare temporary matrix to hold padded channel
  Matrix2d pad_channel;

  // Iterate through all channels and pad each channel independently
  // Ifmap
  for (int c = 0; c < mat_ofmap_shape.c; ++c)
  {
    // Pad ofmap per channel
    CALL_FUNC(
      padMatrix(
        mat_ofmap[c], pad_ofmap_h, pad_ofmap_w, mat_padder, pad_channel),
      nullptr);
    padded_mat_ofmap.push_back(pad_channel);

    // Pad mask ofmap per channel
    CALL_FUNC(
      padMatrix(
        mask_ofmap[c], pad_ofmap_h, pad_ofmap_w, mat_padder, pad_channel),
      nullptr);
    padded_mask_ofmap.push_back(pad_channel);
  }

  // Return success
  return Result<>::Ok();
}
