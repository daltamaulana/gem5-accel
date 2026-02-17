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
#include "cpu_mapper.hh"

/********************** Cpu MatMul Mapper Constructor **********************/
CpuMatMulMapper::CpuMatMulMapper(
  const std::tuple<int, int, int> &cube_shape,
  const std::string &cube_op_mode,
  const std::string &tiling_scheme,
  int stride,
  int padding)
  : cubeShape(cube_shape), cubeOpMode(cube_op_mode),
    tilingScheme(tiling_scheme), stride(stride), padding(padding)
{
}

/*********************** Cpu MatMul Mapper Destructor **********************/
CpuMatMulMapper::~CpuMatMulMapper() = default;

/************************* Get Matrix Shape Method *************************/
std::tuple<int, int>
CpuMatMulMapper::getMatrixShape(const std::vector<std::vector<float>> &mat)
{
  // Get number of rows and ensure the matrix has at least one row.
  int rows = mat.size();
  if (rows == 0)
    throw std::invalid_argument("matrix must have at least one row");

  // Get number of columns and ensure all rows have the same num of columns.
  int cols = mat[0].size();
  for (int r = 1; r < rows; ++r) {
    if (static_cast<int>(mat[r].size()) != cols) {
      throw std::invalid_argument(
        "matrix rows must all have the same number of columns");
    }
  }

  // Return rows and columns as a tuple.
  return std::make_tuple(rows, cols);
}

/*************************** Get Pad Size Method ***************************/
int
CpuMatMulMapper::getPadSize(int mat_dim, int cube_dim)
{
  if (cube_dim <= 0)
    throw std::invalid_argument(
      "cube dimension must be greater than zero");

  int pad = 0;
  if (mat_dim % cube_dim != 0)
    pad = cube_dim - (mat_dim % cube_dim);

  return pad;
}

/************************ Get Input Pad Sizes Method ***********************/
void
CpuMatMulMapper::getInputPadSizes(
  const std::vector<std::vector<float>> &mat_a,
  const std::vector<std::vector<float>> &mat_b,
  int &pad_a_rows,
  int &pad_a_cols,
  int &pad_b_rows,
  int &pad_b_cols)
{
  // Cube dimensions (x, y, z).
  int x_dim, y_dim, z_dim;
  std::tie(x_dim, y_dim, z_dim) = cubeShape;

  // Matrix A/B shapes.
  int mat_a_rows, mat_a_cols, mat_b_rows, mat_b_cols;
  std::tie(mat_a_rows, mat_a_cols) = getMatrixShape(mat_a);
  std::tie(mat_b_rows, mat_b_cols) = getMatrixShape(mat_b);

  // Mode-specific axis mapping.
  if (cubeOpMode == "vi") {
    // Input A: rows -> Y, cols -> Z
    pad_a_rows = getPadSize(mat_a_rows, y_dim);
    pad_a_cols = getPadSize(mat_a_cols, z_dim);
    // Input B: rows -> Z, cols -> X
    pad_b_rows = getPadSize(mat_b_rows, z_dim);
    pad_b_cols = getPadSize(mat_b_cols, x_dim);
  } else if (cubeOpMode == "vw") {
    // Input A: rows -> Z, cols -> X
    pad_a_rows = getPadSize(mat_a_rows, z_dim);
    pad_a_cols = getPadSize(mat_a_cols, x_dim);
    // Input B: rows -> X, cols -> Y
    pad_b_rows = getPadSize(mat_b_rows, x_dim);
    pad_b_cols = getPadSize(mat_b_cols, y_dim);
  } else {
    // Input A: rows -> Z, cols -> Y
    pad_a_rows = getPadSize(mat_a_rows, z_dim);
    pad_a_cols = getPadSize(mat_a_cols, y_dim);
    // Input B: rows -> Y, cols -> X
    pad_b_rows = getPadSize(mat_b_rows, y_dim);
    pad_b_cols = getPadSize(mat_b_cols, x_dim);
  }
}

/***************************** PadMatrix Method ****************************/
void
CpuMatMulMapper::padMatrix(
  const std::vector<std::vector<float>> &mat,
  int pad_rows,
  int pad_cols,
  float padder,
  std::vector<std::vector<float>> &padded_mat)
{
  int mat_rows, mat_cols;
  std::tie(mat_rows, mat_cols) = getMatrixShape(mat);

  int padded_rows = mat_rows + pad_rows;
  int padded_cols = mat_cols + pad_cols;

  padded_mat.assign(padded_rows, std::vector<float>(padded_cols, padder));
  for (int r = 0; r < mat_rows; ++r) {
    for (int c = 0; c < mat_cols; ++c) {
      padded_mat[r][c] = mat[r][c];
    }
  }
}

/****************************** PadMask Method *****************************/
void
CpuMatMulMapper::padMask(
  const std::vector<std::vector<float>> &mask,
  int pad_rows,
  int pad_cols,
  float padder,
  std::vector<std::vector<float>> &padded_mask)
{
  // Reuse matrix padding logic for masks.
  padMatrix(mask, pad_rows, pad_cols, padder, padded_mask);
}

/******************* PadInputMatrix Without Masks Method *******************/
void
CpuMatMulMapper::padInputMatrix(
  const std::vector<std::vector<float>> &mat_a,
  const std::vector<std::vector<float>> &mat_b,
  std::vector<std::vector<float>> &padded_mat_a,
  std::vector<std::vector<float>> &padded_mat_b,
  float mat_padder)
{
  int pad_a_rows, pad_a_cols, pad_b_rows, pad_b_cols;

  getInputPadSizes(
    mat_a, mat_b, pad_a_rows, pad_a_cols, pad_b_rows, pad_b_cols);

  padMatrix(mat_a, pad_a_rows, pad_a_cols, mat_padder, padded_mat_a);
  padMatrix(mat_b, pad_b_rows, pad_b_cols, mat_padder, padded_mat_b);
}

/********************* PadInputMatrix With Masks Method ********************/
void
CpuMatMulMapper::padInputMatrix(
  const std::vector<std::vector<float>> &mat_a,
  const std::vector<std::vector<float>> &mat_b,
  const std::vector<std::vector<float>> &mask_a,
  const std::vector<std::vector<float>> &mask_b,
  std::vector<std::vector<float>> &padded_mat_a,
  std::vector<std::vector<float>> &padded_mat_b,
  std::vector<std::vector<float>> &padded_mask_a,
  std::vector<std::vector<float>> &padded_mask_b,
  float mat_padder,
  float mask_padder)
{
  int pad_a_rows, pad_a_cols, pad_b_rows, pad_b_cols;

  getInputPadSizes(
    mat_a, mat_b, pad_a_rows, pad_a_cols, pad_b_rows, pad_b_cols);

  padMatrix(mat_a, pad_a_rows, pad_a_cols, mat_padder, padded_mat_a);
  padMatrix(mat_b, pad_b_rows, pad_b_cols, mat_padder, padded_mat_b);

  padMask(mask_a, pad_a_rows, pad_a_cols, mask_padder, padded_mask_a);
  padMask(mask_b, pad_b_rows, pad_b_cols, mask_padder, padded_mask_b);
}

/******************* PadOutputMatrix Without Mask Method *******************/
void
CpuMatMulMapper::padOutputMatrix(
  const std::vector<std::vector<float>> &padded_mat_a,
  const std::vector<std::vector<float>> &padded_mat_b,
  const std::vector<std::vector<float>> &mat_out,
  std::vector<std::vector<float>> &padded_mat_out,
  float mat_padder)
{
  // Shapes of padded inputs.
  int padded_a_rows, padded_a_cols, padded_b_rows, padded_b_cols;
  std::tie(padded_a_rows, padded_a_cols) = getMatrixShape(padded_mat_a);
  std::tie(padded_b_rows, padded_b_cols) = getMatrixShape(padded_mat_b);

  // Shape of output.
  int out_rows, out_cols;
  std::tie(out_rows, out_cols) = getMatrixShape(mat_out);

  if (padded_a_rows < out_rows || padded_b_cols < out_cols) {
    throw std::invalid_argument(
      "output matrix shape exceeds padded input envelope");
  }

  // Additional rows/cols needed on output.
  int pad_rows = padded_a_rows - out_rows;
  int pad_cols = padded_b_cols - out_cols;
  padMatrix(mat_out, pad_rows, pad_cols, mat_padder, padded_mat_out);
}

/******************** Pad OutputMatrix With Mask Method ********************/
void
CpuMatMulMapper::padOutputMatrix(
  const std::vector<std::vector<float>> &padded_mat_a,
  const std::vector<std::vector<float>> &padded_mat_b,
  const std::vector<std::vector<float>> &mat_out,
  const std::vector<std::vector<float>> &mask_out,
  std::vector<std::vector<float>> &padded_mat_out,
  std::vector<std::vector<float>> &padded_mask_out,
  float mat_padder,
  float mask_padder)
{
  // Shapes of padded inputs.
  int padded_a_rows, padded_a_cols, padded_b_rows, padded_b_cols;
  std::tie(padded_a_rows, padded_a_cols) = getMatrixShape(padded_mat_a);
  std::tie(padded_b_rows, padded_b_cols) = getMatrixShape(padded_mat_b);

  // Shape of output.
  int out_rows, out_cols;
  std::tie(out_rows, out_cols) = getMatrixShape(mat_out);

  if (padded_a_rows < out_rows || padded_b_cols < out_cols) {
    throw std::invalid_argument(
      "output matrix shape exceeds padded input envelope");
  }

  // Additional rows/cols needed on output.
  int pad_rows = padded_a_rows - out_rows;
  int pad_cols = padded_b_cols - out_cols;
  padMatrix(mat_out, pad_rows, pad_cols, mat_padder, padded_mat_out);
  padMask(mask_out, pad_rows, pad_cols, mask_padder, padded_mask_out);
}
