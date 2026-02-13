#include <stdexcept>

#include "cpu_matmul_mapper.hh"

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

CpuMatMulMapper::~CpuMatMulMapper() = default;

std::tuple<int, int>
CpuMatMulMapper::getMatrixShape(const std::vector<std::vector<int>> &mat)
{
    int rows = mat.size();
    if (rows == 0)
        throw std::invalid_argument("matrix must have at least one row");

    int cols = mat[0].size();
    for (int r = 1; r < rows; ++r) {
        if (static_cast<int>(mat[r].size()) != cols) {
            throw std::invalid_argument(
                "matrix rows must all have the same number of columns");
        }
    }

    return std::make_tuple(rows, cols);
}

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

void
CpuMatMulMapper::getInputPadSizes(
    const std::vector<std::vector<int>> &mat_a,
    const std::vector<std::vector<int>> &mat_b,
    int &pad_a_rows,
    int &pad_a_cols,
    int &pad_b_rows,
    int &pad_b_cols)
{
    int x_dim, y_dim, z_dim;
    std::tie(x_dim, y_dim, z_dim) = cubeShape;

    int mat_a_rows, mat_a_cols, mat_b_rows, mat_b_cols;
    std::tie(mat_a_rows, mat_a_cols) = getMatrixShape(mat_a);
    std::tie(mat_b_rows, mat_b_cols) = getMatrixShape(mat_b);

    if (cubeOpMode == "vi") {
        pad_a_rows = getPadSize(mat_a_rows, y_dim);
        pad_a_cols = getPadSize(mat_a_cols, z_dim);
        pad_b_rows = getPadSize(mat_b_rows, z_dim);
        pad_b_cols = getPadSize(mat_b_cols, x_dim);
    } else if (cubeOpMode == "vw") {
        pad_a_rows = getPadSize(mat_a_rows, z_dim);
        pad_a_cols = getPadSize(mat_a_cols, x_dim);
        pad_b_rows = getPadSize(mat_b_rows, x_dim);
        pad_b_cols = getPadSize(mat_b_cols, y_dim);
    } else {
        pad_a_rows = getPadSize(mat_a_rows, z_dim);
        pad_a_cols = getPadSize(mat_a_cols, y_dim);
        pad_b_rows = getPadSize(mat_b_rows, y_dim);
        pad_b_cols = getPadSize(mat_b_cols, x_dim);
    }
}

void
CpuMatMulMapper::padMatrix(
    const std::vector<std::vector<int>> &mat,
    int pad_rows,
    int pad_cols,
    int padder,
    std::vector<std::vector<int>> &padded_mat)
{
    int mat_rows, mat_cols;
    std::tie(mat_rows, mat_cols) = getMatrixShape(mat);

    int padded_rows = mat_rows + pad_rows;
    int padded_cols = mat_cols + pad_cols;

    padded_mat.assign(padded_rows, std::vector<int>(padded_cols, padder));
    for (int r = 0; r < mat_rows; ++r) {
        for (int c = 0; c < mat_cols; ++c) {
            padded_mat[r][c] = mat[r][c];
        }
    }
}

void
CpuMatMulMapper::padMask(
    const std::vector<std::vector<int>> &mask,
    int pad_rows,
    int pad_cols,
    int padder,
    std::vector<std::vector<int>> &padded_mask)
{
    padMatrix(mask, pad_rows, pad_cols, padder, padded_mask);
}

void
CpuMatMulMapper::padInputMatrix(
    const std::vector<std::vector<int>> &mat_a,
    const std::vector<std::vector<int>> &mat_b,
    std::vector<std::vector<int>> &padded_mat_a,
    std::vector<std::vector<int>> &padded_mat_b,
    int mat_padder)
{
    int pad_a_rows, pad_a_cols, pad_b_rows, pad_b_cols;
    getInputPadSizes(
        mat_a, mat_b, pad_a_rows, pad_a_cols, pad_b_rows, pad_b_cols);
    padMatrix(mat_a, pad_a_rows, pad_a_cols, mat_padder, padded_mat_a);
    padMatrix(mat_b, pad_b_rows, pad_b_cols, mat_padder, padded_mat_b);
}

void
CpuMatMulMapper::padInputMatrix(
    const std::vector<std::vector<int>> &mat_a,
    const std::vector<std::vector<int>> &mat_b,
    const std::vector<std::vector<int>> &mask_a,
    const std::vector<std::vector<int>> &mask_b,
    std::vector<std::vector<int>> &padded_mat_a,
    std::vector<std::vector<int>> &padded_mat_b,
    std::vector<std::vector<int>> &padded_mask_a,
    std::vector<std::vector<int>> &padded_mask_b,
    int mat_padder,
    int mask_padder)
{
    int pad_a_rows, pad_a_cols, pad_b_rows, pad_b_cols;
    getInputPadSizes(
        mat_a, mat_b, pad_a_rows, pad_a_cols, pad_b_rows, pad_b_cols);
    padMatrix(mat_a, pad_a_rows, pad_a_cols, mat_padder, padded_mat_a);
    padMatrix(mat_b, pad_b_rows, pad_b_cols, mat_padder, padded_mat_b);
    padMask(mask_a, pad_a_rows, pad_a_cols, mask_padder, padded_mask_a);
    padMask(mask_b, pad_b_rows, pad_b_cols, mask_padder, padded_mask_b);
}

void
CpuMatMulMapper::padOutputMatrix(
    const std::vector<std::vector<int>> &padded_mat_a,
    const std::vector<std::vector<int>> &padded_mat_b,
    const std::vector<std::vector<int>> &mat_out,
    std::vector<std::vector<int>> &padded_mat_out,
    int mat_padder)
{
    int padded_a_rows, padded_a_cols, padded_b_rows, padded_b_cols;
    std::tie(padded_a_rows, padded_a_cols) = getMatrixShape(padded_mat_a);
    std::tie(padded_b_rows, padded_b_cols) = getMatrixShape(padded_mat_b);

    int out_rows, out_cols;
    std::tie(out_rows, out_cols) = getMatrixShape(mat_out);

    if (padded_a_rows < out_rows || padded_b_cols < out_cols) {
        throw std::invalid_argument(
            "output matrix shape exceeds padded input envelope");
    }

    int pad_rows = padded_a_rows - out_rows;
    int pad_cols = padded_b_cols - out_cols;
    padMatrix(mat_out, pad_rows, pad_cols, mat_padder, padded_mat_out);
}

void
CpuMatMulMapper::padOutputMatrix(
    const std::vector<std::vector<int>> &padded_mat_a,
    const std::vector<std::vector<int>> &padded_mat_b,
    const std::vector<std::vector<int>> &mat_out,
    const std::vector<std::vector<int>> &mask_out,
    std::vector<std::vector<int>> &padded_mat_out,
    std::vector<std::vector<int>> &padded_mask_out,
    int mat_padder,
    int mask_padder)
{
    int padded_a_rows, padded_a_cols, padded_b_rows, padded_b_cols;
    std::tie(padded_a_rows, padded_a_cols) = getMatrixShape(padded_mat_a);
    std::tie(padded_b_rows, padded_b_cols) = getMatrixShape(padded_mat_b);

    int out_rows, out_cols;
    std::tie(out_rows, out_cols) = getMatrixShape(mat_out);

    if (padded_a_rows < out_rows || padded_b_cols < out_cols) {
        throw std::invalid_argument(
            "output matrix shape exceeds padded input envelope");
    }

    int pad_rows = padded_a_rows - out_rows;
    int pad_cols = padded_b_cols - out_cols;
    padMatrix(mat_out, pad_rows, pad_cols, mat_padder, padded_mat_out);
    padMask(mask_out, pad_rows, pad_cols, mask_padder, padded_mask_out);
}
