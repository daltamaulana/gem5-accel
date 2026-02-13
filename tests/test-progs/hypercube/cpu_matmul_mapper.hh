#ifndef CPU_MATMUL_MAPPER_HH
#define CPU_MATMUL_MAPPER_HH

#include <string>
#include <tuple>
#include <vector>

class CpuMatMulMapper
{
  private:
    std::tuple<int, int, int> cubeShape;
    std::string cubeOpMode;
    std::string tilingScheme;
    int stride;
    int padding;

    std::tuple<int, int>
    getMatrixShape(const std::vector<std::vector<int>> &mat);

    int
    getPadSize(int mat_dim, int cube_dim);

    void
    getInputPadSizes(
        const std::vector<std::vector<int>> &mat_a,
        const std::vector<std::vector<int>> &mat_b,
        int &pad_a_rows,
        int &pad_a_cols,
        int &pad_b_rows,
        int &pad_b_cols);

    void
    padMatrix(
        const std::vector<std::vector<int>> &mat,
        int pad_rows,
        int pad_cols,
        int padder,
        std::vector<std::vector<int>> &padded_mat);

    void
    padMask(
        const std::vector<std::vector<int>> &mask,
        int pad_rows,
        int pad_cols,
        int padder,
        std::vector<std::vector<int>> &padded_mask);

  public:
    CpuMatMulMapper(
        const std::tuple<int, int, int> &cube_shape,
        const std::string &cube_op_mode,
        const std::string &tiling_scheme,
        int stride,
        int padding);

    ~CpuMatMulMapper();

    void
    padInputMatrix(
        const std::vector<std::vector<int>> &mat_a,
        const std::vector<std::vector<int>> &mat_b,
        std::vector<std::vector<int>> &padded_mat_a,
        std::vector<std::vector<int>> &padded_mat_b,
        int mat_padder = 0);

    void
    padInputMatrix(
        const std::vector<std::vector<int>> &mat_a,
        const std::vector<std::vector<int>> &mat_b,
        const std::vector<std::vector<int>> &mask_a,
        const std::vector<std::vector<int>> &mask_b,
        std::vector<std::vector<int>> &padded_mat_a,
        std::vector<std::vector<int>> &padded_mat_b,
        std::vector<std::vector<int>> &padded_mask_a,
        std::vector<std::vector<int>> &padded_mask_b,
        int mat_padder = 0,
        int mask_padder = 0);

    void
    padOutputMatrix(
        const std::vector<std::vector<int>> &padded_mat_a,
        const std::vector<std::vector<int>> &padded_mat_b,
        const std::vector<std::vector<int>> &mat_out,
        std::vector<std::vector<int>> &padded_mat_out,
        int mat_padder = 0);

    void
    padOutputMatrix(
        const std::vector<std::vector<int>> &padded_mat_a,
        const std::vector<std::vector<int>> &padded_mat_b,
        const std::vector<std::vector<int>> &mat_out,
        const std::vector<std::vector<int>> &mask_out,
        std::vector<std::vector<int>> &padded_mat_out,
        std::vector<std::vector<int>> &padded_mask_out,
        int mat_padder = 0,
        int mask_padder = 0);
};

#endif // CPU_MATMUL_MAPPER_HH
