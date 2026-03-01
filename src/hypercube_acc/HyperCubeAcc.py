# ***************************************************************************#
#              HyperCube Accelerator Python SimObject Interface             #
# ***************************************************************************#
# * Description:
# * - This file defines the Python interface for the
#   HyperCube Accelerator SimObject in gem5-accel framework.
# *
# * Project Details:
# * - Institution : KAIST - SEED Lab
# * - Project     : HyperCube Gem5 Model
# * - Version     : 1.0.0
# * - Python      : >= 3.9
# * - Author      : Dalta Imam Maulana
# * - Created     : February 14, 2026
# *
# ***************************************************************************#

# ***************************** Import Libraries ****************************#
from m5.proxy import *
from m5.params import *
from m5.objects.NDP import NDP
from m5.objects.HyperCube import HyperCube

# ********************** Declare HyperCubeAcc SimObject *********************#
class HyperCubeAcc(NDP):
    # Basic configuration
    type = "HyperCubeAcc"
    cxx_header = "hypercube_acc/hypercube_acc.hh"
    cxx_class = "gem5::HyperCubeAcc"

    # ************************ Parameter Declaration ************************#
    # Cube shape in x, y, z dimensions
    cube_shape = VectorParam.Int((3, 3, 3), "Shape of the cube (x, y, z)")

    # Cube operating mode
    # There are three operating mode:
    # 1. VI - In A (weight): YZ, In B (input): ZX, Out (output): YX
    # 2. VW - In A (weight): ZX, In B (input): XY, Out (output): ZY
    # 3. VO - In A (weight): ZY, In B (input): YX, Out (output): ZX
    cube_op_mode = Param.String(
        "vi", "Operating mode of the cube (vi, vw, vo)"
    )

    # Cube tiling scheme
    # There are three tiling scheme:
    # 1. Inner product ('inner')
    # 2. Outer product ('outer')
    # 3. Row-wise product ('row-wise')
    tiling_scheme = Param.String(
        "inner", "Tiling scheme for matmul (inner, outer, row-wise)"
    )

    # Compute latency in cycles
    # This is the latency for each cell to compute multiply-add operation
    cell_compute_latency = Param.Int(
        1, "Latency for each compute cell to compute multiply-add operation"
    )

    # HyperCube object parameters
    hypercube = Param.HyperCube(
        HyperCube(
            cube_shape=Parent.cube_shape,
            cube_op_mode=Parent.cube_op_mode,
            tiling_scheme=Parent.tiling_scheme,
            cell_compute_latency=Parent.cell_compute_latency,
            clk_domain=Parent.clk_domain,
        ),
        "HyperCube compute unit parameters",
    )
