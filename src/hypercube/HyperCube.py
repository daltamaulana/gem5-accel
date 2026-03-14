# ***************************************************************************#
#              HyperCube Accelerator Python SimObject Interface             #
# ***************************************************************************#
# * Description:
# * - This file defines the Python interface for the
#    HyperCube Accelerator SimObject in gem5-accel framework.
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
# Gem5 libraries
from m5.params import *
from m5.proxy import *
from m5.objects.ClockedObject import ClockedObject

# ********************* Declare HyperCube ClockedObject *********************#
class HyperCube(ClockedObject):
    # ************************** Basic Configuration **************************#
    type = "HyperCube"
    cxx_header = "hypercube/hypercube.hh"
    cxx_class = "gem5::HyperCube"

    # ************************* Parameter Declaration *************************#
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

    # Broadcast latency for data to reach all cells in the cube
    # This latency is used only when pipeline is enabled on input axis
    # of the cube (e.g., for VO, then pipeline in X and Y axis).
    # In other words, the latency is equal to the pipeline depth which is 0
    # when there is no pipelining
    broadcast_latency = Param.Int(
        0, "Latency for broadcasting data inside the cube (pipeline depth)"
    )

    # Multiplier latency (in cycles) in case for multi-cycle multiplier design.
    multiplier_latency = Param.Int(
        1, "Latency for the multiplier unit (in cycles)"
    )

    # Adder latency (in cycles) in case for multi-cycle adder design.
    adder_latency = Param.Int(1, "Latency for the adder unit (in cycles)")
