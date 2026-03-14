# ***************************************************************************#
#              HyperCube Accelerator SE Configuration File (X86)             #
# ***************************************************************************#
# * Description:
# * - This file defines the SE simulation configuration for the
# *   HyperCube Accelerator on X86 architecture.
# *
# * Project Details:
# * - Institution : KAIST - SEED Lab
# * - Project     : HyperCube Gem5 Model
# * - Version     : 1.0.0
# * - Python      : >= 3.9
# * - Author      : Dalta Imam Maulana
# * - Created     : February 25, 2026
# *
# ***************************************************************************#

# ***************************** Import Libraries ****************************#
# Standard libraries
import argparse

# Gem5 libraries
import m5
from m5.objects import *
from caches import *

# ***************************** Helper Function *****************************#
# Function for parsing CLI arguments
def parse_args():
    # Setup argument parser
    parser = argparse.ArgumentParser(
        description="Run HyperCube accelerator SE simulation (X86)"
    )
    parser.add_argument("--binary")
    parser.add_argument("--cube-shape")
    parser.add_argument("--cube-op-mode", choices=["vi", "vw", "vo"])
    parser.add_argument(
        "--tiling-scheme", choices=["inner", "outer", "row-wise"]
    )
    args = parser.parse_args()

    # Validate and parse arguments
    # Binary argument is required
    if not args.binary:
        parser.error("--binary argument is required")

    # Cube shape
    if args.cube_shape:
        # Get cube shape
        try:
            cube_shape = tuple(int(dim) for dim in args.cube_shape.split(","))
        except ValueError as exc:
            parser.error(f"invalid --cube-shape '{args.cube_shape}': {exc}")
        # Validate cube shape
        if len(cube_shape) != 3:
            parser.error(
                "--cube-shape must have exactly three comma-separated integers"
            )
        if any(dim <= 0 for dim in cube_shape):
            parser.error("--cube-shape dimensions must be greater than zero")
    else:
        # Set default cube shape if not provided
        cube_shape = (3, 3, 3)

    # Return parsed arguments and cube shape
    return cube_shape, args.cube_op_mode, args.tiling_scheme, args.binary


# *************************** System Configuration **************************#
# Parse command line arguments and get binary to run
cube_shape, cube_op_mode, tiling_scheme, binary = parse_args()

# Simulation system
system = System()

# Clock configuration
system.clk_domain = SrcClockDomain()
system.clk_domain.clock = "1GHz"
system.clk_domain.voltage_domain = VoltageDomain()

# Memory configuration
system.mem_mode = "timing"
system.mem_ranges = [AddrRange("2GB")]

# Create CPU
system.cpu = X86MinorCPU()

# Create HyperCube device
system.hypercube_acc = HyperCubeAcc(
    ndp_ctrl=("0x40000000", "0x40001000"),
    ndp_data=("0x40001000", "0x80000000"),
    max_rsze=0x40,
    max_reqs=64,
    cube_shape=cube_shape,
    cube_op_mode=cube_op_mode,
    tiling_scheme=tiling_scheme,
    broadcast_latency=0,
    multiplier_latency=100,
    adder_latency=0,
)

# Create L1 caches
system.cpu.icache = L1Cache()
system.cpu.dcache = L1Cache()
system.cpu.dcache.addr_ranges = system.mem_ranges

# Connect L1I cache to the CPU
system.cpu.icache.cpu_side = system.cpu.icache_port

# Connect HyperCube device to the CPU and L1D to HyperCube device
system.hypercube_acc.cpu_side = system.cpu.dcache_port
system.cpu.dcache.cpu_side = system.hypercube_acc.mem_side

# Create L1 to L2 interconnect
system.l2bus = L2XBar()

# Link L1 with interconnect
system.cpu.icache.mem_side = system.l2bus.cpu_side_ports
system.cpu.dcache.mem_side = system.l2bus.cpu_side_ports

# Create L2 cache
system.l2cache = L2Cache()

# Link L2 cache with L1 to L2 interconnect
system.l2cache.cpu_side = system.l2bus.mem_side_ports

# Create memory bus
system.membus = SystemXBar()

# Link L2 with interconnect
system.l2cache.mem_side = system.membus.cpu_side_ports

# Connect HyperCube device to L2
system.hypercube_acc.dma_port = system.l2bus.cpu_side_ports

# Create interrupt controller
system.cpu.createInterruptController()

# Connect interruptions and IO with memory bus (required by X86)
if m5.defines.buildEnv["USE_X86_ISA"]:
    system.cpu.interrupts[0].pio = system.membus.mem_side_ports
    system.cpu.interrupts[0].int_requestor = system.membus.cpu_side_ports
    system.cpu.interrupts[0].int_responder = system.membus.mem_side_ports

# Connect special port to allow read/write memory
system.system_port = system.membus.cpu_side_ports

# Create a DDR3 memory controller
system.mem_ctrl = MemCtrl()
system.mem_ctrl.dram = DDR3_1600_8x8()
system.mem_ctrl.dram.range = system.mem_ranges[0]
system.mem_ctrl.port = system.membus.mem_side_ports

# ************************** Workload Configuration *************************#
# Set binary to run on the system
system.workload = SEWorkload.init_compatible(binary)

# Create a process for the application
process = Process()

# Pass the same cube parameters to the guest test binary.
process.cmd = [
    binary,
    "--cube-shape",
    str(cube_shape[0]) + "," + str(cube_shape[1]) + "," + str(cube_shape[2]),
    "--cube-op-mode",
    cube_op_mode,
    "--tiling-scheme",
    tiling_scheme,
]

# Set the cpu to use the process as its workload and create thread contexts
system.cpu.workload = process
system.cpu.createThreads()

# Set up the root SimObject and start the simulation
root = Root(full_system=False, system=system)

# Instantiate all of the objects we've created above
m5.instantiate()

# Dedicate upper 1GB to HyperCube accelerator device
system.cpu.workload[0].map(0x40000000, 0x40000000, 0x40000000, cacheable=False)

# ****************************** Run Simulation *****************************#
print("\n==================== Invoking Simulation ====================")
print(
    "HyperCube configuration:\n  - Shape: {}\n  - Operation mode: {}\n"
    "  - Tiling scheme: {}\n  - Binary: {}\n".format(
        cube_shape, cube_op_mode, tiling_scheme, binary
    )
)
exit_event = m5.simulate()
print(
    "Exiting @ tick {} due to {}".format(m5.curTick(), exit_event.getCause())
)
