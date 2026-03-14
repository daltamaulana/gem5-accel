/***************************************************************************/
/*                     HyperCubeAcc Implementation File                    */
/***************************************************************************/
/* Description:                                                            */
/* - This file implements the HyperCubeAcc class, which models a           */
/*   full HyperCube accelerator which contains compute unit, memory, and   */
/*   interconnect, and also controller logic.                              */
/*                                                                         */
/* Project Details:                                                        */
/* - Institution : KAIST - SEED Lab                                        */
/* - Project     : HyperCube Gem5 Model                                    */
/* - Version     : 1.0.0                                                   */
/* - Python      : >= 3.9                                                  */
/* - Author      : Dalta Imam Maulana                                      */
/* - Created     : February 15, 2026                                       */
/*                                                                         */
/***************************************************************************/

/**************************** Include Libraries ****************************/
#include "hypercube_acc/hypercube_acc.hh"
#include "hypercube_acc/hypercube_util.hh"

namespace gem5
{
  /********************** Free Buffer Helper Function **********************/
  /**
   * Helper function to free allocated buffer and set pointer to nullptr.
   * @param buff Reference to the pointer of the buffer to be freed.
   */
  static void
  freeBuffer(float *&buff)
  {
    if (buff)
    {
      free(buff);
      buff = nullptr;
    }
  }

  /********************* HyperCubeAcc Class Constructor ********************/
  HyperCubeAcc::HyperCubeAcc(const HyperCubeAccParams &params) :
    NDP(params),
    hypercube(params.hypercube),
    computeEvent([this]{ computeTick(); }, name() + ".computeTick"),
    accStats(this)
  {
    // Print debug message
    DPRINTF(HyperCubeComp,
      "Constructing HyperCubeAcc with the following parameters:\n");
    // Cube shape
    int cube_x, cube_y, cube_z;
    std::tie(cube_x, cube_y, cube_z) = hypercube->getCubeShape();
    DPRINTF(HyperCubeComp,
      " - Cube Shape: (%d, %d, %d)\n", cube_x, cube_y, cube_z);
    // Cube operating mode
    std::string cube_op_mode = hypercube->getCubeOpMode();
    DPRINTF(HyperCubeComp,
      " - Cube Operating Mode: %s\n", cube_op_mode.c_str());
    // Cube tiling scheme
    std::string tiling_scheme = hypercube->getTilingScheme();
    DPRINTF(HyperCubeComp,
      " - Tiling Scheme: %s\n", tiling_scheme.c_str());

    // Assign latency values parameters
    broadcastLat = params.broadcast_latency;
    multLat = params.multiplier_latency;
    addLat = params.adder_latency;

    // Compute hypercube compute unit timing model
    recomputeTimingModel();
  }

  /****************** HyperCubeAcc Stats Class Constructor *****************/
  HyperCubeAcc::HyperCubeAccStats::HyperCubeAccStats(
    statistics::Group *parent) :
      statistics::Group(parent),
      ADD_STAT(numMemOps, statistics::units::Count::get(),
        "Number of memory operations executed"),
      ADD_STAT(numCompOps, statistics::units::Count::get(),
        "Number of computation operations executed"),
      ADD_STAT(compCycles, statistics::units::Cycle::get(),
        "Total cycles spent on computation"),
      ADD_STAT(memCycles, statistics::units::Cycle::get(),
        "Total cycles spent on memory operations"),
      ADD_STAT(totalCycles, statistics::units::Cycle::get(),
        "Total cycles spent on the accelerator")
  {

  }

  /********** Recompute HyperCube Compute Unit Timing Model Method *********/
  void
  HyperCubeAcc::recomputeTimingModel()
  {
    // Get cube operating mode and shape from the HyperCube compute unit
    int cube_x, cube_y, cube_z;
    std::tie(cube_x, cube_y, cube_z) = hypercube->getCubeShape();
    std::string cube_op_mode = hypercube->getCubeOpMode();

    // Get the partial sum reduction dimension based on the operating mode
    int reduction_dim;
    if (cube_op_mode == "vi")
    {
      // Reduction in y-axis
      reduction_dim = cube_y;
    }
    else if (cube_op_mode == "vw")
    {
      // Reduction in x-axis
      reduction_dim = cube_x;
    }
    else if (cube_op_mode == "vo")
    {
      // Reduction in z-axis
      reduction_dim = cube_z;
    }
    else
    {
      panic("Invalid cube operating mode: %s\n", cube_op_mode.c_str());
    }

    // Compute reduction depth (assuming adder tree with fan-in of 2)
    int reduction_depth = ceilLog2(reduction_dim);

    // Compute latency for computing 1 matrix multiplication tile
    tileLat = std::max(
      1, broadcastLat + multLat + (reduction_depth * addLat)
    );

    // Set issue interval
    issueInterval = tileLat;
  }

  /********************** HyperCubeAcc Read PI Method **********************/
  uint64_t
  HyperCubeAcc::readPI(uint64_t ridx)
  {
    // Read data based on the register index and return the value
    switch (ridx)
    {
      case 0: return r_op_a_addr;
      case 1: return r_op_b_addr;
      case 2: return r_op_out_addr;
      case 3: return r_op_a_c;
      case 4: return r_op_a_h;
      case 5: return r_op_a_w;
      case 6: return r_op_b_c;
      case 7: return r_op_b_h;
      case 8: return r_op_b_w;
      case 9: return r_op_out_c;
      case 10: return r_op_out_h;
      case 11: return r_op_out_w;
      case 12: return r_opcode;
      case 13: return r_acc_start;
      case 14: return r_acc_status;
      default:
        panic("HyperCubeAcc does not have readable r[%lu] register!\n", ridx);
    }
  }

  /********************** HyperCubeAcc Write PI Method *********************/
  void
  HyperCubeAcc::writePI(uint64_t ridx, uint64_t data)
  {
    // Print debug message
    DPRINTF(
      HyperCubePI, "Writing HyperCubeAcc PI: %lu -> r[%lu]\n", data, ridx);

    // Only write to PI registers when accelerator is idle
    if (!r_acc_status)
    {
      panic("Tried to write PI when accelerator is busy!\n");
    }

    // Write data to register based on the register index
    switch (ridx)
    {
      case 0: r_op_a_addr = data; break;
      case 1: r_op_b_addr = data; break;
      case 2: r_op_out_addr = data; break;
      case 3: r_op_a_c = data; break;
      case 4: r_op_a_h = data; break;
      case 5: r_op_a_w = data; break;
      case 6: r_op_b_c = data; break;
      case 7: r_op_b_h = data; break;
      case 8: r_op_b_w = data; break;
      case 9: r_op_out_c = data; break;
      case 10: r_op_out_h = data; break;
      case 11: r_op_out_w = data; break;
      case 12: r_opcode = data; break;
      case 13:
        r_acc_start = data;
        // Start accelerator operation when start signal is set to 1
        if (r_acc_start)
        {
          // Set accelerator status to busy
          r_acc_status = 0;
          // Change the accelerator FSM state to LOAD_OP_A
          accState = LOAD_OP_A;
          // Set start timer
          opStartTick = curTick();
          // Start FSM
          processFSM();
        }
        break;
      default:
        panic("HyperCubeAcc does not have writable r[%lu] register!\n", ridx);
    }
  }

  /******************** HyperCubeAcc Receive Data Method *******************/
  void
  HyperCubeAcc::recvData(Addr addr, uint8_t *data, size_t size)
  {
    // Print debug message
    DPRINTF(HyperCubeMem,
      "Received %u bytes of data from memory address %lu\n", size, addr);

    // Data handling logic
    // Case 1: when data is not empty (read operation to memory)
    if (data)
    {
      // Increment the accelerator FSM state
      // In this method, it is assumed that only memory related operations
      // are handled, thus the FSM state can only be LOAD_OP_A, LOAD_OP_B,
      // or LOAD_OUT
      switch (accState)
      {
        // Case 1: LOAD_OP_A state
        case LOAD_OP_A:
          // REVIEW: Currently, the mask is allocated after loading operand A.
          // Other option might be allocating the mask in the CPU side and
          // loading it together with operand A. However, this may add
          // additional cycles for loading the mask which is not how the
          // accelerator supposed to work.
          // Allocate memory for mask A
          maskA = (float *) malloc(opASize);
          // Initialize mask A value
          for (int i = 0; i < (r_op_a_h * r_op_a_w); i++)
          {
            if (opA[i] != 0)
            {
              maskA[i] = 1;
            }
            else
            {
              maskA[i] = 0;
            }
          }

          // TODO: Update the FSM state to include other possible opcodes
          switch (r_opcode)
          {
            // Case 1: matrix multiplication without accumulation
            case MATMUL:
              accState = LOAD_OP_B; break;
            // Case 2: matrix multiplication with accumulation
            case MATMUL_ACC:
              accState = LOAD_OP_B; break;
            // Case 3: 2D convolution
            case CONV_2D:
              accState = LOAD_OP_B; break;
            default:
              panic("Invalid opcode: %lu\n", r_opcode); break;
          }
          // Update accelerator stats for memory operation
          accStats.memCycles += ticksToCycles((curTick() - memStartTick));
          break;

        // Case 2: LOAD_OP_B state
        case LOAD_OP_B:
          // REVIEW: Currently, the mask is allocated after loading operand A.
          // Other option might be allocating the mask in the CPU side and
          // loading it together with operand A. However, this may add
          // additional cycles for loading the mask which is not how the
          // accelerator supposed to work.
          // Allocate memory for mask B
          maskB = (float *) malloc(opBSize);
          // Initialize mask B value
          for (int i = 0; i < (r_op_b_h * r_op_b_w); i++)
          {
            if (opB[i] != 0)
            {
              maskB[i] = 1;
            }
            else
            {
              maskB[i] = 0;
            }
          }

          // TODO: Update the FSM state to include other possible opcodes
          switch (r_opcode)
          {
            // Case 1: matrix multiplication without accumulation
            case MATMUL:
              accState = COMPUTE; break;
            // Case 2: matrix multiplication with accumulation
            case MATMUL_ACC:
              accState = LOAD_OUT; break;
            // Case 3: 2D convolution
            case CONV_2D:
              accState = COMPUTE; break;
            default:
              panic("Invalid opcode: %lu\n", r_opcode); break;
          }
          // Update accelerator stats for memory operation
          accStats.memCycles += ticksToCycles((curTick() - memStartTick));
          break;

        // Case 3: LOAD_OUT state
        case LOAD_OUT:
          // REVIEW: Currently, the mask is allocated after loading operand A.
          // Other option might be allocating the mask in the CPU side and
          // loading it together with operand A. However, this may add
          // additional cycles for loading the mask which is not how the
          // accelerator supposed to work.
          // Allocate memory for mask out
          maskOut = (float *) malloc(opOutSize);
          // Initialize mask out value
          for (int i = 0; i < (r_op_out_c * r_op_out_h * r_op_out_w); i++)
          {
            if (opOut[i] != 0)
            {
              maskOut[i] = 1;
            }
            else
            {
              maskOut[i] = 0;
            }
          }
          // Change the accelerator FSM state
          accState = COMPUTE;
          // Update accelerator stats for memory operation
          accStats.memCycles += ticksToCycles((curTick() - memStartTick));
          break;

        // Default case: invalid state for receiving data from memory
        default: break;
      }

      // Trigger the processFSM method to run the next operation
      processFSM();
    }

    // Case 2: when data is empty (write operation to memory)
    else
    {
      // Print debug message
      DPRINTF(HyperCubeMem,
        "Write operation to memory address %lu completed\n", addr);

      // Free allocated memory for operands and output
      freeBuffer(opA);
      freeBuffer(opB);
      freeBuffer(opOut);
      freeBuffer(maskA);
      freeBuffer(maskB);
      freeBuffer(maskOut);

      // Set accelerator back to idle state and update status
      accState = IDLE;
      r_acc_status = 1;
      r_acc_start = 0;

      // Update accelerator stats for memory operation
      accStats.memCycles += ticksToCycles((curTick() - memStartTick));
      accStats.totalCycles += ticksToCycles((curTick() - opStartTick));
    }
  }

  /***** HyperCubeAcc Preprocess Matrix Multiplication Operation Method ****/
  void
  HyperCubeAcc::preprocessMatmul()
  {
    // Get matrix shapes
    Matrix2dShape mat_a_shape = {r_op_a_h, r_op_a_w};
    Matrix2dShape mat_b_shape = {r_op_b_h, r_op_b_w};
    Matrix2dShape mat_out_shape = {r_op_out_h, r_op_out_w};

    // Validate matrix dimensions from PI register
    // Input operand matrices
    if (mat_a_shape.w != mat_b_shape.h)
    {
      panic("Invalid matrix shape: A width (%lu) != B height (%lu)\n",
        r_op_a_w, r_op_b_h);
    }
    // Output matrix
    if ((mat_out_shape.h != mat_a_shape.h) ||
        (mat_out_shape.w != mat_b_shape.w))
    {
      panic("Invalid output shape: out(%lu, %lu) expected (%lu, %lu)\n",
        mat_out_shape.h, mat_out_shape.w, mat_a_shape.h, mat_b_shape.w);
    }

    // Convert flat operand matrices to 2D matrix
    bufferToMatrix2d(opA, opMatA, mat_a_shape);
    bufferToMatrix2d(opB, opMatB, mat_b_shape);
    bufferToMatrix2d(opOut, opMatOut, mat_out_shape);

    // Convert flat utilization mask to 2D matrix
    bufferToMatrix2d(maskA, maskMatA, mat_a_shape);
    bufferToMatrix2d(maskB, maskMatB, mat_b_shape);
    bufferToMatrix2d(maskOut, maskMatOut, mat_out_shape);

    // Get accelerator configuration from the HyperCube compute unit
    std::tuple<int, int, int> cube_shape = hypercube->getCubeShape();
    std::string cube_op_mode = hypercube->getCubeOpMode();
    std::string tiling_scheme = hypercube->getTilingScheme();

    // Initialize matrix multiplication mapper
    matmulMapper = std::make_unique<AccMatMulMapper>(
      cube_shape, cube_op_mode, tiling_scheme);

    // Create mapping plan for the matrix multiplication operation
    // TODO: Update the number of groups based on the actual mapping strategy
    opPlan = matmulMapper->createOpPlan(
      mat_a_shape, mat_b_shape, std::make_tuple(1, 1, 1));

    // Schedule tiled matrix multiplication based on the mapping plan
    // Get loop bounds from the mapping plan
    int hh, ii, jj, kk, ll, mm, nn;
    std::tie(hh, ii, jj, kk, ll, mm, nn) = opPlan.loopBounds;

    // Clear work queue before pushing new workloads
    workQueue.clear();
    // Iterate through the tiled matrix multiplication loop
    for (int i = 0; i < ii; i++)
    {
      for (int j = 0; j < jj; j++)
      {
        for (int k = 0; k < kk; k++)
        {
          for (int l = 0; l < ll; l++)
          {
            for (int m = 0; m < mm; m++)
            {
              for (int n = 0; n < nn; n++)
              {
                // Get current loop indices
                loopIndices loop_idx =
                  std::make_tuple(1, i, j, k, l, m, n);

                // Push the loop indices to the work queue
                workQueue.push_back(loop_idx);
              }
            }
          }
        }
      }
    }
  }

  /******** HyperCubeAcc Preprocess 2D Convolution Operation Method ********/
  void
  HyperCubeAcc::preprocessConv2d()
  {
    // Pack tensor shapes
    Tensor3dShape tensor_ifmap_shape = {r_op_a_c, r_op_a_h, r_op_a_w};
    Tensor3dShape tensor_kernel_shape = {r_op_b_c, r_op_b_h, r_op_b_w};
    Tensor3dShape tensor_ofmap_shape = {r_op_out_c, r_op_out_h, r_op_out_w};

    // Validate tensor dimensions from PI register
    // Input operand tensors
    if (tensor_kernel_shape.w != tensor_ifmap_shape.h)
    {
      panic("Invalid tensor shape: kernel width (%lu) != ifmap height (%lu)\n",
        tensor_kernel_shape.w, tensor_ifmap_shape.h);
    }
    // Output tensor
    if ((tensor_ofmap_shape.h != tensor_kernel_shape.h) ||
        (tensor_ofmap_shape.w != tensor_ifmap_shape.w))
    {
      panic("Invalid output shape: ofmap(%lu, %lu) expected (%lu, %lu)\n",
        tensor_ofmap_shape.h, tensor_ofmap_shape.w,
        tensor_kernel_shape.h, tensor_ifmap_shape.w);
    }

    // Convert flat operand matrices to 3D tensors
    bufferToTensor3d(opA, opTensorIfmap, tensor_ifmap_shape);
    bufferToTensor3d(opB, opTensorKernel, tensor_kernel_shape);
    bufferToTensor3d(opOut, opTensorOfmap, tensor_ofmap_shape);

    // Convert flat utilization mask to 2D matrix
    bufferToTensor3d(maskA, maskTensorIfmap, tensor_ifmap_shape);
    bufferToTensor3d(maskB, maskTensorKernel, tensor_kernel_shape);
    bufferToTensor3d(maskOut, maskTensorOfmap, tensor_ofmap_shape);

    // Get accelerator configuration from the HyperCube compute unit
    std::tuple<int, int, int> cube_shape = hypercube->getCubeShape();
    std::string cube_op_mode = hypercube->getCubeOpMode();
    std::string tiling_scheme = hypercube->getTilingScheme();

    // Initialize 2d convolution mapper
    conv2dMapper = std::make_unique<AccConv2dMapper>(
      cube_shape, cube_op_mode, tiling_scheme);

    // Create mapping plan for the 2d convolution operation
    // TODO: Update the number of groups based on the actual mapping strategy
    opPlan = conv2dMapper->createOpPlan(
      tensor_ifmap_shape, tensor_kernel_shape, tensor_ofmap_shape,
      std::make_tuple(1, 1, 1));

    // Schedule tiled matrix multiplication based on the mapping plan
    // Get loop bounds from the mapping plan
    int hh, ii, jj, kk, ll, mm, nn;
    std::tie(hh, ii, jj, kk, ll, mm, nn) = opPlan.loopBounds;

    // Clear work queue before pushing new workloads
    workQueue.clear();
    // Iterate through the tiled matrix multiplication loop
    for (int h = 0; h < hh; h++)
    {
      for (int i = 0; i < ii; i++)
      {
        for (int j = 0; j < jj; j++)
        {
          for (int k = 0; k < kk; k++)
          {
            for (int l = 0; l < ll; l++)
            {
              for (int m = 0; m < mm; m++)
              {
                for (int n = 0; n < nn; n++)
                {
                  // Get current loop indices
                  loopIndices loop_idx =
                    std::make_tuple(h, i, j, k, l, m, n);

                  // Push the loop indices to the work queue
                  workQueue.push_back(loop_idx);
                }
              }
            }
          }
        }
      }
    }
  }

  /***** HyperCubeAcc Compute Single Matrix Multiplication Tile Method *****/
  void
  HyperCubeAcc::compMatmulTile()
  {
    // Get the next workload (loop indices) from the work queue
    if (!workQueue.empty())
    {
      // Get the earliest workload and remove it from the work queue
      loopIndices loop_idx = workQueue.front();
      workQueue.erase(workQueue.begin());

      // Get current loop indices
      int h, i, j, k, l, m, n;
      std::tie(h, i, j, k, l, m, n) = loop_idx;
      // Create new loop index tuple without the outermost loop index (h)
      std::tuple<int, int, int, int, int, int> curr_loop_idx =
      std::make_tuple(i, j, k, l, m, n);

      // Get tile indices for the current loop iteration
      MatTileBounds tile_a_idx, tile_b_idx, tile_out_idx;
      std::tuple<MatTileBounds, MatTileBounds, MatTileBounds>
        tile_idx = matmulMapper->getTileIdx(opPlan, curr_loop_idx);
      std::tie(tile_a_idx, tile_b_idx, tile_out_idx) = tile_idx;

      // Get tile value for matrices A, B, and C (output)
      opTileA = matmulMapper->getTileData(opMatA, tile_a_idx);
      opTileB = matmulMapper->getTileData(opMatB, tile_b_idx);
      opTileOut = matmulMapper->getTileData(opMatOut, tile_out_idx);

      // Get tile utilization mask for matrices A, B, and C (output)
      // REVIEW: Do we need to update the util matrix each iteration?
      maskTileA = matmulMapper->getTileData(maskMatA, tile_a_idx);
      maskTileB = matmulMapper->getTileData(maskMatB, tile_b_idx);
      maskTileOut = matmulMapper->getTileData(maskMatOut, tile_out_idx);

      // Run the HyperCube compute cell for the current tile
      hypercube->runCycle(opTileA, opTileB, opTileOut,
        maskTileA, maskTileB, maskTileOut);

      // Get output tile from compute cell
      Matrix2d val_tile_out_new =
        hypercube->getCubeOutput();

      // Update output tile value in the output matrix
      matmulMapper->updateTileData(
        opMatOut, tile_out_idx, val_tile_out_new);
    }
  }

  /********* HyperCubeAcc Compute 2D Convolution Matmul Tile Method ********/
  void
  HyperCubeAcc::compConv2dTile()
  {
    // Get the next workload (loop indices) from the work queue
    if (!workQueue.empty())
    {
      // Get the earliest workload and remove it from the work queue
      loopIndices loop_idx = workQueue.front();
      workQueue.erase(workQueue.begin());

      // Get current loop indices
      int h, i, j, k, l, m, n;
      std::tie(h, i, j, k, l, m, n) = loop_idx;
      // Create new loop index tuple without the outermost loop index (h)
      std::tuple<int, int, int, int, int, int> curr_loop_idx =
      std::make_tuple(i, j, k, l, m, n);

      // Get tile indices for the current loop iteration
      MatTileBounds tile_ifmap_idx, tile_kernel_idx, tile_ofmap_idx;
      std::tuple<MatTileBounds, MatTileBounds, MatTileBounds>
        tile_idx = conv2dMapper->getTileIdx(opPlan, curr_loop_idx);
      std::tie(tile_kernel_idx, tile_ifmap_idx, tile_ofmap_idx) = tile_idx;

      // Get tile value for matrices A, B, and C (output)
      opTileA = conv2dMapper->getTileData(
        opTensorKernel[h], tile_kernel_idx);
      opTileB = conv2dMapper->getTileData(
        opTensorIfmap[h], tile_ifmap_idx);
      opTileOut = conv2dMapper->getTileData(
        opTensorOfmap[h], tile_ofmap_idx);

      // Get tile utilization mask for matrices A, B, and C (output)
      // REVIEW: Do we need to update the util matrix each iteration?
      maskTileA = conv2dMapper->getTileData(
        maskTensorKernel[h], tile_kernel_idx);
      maskTileB = conv2dMapper->getTileData(
        maskTensorIfmap[h], tile_ifmap_idx);
      maskTileOut = conv2dMapper->getTileData(
        maskTensorOfmap[h], tile_ofmap_idx);

      // Run the HyperCube compute cell for the current tile
      hypercube->runCycle(opTileA, opTileB, opTileOut,
        maskTileA, maskTileB, maskTileOut);

      // Get output tile from compute cell
      Matrix2d val_tile_out_new =
        hypercube->getCubeOutput();

      // Update output tile value in the output matrix
      conv2dMapper->updateTileData(
        opTensorOfmap[h], tile_ofmap_idx, val_tile_out_new);
    }
  }

  /**** HyperCubeAcc Postprocess Matrix Multiplication Operation Method ****/
  void
  HyperCubeAcc::postprocessMatmul()
  {
    // Get matrix output shape
    Matrix2dShape mat_out_shape = {r_op_out_h, r_op_out_w};

    // Convert the output 2D matrix back to flat buffer
    matrix2dToBuffer(opMatOut, opOut, mat_out_shape);

    // Update output mask based on output matrix value
    for (uint64_t i = 0; i < (r_op_out_c * r_op_out_h * r_op_out_w); i++)
    {
      if (opOut[i] != 0)
      {
        maskOut[i] = 1;
      }
      else
      {
        maskOut[i] = 0;
      }
    }

    // Clear mapper and work queue after the operation is done
    matmulMapper.reset();
    workQueue.clear();
  }

  /******** HyperCubeAcc Postprocess 2D Convolution Operation Method *******/
  void
  HyperCubeAcc::postprocessConv2d()
  {
    // Get output tensor shape
    Tensor3dShape tensor_out_shape = {r_op_out_c, r_op_out_h, r_op_out_w};

    // Convert the output 3D tensor back to flat buffer
    tensor3dToBuffer(opTensorOfmap, opOut, tensor_out_shape);

    // Update output mask based on output matrix value
    for (uint64_t i = 0; i < (r_op_out_c * r_op_out_h * r_op_out_w); i++)
    {
      if (opOut[i] != 0)
      {
        maskOut[i] = 1;
      }
      else
      {
        maskOut[i] = 0;
      }
    }

    // Clear mapper and work queue after the operation is done
    conv2dMapper.reset();
    workQueue.clear();
  }

  /******************* HyperCubeAcc Compute Event Method *******************/
  void
  HyperCubeAcc::computeTick()
  {
    // Compute event based on the opcode
    switch (r_opcode)
    {
      // Case 1: matrix multiplication without accumulation
      case MATMUL:
        // Compute current matrix multiplication tile
        compMatmulTile();
        // Check if there are more tiles to compute
        if (!workQueue.empty())
        {
          // Schedule the next compute event after 1 cycle delay
          schedule(computeEvent, clockEdge(Cycles(issueInterval)));
          // Return early to wait for the next compute event
          return;
        }
        // Postprocess output after all tiles are computed
        postprocessMatmul();
        break;

      // Case 2: matrix multiplication with accumulation
      case MATMUL_ACC:
        // Compute current matrix multiplication tile
        compMatmulTile();
        // Check if there are more tiles to compute
        if (!workQueue.empty())
        {
          // Schedule the next compute event after 1 cycle delay
          schedule(computeEvent, clockEdge(Cycles(issueInterval)));
          // Return early to wait for the next compute event
          return;
        }
        // Postprocess output after all tiles are computed
        postprocessMatmul();
        break;

      // Case 3: 2D convolution
      case CONV_2D:
        // Compute current 2D convolution tile
        compConv2dTile();
        // Check if there are more tiles to compute
        if (!workQueue.empty())
        {
          // Schedule the next compute event after 1 cycle delay
          schedule(computeEvent, clockEdge(Cycles(issueInterval)));
          // Return early to wait for the next compute event
          return;
        }
        // Postprocess output after all tiles are computed
        postprocessConv2d();
        break;

      // Default case: invalid opcode for compute event
      default:
        panic("Invalid opcode: %lu\n", r_opcode); break;
    }

    // Update accelerator stats for computation operation
    accStats.compCycles += ticksToCycles((curTick() - compStartTick));

    // Change the accelerator FSM state to WRITE_BACK and start the process
    accState = WRITE_BACK;
    processFSM();
  }

  /******************** HyperCubeAcc Process FSM Method ********************/
  void
  HyperCubeAcc::processFSM()
  {
    // Run the FSM
    switch (accState)
    {
      // Case 1: Accelerator is in idle state
      case IDLE:
        // Print debug message
        DPRINTF(HyperCubeSys, "HyperCubeAcc FSM: IDLE\n");
        break;

      // Case 2: Load operand A from memory
      case LOAD_OP_A:
        // Print debug message
        DPRINTF(HyperCubeSys, "HyperCubeAcc FSM: LOAD_OP_A\n");
        DPRINTF(HyperCubeMem,
          "Loading operand A from memory address %lu\n", r_op_a_addr);

        // Calculate total size of operand A and also allocate memory
        opASize = r_op_a_c * r_op_a_h * r_op_a_w * sizeof(float);
        opA = (float *) malloc(opASize);

        // Update accelerator stats for memory operation
        accStats.numMemOps++;
        memStartTick = curTick();

        // Load operand matrices A from memory
        accessMemory
        (
          Addr(r_op_a_addr),
          opASize,
          false,
          (uint8_t *) opA
        );
        break;

      // Case 3: Load operand B from memory
      case LOAD_OP_B:
        // Print debug message
        DPRINTF(HyperCubeSys, "HyperCubeAcc FSM: LOAD_OP_B\n");
        DPRINTF(HyperCubeMem,
          "Loading operand B from memory address %lu\n", r_op_b_addr);

        // Calculate total size of operand B and also allocate memory
        opBSize = r_op_b_c * r_op_b_h * r_op_b_w * sizeof(float);
        opB = (float *) malloc(opBSize);

        // Update accelerator stats for memory operation
        accStats.numMemOps++;
        memStartTick = curTick();

        // Load operand matrices B from memory
        accessMemory
        (
          Addr(r_op_b_addr),
          opBSize,
          false,
          (uint8_t *) opB
        );
        break;

      // Case 4: Load output matrix from memory (for accumulation)
      case LOAD_OUT:
        // Print debug message
        DPRINTF(HyperCubeSys, "HyperCubeAcc FSM: LOAD_OUT\n");
        DPRINTF(HyperCubeMem,
          "Loading output matrix from memory address %lu\n", r_op_out_addr);

        // Calculate total size of output matrix and also allocate memory
        opOutSize = r_op_out_c * r_op_out_h * r_op_out_w * sizeof(float);
        opOut = (float *) malloc(opOutSize);

        // Update accelerator stats for memory operation
        accStats.numMemOps++;
        memStartTick = curTick();

        // Load output matrix from memory
        accessMemory
        (
          Addr(r_op_out_addr),
          opOutSize,
          false,
          (uint8_t *) opOut
        );
        break;

      // Case 5: Perform computation in the HyperCube compute unit
      case COMPUTE:
        // Perform computation based on the opcode
        switch (r_opcode)
        {
          // Case 5.1: Matrix multiplication operation
          case MATMUL:
            // Print debug message
            DPRINTF(HyperCubeComp, "HyperCubeAcc FSM: COMPUTE - MATMUL\n");

            // Calculate output msize and check whether memory is allocated
            opOutSize = r_op_out_c * r_op_out_h * r_op_out_w * sizeof(float);
            if (!opOut)
            {
              // If not allocated, allocate memory for output matrix
              opOut = (float *) malloc(opOutSize);

              // NOTE: It is assumed that if the output matrix is not
              // allocated, then mask output is also not allocated
              maskOut = (float *) malloc(opOutSize);
              // Initialize output and mask output value to 0
              for (int i = 0; i < (r_op_out_c * r_op_out_h * r_op_out_w); i++)
              {
                opOut[i] = 0;
                maskOut[i] = 0;
              }
            }

            // Preprocess step
            preprocessMatmul();
            // Schedule the first compute event to start compute loop
            if (!computeEvent.scheduled())
            {
              // Update accelerator stats for computation operation
              accStats.numCompOps++;
              compStartTick = curTick();
              // Schedule the first compute event to start compute loop
              schedule(computeEvent, clockEdge(Cycles(issueInterval)));
            }
            break;

          // Case 5.2: Matrix multiplication with accumulation operation
          case MATMUL_ACC:
            // Print debug message
            DPRINTF(HyperCubeComp, "HyperCubeAcc FSM: COMPUTE - MATMUL_ACC\n");

            // Check whether output matrix is loaded for accumulation
            if (!opOut)
            {
              panic("Output matrix not loaded for accumulation operation!\n");
            }

            // Preprocess step
            preprocessMatmul();
            // Schedule the first compute event to start compute loop
            if (!computeEvent.scheduled())
            {
              // Update accelerator stats for computation operation
              accStats.numCompOps++;
              compStartTick = curTick();
              // Schedule the first compute event to start compute loop
              schedule(computeEvent, clockEdge(Cycles(issueInterval)));
            }
            break;

          // Case 5.3: 2D convolution operation
          case CONV_2D:
            // Print debug message
            DPRINTF(HyperCubeComp, "HyperCubeAcc FSM: COMPUTE - CONV_2D\n");

            // Calculate output msize and check whether memory is allocated
            opOutSize = r_op_out_c * r_op_out_h * r_op_out_w * sizeof(float);
            if (!opOut)
            {
              // If not allocated, allocate memory for output matrix
              opOut = (float *) malloc(opOutSize);

              // NOTE: It is assumed that if the output matrix is not
              // allocated, then mask output is also not allocated
              maskOut = (float *) malloc(opOutSize);
              // Initialize output and mask output value to 0
              for (int i = 0; i < (r_op_out_c * r_op_out_h * r_op_out_w); i++)
              {
                opOut[i] = 0;
                maskOut[i] = 0;
              }
            }

            // Preprocess step
            preprocessConv2d();
            // Schedule the first compute event to start compute loop
            if (!computeEvent.scheduled())
            {
              // Update accelerator stats for computation operation
              accStats.numCompOps++;
              compStartTick = curTick();
              // Schedule the first compute event to start compute loop
              schedule(computeEvent, clockEdge(Cycles(issueInterval)));
            }
            break;

          // Default case: Unsupported opcode
          default:
            panic("Unsupported opcode for HyperCubeAcc!\n");
        };
        break;

      // Case 6: Write back the output matrix to memory
      case WRITE_BACK:
        // Print debug message
        DPRINTF(HyperCubeSys, "HyperCubeAcc FSM: WRITE_BACK\n");
        DPRINTF(HyperCubeMem,
          "Writing back output matrix to memory address %lu\n", r_op_out_addr);

        // Update accelerator stats for memory operation
        accStats.numMemOps++;
        memStartTick = curTick();

        // Calculate total size of output matrix and write back to memory
        opOutSize = r_op_out_c * r_op_out_h * r_op_out_w * sizeof(float);
        accessMemory
        (
          Addr(r_op_out_addr),
          opOutSize,
          true,
          (uint8_t *) opOut
        );
        break;
    }
  }
} // namespace gem5
