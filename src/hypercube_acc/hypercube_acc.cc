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
#include "hypercube_acc/hypercube_mapper.hh"

namespace gem5
{
  /***************** 1D Buffer To 2D Matrix Helper Function ****************/
  /**
   * Helper function to convert flat buffer (interface with memory) to
   * 2D matrix format (interface with compute cell)
   * @param buff_1d Pointer to the flat buffer.
   * @param mat_h Height of the matrix.
   * @param mat_w Width of the matrix.
   * @return The converted 2D matrix.
   */
  static std::vector<std::vector<float>>
  bufferToMatrix(const float *buff_1d, int mat_h, int mat_w)
  {
    // Validate input pointer
    if (!buff_1d)
    {
      panic("Input buffer pointer is null!\n");
    }

    // Prepare 2D matrix container
    std::vector<std::vector<float>> mat_2d;
    // Resize the first dimension to the matrix height
    mat_2d.resize(mat_h);

    // Convert row-major flat matrix to 2D matrix
    for (int h = 0; h < mat_h; h++)
    {
      // Resize the second dimension to the matrix width
      mat_2d[h].resize(mat_w);
      // Populate the 2D matrix with values from the flat buffer
      for (int w = 0; w < mat_w; w++)
      {
        mat_2d[h][w] = buff_1d[(h * mat_w) + w];
      }
    }

    // Return converted 2D matrix
    return mat_2d;
  }

  /***************** 2D Matrix To 1D Buffer Helper Function ****************/
  /**
   * Helper function to convert 2D matrix (interface with compute cell)
   * to flat buffer format (interface with memory)
   * @param mat_2d The 2D matrix to be converted.
   * @param buff_1d Pointer to the output flat buffer.
   * @param mat_h Height of the matrix.
   * @param mat_w Width of the matrix.
   * @return Flat 1D buffer.
   */
  static void
  matrixToBuffer(
    const std::vector<std::vector<float>> &mat_2d,
    float *buff_1d,
    int mat_h,
    int mat_w)
  {
    // Validate output pointer
    if (!buff_1d)
    {
      panic("Output buffer pointer is null!\n");
    }

    // Validate matrix height dimension
    if (mat_2d.size() != mat_h)
    {
      panic("Output matrix height mismatch!\n");
    }

    // Convert 2D matrix to row-major flat matrix
    for (int h = 0; h < mat_h; h++)
    {
      // Validate matrix width dimension
      if (mat_2d[h].size() != mat_w)
      {
        panic("Output matrix width mismatch in row %d!\n", h);
      }
      // Populate the flat buffer with values from the 2D matrix
      for (int w = 0; w < mat_w; w++)
      {
        buff_1d[(h * mat_w) + w] = mat_2d[h][w];
      }
    }
  }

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
    NDP(params), hypercube(params.hypercube)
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
      case 3: return r_op_a_h;
      case 4: return r_op_a_w;
      case 5: return r_op_b_h;
      case 6: return r_op_b_w;
      case 7: return r_op_out_h;
      case 8: return r_op_out_w;
      case 9: return r_opcode;
      case 10: return r_acc_start;
      case 11: return r_acc_status;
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
      case 3: r_op_a_h = data; break;
      case 4: r_op_a_w = data; break;
      case 5: r_op_b_h = data; break;
      case 6: r_op_b_w = data; break;
      case 7: r_op_out_h = data; break;
      case 8: r_op_out_w = data; break;
      case 9: r_opcode = data; break;
      case 10:
        r_acc_start = data;
        // Start accelerator operation when start signal is set to 1
        if (r_acc_start)
        {
          // Set accelerator status to busy
          r_acc_status = 0;
          // Change the accelerator FSM state to LOAD_OP_A
          acc_state = LOAD_OP_A;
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
      switch (acc_state)
      {
        // Case 1: LOAD_OP_A state
        case LOAD_OP_A:
          // REVIEW: Currently, the mask is allocated after loading operand A.
          // Other option might be allocating the mask in the CPU side and
          // loading it together with operand A. However, this may add
          // additional cycles for loading the mask which is not how the
          // accelerator supposed to work.
          // Allocate memory for mask A
          mask_a = (float *) malloc(op_a_size);
          // Initialize mask A value
          for (int i = 0; i < (r_op_a_h * r_op_a_w); i++)
          {
            if (op_a[i] != 0)
            {
              mask_a[i] = 1;
            }
            else
            {
              mask_a[i] = 0;
            }
          }

          // TODO: Update the FSM state to include other possible opcodes
          switch (r_opcode)
          {
            // Case 1: matrix multiplication without accumulation
            case MATMUL:
              acc_state = LOAD_OP_B; break;
            // Case 2: matrix multiplication with accumulation
            case MATMUL_ACC:
              acc_state = LOAD_OP_B; break;
            default:
              panic("Invalid opcode: %lu\n", r_opcode); break;
          }
          break;

        // Case 2: LOAD_OP_B state
        case LOAD_OP_B:
          // REVIEW: Currently, the mask is allocated after loading operand A.
          // Other option might be allocating the mask in the CPU side and
          // loading it together with operand A. However, this may add
          // additional cycles for loading the mask which is not how the
          // accelerator supposed to work.
          // Allocate memory for mask B
          mask_b = (float *) malloc(op_b_size);
          // Initialize mask B value
          for (int i = 0; i < (r_op_b_h * r_op_b_w); i++)
          {
            if (op_b[i] != 0)
            {
              mask_b[i] = 1;
            }
            else
            {
              mask_b[i] = 0;
            }
          }

          // TODO: Update the FSM state to include other possible opcodes
          switch (r_opcode)
          {
            // Case 1: matrix multiplication without accumulation
            case MATMUL:
              acc_state = COMPUTE; break;
            // Case 2: matrix multiplication with accumulation
            case MATMUL_ACC:
              acc_state = LOAD_OUT; break;
            default:
              panic("Invalid opcode: %lu\n", r_opcode); break;
          }
          break;

        // Case 3: LOAD_OUT state
        case LOAD_OUT:
          // REVIEW: Currently, the mask is allocated after loading operand A.
          // Other option might be allocating the mask in the CPU side and
          // loading it together with operand A. However, this may add
          // additional cycles for loading the mask which is not how the
          // accelerator supposed to work.
          // Allocate memory for mask out
          mask_out = (float *) malloc(op_out_size);
          // Initialize mask out value
          for (int i = 0; i < (r_op_out_h * r_op_out_w); i++)
          {
            if (op_out[i] != 0)
            {
              mask_out[i] = 1;
            }
            else
            {
              mask_out[i] = 0;
            }
          }

          // Change the accelerator FSM state
          acc_state = COMPUTE; break;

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
      freeBuffer(op_a);
      freeBuffer(op_b);
      freeBuffer(op_out);
      freeBuffer(mask_a);
      freeBuffer(mask_b);
      freeBuffer(mask_out);

      // Set accelerator back to idle state and update status
      acc_state = IDLE;
      r_acc_status = 1;
      r_acc_start = 0;
    }
  }

  /*********** HyperCubeAcc Compute Matrix Multiplication Method ***********/
  void
  HyperCubeAcc::compMatMul(
    float *mat_a,
    float *mat_b,
    float *mat_out,
    float *mask_a,
    float *mask_b,
    float *mask_out)
  {
    // Validate operand pointers
    if (!mat_a || !mat_b || !mat_out || !mask_a || !mask_b || !mask_out)
    {
      panic("HyperCubeAcc compMatMul received null pointer!\n");
    }

    // Validate matrix dimensions from PI register
    // Input operand matrices
    if (r_op_a_w != r_op_b_h)
    {
      panic("Invalid matrix shape: A width (%lu) != B height (%lu)\n",
        r_op_a_w, r_op_b_h);
    }
    // Output matrix
    if ((r_op_out_h != r_op_a_h) || (r_op_out_w != r_op_b_w))
    {
      panic("Invalid output shape: out(%lu, %lu) expected (%lu, %lu)\n",
        r_op_out_h, r_op_out_w, r_op_a_h, r_op_b_w);
    }

    // Convert flat operand matrices to 2D matrix
    std::vector<std::vector<float>> val_a =
      bufferToMatrix(mat_a, r_op_a_h, r_op_a_w);
    std::vector<std::vector<float>> val_b =
      bufferToMatrix(mat_b, r_op_b_h, r_op_b_w);
    std::vector<std::vector<float>> val_out =
      bufferToMatrix(mat_out, r_op_out_h, r_op_out_w);

    // Convert flat utilization mask to 2D matrix
    std::vector<std::vector<float>> util_a =
      bufferToMatrix(mask_a, r_op_a_h, r_op_a_w);
    std::vector<std::vector<float>> util_b =
      bufferToMatrix(mask_b, r_op_b_h, r_op_b_w);
    std::vector<std::vector<float>> util_out =
      bufferToMatrix(mask_out, r_op_out_h, r_op_out_w);

    // Get accelerator configuration from the HyperCube compute unit
    std::tuple<int, int, int> cube_shape = hypercube->getCubeShape();
    std::string cube_op_mode = hypercube->getCubeOpMode();
    std::string tiling_scheme = hypercube->getTilingScheme();

    // Initialize matrix multiplication mapper
    AccMatMulMapper matmul_mapper(cube_shape, cube_op_mode, tiling_scheme);

    // Create mapping plan for the matrix multiplication operation
    // TODO: Update the number of groups based on the actual mapping strategy
    AccMapperPlan matmul_plan = matmul_mapper.createOpPlan(
      std::make_tuple(r_op_a_h, r_op_a_w),
      std::make_tuple(r_op_b_h, r_op_b_w),
      std::make_tuple(1, 1, 1));

    // Run the tiled matrix multiplication based on the mapping plan
    // Get loop bounds from the mapping plan
    int ii, jj, kk, ll, mm, nn;
    std::tie(ii, jj, kk, ll, mm, nn) = matmul_plan.loopBounds;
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
                std::tuple<int, int, int, int, int, int> loop_idx =
                  std::make_tuple(i, j, k, l, m, n);

                // Get tile indices for the current loop iteration
                MatTileBounds tile_a_idx, tile_b_idx, tile_out_idx;
                std::tuple<MatTileBounds, MatTileBounds, MatTileBounds>
                  tile_idx = matmul_mapper.getTileIdx(matmul_plan, loop_idx);
                std::tie(tile_a_idx, tile_b_idx, tile_out_idx) = tile_idx;

                // Get tile value for matrices A, B, and C (output)
                std::vector<std::vector<float>> val_tile_a =
                  matmul_mapper.getTileData(val_a, tile_a_idx);
                std::vector<std::vector<float>> val_tile_b =
                  matmul_mapper.getTileData(val_b, tile_b_idx);
                std::vector<std::vector<float>> val_tile_out =
                  matmul_mapper.getTileData(val_out, tile_out_idx);

                // Get tile utilization mask for matrices A, B, and C (output)
                // REVIEW: Do we need to update the util matrix each iteration?
                std::vector<std::vector<float>> util_tile_a =
                  matmul_mapper.getTileData(util_a, tile_a_idx);
                std::vector<std::vector<float>> util_tile_b =
                  matmul_mapper.getTileData(util_b, tile_b_idx);
                std::vector<std::vector<float>> util_tile_out =
                  matmul_mapper.getTileData(util_out, tile_out_idx);

                // Run the HyperCube compute cell for the current tile
                hypercube->runCycle(val_tile_a, val_tile_b, val_tile_out,
                  util_tile_a, util_tile_b, util_tile_out);

                // Get output tile from compute cell
                std::vector<std::vector<float>> val_tile_out_new =
                  hypercube->getCubeOutput();

                // Update output tile value in the output matrix
                matmul_mapper.updateTileData(
                  val_out, tile_out_idx, val_tile_out_new);
              }
            }
          }
        }
      }
    }

    // Convert the output 2D matrix back to flat buffer
    matrixToBuffer(val_out, mat_out, r_op_out_h, r_op_out_w);

    // Update output mask based on output matrix value
    for (uint64_t i = 0; i < (r_op_out_h * r_op_out_w); i++)
    {
      if (mat_out[i] != 0)
      {
        mask_out[i] = 1;
      }
      else
      {
        mask_out[i] = 0;
      }
    }

    // Change the accelerator FSM state
    acc_state = WRITE_BACK;
    // Trigger the processFSM method to run the next operation
    processFSM();
  }

  /******************** HyperCubeAcc Process FSM Method ********************/
  void
  HyperCubeAcc::processFSM()
  {
    // Run the FSM
    switch (acc_state)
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
        op_a_size = r_op_a_h * r_op_a_w * sizeof(float);
        op_a = (float *) malloc(op_a_size);

        // Load operand matrices A from memory
        accessMemory
        (
          Addr(r_op_a_addr),
          op_a_size,
          false,
          (uint8_t *) op_a
        );
        break;

      // Case 3: Load operand B from memory
      case LOAD_OP_B:
        // Print debug message
        DPRINTF(HyperCubeSys, "HyperCubeAcc FSM: LOAD_OP_B\n");
        DPRINTF(HyperCubeMem,
          "Loading operand B from memory address %lu\n", r_op_b_addr);

        // Calculate total size of operand B and also allocate memory
        op_b_size = r_op_b_h * r_op_b_w * sizeof(float);
        op_b = (float *) malloc(op_b_size);

        // Load operand matrices B from memory
        accessMemory
        (
          Addr(r_op_b_addr),
          op_b_size,
          false,
          (uint8_t *) op_b
        );
        break;

      // Case 4: Load output matrix from memory (for accumulation)
      case LOAD_OUT:
        // Print debug message
        DPRINTF(HyperCubeSys, "HyperCubeAcc FSM: LOAD_OUT\n");
        DPRINTF(HyperCubeMem,
          "Loading output matrix from memory address %lu\n", r_op_out_addr);

        // Calculate total size of output matrix and also allocate memory
        op_out_size = r_op_out_h * r_op_out_w * sizeof(float);
        op_out = (float *) malloc(op_out_size);

        // Load output matrix from memory
        accessMemory
        (
          Addr(r_op_out_addr),
          op_out_size,
          false,
          (uint8_t *) op_out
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
            op_out_size = r_op_out_h * r_op_out_w * sizeof(float);
            if (!op_out)
            {
              // If not allocated, allocate memory for output matrix
              op_out = (float *) malloc(op_out_size);

              // NOTE: It is assumed that if the output matrix is not
              // allocated, then mask output is also not allocated
              mask_out = (float *) malloc(op_out_size);
              // Initialize output and mask output value to 0
              for (int i = 0; i < (r_op_out_h * r_op_out_w); i++)
              {
                op_out[i] = 0;
                mask_out[i] = 0;
              }
            }
            // Call compMatMul method to run matmul in HyperCube compute cell
            compMatMul(op_a, op_b, op_out, mask_a, mask_b, mask_out);
            break;

          // Case 5.1: Matrix multiplication with accumulation operation
          case MATMUL_ACC:
            // Print debug message
            DPRINTF(HyperCubeComp, "HyperCubeAcc FSM: COMPUTE - MATMUL_ACC\n");

            // Check whether output matrix is loaded for accumulation
            if (!op_out)
            {
              panic("Output matrix not loaded for accumulation operation!\n");
            }
            // Call compMatMul method to run matmul in HyperCube compute cell
            compMatMul(op_a, op_b, op_out, mask_a, mask_b, mask_out);
            break;

          //FIXME: Implement other operations (MATMUL_ACC, CONV_2D, DW_CONV_2D)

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

        // Calculate total size of output matrix and write back to memory
        op_out_size = r_op_out_h * r_op_out_w * sizeof(float);
        accessMemory
        (
          Addr(r_op_out_addr),
          op_out_size,
          true,
          (uint8_t *) op_out
        );
        break;
    }
  }
} // namespace gem5
