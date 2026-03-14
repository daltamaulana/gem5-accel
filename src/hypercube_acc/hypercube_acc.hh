/***************************************************************************/
/*                         HyperCubeAcc Header File                        */
/***************************************************************************/
/* Description:                                                            */
/* - This header file defines the HyperCubeAcc class, which models a       */
/*   full HyperCube accelerator which contains compute unit, memory, and   */
/*   interconnect, and also controller logic.                              */
/*                                                                         */
/* Project Details:                                                        */
/* - Institution : KAIST - SEED Lab                                        */
/* - Project     : HyperCube Gem5 Model                                    */
/* - Version     : 1.0.0                                                   */
/* - Python      : >= 3.9                                                  */
/* - Author      : Dalta Imam Maulana                                      */
/* - Created     : February 14, 2026                                       */
/*                                                                         */
/***************************************************************************/

#ifndef __HYPERCUBE_ACC_HH__
#define __HYPERCUBE_ACC_HH__

/**************************** Include Libraries ****************************/
#include "base/statistics.hh"
#include "debug/HyperCubeComp.hh"
#include "debug/HyperCubeMem.hh"
#include "debug/HyperCubePI.hh"
#include "debug/HyperCubeSys.hh"
#include "hypercube/hypercube.hh"
#include "hypercube_acc/hypercube_mapper.hh"
#include "ndp/ndp.hh"
#include "params/HyperCubeAcc.hh"

namespace gem5
{
  /********************* HyperCubeAcc Class Declaration ********************/
  class HyperCubeAcc : public NDP
  {
    /******************* HyperCubeAcc Private Attributes *******************/
    private:
      // Define operation codes for the accelerator
      typedef enum Opcode_
      {
        MATMUL = 0, // Matrix multiplication operation
        MATMUL_ACC = 1, // Matrix multiplication with accumulation operation
        CONV_2D = 2, // 2D convolution operation
        DW_CONV_2D = 3 // Depthwise 2D convolution operation
      } Opcode;
      // Define FSM states for accelerator control logic
      typedef enum FSMState_
      {
        IDLE = 0, // Accelerator is idle
        LOAD_OP_A = 1, // Loading operand matrix A from memory
        LOAD_OP_B = 2, // Loading operand matrix B from memory
        LOAD_OUT = 3, // Loading output matrix from memory (for accumulation)
        COMPUTE = 4, // Performing computation in the HyperCube compute unit
        WRITE_BACK = 5 // Writing back the output matrix to memory
      } FSMState;

      // HyperCube compute unit
      HyperCube *hypercube;
      // Latency for each compute operation (in cycles)
      int broadcastLat, multLat, addLat;
      int tileLat, issueInterval;
      // HyperCube accelerator programming interface (PI) registers
      uint64_t r_op_a_addr = 0, // Operand matrix A address
               r_op_b_addr = 0, // Operand matrix B address
               r_op_out_addr = 0, // Output matrix address
               r_op_a_c = 0, // Operand matrix A channels (1 for matmul)
               r_op_a_h = 0, // Operand matrix A height
               r_op_a_w = 0, // Operand matrix A width
               r_op_b_c = 0, // Operand matrix B channels (1 for matmul)
               r_op_b_h = 0, // Operand matrix B height
               r_op_b_w = 0, // Operand matrix B width
               r_op_out_c = 0, // Output matrix channels (1 for matmul)
               r_op_out_h = 0, // Output matrix height
               r_op_out_w = 0, // Output matrix width
               r_opcode = 0, // Operating code
               r_acc_start = 0, // Accelerator start signal (0:stop, 1:start)
               r_acc_status = 1; // Accelerator status (0:busy, 1:idle)
      // Flag indicating the current FSM state
      FSMState accState = IDLE;
      // Pointer to store operands
      float *opA = nullptr, *opB = nullptr, *opOut = nullptr;
      // Pointer to store mask
      float *maskA = nullptr, *maskB = nullptr, *maskOut = nullptr;
      // Operand size
      size_t opASize, opBSize, opOutSize;

      // Event handler for compute operation
      EventFunctionWrapper computeEvent;
      // Store mapper configurations
      std::unique_ptr<AccMatMulMapper> matmulMapper;
      std::unique_ptr<AccConv2dMapper> conv2dMapper;
      // Store accelerator operation plan
      AccMapperPlan opPlan;
      // Store workloads (loop indices) for each tiled matmul iterations
      std::vector<loopIndices> workQueue;
      // Value and masks for operand in 2D matrix form (for matmul operation)
      Matrix2d opMatA, opMatB, opMatOut;
      Matrix2d maskMatA, maskMatB, maskMatOut;
      // Value and masks for operand in 3D tensor form (for conv2d operation)
      Tensor3d opTensorIfmap, opTensorKernel, opTensorOfmap;
      Tensor3d maskTensorIfmap, maskTensorKernel, maskTensorOfmap;
      // Value and masks for the current tile being computed
      Matrix2d opTileA, opTileB, opTileOut;
      Matrix2d maskTileA, maskTileB, maskTileOut;

      // Accelerator statistics
      Tick opStartTick = 0;
      Tick memStartTick = 0;
      Tick compStartTick = 0;

      /**
       * Compute the timing model for the hypercube compute unit based on
       * the given latency parameters.
       */
      void
      recomputeTimingModel();

      /**
       * Perform preprocessing steps for matrix multiplication operation,
       * such as data transformation and mapping plan generation. In addition,
       * this function will also create work queue for tiled matmul.
       */
      void
      preprocessMatmul();

      /**
       * Perform preprocessing steps for 2D convolution operation,
       * such as data transformation and mapping plan generation. In addition,
       * this function will also create work queue for tiled matmul.
       */
      void
      preprocessConv2d();

      /**
       * Compute a tile of the matrix multiplication operation based on the
       * work queue generated in the preprocessMatmul step. This function will
       * also update the output tile value and mask after computation.
       */
      void
      compMatmulTile();

      /**
       * Compute a tile of the matrix multiplication operation for
       * 2D convolution operation based on the work queue generated in the
       * preprocessConv2d step. This function will also update the output tile
       * value and mask after computation.
       */
      void
      compConv2dTile();

      /**
       * Perform postprocessing steps for matrix multiplication operation,
       * such as converting the output matrix back to flat buffer and updating
       * the output mask. In addition, this function will also clear the mapper
       * and work queue after the operation is done
       */
      void
      postprocessMatmul();

      /**
       * Perform postprocessing steps for 2D convolution operation,
       * such as converting the output tensor back to flat buffer and updating
       * the output mask. In addition, this function will also clear the mapper
       * and work queue after the operation is done
       */
      void
      postprocessConv2d();

      /**
       * Function wrapper that is called when the compute event is triggered.
       * This function calls the compMatmulTile function to compute the current
       * tile. In case there are more tiles to compute, this function will also
       * schedule the next compute event for the next tile.
       */
      void
      computeTick();

      /**
       * Control overall accelerator operation based on the operation
       * code written to the PI.
       */
      void
      processFSM();

    /****************** HyperCubeAcc Protected Attributes ******************/
    protected:
      // Declare struct for storing accelerator statistics
      struct HyperCubeAccStats : public statistics::Group
      {
        // Constructor for initializing statistics
        HyperCubeAccStats(statistics::Group *parent);
        // Number of memory operations
        statistics::Scalar numMemOps;
        // Number of compute operations
        statistics::Scalar numCompOps;
        // Total cycles spent on computation
        statistics::Scalar compCycles;
        // Total cycles spent on memory operations
        statistics::Scalar memCycles;
        // Total cycles spent on the accelerator
        statistics::Scalar totalCycles;
      } accStats;

    /******************** HyperCubeAcc Public Attributes *******************/
    public:
      /**
       * Constructs HyperCube accelerator with given parameters.
       * @param params HyperCubeAcc parameters.
       */
      HyperCubeAcc(const HyperCubeAccParams &params);

      /**
       * Get control register value based on the specified register index.
       * @param ridx Register index to get value from.
       * @return The value corresponding to the specified register index.
       */
      uint64_t
      readPI(uint64_t ridx) override;

      /**
       * Write data to register based on the specified register index.
       * @param ridx Register index to write data to.
       * @param data Data to be written to the register.
       */
      void
      writePI(uint64_t ridx, uint64_t data) override;

      /**
       * Receive data from memory.
       * @param addr Address of the data to be received.
       * @param data Data to be received.
       * @param size Size of the data to be received.
       */
      void
      recvData(Addr addr, uint8_t *data, size_t size) override;
  };
} // namespace gem5

#endif // __HYPERCUBE_ACC_HH__
