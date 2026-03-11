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
#include "debug/HyperCubeComp.hh"
#include "debug/HyperCubeMem.hh"
#include "debug/HyperCubePI.hh"
#include "debug/HyperCubeSys.hh"
#include "hypercube/hypercube.hh"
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
      FSMState acc_state = IDLE;
      // Pointer to store operands
      float *op_a = nullptr, *op_b = nullptr, *op_out = nullptr;
      // Pointer to store mask
      float *mask_a = nullptr, *mask_b = nullptr, *mask_out = nullptr;
      // Operand size
      size_t op_a_size, op_b_size, op_out_size;

      /** Control overall accelerator operation based on the operation
       * code written to the PI. */
      void
      processFSM();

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

      /**
       * Perform matrix multiplication operation by passing the operand
       * matrices to the HyperCube compute unit.
       * @param buf_a First input matrix (m x n).
       * @param buf_b Second input matrix (n x k).
       * @param buf_out Output matrix (m x k).
       * @param buf_mask_a Mask for the first input matrix (m x n).
       * @param buf_mask_b Mask for the second input matrix (n x k).
       * @param buf_mask_out Mask for the output matrix (m x k).
       */
      void
      compMatMul(
        float *buf_a,
        float *buf_b,
        float *buf_out,
        float *buf_mask_a,
        float *buf_mask_b,
        float *buf_mask_out);

      /**
       * Perform 2D convolution operation (GEMM form) by passing the operand
       * matrices to the HyperCube compute unit.
       * @param buf_ifmap Flat ifmap (b x n x k).
       * @param buf_kernel Flat kernel (b x m x n).
       * @param buf_ofmap Flat ofmap (b x m x k).
       * @param buf_mask_ifmap Mask for the ifmap (b x n x k).
       * @param buf_mask_kernel Mask for the kernel (b x m x n).
       * @param buf_mask_ofmap Mask for the ofmap (b x m x k).
       */
      void
      compConv2d(
        float *buf_ifmap,
        float *buf_kernel,
        float *buf_ofmap,
        float *buf_mask_ifmap,
        float *buf_mask_kernel,
        float *buf_mask_ofmap);
  };
} // namespace gem5

#endif // __HYPERCUBE_ACC_HH__
