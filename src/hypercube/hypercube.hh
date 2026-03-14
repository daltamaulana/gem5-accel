/***************************************************************************/
/*                          HyperCube Header File                          */
/***************************************************************************/
/* Description:                                                            */
/* - This header file declares the HyperCube class which is constructed    */
/*   by connecting multiple ComputeCells in a 3D mesh. The HyperCube       */
/*   class inherits from the ClockedObject class, allowing it to operate   */
/*   in sync with the global clock.                                        */
/*                                                                         */
/* Project Details:                                                        */
/* - Institution : KAIST - SEED Lab                                        */
/* - Project     : HyperCube Gem5 Model                                    */
/* - Version     : 1.0.0                                                   */
/* - Python      : >= 3.9                                                  */
/* - Author      : Dalta Imam Maulana                                      */
/* - Created     : February 4, 2026                                        */
/*                                                                         */
/***************************************************************************/

#ifndef __HYPERCUBE_HH__
#define __HYPERCUBE_HH__

/**************************** Include Libraries ****************************/
#include <string>
#include <tuple>
#include <vector>

#include "hypercube_acc/hypercube_types.hh"
#include "params/HyperCube.hh"
#include "sim/clocked_object.hh"

namespace gem5 {
  /********************** HyperCube Class Declaration **********************/
  class HyperCube : public ClockedObject
  {
    /********************* HyperCube Private Attributes ********************/
    private:
      /******************* ComputeCell Class Declaration *******************/
      class ComputeCell
      {
        /****************** ComputeCell Private Attributes *****************/
        private:
          // Compute cell name
          std::string name;
          // Compute cell input and output values
          float xIn = 0.0;
          float yIn = 0.0;
          float zIn = 0.0;
          float zOut = 0.0;
          // Compute cell utilization
          float util = 0.0;

        /****************** ComputeCell Public Attributes ******************/
        public:
          /**
           * Constructs compute cell with specified parameter.
           * @param name Compute cell name.
           */
          ComputeCell(const std::string &name);

          /** Destroys the compute cell. */
          ~ComputeCell();

          /**
           * Update compute cell internal state by computing multiply-add
           * operation on input values
           * @param x_in X input value.
           * @param y_in Y input value.
           * @param z_in Z input value.
           */
          void
          updateValue(float x_in, float y_in, float z_in);

          /**
           * Update compute cell utilization based on the input values.
           * @param x_in X input value.
           * @param y_in Y input value.
           * @param z_in Z input value.
           */
          void
          updateUtil(float x_util, float y_util, float z_util);

          /** Reset compute cell internal state. */
          void
          resetValue();

          /** Get compute cell name. */
          std::string
          getName();

          /**
           * Get compute cell value based on the specified value type.
           * @param val_type Value type to get (x, y, z_in, z_out).
           * @return The value corresponding to the specified value type.
           */
          float
          getValue(std::string val_type);

          /**
           * Get all compute cell internal state, which includes
           * xIn, yIn, zIn, zOut.
           * @return xIn, yIn, zIn, zOut tuples.
           */
          std::tuple<float, float, float, float>
          getValue();

          /**
           * Get all compute cell utilization.
           * @return Compute cell utilization.
           */
          float
          getUtil();
      };

      // Compute cube operating mode
      std::string cubeOpMode;
      // Compute cube shape (x, y, z)
      std::tuple<int, int, int> cubeShape;
      // Compute cube tiling scheme
      std::string tilingScheme;
      // Latency for each compute operation (in cycles)
      int broadcastLat, multLat, addLat;
      // Compute cube cells
      std::vector<std::vector<std::vector<ComputeCell>>> computeCell;

    /********************* HyperCube Public Attributes *********************/
    public:
      /**
       * Constructs HyperCube compute unit with given parameters.
       * @param params HyperCube parameters.
       */
      HyperCube(const HyperCubeParams &params);

      /** Destroys the HyperCube compute unit. */
      ~HyperCube();

      /**
       * Update HyperCube compute cell state by running one cycle of
       * computation. This operation is basically performing matrix
       * multiplication given two input matrices (val_a and val_b)
       * and add partial sum from previous cycle (val_c). Compute cell
       * utilization is also updated based on the input values' utilization.
       * @param val_a First input matrix (m x n).
       * @param val_b Second input matrix (n x k).
       * @param val_c Partial sum matrix from previous cycle (m x k).
       * @param util_a Utilization of first input matrix (m x n).
       * @param util_b Utilization of second input matrix (n x k).
       * @param util_c Utilization of partial sum from previous cycle (m x k).
       */
      void
      runCycle(
        const std::vector<std::vector<float>> &val_a,
        const std::vector<std::vector<float>> &val_b,
        const std::vector<std::vector<float>> &val_c,
        const std::vector<std::vector<float>> &util_a,
        const std::vector<std::vector<float>> &util_b,
        const std::vector<std::vector<float>> &util_c
      );

      /**
       * Get HyperCube shape
       * @return x, y, z dimensions of the HyperCube.
       */
      std::tuple<int, int, int>
      getCubeShape();

      /**
       * Get HyperCube operating mode.
       * @return HyperCube operating mode (vi, vw, or vo).
       */
      std::string
      getCubeOpMode();

      /**
       * Get HyperCube tiling scheme.
       * @return HyperCube tiling scheme.
       */
      std::string
      getTilingScheme();

      /**
       * Get HyperCube output value based on the compute cell state and
       * operating mode.
       * @return Output value of the HyperCube (zOut) with shape of (m x k).
       */
      Matrix2d
      getCubeOutput();

      /**
       * Get latest HyperCube utilization.
       * @return HyperCube utilization.
       */
      float
      getCubeUtil();
  };
} // namespace gem5

#endif // __HYPERCUBE_HH__
