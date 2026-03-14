/***************************************************************************/
/*                      HyperCube Implementation File                      */
/***************************************************************************/
/* Description:                                                            */
/* - This file contains the implementation of the HyperCube class,         */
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

/**************************** Include Libraries ****************************/
#include "hypercube/hypercube.hh"

namespace gem5 {
  /********************* ComputeCell Class Constructor *********************/
  HyperCube::ComputeCell::ComputeCell(const std::string &name) : name(name)
  {

  }

  /********************** ComputeCell Class Destructor *********************/
  HyperCube::ComputeCell::~ComputeCell()
  {

  }

  /******************** ComputeCell Update Value Method ********************/
  void
  HyperCube::ComputeCell::updateValue(float x_in, float y_in, float z_in)
  {
    // Update internal state
    xIn = x_in;
    yIn = y_in;
    zIn = z_in;
    // Compute output value
    zOut = (xIn * yIn) + zIn;
  }

  /***************** ComputeCell Update Utilization Method *****************/
  void
  HyperCube::ComputeCell::updateUtil(float x_util, float y_util, float z_util)
  {
    util = (x_util * y_util);
  }

  /********************* ComputeCell Reset Value Method ********************/
  void
  HyperCube::ComputeCell::resetValue()
  {
    xIn = 0.0;
    yIn = 0.0;
    zIn = 0.0;
    zOut = 0.0;
    util = 0.0;
  }

  /********************** ComputeCell Get Name Method **********************/
  std::string
  HyperCube::ComputeCell::getName()
  {
    return name;
  }

  /***************** ComputeCell Get Value (single) Method *****************/
  float
  HyperCube::ComputeCell::getValue(std::string val_type)
  {
    if (val_type == "x_in") {
      return xIn;
    }
    else if (val_type == "y_in") {
      return yIn;
    }
    else if (val_type == "z_in") {
      return zIn;
    }
    else if (val_type == "z_out") {
      return zOut;
    }
    else {
      panic("Invalid value type: %s", val_type.c_str());
    }
  }

  /******************* ComputeCell Get Value (all) Method ******************/
  std::tuple<float, float, float, float>
  HyperCube::ComputeCell::getValue()
  {
    return std::make_tuple(xIn, yIn, zIn, zOut);
  }

  /******************* ComputeCell Get Utilization Method ******************/
  float
  HyperCube::ComputeCell::getUtil()
  {
    return util;
  }

  /********************** HyperCube Class Constructor **********************/
  HyperCube::HyperCube(const HyperCubeParams &params) :
    ClockedObject(params)
  {
    // Get cube operating mode
    std::string op_mode = params.cube_op_mode;
    // Validate cube operating mode
    if ((op_mode != "vi") && (op_mode != "vw") && (op_mode != "vo")) {
      panic("Invalid cube operating mode: %s", op_mode.c_str());
    }
    // Set cube operating mode
    cubeOpMode = op_mode;

    // Get cube shape
    int x_shape, y_shape, z_shape;
    if (params.cube_shape.size() != 3) {
      panic("Invalid cube shape size: %lu", params.cube_shape.size());
    }
    std::tie(x_shape, y_shape, z_shape) = std::make_tuple(
      params.cube_shape[0],
      params.cube_shape[1],
      params.cube_shape[2]
    );
    // Validate cube shape
    if ((x_shape <= 0) || (y_shape <= 0) || (z_shape <= 0)) {
      panic("Invalid cube shape: (%d, %d, %d)", x_shape, y_shape, z_shape);
    }
    // Set cube shape
    cubeShape = std::make_tuple(x_shape, y_shape, z_shape);

    // Get cube tiling scheme
    std::string tiling_scheme = params.tiling_scheme;
    // Validate cube tiling scheme
    if ((tiling_scheme != "inner") && (tiling_scheme != "outer")
      && (tiling_scheme != "row-wise")) {
      panic("Invalid cube tiling scheme: %s", tiling_scheme.c_str());
    }
    // Set cube tiling scheme
    tilingScheme = tiling_scheme;

    // Set cube compute cell latency parameters
    broadcastLat = params.broadcast_latency;
    multLat = params.multiplier_latency;
    addLat = params.adder_latency;

    // Construct compute cell array (indexing: [z][y][x])
    for (int z = 0; z < z_shape; z++) {
      // Create temporary cell array for y dimension
      std::vector<std::vector<ComputeCell>> temp_cell_y;

      for (int y = 0; y < y_shape; y++) {
        // Create temporary cell array for x dimension
        std::vector<ComputeCell> temp_cell_x;

        for (int x = 0; x < x_shape; x++) {
          // Set compute cell name
          std::string cell_name =
            "x" + std::to_string(x) + "-y" + std::to_string(y)
            + "-z" + std::to_string(z);

          // Add compute cell to temporary cell array
          temp_cell_x.push_back(ComputeCell(cell_name));
        }

        // Add x dimension cell array to y dimension cell array
        temp_cell_y.push_back(temp_cell_x);
      }

      // Add y dimension cell array to compute cell array
      computeCell.push_back(temp_cell_y);
    }
  }

  /*********************** HyperCube Class Destructor **********************/
  HyperCube::~HyperCube()
  {

  }

  /*********************** HyperCube Run Cycle Method **********************/
  void
  HyperCube::runCycle(
    const std::vector<std::vector<float>> &val_a,
    const std::vector<std::vector<float>> &val_b,
    const std::vector<std::vector<float>> &val_c,
    const std::vector<std::vector<float>> &util_a,
    const std::vector<std::vector<float>> &util_b,
    const std::vector<std::vector<float>> &util_c)
  {
    // Get cube shape
    int x_shape, y_shape, z_shape;
    std::tie(x_shape, y_shape, z_shape) = cubeShape;

    // Update compute cell value and utilization based on operating mode
    // Case 1: vertical input (vi) mode
    if (cubeOpMode == "vi") {
      for (int z = 0; z < z_shape; z++) {
        for (int y = 0; y < y_shape; y++) {
          for (int x = 0; x < x_shape; x++) {
            // Case 1.1: first compute cube layer
            if (z == 0) {
              // Update compute cell value
              computeCell[z][y][x].updateValue(
                val_a[y][z], val_b[z][x], val_c[y][x]);
              // Update compute cell utilization
              computeCell[z][y][x].updateUtil(
                util_a[y][z], util_b[z][x], util_c[y][x]);
            }

            // Case 1.2: other compute cube layer
            else {
              // Get previous compute cell value and utilization
              float prev_z_out = computeCell[z-1][y][x].getValue("z_out");
              float prev_util = computeCell[z-1][y][x].getUtil();

              // Update compute cell value
              computeCell[z][y][x].updateValue(
                val_a[y][z], val_b[z][x], prev_z_out);
              // Update compute cell utilization
              computeCell[z][y][x].updateUtil(
                util_a[y][z], util_b[z][x], prev_util);
            }
          }
        }
      }
    }

    // Case 2: vertical weight (vw) mode
    else if (cubeOpMode == "vw") {
      for (int x = 0; x < x_shape; x++) {
        for (int z = 0; z < z_shape; z++) {
          for (int y = 0; y < y_shape; y++) {
            // Case 2.1: first compute cube layer
            if (x == 0) {
              computeCell[z][y][x].updateValue(
                val_a[z][x], val_b[x][y], val_c[z][y]);
              computeCell[z][y][x].updateUtil(
                util_a[z][x], util_b[x][y], util_c[z][y]);
            }

            // Case 2.2: other compute cube layer
            else {
              // Get previous compute cell value and utilization
              float prev_z_out = computeCell[z][y][x-1].getValue("z_out");
              float prev_util = computeCell[z][y][x-1].getUtil();

              // Update compute cell value
              computeCell[z][y][x].updateValue(
                val_a[z][x], val_b[x][y], prev_z_out);
              // Update compute cell utilization
              computeCell[z][y][x].updateUtil(
                util_a[z][x], util_b[x][y], prev_util);
            }
          }
        }
      }
    }

    // Case 3: vertical output (vo) mode
    else {
      for (int y = 0; y < y_shape; y++) {
        for (int z = 0; z < z_shape; z++) {
          for (int x = 0; x < x_shape; x++) {
            // Case 3.1: first compute cube layer
            if (y == 0) {
              // Update compute cell value
              computeCell[z][y][x].updateValue(
                val_a[z][y], val_b[y][x], val_c[z][x]);
              // Update compute cell utilization
              computeCell[z][y][x].updateUtil(
                util_a[z][y], util_b[y][x], util_c[z][x]);
            }
            // Case 3.2: other compute cube layer
            else {
              // Get previous compute cell value and utilization
              float prev_z_out = computeCell[z][y-1][x].getValue("z_out");
              float prev_util = computeCell[z][y-1][x].getUtil();

              // Update compute cell value
              computeCell[z][y][x].updateValue(
                val_a[z][y], val_b[y][x], prev_z_out);
              // Update compute cell utilization
              computeCell[z][y][x].updateUtil(
                util_a[z][y], util_b[y][x], prev_util);
            }
          }
        }
      }
    }
  }

  /******************** HyperCube Get Cube Shape Method ********************/
  std::tuple<int, int, int>
  HyperCube::getCubeShape()
  {
    return cubeShape;
  }

  /**************** HyperCube Get Cube Operating Mode Method ***************/
  std::string
  HyperCube::getCubeOpMode()
  {
    return cubeOpMode;
  }

  /******************* HyperCube Get Tiling Scheme Method ******************/
  std::string
  HyperCube::getTilingScheme()
  {
    return tilingScheme;
  }

  /******************** HyperCube Get Cube Output Method *******************/
  Matrix2d
  HyperCube::getCubeOutput()
  {
    // Declare array for storing output value
    std::vector<std::vector<float>> val_out;

    // Get cube shape
    int x_shape, y_shape, z_shape;
    std::tie(x_shape, y_shape, z_shape) = cubeShape;

    // Get output value based on the cube operating mode
    // Case 1: Vertical input (vi) mode
    if (cubeOpMode == "vi") {
      for (int y = 0; y < y_shape; y++) {
        std::vector<float> temp_out;

        for (int x = 0; x < x_shape; x++) {
          // Get output value from compute cell
          auto [x_val, y_val, z_in_val, z_out_val] =
            computeCell[z_shape-1][y][x].getValue();

          // Store output value
          temp_out.push_back(z_out_val);
        }

        // Update output value
        val_out.push_back(temp_out);
      }
    }

    // Case 2: Vertical weight (vw) mode
    else if (cubeOpMode == "vw") {
      for (int z = 0; z < z_shape; z++) {
        std::vector<float> temp_out;

        for (int y = 0; y < y_shape; y++) {
          // Get output value from compute cell
          auto [x_val, y_val, z_in_val, z_out_val] =
            computeCell[z][y][x_shape-1].getValue();

          // Store output value
          temp_out.push_back(z_out_val);
        }

        // Update output value
        val_out.push_back(temp_out);
      }
    }

    // Case 3: Vertical output (vo) mode
    else {
      for (int z = 0; z < z_shape; z++) {
        std::vector<float> temp_out;

        for (int x = 0; x < x_shape; x++) {
          // Get output value from compute cell
          auto [x_val, y_val, z_in_val, z_out_val] =
            computeCell[z][y_shape-1][x].getValue();

            // Store output value
          temp_out.push_back(z_out_val);
        }

        // Update output value
        val_out.push_back(temp_out);
      }
    }

    // Return output value
    return val_out;
  }

  /***************** HyperCube Get Cube Utilization Method *****************/
  float
  HyperCube::getCubeUtil()
  {
    // Declare variable for storing utilization
    float util = 0.0;

    // Get cube shape
    int x_shape, y_shape, z_shape;
    std::tie(x_shape, y_shape, z_shape) = cubeShape;

    // Calculate utilization per cycle
    for (int z = 0; z < z_shape; z++) {
      for (int y = 0; y < y_shape; y++) {
        for (int x = 0; x < x_shape; x++) {
          util += computeCell[z][y][x].getUtil();
        }
      }
    }
    // Normalize utilization
    util /= (x_shape * y_shape * z_shape);
    // Return utilization per cycle
    return util;
  }
} // namespace gem5
