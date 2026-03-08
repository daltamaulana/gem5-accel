/***************************************************************************/
/*                   CLI Utility Functions Implementation                  */
/***************************************************************************/
/* Description:
/* - This file contains implementation of the helper / utility functions
/*   used for parsing command line arguments in the test programs
/*
/* Project Details:
/* - Institution : KAIST - SEED Lab
/* - Project     : HyperCube Gem5 Model
/* - Version     : 1.0.0
/* - Python      : >= 3.9
/* - Author      : Dalta Imam Maulana
/* - Created     : February 25, 2026
/*
/***************************************************************************/

/**************************** Include Libraries ****************************/
#include "cli_util.hh"

/************************** Print Helper Function **************************/
void
printHelp(const char *prog_name)
{
  printf(
    "Usage: %s [--cube-shape X,Y,Z] [--cube-op-mode vi|vw|vo]\n\n"
    "Options:\n"
    "  --cube-shape <x,y,z>  HyperCube shape (example: 3,3,3)\n"
    "  --cube-op-mode <mode> HyperCube operation mode (example: vi)\n"
    "  --help, -h            Show help message\n",
    prog_name);
  exit(0);
}

/*********************** Parse CLI Arguments Function **********************/
CLIArgs
parseCLIArgs(int argc, char *argv[])
{
  // Declare local variables
  CLIArgs cli_args;

  // Iterate through command line arguments
  for (int i = 1; i < argc; i += 2)
  {
    // Get the current argument
    std::string arg = argv[i];

    // Assign value to variable based on the argument
    // Case 1: --cube-shape
    if (arg == "--cube-shape")
    {
      if ((i + 1) < argc)
      {
        // Get the shape string and parse it
        std::string shape_str = argv[i + 1];
        cli_args.cube_shape = parseCubeShape(shape_str);
      }
      else
      {
        throw std::invalid_argument(
          "Missing value for --cube-shape.");
      }
    }
    // Case 2: --cube-op-mode
    else if (arg == "--cube-op-mode")
    {
      if ((i + 1) < argc)
      {
        // Get the operation mode and check if it is valid
        std::string op_mode_str = argv[i + 1];
        if (
          (op_mode_str != "vi") &&
          (op_mode_str != "vw") &&
          (op_mode_str != "vo"))
        {
          throw std::invalid_argument(
            "Invalid op_mode: " + op_mode_str + " (should be vi, vw, or vo)");
        }
        // Assign the operation mode to the variable
        cli_args.cube_op_mode = op_mode_str;
      }
      else
      {
        throw std::invalid_argument(
          "Missing value for --cube-op-mode.");
      }
    }
    // Case 3: --tiling-scheme
    else if (arg == "--tiling-scheme")
    {
      if ((i + 1) < argc)
      {
        // Get the tiling scheme and check if it is valid
        std::string tiling_scheme = argv[i + 1];
        if (
          (tiling_scheme != "inner") &&
          (tiling_scheme != "outer") &&
          (tiling_scheme != "row-wise"))
        {
          throw std::invalid_argument(
            "Invalid tiling scheme: " + tiling_scheme +
            " (should be inner, outer, or row-wise)");
        }
        // Assign the tiling scheme to the variable
        cli_args.tiling_scheme = tiling_scheme;
      }
      else
      {
        throw std::invalid_argument(
          "Missing value for --tiling-scheme.");
      }
    }
    // Case 4: --help or -h
    else if (arg == "--help" || arg == "-h")
    {
      printHelp(argv[0]);
      exit(0);
    }
    // Case 5: Unknown argument
    else
    {
      throw std::invalid_argument(
        "Unknown argument: " + arg);
    }
  }

  // Return the parsed CLI arguments
  return cli_args;
}

/************************ Parse Cube Shape Function ************************/
std::tuple<int, int, int>
parseCubeShape(const std::string &shape_str)
{
  // Find the first and second commas in the shape string
  size_t first_sep = shape_str.find(',');
  size_t second_sep = shape_str.find(',', first_sep + 1);

  // Validate input format
  // Should have exactly two commas
  if ((first_sep == std::string::npos) || (second_sep == std::string::npos))
  {
    throw std::invalid_argument(
      "Invalid cube shape: " + shape_str + " (should be in format X,Y,Z)");
  }
  // Should not have any other commas after the second one
  if (shape_str.find(',', second_sep + 1) != std::string::npos)
  {
    throw std::invalid_argument(
      "Invalid cube shape: " + shape_str + " (should be in format X,Y,Z)");
  }

  // Extract the x, y, and z values from the shape string
  std::string x_str = shape_str.substr(0, first_sep);
  std::string y_str = shape_str.substr(
    (first_sep + 1), (second_sep - first_sep - 1));
  std::string z_str = shape_str.substr(
    (second_sep + 1), (shape_str.size() - second_sep - 1));

  // Convert the x, y, and z values from strings to integers
  char *end_ptr = nullptr;
  int x = std::strtol(x_str.c_str(), &end_ptr, 10);
  if (*end_ptr != '\0')
  {
    throw std::invalid_argument(
      "Invalid cube shape: " + shape_str + " (X value is invalid)");
  }
  int y = std::strtol(y_str.c_str(), &end_ptr, 10);
  if (*end_ptr != '\0')
  {
    throw std::invalid_argument(
      "Invalid cube shape: " + shape_str + " (Y value is invalid)");
  }
  int z = std::strtol(z_str.c_str(), &end_ptr, 10);
  if (*end_ptr != '\0')
  {
    throw std::invalid_argument(
      "Invalid cube shape: " + shape_str + " (Z value is invalid)");
  }

  // Return the x, y, and z values as a tuple
  return std::make_tuple(x, y, z);
}
