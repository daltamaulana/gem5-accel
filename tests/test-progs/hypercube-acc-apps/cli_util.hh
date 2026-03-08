/***************************************************************************/
/*                    CLI Utility Functions Header File                    */
/***************************************************************************/
/* Description:
/* - This header file contains declaration of the helper / utility functions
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

#ifndef __CLI_UTIL_H__
#define __CLI_UTIL_H__

/**************************** Include Libraries ****************************/
#include <stdexcept>
#include <string>
#include <tuple>

/**************************** Struct Declaration ***************************/
typedef struct
{
  // Arguments related to HyperCube configuration
  std::tuple<int, int, int> cube_shape;
  std::string cube_op_mode;
  std::string tiling_scheme;
} CLIArgs;

/*************************** Function Declaration **************************/
/**
 * Helper function to parse the command line arguments.
 * @param argc The number of command line arguments.
 * @param argv The array of command line argument strings.
 * @return The parsed CLI arguments as a CLIArgs struct.
 */
CLIArgs parseCLIArgs(int argc, char *argv[]);

/**
 * Helper function to parse cube shape from command line argument.
 * @param shape_str The input cube shape string in the format "X,Y,Z".
 * @return The parsed cube shape as a tuple of integers (X, Y, Z).
 */
std::tuple<int, int, int>
parseCubeShape(const std::string &shape_str);

/**
 * Helper function to print help message.
 * @param prog_name The name of the program.
 */
void printHelp(const char *prog_name);

#endif // __CLI_UTIL_H__
