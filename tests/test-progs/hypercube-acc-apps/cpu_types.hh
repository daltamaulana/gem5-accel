/* **************************************************************************/
/*                       HyperCube CPU Type Header File                     */
/* **************************************************************************/
/* Description:
/* - This header file contains declaration of the data types
/*   used in the test programs for the HyperCube accelerator.
/*
/* Project Details:
/* - Institution : KAIST - SEED Lab
/* - Project     : HyperCube Gem5 Model
/* - Version     : 1.0.0
/* - Python      : >= 3.9
/* - Author      : Dalta Imam Maulana
/* - Created     : March 4, 2026
/*
/***************************************************************************/

#ifndef CPU_TYPES_HH
#define CPU_TYPES_HH

/**************************** Include Libraries ****************************/
#include <string>
#include <utility>
#include <variant>
#include <vector>

/**************************** Struct Declaration ***************************/
// Struct for checking the function return status and error message
template <typename T = std::monostate>
struct Result
{
  bool ok;
  std::string msg;
  T value{};
  static Result Ok(T v = {}) { return {true, "", std::move(v)}; }
  static Result Err(std::string m) { return {false, std::move(m), {}}; }
};

// Matrix 2D shape struct
typedef struct Matrix2dShape
{
  unsigned int h; // Height (rows)
  unsigned int w; // Width (cols)
} Matrix2dShape;

// Tensor 3D shape struct
typedef struct Tensor3dShape
{
  unsigned int c;  // Channels / batch
  unsigned int h;  // Height
  unsigned int w;  // Width
} Tensor3dShape;

// Tensor 4D shape struct
typedef struct Tensor4dShape
{
  unsigned int oc; // Output Channels
  unsigned int ic; // Input Channels
  unsigned int h;  // Height
  unsigned int w;  // Width
} Tensor4dShape;

/************************** Type Alias Declaration *************************/
// Operand data type aliases
typedef float OpDtype;
// Vector type aliases
typedef std::vector<OpDtype> Vector1d;
// Matrix multiplication related type aliases
typedef std::vector<std::vector<OpDtype>> Matrix2d;
// Convolution 2D related type aliases
typedef std::vector<std::vector<std::vector<OpDtype>>> Tensor3d;
typedef std::vector<std::vector<std::vector<std::vector<OpDtype>>>> Tensor4d;

#endif // CPU_TYPES_HH
