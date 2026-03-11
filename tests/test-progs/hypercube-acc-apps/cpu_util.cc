/***************************************************************************/
/*                     Utility Functions Implementation                    */
/***************************************************************************/
/* Description:
/* - This file contains implementation of the helper / utility functions
/*   used in the HyperCube accelerator test programs.
/*
/* Project Details:
/* - Institution : KAIST - SEED Lab
/* - Project     : HyperCube Gem5 Model
/* - Version     : 1.0.0
/* - Python      : >= 3.9
/* - Author      : Dalta Imam Maulana
/* - Created     : February 16, 2026
/*
/***************************************************************************/

/**************************** Include Libraries ****************************/
#include "cpu_util.hh"

/************************ Buffer To Matrix Function ************************/
Result<>
bufferToMatrix2d(
  const OpDtype *buff_1d,
  Matrix2d &mat_2d,
  Matrix2dShape mat_shape)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Validate input pointer
  if (!buff_1d)
  {
    err_msg = "[" + func_name + "] Input buffer pointer is null!\n";
    return Result<>::Err(err_msg);
  }

  // Prepare 2D matrix container
  mat_2d.clear();
  // Resize the first dimension to the matrix height
  mat_2d.resize(mat_shape.h);

  // Convert flat buffer to 2D matrix format
  for (int h = 0; h < mat_shape.h; h++)
  {
    // Resize the second dimension to the matrix width
    mat_2d[h].resize(mat_shape.w);
    // Populate the 2D matrix with values from the flat buffer
    for (int w = 0; w < mat_shape.w; w++)
    {
      // Calculate the corresponding index in the flat buffer
      int idx = (h * mat_shape.w) + w;
      // Copy value from flat buffer to 2D matrix
      mat_2d[h][w] = buff_1d[idx];
    }
  }

  // Return success
  return Result<>::Ok();
}

/************************ Matrix To Buffer Function ************************/
Result<>
matrix2dToBuffer(
  const Matrix2d &mat_2d,
  OpDtype *buff_1d,
  Matrix2dShape mat_shape)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Validate output pointer
  if (!buff_1d)
  {
    err_msg = "[" + func_name + "] Output buffer pointer is null!\n";
    return Result<>::Err(err_msg);
  }

  // Convert 2D matrix to flat buffer
  // Validate matrix height dimension
  if (mat_2d.size() != mat_shape.h)
  {
    err_msg = "[" + func_name + "] Output matrix height mismatch!\n";
    return Result<>::Err(err_msg);
  }
  // Iterate over matrix height
  for (int h = 0; h < mat_shape.h; h++)
  {
    // Validate matrix width dimension
    if (mat_2d[h].size() != mat_shape.w)
    {
      err_msg = "[" + func_name + "] Output matrix width mismatch!\n";
      return Result<>::Err(err_msg);
    }
    // Iterate over matrix width
    for (int w = 0; w < mat_shape.w; w++)
    {
      // Calculate the corresponding index in the flat buffer
      int idx = (h * mat_shape.w) + w;
      // Copy value from 2D matrix to flat buffer
      buff_1d[idx] = mat_2d[h][w];
    }
  }

  // Return success
  return Result<>::Ok();
}

/******************** Initialize Random Matrix Function ********************/
Result<>
initRandMatrix2d(
  Matrix2d &mat,
  Matrix2dShape mat_shape,
  float min_val,
  float max_val)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Validate matrix dimensions
  if ((mat_shape.h <= 0) || (mat_shape.w <= 0))
  {
    err_msg = "[" + func_name + "] Matrix dimensions must be greater" +
      " than zero!\n";
    return Result<>::Err(err_msg);
  }

  // Validate value range
  if (min_val >= max_val)
  {
    err_msg = "[" + func_name + "] Minimum value must be less than" +
      " maximum value!\n";
    return Result<>::Err(err_msg);
  }

  // Resize the first dimension to the matrix height
  mat.resize(mat_shape.h);
  for (int h = 0; h < mat_shape.h; h++)
  {
    // Resize the second dimension to the matrix width
    mat[h].resize(mat_shape.w);
    // Populate the matrix with random values in the specified range
    for (int w = 0; w < mat_shape.w; w++)
    {
      // Generate random float
      float rand_val = min_val + (float) (rand() % (int)(max_val - min_val));
      mat[h][w] = rand_val;
    }
  }

  // Return success
  return Result<>::Ok();
}

/************************ Initialize Matrix Function ***********************/
Result<>
initMatrix2d(
  Matrix2d &mat,
  Matrix2dShape mat_shape,
  float init_val)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Validate matrix dimensions
  if (mat_shape.h <= 0 || mat_shape.w <= 0)
  {
    err_msg = "[" + func_name + "] Matrix dimensions must be greater" +
      " than zero!\n";
    return Result<>::Err(err_msg);
  }

  // Resize the first dimension to the matrix height
  mat.resize(mat_shape.h);
  for (int h = 0; h < mat_shape.h; h++)
  {
    // Resize the second dimension to the matrix width
    mat[h].resize(mat_shape.w);
    // Populate the matrix with the specified initialization value
    for (int w = 0; w < mat_shape.w; w++)
    {
      mat[h][w] = init_val;
    }
  }

  // Return success
  return Result<>::Ok();
}

/************************ Compare Matrices Function ************************/
Result<>
compareMatrices2d(
  const Matrix2d &mat_a,
  const Matrix2d &mat_b,
  float eps)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Validate matrix dimensions
  if ((mat_a.size() != mat_b.size()) || (mat_a[0].size() != mat_b[0].size()))
  {
    err_msg = "[" + func_name + "] Matrix dimensions must match for" +
      " comparison!\n";
    return Result<>::Err(err_msg);
  }

  // Compare matrices element-wise with given tolerance
  for (size_t i = 0; i < mat_a.size(); i++)
  {
    for (size_t j = 0; j < mat_a[0].size(); j++)
    {
      // If absolute difference exceeds epsilon, matrices are not equal
      // return false
      if (std::abs(mat_a[i][j] - mat_b[i][j]) > eps)
      {
        err_msg = "[" + func_name + "] CPU and accelerator outputs " +
          "do not match!\n";
        return Result<>::Err(err_msg);
      }
    }
  }

  // Otherwise, matrices are equal within tolerance, return true
  return Result<>::Ok();
}

/************************** Print Matrix Function **************************/
void
printMatrix2d(
  const Matrix2d &mat,
  Matrix2dShape mat_shape)
{
  for (int h = 0; h < mat_shape.h; h++)
  {
    std::cout << "[ ";
    for (int w = 0; w < mat_shape.w; w++)
    {
      std::cout << mat[h][w] << " ";
    }
    std::cout << "]" << std::endl;
  }
}

/*********************** Buffer To Tensor 3D Function **********************/
Result<>
bufferToTensor3d(
  const OpDtype *buff_1d,
  Tensor3d &tensor_3d,
  Tensor3dShape tensor_shape)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Validate input pointer
  if (!buff_1d)
  {
    err_msg = "[" + func_name + "] Input buffer pointer is null!\n";
    return Result<>::Err(err_msg);
  }

  // Prepare 3D tensor container
  tensor_3d.clear();
  // Resize the first dimension to the tensor channel
  tensor_3d.resize(tensor_shape.c);

  // Convert flat buffer to 3D tensor
  for (int c = 0; c < tensor_shape.c; c++)
  {
    // Resize the second dimension to the tensor height
    tensor_3d[c].resize(tensor_shape.h);
    for (int h = 0; h < tensor_shape.h; h++)
    {
      // Resize the third dimension to the tensor width
      tensor_3d[c][h].resize(tensor_shape.w);
      // Populate the 3D tensor with values from the flat buffer
      for (int w = 0; w < tensor_shape.w; w++)
      {
        // Calculate the corresponding index in the flat buffer
        int idx = (c * tensor_shape.h * tensor_shape.w) +
                  (h * tensor_shape.w) + w;
        // Copy value from flat buffer to 3D tensor
        tensor_3d[c][h][w] = buff_1d[idx];
      }
    }
  }

  // Return success
  return Result<>::Ok();
}

/*********************** Tensor 3D To Buffer Function **********************/
Result<>
tensor3dToBuffer(
  const Tensor3d &tensor_3d,
  OpDtype *buff_1d,
  Tensor3dShape tensor_shape)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Validate output pointer
  if (!buff_1d)
  {
    err_msg = "[" + func_name + "] Output buffer pointer is null!\n";
    return Result<>::Err(err_msg);
  }

  // Convert 3D tensor to flat buffer
  // Validate tensor channel dimension
  if (tensor_3d.size() != tensor_shape.c)
  {
    err_msg = "[" + func_name + "] Tensor channel dimension mismatch!\n";
    return Result<>::Err(err_msg);
  }
  // Iterate over tensor channel
  for (int c = 0; c < tensor_shape.c; c++)
  {
    // Validate tensor height dimension
    if (tensor_3d[c].size() != tensor_shape.h)
    {
      err_msg = "[" + func_name + "] Tensor height dimension mismatch!\n";
      return Result<>::Err(err_msg);
    }
    // Iterate over tensor height
    for (int h = 0; h < tensor_shape.h; h++)
    {
      // Validate tensor width dimension
      if (tensor_3d[c][h].size() != tensor_shape.w)
      {
        err_msg = "[" + func_name + "] Tensor width dimension mismatch!\n";
        return Result<>::Err(err_msg);
      }
      // Iterate over tensor width
      for (int w = 0; w < tensor_shape.w; w++)
      {
        // Calculate the corresponding index in the flat buffer
        int idx = (c * tensor_shape.h * tensor_shape.w) +
                  (h * tensor_shape.w) + w;
        // Copy value from 3D tensor to flat buffer
        buff_1d[idx] = tensor_3d[c][h][w];
      }
    }
  }

  // Return success
  return Result<>::Ok();
}

/********************** Initialize Tensor 3D Function **********************/
Result<>
initTensor3d(
  Tensor3d &tensor_3d,
  Tensor3dShape tensor_shape,
  float init_val)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Validate tensor dimensions
  if ((tensor_shape.c <= 0) || (tensor_shape.h <= 0) || (tensor_shape.w <= 0))
  {
    err_msg = "[" + func_name + "] Input tensor dimensions must be" +
      " greater than zero!\n";
    return Result<>::Err(err_msg);
  }

  // Resize the first dimension to the tensor channel
  tensor_3d.resize(tensor_shape.c);
  for (int c = 0; c < tensor_shape.c; c++)
  {
    // Resize the second dimension to the tensor height
    tensor_3d[c].resize(tensor_shape.h);
    for (int h = 0; h < tensor_shape.h; h++)
    {
      // Resize the third dimension to the tensor width
      tensor_3d[c][h].resize(tensor_shape.w);
      // Populate tensor with the specified initialization value
      for (int w = 0; w < tensor_shape.w; w++)
      {
        tensor_3d[c][h][w] = init_val;
      }
    }
  }

  // Return success
  return Result<>::Ok();
}

/******************* Initialize Random Tensor 3D Function ******************/
Result<>
initRandTensor3d(
  Tensor3d &tensor_3d,
  Tensor3dShape tensor_shape,
  float min_val,
  float max_val)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Validate tensor dimensions
  if ((tensor_shape.c <= 0) || (tensor_shape.h <= 0) || (tensor_shape.w <= 0))
  {
    err_msg = "[" + func_name + "] Input tensor dimensions must be" +
      " greater than zero!\n";
    return Result<>::Err(err_msg);
  }

  // Validate value range
  if (min_val >= max_val)
  {
    err_msg = "[" + func_name + "] Minimum value must be less than maximum" +
      " value!\n";
    return Result<>::Err(err_msg);
  }

  // Resize the first dimension to the tensor channel
  tensor_3d.resize(tensor_shape.c);
  for (int c = 0; c < tensor_shape.c; c++)
  {
    // Resize the second dimension to the tensor height
    tensor_3d[c].resize(tensor_shape.h);
    for (int h = 0; h < tensor_shape.h; h++)
    {
      // Resize the third dimension to the tensor width
      tensor_3d[c][h].resize(tensor_shape.w);
      // Populate tensor with the specified initialization value
      for (int w = 0; w < tensor_shape.w; w++)
      {
        // Generate random float
        float rand_val = min_val + (float) (rand() % (int)(max_val - min_val));
        tensor_3d[c][h][w] = rand_val;
      }
    }
  }

  // Return success
  return Result<>::Ok();
}

/********************** Initialize Tensor 4D Function **********************/
Result<>
initTensor4d(
  Tensor4d &tensor_4d,
  Tensor4dShape tensor_shape,
  float init_val)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Validate tensor dimensions
  if ((tensor_shape.oc <= 0) || (tensor_shape.ic <= 0) ||
      (tensor_shape.h <= 0) || (tensor_shape.w <= 0))
  {
    err_msg = "[" + func_name + "] Input tensor dimensions must be" +
      " greater than zero!\n";
    return Result<>::Err(err_msg);
  }

  // Resize the first dimension to the tensor channel
  tensor_4d.resize(tensor_shape.oc);
  for (int oc = 0; oc < tensor_shape.oc; oc++)
  {
    // Resize the second dimension to the tensor height
    tensor_4d[oc].resize(tensor_shape.ic);
    for (int ic = 0; ic < tensor_shape.ic; ic++)
    {
      // Resize the third dimension to the tensor width
      tensor_4d[oc][ic].resize(tensor_shape.h);
      for (int h = 0; h < tensor_shape.h; h++)
      {
        // Resize the fourth dimension to the tensor depth
        tensor_4d[oc][ic][h].resize(tensor_shape.w);
        // Populate tensor with the specified initialization value
        for (int w = 0; w < tensor_shape.w; w++)
        {
          tensor_4d[oc][ic][h][w] = init_val;
        }
      }
    }
  }

  // Return success
  return Result<>::Ok();
}

/******************* Initialize Random Tensor 3D Function ******************/
Result<>
initRandTensor4d(
  Tensor4d &tensor_4d,
  Tensor4dShape tensor_shape,
  float min_val,
  float max_val)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Validate tensor dimensions
  if ((tensor_shape.oc <= 0) || (tensor_shape.ic <= 0) ||
      (tensor_shape.h <= 0) || (tensor_shape.w <= 0))
  {
    err_msg = "[" + func_name + "] Input tensor dimensions must be" +
      " greater than zero!\n";
    return Result<>::Err(err_msg);
  }

  // Validate value range
  if (min_val >= max_val)
  {
    err_msg = "[" + func_name + "] Minimum value must be less than maximum" +
      " value!\n";
    return Result<>::Err(err_msg);
  }

  // Resize the first dimension to the tensor channel
  tensor_4d.resize(tensor_shape.oc);
  for (int oc = 0; oc < tensor_shape.oc; oc++)
  {
    // Resize the second dimension to the tensor height
    tensor_4d[oc].resize(tensor_shape.ic);
    for (int ic = 0; ic < tensor_shape.ic; ic++)
    {
      // Resize the third dimension to the tensor width
      tensor_4d[oc][ic].resize(tensor_shape.h);
      for (int h = 0; h < tensor_shape.h; h++)
      {
        // Resize the fourth dimension to the tensor depth
        tensor_4d[oc][ic][h].resize(tensor_shape.w);
        // Populate tensor with the specified initialization value
        for (int w = 0; w < tensor_shape.w; w++)
        {
          // Generate random float
          float rand_val = min_val +
            (float) (rand() % (int)(max_val - min_val));
          tensor_4d[oc][ic][h][w] = rand_val;
        }
      }
    }
  }

  // Return success
  return Result<>::Ok();
}

/*************** Initialize Random Input Feature Map Function **************/
Result<>
initRandIfmap(
  Tensor3d &ifmap,
  Tensor3dShape ifmap_shape,
  float min_val,
  float max_val)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Validate ifmap dimensions
  if ((ifmap_shape.c <= 0) || (ifmap_shape.h <= 0) || (ifmap_shape.w <= 0))
  {
    err_msg = "[" + func_name + "] Input feature map dimensions must be" +
      " greater than zero!\n";
    return Result<>::Err(err_msg);
  }

  // Validate value range
  if (min_val >= max_val)
  {
    err_msg = "[" + func_name + "] Minimum value must be less than maximum" +
      " value!\n";
    return Result<>::Err(err_msg);
  }

  // Resize the first dimension to the ifmap channel
  ifmap.resize(ifmap_shape.c);
  for (int c = 0; c < ifmap_shape.c; c++)
  {
    // Resize the second dimension to the ifmap height
    ifmap[c].resize(ifmap_shape.h);
    for (int h = 0; h < ifmap_shape.h; h++)
    {
      // Resize the third dimension to the ifmap width
      ifmap[c][h].resize(ifmap_shape.w);
      for (int w = 0; w < ifmap_shape.w; w++)
      {
        // Generate random float
        float rand_val = min_val + (float) (rand() % (int)(max_val - min_val));
        ifmap[c][h][w] = rand_val;
      }
    }
  }

  // Return success
  return Result<>::Ok();
}

/****************** Initialize Input Feature Map Function ******************/
Result<>
initIfmap(
  Tensor3d &ifmap,
  Tensor3dShape ifmap_shape,
  float init_val)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Validate ifmap dimensions
  if ((ifmap_shape.c <= 0) || (ifmap_shape.h <= 0) || (ifmap_shape.w <= 0))
  {
    err_msg = "[" + func_name + "] Input feature map dimensions must be" +
      " greater than zero!\n";
    return Result<>::Err(err_msg);
  }

  // Resize the first dimension to the ifmap channel
  ifmap.resize(ifmap_shape.c);
  for (int c = 0; c < ifmap_shape.c; c++)
  {
    // Resize the second dimension to the ifmap height
    ifmap[c].resize(ifmap_shape.h);
    for (int h = 0; h < ifmap_shape.h; h++)
    {
      // Resize the third dimension to the ifmap width
      ifmap[c][h].resize(ifmap_shape.w);
      // Populate ifmap with the specified initialization value
      for (int w = 0; w < ifmap_shape.w; w++)
      {
        ifmap[c][h][w] = init_val;
      }
    }
  }

  // Return success
  return Result<>::Ok();
}

/******************** Initialize Random Kernel Function ********************/
Result<>
initRandKernel(
  Tensor4d &kernel,
  Tensor4dShape kernel_shape,
  float min_val,
  float max_val)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Validate kernel dimensions
  if ((kernel_shape.oc <= 0) || (kernel_shape.ic <= 0) ||
      (kernel_shape.h <= 0) || (kernel_shape.w <= 0))
  {
    err_msg = "[" + func_name + "] Kernel dimensions must be greater than" +
      " zero!\n";
    return Result<>::Err(err_msg);
  }

  // Validate value range
  if (min_val >= max_val)
  {
    err_msg = "[" + func_name + "] Minimum value must be less than maximum" +
      " value!\n";
    return Result<>::Err(err_msg);
  }

  // Resize the first dimension to the kernel output channels
  kernel.resize(kernel_shape.oc);
  for (int oc = 0; oc < kernel_shape.oc; oc++)
  {
    // Resize the second dimension to the kernel input channels
    kernel[oc].resize(kernel_shape.ic);
    for (int ic = 0; ic < kernel_shape.ic; ic++)
    {
      // Resize the third dimension to the kernel height
      kernel[oc][ic].resize(kernel_shape.h);
      for (int h = 0; h < kernel_shape.h; h++)
      {
        // Resize the fourth dimension to the kernel width
        kernel[oc][ic][h].resize(kernel_shape.w);
        for (int w = 0; w < kernel_shape.w; w++)
        {
          // Generate random float
          float rand_val =
            min_val + (float) (rand() % (int)(max_val - min_val));
          kernel[oc][ic][h][w] = rand_val;
        }
      }
    }
  }

  // Return success
  return Result<>::Ok();
}

/************************ Initialize Kernel Function ***********************/
Result<>
initKernel(
  Tensor4d &kernel,
  Tensor4dShape kernel_shape,
  float init_val)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Validate kernel dimensions
  if ((kernel_shape.oc <= 0) || (kernel_shape.ic <= 0) ||
      (kernel_shape.h <= 0) || (kernel_shape.w <= 0))
  {
    err_msg = "[" + func_name + "] Kernel dimensions must be greater than" +
      " zero!\n";
    return Result<>::Err(err_msg);
  }

  // Resize the first dimension to the kernel output channels
  kernel.resize(kernel_shape.oc);
  for (int oc = 0; oc < kernel_shape.oc; oc++)
  {
    // Resize the second dimension to the kernel input channels
    kernel[oc].resize(kernel_shape.ic);
    for (int ic = 0; ic < kernel_shape.ic; ic++)
    {
      // Resize the third dimension to the kernel height
      kernel[oc][ic].resize(kernel_shape.h);
      for (int h = 0; h < kernel_shape.h; h++)
      {
        // Resize the fourth dimension to the kernel width
        kernel[oc][ic][h].resize(kernel_shape.w);
        // Populate kernel with the specified initialization value
        for (int w = 0; w < kernel_shape.w; w++)
        {
          kernel[oc][ic][h][w] = init_val;
        }
      }
    }
  }

  // Return success
  return Result<>::Ok();
}

/************************ Compare Tensor 3D Function ***********************/
Result<>
compareTensors3d(
  const Tensor3d &tensor_a,
  const Tensor3d &tensor_b,
  float eps)
{
  // Declare variable for error message
  std::string err_msg;
  std::string func_name = __func__;

  // Validate tensor dimensions
  if ((tensor_a.size() != tensor_b.size()) ||
      (tensor_a[0].size() != tensor_b[0].size()) ||
      (tensor_a[0][0].size() != tensor_b[0][0].size()))
  {
    err_msg = "[" + func_name + "] Tensor dimensions must match for" +
      " comparison!\n";
    return Result<>::Err(err_msg);
  }

  // Compare tensors element-wise with given tolerance
  for (size_t i = 0; i < tensor_a.size(); i++)
  {
    for (size_t j = 0; j < tensor_a[0].size(); j++)
    {
      for (size_t k = 0; k < tensor_a[0][0].size(); k++)
        // If absolute difference exceeds epsilon, matrices are not equal
        // return false
        if (std::abs(tensor_a[i][j][k] - tensor_b[i][j][k]) > eps)
        {
          err_msg = "[" + func_name + "] CPU and accelerator outputs " +
            "do not match!\n";
          return Result<>::Err(err_msg);
        }
    }
  }

  // Otherwise, matrices are equal within tolerance, return true
  return Result<>::Ok();
}

/************************* Print Tensor 3D Function ************************/
void
printTensor3d(
  const Tensor3d &tensor,
  Tensor3dShape tensor_shape)
{
  std::cout << "[";
  for (int c = 0; c < tensor_shape.c; c++)
  {
    std::cout << (c == 0 ? "[" : " [");

    for (int h = 0; h < tensor_shape.h; h++)
    {
      std::cout << (h == 0 ? "[ " : "  [ ");
      for (int w = 0; w < tensor_shape.w; w++)
      {
        std::cout << tensor[c][h][w] << " ";
      }
      std::cout << "]";

      if (h != (tensor_shape.h - 1))
      {
        std::cout << std::endl;
      }
    }

    std::cout << "]";
    if (c != (tensor_shape.c - 1))
    {
      std::cout << std::endl << std::endl;
    }
  }
  std::cout << "]" << std::endl;
}

/************************* Print Tensor 4D Function ************************/
void
printTensor4d(
  const Tensor4d &tensor,
  Tensor4dShape tensor_shape)
{
  std::cout << "[";
  for (int oc = 0; oc < tensor_shape.oc; oc++)
  {
    std::cout << (oc == 0 ? "[" : " [");

    for (int ic = 0; ic < tensor_shape.ic; ic++)
    {
      std::cout << (ic == 0 ? "[" : "  [");

      for (int h = 0; h < tensor_shape.h; h++)
      {
        std::cout << (h == 0 ? "[ " : "   [ ");
        for (int w = 0; w < tensor_shape.w; w++)
        {
          std::cout << tensor[oc][ic][h][w] << " ";
        }
        std::cout << "]";

        if (h != (tensor_shape.h - 1))
        {
          std::cout << std::endl;
        }
      }

      std::cout << "]";
      if (ic != (tensor_shape.ic - 1))
      {
        std::cout << std::endl << std::endl;
      }
    }

    std::cout << "]";
    if (oc != (tensor_shape.oc - 1))
    {
      std::cout << std::endl << std::endl;
    }
  }
  std::cout << "]" << std::endl;
}
