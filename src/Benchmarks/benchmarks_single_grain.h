// Copyright Leuphana Lüneburg, SSMP

// This file is part of FE-SPH-GPU

// FE-SPH-GPU is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
//(at your option) any later version.

// FE-SPH-GPU is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.

// You should have received a copy of the GNU General Public License
// along with FE-SPH-GPU.  If not, see <http://www.gnu.org/licenses/>.

// Copyright ETH Zurich, IWF

// This file also is part of iwf_mfree_gpu_3d.

// iwf_mfree_gpu_3d is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
//(at your option) any later version.

// iwf_mfree_gpu_3d is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.

// You should have received a copy of the GNU General Public License
// along with mfree_iwf.  If not, see <http://www.gnu.org/licenses/>.

#ifndef BENCHMARKS_MR_H_
#define BENCHMARKS_MR_H_

#include <thrust/device_vector.h>

#include <algorithm>

#include "../constants_structs.h"
#include "../particle_gpu.h"
#include "../types.h"
#include "../actions_gpu.h"
#include "../interactions_gpu.h"
#include "../types.h"
#include "../grid_gpu_base.h"
#include "../grid_gpu_rothlin.h"
#include "../json_reader.h"
#include "../surface_tri_mesh.h"
#include "../geometry_utils.h"
#include "../ldynak_reader.h"
#include "../vtk_reader.h"
#include "interp_utils.h"
#include "../materials.h"
#include "../vtk_writer.h"

// globals holding the tools and the blanking mechanism
extern std::vector<tool_3d_gpu *> global_tool;
extern blanking *global_blanking;

// globals holding time step and termination time
extern float_t global_time_dt;
extern float_t global_time_final;
extern float_t top_surface;
extern float_t global_die_velocity;
extern float_t global_Vsf;
extern float_t global_wz;

particle_gpu *setup_FEx_g_mm_sec(grid_base **grid, float_t &p_mass);

#endif /* BENCHMARKS_MR_H_ */
