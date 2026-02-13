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

// leap frog time integration. This file contains the basic simulation loop

#ifndef LEAP_FROG_H_
#define LEAP_FROG_H_

#include "grid_gpu_base.h"
#include "particle_gpu.h"

#include "actions_gpu.h"
#include "blanking.h"
#include "interactions_gpu.h"
#include "tool_3d_gpu.h"
#include "ForcePIDController.h"
#include "types.h"

extern std::vector<tool_3d_gpu *> global_tool;
extern tool_forces *global_tool_forces;
extern blanking *global_blanking;
extern float_t global_Vsf;
extern float_t global_wz;
extern float_t global_die_velocity;
extern float_t global_time_dt;
extern float_t global_time_final;


class leap_frog
{
private:
	float4_t *pos_init;
	float4_t *vel_init;
	mat3x3_t *S_init;
	float_t *rho_init;
	float_t *T_init;

	int *cell_start;
	int *cell_end;

	float3_t *sum_buff;
	int *count_buff;

	int *start_array;
	int *end_array;
	float3 *forces;
	
	float *pl_heat_gen;
	float *fr_heat_gen;

	int *joined_count;
	float_t *joined_mean;

	FILE *m_fp = 0;
	FILE *m_pl_heat_gen = 0;
	FILE *m_fr_heat_gen = 0;
	bool m_verbose = true;

	float_t dt_control = 0.01; // for the PID control loop
	
	ForcePIDController pid_extrusion;
	

public:
	void step(particle_gpu *particles, grid_base *g, bool record_forces, int s);
	leap_frog(unsigned int num_part, unsigned int num_cell, int gd, float_t p_mass);
	~leap_frog();
	void rest_force();
	void report_foce(int) const;
	void force_PID_control(double value, double default_v, int s);
	void update_wz();

	long _num_part;
	float_t _p_mass;

};

#endif /* LEAP_FROG_H_ */
