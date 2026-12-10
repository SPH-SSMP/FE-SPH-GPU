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

#include "leap_frog.h"

#include "grid_gpu_green.h"
struct inistate_struct
{
	float4_t *pos_init;
	float4_t *vel_init;
	mat3x3_t *S_init;
	float_t *rho_init;
	float_t *T_init;
	float_t *T_init_tool;
};

__global__ void init(particle_gpu particles, inistate_struct inistate)
{
	unsigned int pidx = blockIdx.x * blockDim.x + threadIdx.x;
	if (pidx >= particles.N_init)
		return;
	if (particles.blanked[pidx] == 1.)
		return;

	int part = particles.tool_particle[pidx];
	// die return or container
	if (part == 0 || part == 2 || particles.fixed[pidx] == 8.0)
	{
		inistate.T_init[pidx] = particles.T[pidx];
		return;
	}

	inistate.pos_init[pidx] = particles.pos[pidx];
	inistate.vel_init[pidx] = particles.vel[pidx];
	inistate.S_init[pidx] = particles.S[pidx];
	inistate.rho_init[pidx] = particles.rho[pidx];
	inistate.T_init[pidx] = particles.T[pidx];
}

__global__ void predict(particle_gpu particles, inistate_struct inistate, float_t dt)
{
	unsigned int pidx = blockIdx.x * blockDim.x + threadIdx.x;
	if (pidx >= particles.N_init)
		return;
	if (particles.blanked[pidx] == 1.)
		return;

	int part = particles.tool_particle[pidx];
	// die return or container
	if (part == 0 || part == 2 || particles.fixed[pidx] == 8.0)
	{
		particles.T[pidx] = inistate.T_init[pidx] + 0.5 * dt * particles.T_t[pidx];
		return;
	}

	particles.pos[pidx].x = inistate.pos_init[pidx].x + 0.5 * dt * particles.pos_t[pidx].x;
	particles.pos[pidx].y = inistate.pos_init[pidx].y + 0.5 * dt * particles.pos_t[pidx].y;
	particles.pos[pidx].z = inistate.pos_init[pidx].z + 0.5 * dt * particles.pos_t[pidx].z;

	particles.vel[pidx].x = inistate.vel_init[pidx].x + 0.5 * dt * particles.vel_t[pidx].x;
	particles.vel[pidx].y = inistate.vel_init[pidx].y + 0.5 * dt * particles.vel_t[pidx].y;
	particles.vel[pidx].z = inistate.vel_init[pidx].z + 0.5 * dt * particles.vel_t[pidx].z;

	particles.S[pidx][0][0] = inistate.S_init[pidx][0][0] + 0.5 * dt * particles.S_t[pidx][0][0];
	particles.S[pidx][0][1] = inistate.S_init[pidx][0][1] + 0.5 * dt * particles.S_t[pidx][0][1];
	particles.S[pidx][0][2] = inistate.S_init[pidx][0][2] + 0.5 * dt * particles.S_t[pidx][0][2];

	particles.S[pidx][1][0] = inistate.S_init[pidx][1][0] + 0.5 * dt * particles.S_t[pidx][1][0];
	particles.S[pidx][1][1] = inistate.S_init[pidx][1][1] + 0.5 * dt * particles.S_t[pidx][1][1];
	particles.S[pidx][1][2] = inistate.S_init[pidx][1][2] + 0.5 * dt * particles.S_t[pidx][1][2];

	particles.S[pidx][2][0] = inistate.S_init[pidx][2][0] + 0.5 * dt * particles.S_t[pidx][2][0];
	particles.S[pidx][2][1] = inistate.S_init[pidx][2][1] + 0.5 * dt * particles.S_t[pidx][2][1];
	particles.S[pidx][2][2] = inistate.S_init[pidx][2][2] + 0.5 * dt * particles.S_t[pidx][2][2];

	particles.rho[pidx] = inistate.rho_init[pidx] + 0.5 * dt * particles.rho_t[pidx];

	particles.T[pidx] = inistate.T_init[pidx] + 0.5 * dt * particles.T_t[pidx];
}

__global__ void correct(particle_gpu particles, inistate_struct inistate, float_t dt)
{
	unsigned int pidx = blockIdx.x * blockDim.x + threadIdx.x;
	if (pidx >= particles.N_init)
		return;
	if (particles.blanked[pidx] == 1.)
		return;

	int part = particles.tool_particle[pidx];
	if (part == 0 || part == 2 || particles.fixed[pidx] == 8.0)
	{
		particles.T[pidx] = inistate.T_init[pidx] + dt * particles.T_t[pidx];
		return;
	}

	particles.pos[pidx].x = inistate.pos_init[pidx].x + dt * particles.pos_t[pidx].x;
	particles.pos[pidx].y = inistate.pos_init[pidx].y + dt * particles.pos_t[pidx].y;
	particles.pos[pidx].z = inistate.pos_init[pidx].z + dt * particles.pos_t[pidx].z;

	particles.vel[pidx].x = inistate.vel_init[pidx].x + dt * particles.vel_t[pidx].x;
	particles.vel[pidx].y = inistate.vel_init[pidx].y + dt * particles.vel_t[pidx].y;
	particles.vel[pidx].z = inistate.vel_init[pidx].z + dt * particles.vel_t[pidx].z;

	particles.S[pidx][0][0] = inistate.S_init[pidx][0][0] + dt * particles.S_t[pidx][0][0];
	particles.S[pidx][0][1] = inistate.S_init[pidx][0][1] + dt * particles.S_t[pidx][0][1];
	particles.S[pidx][0][2] = inistate.S_init[pidx][0][2] + dt * particles.S_t[pidx][0][2];

	particles.S[pidx][1][0] = inistate.S_init[pidx][1][0] + dt * particles.S_t[pidx][1][0];
	particles.S[pidx][1][1] = inistate.S_init[pidx][1][1] + dt * particles.S_t[pidx][1][1];
	particles.S[pidx][1][2] = inistate.S_init[pidx][1][2] + dt * particles.S_t[pidx][1][2];

	particles.S[pidx][2][0] = inistate.S_init[pidx][2][0] + dt * particles.S_t[pidx][2][0];
	particles.S[pidx][2][1] = inistate.S_init[pidx][2][1] + dt * particles.S_t[pidx][2][1];
	particles.S[pidx][2][2] = inistate.S_init[pidx][2][2] + dt * particles.S_t[pidx][2][2];

	particles.rho[pidx] = inistate.rho_init[pidx] + dt * particles.rho_t[pidx];

	particles.T[pidx] = inistate.T_init[pidx] + dt * particles.T_t[pidx];
}

__global__ void do_reset_contact_forces(particle_gpu particles)
{
	const unsigned int N = particles.N;

	unsigned int pidx = blockIdx.x * blockDim.x + threadIdx.x;
	if (pidx >= N)
		return;
	int part = particles.tool_particle[pidx];
	if (part == 0 || part == 2 || particles.fixed[pidx] == 8.0)
		return;

	// reset contact forces
	particles.fc[pidx].x = 0.;
	particles.fc[pidx].y = 0.;
	particles.fc[pidx].z = 0.;
	particles.ft[pidx].x = 0.;
	particles.ft[pidx].y = 0.;
	particles.ft[pidx].z = 0.;
	particles.n[pidx].x = 0.;
	particles.n[pidx].y = 0.;
	particles.n[pidx].z = 0.;
}

void leap_frog::step(particle_gpu *particles, grid_base *g, bool record_forces, int s)
{
	const unsigned int block_size = BLOCK_SIZE;
	dim3 dG((particles->N_init + block_size - 1) / block_size);
	dim3 dB(block_size);

	inistate_struct inistate;
	inistate.pos_init = pos_init;
	inistate.vel_init = vel_init;
	inistate.S_init = S_init;
	inistate.rho_init = rho_init;
	inistate.T_init = T_init;

	if (global_blanking)
	{
		global_blanking->update();
		perform_blanking(particles, global_blanking);
	}

	// spatial sorting
	g->update_geometry(particles);
	g->assign_hashes(particles);
	if (global_blanking)
	{
		g->adapt_particle_number(particles);
	}
	g->sort(particles);
	g->get_cells(particles, cell_start, cell_end);

	init<<<dG, dB>>>(*particles, inistate);
	predict<<<dG, dB>>>(*particles, inistate, global_time_dt);

	material_eos(particles);
	corrector_artificial_stress(particles);

	interactions_setup_geometry_constants(g);
	interactions_monaghan(particles, cell_start, cell_end, g->num_cell(), s);

#ifdef Thermal_Conduction_PSE
	interactions_heat_pse(particles, cell_start, cell_end, g->num_cell());
#endif

	material_stress_rate_jaumann(particles);
	contmech_continuity(particles);
	contmech_momentum(particles);
	contmech_advection(particles);

#ifndef NDEBUG
	debug_invalidate(particles);
#endif

	correct<<<dG, dB>>>(*particles, inistate, global_time_dt);

	rest_force();
	plasticity_johnson_cook(particles, pl_heat_gen);

	do_reset_contact_forces<<<dG, dB>>>(*particles);

	if (record_forces)
	{
		global_tool_forces->reset();
	}

	external_force_calculation(particles, cell_start, cell_end, g->num_cell(),
								   joined_count, joined_mean, forces, fr_heat_gen);

	update_cp_and_k(particles);
	force_PID_control(global_time_current * global_Vsf, 19.0e-3, s);
	//update_wz();
	perform_boundary_conditions(particles, joined_count, joined_mean);
	perform_boundary_conditions_thermal(particles);

#ifndef NDEBUG
	debug_check_valid_full(particles);
#endif
	check_cuda_error();
}

// pid_extrusion -> initialized with Kp = 0.015, Ki = 0.02, Kd = 2.0e-5, dt = 0.01, vel_min = -0.04, vel_max = 0.4 * global_Vsf
leap_frog::leap_frog(unsigned int num_part, unsigned int num_cell, int gd, float_t p_mass) : pid_extrusion(0.015f, 0.02f, 2.0e-5, dt_control, -0.04, 0.4 * global_Vsf, "Results_summary/PID_extrusion_log.csv")
{
	_num_part = num_part;
	_p_mass = p_mass;
	printf("p_mass = %.20lf\n", p_mass);

	cudaMalloc((void **)&pos_init, sizeof(float4_t) * num_part);
	cudaMalloc((void **)&vel_init, sizeof(float4_t) * num_part);
	cudaMalloc((void **)&S_init, sizeof(mat3x3_t) * num_part);
	cudaMalloc((void **)&rho_init, sizeof(float_t) * num_part);
	cudaMalloc((void **)&T_init, sizeof(float_t) * num_part);

	cudaMalloc((void **)&cell_start, sizeof(int) * num_cell);
	cudaMalloc((void **)&cell_end, sizeof(int) * num_cell);

	int total_gd = (gd + 1) * (gd + 1) * (gd + 1);

	if (total_gd % 32 != 0)
		total_gd = (total_gd / 32 + 1) * 32;

	cudaMalloc((void **)&sum_buff, sizeof(float3_t) * num_part * total_gd);
	cudaMemset(sum_buff, 0, sizeof(float3_t) * num_part * total_gd);

	cudaMalloc((void **)&count_buff, sizeof(int) * num_part * total_gd);
	cudaMemset(count_buff, 0, sizeof(int) * num_part * total_gd);

	cudaMalloc((void **)&joined_count, sizeof(int));
	cudaMemset(joined_count, 0, sizeof(int));

	cudaMalloc((void **)&joined_mean, sizeof(float_t));
	cudaMemset(joined_mean, 0., sizeof(float_t));

	cudaMalloc((void **)&forces, sizeof(float3));
	cudaMemset(forces, 0., sizeof(float3));

	cudaMalloc((void **)&pl_heat_gen, sizeof(float));
	cudaMemset(pl_heat_gen, 0., sizeof(float));

	cudaMalloc((void **)&fr_heat_gen, sizeof(float));
	cudaMemset(fr_heat_gen, 0., sizeof(float));

	m_fp = fopen("Results_summary/Rforces.csv", "w+");
	m_pl_heat_gen = fopen("Results_summary/pl_heat_gen.csv", "w+");
	m_fr_heat_gen = fopen("Results_summary/fr_heat_gen.csv", "w+");
}

void leap_frog::report_foce(int s) const
{

	float3 *h_force = new float3();
	float *h_pl_heat_gen = new float();
	float *h_fr_heat_gen = new float();
	cudaMemcpy((void *)h_pl_heat_gen, pl_heat_gen, sizeof(float), cudaMemcpyDeviceToHost);
	cudaMemcpy((void *)h_fr_heat_gen, fr_heat_gen, sizeof(float), cudaMemcpyDeviceToHost);
	cudaMemcpy((void *)h_force, forces, sizeof(float3), cudaMemcpyDeviceToHost);

	h_force->x /= 1000.;
	h_force->y /= 1000.;
	h_force->z /= 1000.;

	if (m_verbose)
	{
		printf("Tool Forces:\n");
		printf("%.1f %.1f %.1f ", (1.e-6) * h_force->x, (1.e-6) * h_force->y, (1.e-6) * h_force->z);
		printf("\n");
	}

	fprintf(m_fp, "%f,%f", s * global_time_dt * global_Vsf, h_force->z);
	fprintf(m_fp, "\n");

	fprintf(m_pl_heat_gen, "%f,%f", s * global_time_dt * global_Vsf, *h_pl_heat_gen);
	fprintf(m_pl_heat_gen, "\n");

	fprintf(m_fr_heat_gen, "%f,%f", s * global_time_dt * global_Vsf, *h_fr_heat_gen);
	fprintf(m_fr_heat_gen, "\n");

	fflush(m_fp);
	fflush(m_pl_heat_gen);
	fflush(m_fr_heat_gen);

	delete h_force;
	delete h_pl_heat_gen;
	delete h_fr_heat_gen;
}
void leap_frog::rest_force()
{
	cudaMemset(forces, 0, sizeof(float3));
	cudaMemset(pl_heat_gen, 0, sizeof(float));
	cudaMemset(fr_heat_gen, 0, sizeof(float));
}

leap_frog::~leap_frog()
{
	fclose(m_fp);
	fclose(m_pl_heat_gen);
	fclose(m_fr_heat_gen);
}

void leap_frog::force_PID_control(double value, double default_v, int s)
{

	float_t ct = global_time_current * global_Vsf;

	int step_to_control = dt_control / global_time_dt;

	if (s % step_to_control == 0)
	{
		float3 *h_force = new float3();
		cudaMemcpy((void *)h_force, forces, sizeof(float3), cudaMemcpyDeviceToHost);
		float_t fz = (-1.e-9) * h_force->z; // convert to KN/mm^2
		global_die_velocity = pid_extrusion.computeVelocity(ct, fz, s);
		delete h_force;
	}
}

void leap_frog::update_wz()
{
	float_t ct = global_time_current * global_Vsf;
	float_t wz = 90.;
	global_wz = wz * 0.104719755 * global_Vsf;
}
