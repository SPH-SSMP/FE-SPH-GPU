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

#include "benchmarks_single_grain.h"
template <typename Out>
static void split(const std::string &s, char delim, Out &result)
{
	std::stringstream ss(s);
	std::string item;
	while (std::getline(ss, item, delim))
	{
		result.push_back(item);
	}
}
void generate_circular_arrangement(float_t n, float_t r, float_t z, std::vector<Point> &points)
{

	if (r == 0)
	{
		Point point;
		point.x = r;
		point.y = r;
		point.z = z;
		points.push_back(point);
	}

	for (int i = 0; i < n; i++)
	{
		double angle = 2 * M_PI * i / n;
		Point point;
		point.x = r * cos(angle);
		point.y = r * sin(angle);
		point.z = z;
		points.push_back(point);
	}
}
void generate_square_arrangement(float_t spacing, float_t side_length, float_t z, std::vector<Point> &points)
{

	if (side_length == 0)
	{
		Point point;
		point.x = side_length;
		point.y = side_length;
		point.z = z;
		points.push_back(point);
	}

	int n = (side_length / spacing) + 1;

	for (int i = 0; i < n; i++)
	{
		for (int j = 0; j < n; j++)
		{
			if (i == 0 || i == n - 1 || j == 0 || j == n - 1)
			{
				Point point;
				point.x = i * spacing - side_length / 2;
				point.y = j * spacing - side_length / 2;
				point.z = z;
				points.push_back(point);
			}
		}
	}
}
float_t distance(Point a, Point b)
{

	float deff_x = a.x - b.x;
	float deff_y = a.y - b.y;
	return sqrt(deff_x * deff_x + deff_y * deff_y);
}

particle_gpu *setup_FEx_g_mm_sec(grid_base **grid, float_t &p_mass)
{
	phys_constants phys = make_phys_constants();
	corr_constants corr = make_corr_constants();
	trml_constants trml_sub = make_trml_constants();
	trml_constants trml_rod = make_trml_constants();
	joco_constants joco_sub = make_joco_constants();
	joco_constants joco_rod = make_joco_constants();
	rod_constants Device_global_variable = make_rod_constants();

	// scaling factors
	float_t Lsf = 1000.;  // lenth scale factor (m to mm)
	float_t ms = 100000.; // mass scale factor
	float_t Vsf = 10;	  // velocity scale factor
	global_Vsf = Vsf;

	// discretization
	float_t dz = (1.0e-3) * Lsf;
	float_t hdx = 1.3; // smoothing length factor

	// Dimensions
	float_t top_die_diameter = 49.0e-3 * Lsf;
	float_t orifice = 14.e-3 * Lsf + dz;
	float_t after_orifice = 16.e-3 * Lsf + dz;
	float_t die_length = 25.0e-3 * Lsf;
	float_t bearing_length = 9.e-3 * Lsf;
	float_t container_thickness = 25.e-3 * Lsf;
	float_t container_length = 110.e-3 * Lsf;
	float_t billet_length = 70.e-3 * Lsf;
	float_t billet_diameter = top_die_diameter + 1;
	float_t free_length = container_length - billet_length - die_length;
	top_surface = container_thickness + billet_length;

	// Assymbly dimensions
	float_t lx = billet_diameter + 2.0 * container_thickness;
	float_t ly = billet_diameter + 2.0 * container_thickness;
	float_t lz = container_thickness + billet_length + die_length;
	vec3_t bbmin_tool(-lx / 2., -ly / 2., 0.0);
	vec3_t bbmax_tool(lx / 2., ly / 2., lz);
	float_t lx_tool = bbmax_tool.x - bbmin_tool.x;
	float_t ly_tool = bbmax_tool.y - bbmin_tool.y;
	float_t lz_tool = bbmax_tool.z - bbmin_tool.z;

	// Velocities
	float_t vx = 0.0 * Vsf * Lsf;
	const float_t rpm = 90.;
	const float_t rad_per_sec = 0.104719755; // 2 * pi / 60
	float_t v_die = ((-1.6e-3) / 60.) * Vsf * Lsf;
	glm::vec3 w(0.0, 0.0, rpm * rad_per_sec * Vsf);

	global_die_velocity = v_die;
	global_wz = w.z;

	// initiating global Device_global_variable variablegWz
	Device_global_variable.vz = v_die;
	Device_global_variable.vx = vx;
	Device_global_variable.wz = w.z;
	Device_global_variable.lz = container_length;
	Device_global_variable.radius = (billet_diameter / 2.);
	Device_global_variable.ms = ms;
	Device_global_variable.dz = dz;
	Device_global_variable.lz_tool = container_thickness;
	Device_global_variable.orifice_radius = (orifice / 2.);

	int nz = (lz / dz) + 1;
	int nx = (lx / dz) + 1;
	int ny = (ly / dz) + 1;

	// Phys constants
	float_t friction_coeff = 0.35; // fric ruttiumann

	std::vector<Point> points;

	for (int i = 0; i < nx; i++)
	{
		for (int j = 0; j < ny; j++)
		{
			for (int k = 0; k < nz; k++)
			{
				Point p;
				p.x = i * dz - lx / 2.;
				p.y = j * dz - ly / 2.;
				p.z = k * dz;
				float_t r = sqrt(p.x * p.x + p.y * p.y);

				if (r > lx / 2. || (r < orifice / 2. && p.z > container_thickness + billet_length) || (r < after_orifice / 2. && p.z > container_thickness + billet_length + bearing_length) || (r > top_die_diameter / 2. && p.z > container_length) || (r > top_die_diameter / 2. && r <= dz + (top_die_diameter / 2.) && p.z > container_thickness + billet_length))
				{
					continue;
				}
				points.push_back(p);
			}
		}
	}
	printf("points size: %d\n", points.size());

	//********************************************************* Create a material ************************************************************/
	Device_global_variable.Vsf = Vsf;
	AA7075_gmms al_AA(Device_global_variable.Vsf, dz, ms);

	phys = al_AA.phys;
	float_t c0 = sqrt(phys.K / phys.rho0);

	trml_sub = al_AA.trml;
	joco_sub = al_AA.joco;

	trml_rod = al_AA.trml;
	joco_rod = al_AA.joco;
	p_mass = phys.mass;

	//********************************************************* SPH correction factors ************************************************************/
	corr.alpha = 1.;
	corr.beta = 1.;
	corr.eta = 0.1;
	corr.xspheps = 0.01;
	corr.stresseps = 0.3; // 0.3

	float_t h1 = 1. / (hdx * dz);
	float_t q = dz * h1;
	float_t fac = (M_1_PI)*h1 * h1 * h1;
	corr.wdeltap = fac * (1 - 1.5 * q * q * (1. - 0.5 * q));
	printf("Cubic spline Kernel \n");

	//********************************************************* Initializing the particles ************************************************************/
	int n = points.size();
	float4_t *pos = new float4_t[n];
	for (int i = 0; i < n; i++)
	{
		pos[i].x = points[i].x;
		pos[i].y = points[i].y;
		pos[i].z = points[i].z;
		pos[i].w = 0;
	}

	float4_t *vel = new float4_t[n];
	float_t *h = new float_t[n];
	float_t *rho = new float_t[n];
	float_t *fixed = new float_t[n];
	float_t *T = new float_t[n];
	float_t *tool_p = new float_t[n];
	float_t *cp = new float_t[n];
	float_t *H = new float_t[n];
	float_t *k = new float_t[n];
	float_t *E = new float_t[n];

	// Counters for different parts
	int b, c, d;
	b = 0;
	c = 0;
	d = 0;

	for (int i = 0; i < n; i++)
	{ 
		rho[i] = phys.rho0;
		h[i] = hdx * dz;
		vel[i].w = 0.;
		E[i] = 0.;

		float_t px = pos[i].x;
		float_t py = pos[i].y;
		float_t pz = pos[i].z;
		float sq = px * px + py * py;

		// draw the container only
		float_t inner_dimeter = lx - 2. * container_thickness;
		float_t outer_dimeter = lx;

		if (sq > (billet_diameter * billet_diameter) / 4.0 || abs(pz) < container_thickness)
		{
			// container
			c++;
			rho[i] = 7850. * 1.0e-6 * Device_global_variable.ms;
			tool_p[i] = 2.;
			fixed[i] = 4; // for deformable part

			cp[i] = 519. * 1.0e6 * (1. / Device_global_variable.ms);
			k[i] = 42.6 * 1.0e6 * Device_global_variable.Vsf;

			H[i] = cp[i] * (joco_sub.Tref - 273);
			T[i] = joco_sub.Tref;

			float_t x = pos[i].x;
			float_t y = pos[i].y;
			float_t z = pos[i].z;

			vel[i].x = 0.;
			vel[i].y = 0.;
			vel[i].z = 0.;
			float_t BCD = outer_dimeter - 3 * dz;
			if (sq > (BCD * BCD) / 4.0 || abs(pz) < dz)
				fixed[i] = 7;

			if (abs(pz) > container_length - 1. * dz)
				fixed[i] = 7;

			if (abs(pz) < dz)
				fixed[i] = 9;
		}
		else
		{
			if (abs(pz) > container_thickness + billet_length)
			{
				// Draw the die
				d++;
				rho[i] = 7850. * 1.0e-6 * Device_global_variable.ms;
				tool_p[i] = 0.; // for the top die
				fixed[i] = 5;	// 4 or bigger is used for rigid body
				if (abs(pz) > container_thickness + billet_length + die_length - dz)
					fixed[i] = 9; // 5 or bigger is used for rigid body

				cp[i] = 460. * 1.0e6 * (1. / Device_global_variable.ms);
				k[i] = 24. * 1.0e6 * Device_global_variable.Vsf;

				H[i] = cp[i] * (joco_rod.Tref - 273);
				T[i] = joco_rod.Tref;

				glm::vec3 r(pos[i].x, pos[i].y, 0.0);
				glm::vec3 v = glm::cross(w, r);

				vel[i].x = v.x;
				vel[i].y = v.y;
				vel[i].z = v_die;
			}
			else
			{
				// billet
				b++;
				tool_p[i] = 1.; // for the deformable billet
				fixed[i] = 0;	// for deformable part
				if (abs(pz) < container_thickness + billet_length - 69.)
					fixed[i] = 8;

				H[i] = cp[i] * (joco_sub.Tref - 273);
				T[i] = joco_sub.Tref;

				cp[i] = al_AA.trml.cp;
				k[i] = al_AA.trml.k;

				float_t x = pos[i].x;
				float_t y = pos[i].y;
				float_t z = pos[i].z;

				vel[i].x = 0.;
				vel[i].y = 0.;
				vel[i].z = 0.;

				E[i] = phys.E;
			}
		}
	}

	printf("------------Particles #------------\n");
	printf("Billet %d\n", b);
	printf("Container %d \n", c);
	printf("Die %d \n", d);
	printf("Total %d \n", b + c + d);
	printf("------------------------------------\n");

	// global tool is not used for this benchmark but we need to be initialized to avoid errors
	vec3_t cc(vx, 0., 0.);
	global_tool.push_back(new tool_3d_gpu(cc, phys));

	global_tool[0]->set_algorithm_type(tool_3d_gpu::contact_algorithm::exhaustive);
	global_tool[0]->set_mu(friction_coeff);
	global_tool[0]->set_rod(Device_global_variable);

	particle_gpu *particles = new particle_gpu(pos, vel, rho, T, h, fixed, tool_p, n, cp, E, k);
	assert(check_cuda_error());
	
	//********************************************************* Timing ************************************************************/
	float_t max_vel = max(v_die, w.z * (top_die_diameter / 2.));
	const float_t CFL = 0.3;
	float_t delta_t_max = CFL * hdx * dz / (sqrt(max_vel) + c0);
	global_time_dt = 0.5 * delta_t_max;

	global_time_final = 200. / Vsf; // Simulating 200 s of friction extrusion

	printf("max recommended dt %e, dt used %e\n", delta_t_max, global_time_dt);
	printf("global_time_final %e \n", global_time_final);

	
	//********************************************************* Domain and blanking ************************************************************/
	*grid = new grid_gpu_green(n, make_float3_t(bbmin_tool.x - 2.0 * dz, bbmin_tool.y - 2.0 * dz, -2. * dz),
							   make_float3_t(bbmax_tool.x + 2.0 * dz, bbmax_tool.y + 2.0 * dz, 2.5 * bbmax_tool.z), hdx * dz);
	(*grid)->set_bbox_vel(make_float3_t(0, 0., 0));

	global_blanking = new blanking(vec3_t(bbmin_tool.x - 2 * dz, bbmin_tool.y - 2.0 * dz, -2. * dz),
								   vec3_t(bbmax_tool.x + 2 * dz, bbmax_tool.y + 2.0 * dz, 2.5 * bbmax_tool.z),
								   vec3_t(0, 0., 0), 2000 * 2000 * Lsf * Lsf);

	
	//********************************************************* Copying constants to the GPU global variables in each file ************************************************************/
	actions_setup_corrector_constants(corr);
	actions_setup_physical_constants(phys);
	actions_setup_johnson_cook_constants(joco_sub, joco_rod);
	actions_setup_thermal_constants_substrate(trml_sub);
	actions_setup_thermal_constants_rod(trml_rod);
	actions_setup_rod_constants(Device_global_variable);

	interactions_setup_corrector_constants(corr);
	interactions_setup_physical_constants(phys);
	interactions_setup_thermal_constants_substrate(trml_sub);
	interactions_setup_thermal_constants_rod(trml_rod, global_tool[0]);
	interactions_setup_geometry_constants(*grid);
	interactions_setup_rod_constants(Device_global_variable);

	interactions_setup_johnson_cook_constants(joco_sub, joco_rod);

	global_tool_forces = new tool_forces(global_tool.size());

	return particles;
}
