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

#ifndef ForcePIDController_H_
#define ForcePIDController_H_

#include <algorithm>  // for std::clamp

class ForcePIDController {
public:
    ForcePIDController() {}
    ForcePIDController(float_t Kp_, float_t Ki_, float_t Kd_, float_t dt_, float_t vel_min_, float_t vel_max_, const char* file_path)
        : Kp(Kp_), Ki(Ki_), Kd(Kd_), dt(dt_), vel_min(vel_min_), vel_max(vel_max_),
          integral(0.0), prev_error(0.0)
    {
  	  m_PIDp = fopen(file_path, "w+");
	fprintf(m_PIDp,"ct,fz_target,fz_measured,Kp * error,Ki * integral,Kd * derivative,velocity\n");
	fflush(m_PIDp);
    }

    float_t computeVelocity(float_t ct, float_t fz_measured, int s) {
        // Time-varying target force
        float_t fz_target = 300.0;
        
        // Error signal
        float_t error = fz_target - fz_measured;

        // PID terms
        integral += error * dt;
        float_t derivative = (error - prev_error) / dt;

        // Anti-windup: clamp integral to prevent runaway
        integral = std::clamp(integral, -1000.0, 1000.0);
        
        float_t output = Kp * error + Ki * integral + Kd * derivative;
        
        // Save error for next cycle
        prev_error = error;

        // Clamp velocity to safe bounds
        float_t velocity_command = -1.0 * std::clamp(output, vel_min, vel_max); // change the direction 

        fprintf(m_PIDp, "%lf,%lf,%lf,%lf,%lf,%lf,%lf\n",
            ct,
            fz_target,
            fz_measured,
            Kp * error,
            Ki * integral,
            Kd * derivative,
            -1.*velocity_command
        );

        fflush(m_PIDp);

        return velocity_command;
    }

private:
    float_t Kp, Ki, Kd;
    float_t dt;
    float_t vel_min, vel_max;
    float_t integral;
    float_t prev_error;
    FILE *m_PIDp = 0;
};

#endif /* ACTIONS_GPU_H_ */
