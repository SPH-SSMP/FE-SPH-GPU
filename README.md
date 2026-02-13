# FE-SPH-GPU

## Experimental-numerical investigation of force-controlled friction extrusion process via feedback-controlled simulation
![SPH_friction_extrusion](./img/SPH_Smoothed_particles_hydrodynamic_Friction_extrusion.png)


## Installation

- [cuda-11.0](https://developer.nvidia.com/cuda-11.0-download-archive)
- [cmake](https://cmake.org/download/)
    
## Building and Running

### Run Locally 

- Clone the project 
```
git clone https://github.com/SPH-SSMP/FE-SPH-GPU.git
```
- Change the directory to `FE-SPH-GPU`
```
cd FE-SPH-GPU
```
- Create a directory `build`
```
mkdir build
```
- Change the directory to `build`
```
cd build
```
- Build and compile the code
```
cmake .. && make -j80
```
- Run the project
```
./FE-SPH-GPU
```
### Run on Cluster (SLURM Manager)

- Clone the project 
```
git clone https://github.com/SPH-SSMP/FE-SPH-GPU.git
```
- Change the directory to `FE-SPH-GPU`
```
cd FE-SPH-GPU
```
- Create a directory `build`
```
mkdir build
```
- Change the directory to `build`
```
cd build
```
- Load the following modules
```
module load compilers/cuda/11.0
module load compilers/gnu/9.4.0
module load applications/utils/cmake3.25.2
```
- Check if the above modules are loaded
```
module list
```
- Build and compile the code
```
cmake .. && make -j80
```
- Change to the parent directory
```
cd ..
```
### Submit a job to the cluster 
- Open the `run_SLURM.sh` file and modify based on your cluster config.
- Run the project using the command:
```
sbatch run_SLURM.sh
```
- To see which jobs are currently running, type
```
squeue
```
- If you want to abort your job already submitted to a partition, search for the `job-id` by using `squeue` and abort the job with
```
scancel jobid
```
## PID controller parameters
To tune the PID controller, edit `src/leap_frog.cu` at the constructor initialization line for `pid_extrusion` (around line 254):
```cpp
pid_extrusion(Kp, Ki, Kd, dt_control, vel_min, vel_max, "Results_summary/PID_extrusion_log.csv")
```
Update the first three values to set the controller gains (`Kp`, `Ki`, `Kd`), and optionally adjust `dt_control`, `vel_min`, and `vel_max` if needed.
Example:
```cpp
pid_extrusion(0.020f, 0.015f, 1.0e-5, dt_control, -0.04, 0.4 * global_Vsf, "Results_summary/PID_extrusion_log.csv")
```

## Expected outputs 
- You can monitor the percentage of completion in the `output.txt` file inside the `build` directory
```
cat output.txt
```
- The output files will be saved in the `result` folder inside the `build` directory inside the `results` folder


## License

[GNU](http://www.gnu.org/licenses/)

## Publication
### Title

Experimental-numerical investigation of force-controlled friction extrusion process via feedback-controlled simulation

### Link

https://www.sciencedirect.com/science/article/pii/S2666912926000048

### Cite the work

@article{ELBOSSILY2026100184,
title = {Experimental-numerical investigation of force-controlled friction extrusion process via feedback-controlled simulation},
journal = {Advances in Industrial and Manufacturing Engineering},
pages = {100184},
year = {2026},
issn = {2666-9129},
doi = {https://doi.org/10.1016/j.aime.2026.100184},
url = {https://www.sciencedirect.com/science/article/pii/S2666912926000048},
author = {Ahmed Elbossily and Zina Kallien and Lars Rath and Rupesh Chafle and Mohamadreza Afrasiabi and Benjamin Klusemann},
keywords = {Friction extrusion, Process modeling, Experimental investigation, Temperature field, Material flow},
}

### Funding

This project has received funding from the European Research Council (ERC) under the European Union's Horizon 2020 research and innovation program (grant agreement No 101001567).

## Acknowledgements

This project makes use of the excellent [iwf_mfree_gpu_3d](https://github.com/iwf-inspire/iwf_mfree_gpu_3d) open-source project developed at [ETHZ](https://ethz.ch/en.html). We are grateful for their contributions and the availability of their work, which has significantly aided the development of this software.

## Feedback

If you have any feedback, please reach out to us at Ahmed.elbossily@leuphana.de
