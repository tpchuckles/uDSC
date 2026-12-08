# What is this?

This is a finite difference implementation of the heat equation (also known as Fourier's Law, and identical to the diffusion equation, aka Fick's Second Law) in cylindrical coordinates:

$\frac{dT}{dt}=D_r(\frac{d^2T}{dr^2}+\frac{1}{r}\frac{dT}{dr})+D_z \frac{d^2T}{dz^2}$
for a thermal diffusivity of 
$D=K/C$

This code is written in python, intended for modeling of laser heating experiments. By solving in "2.5D" (3D, cylindrical coordinates, axisymmetric about $\theta$), the system can be discretized into a 2D grid, and becomes much more computationally manageable. The model also offers variable grid resolution for accurate modeling where there are large thermal gradients (e.g. at the surface where the laser heating is applied, or near interfaces) while allowing "semi-infinite" boundary conditions. 

This model captures conductive, radiative, and convective heat flow, and includes latent heat for melting effects. Conductive heat flow has been validated against analytical thermal models (Cahill 2004 DOI 10.1063/1.1819431, via the publicly available implementation found here: [github.com/ExSiTE-Lab/TDTR_fitting](https://github.com/ExSiTE-Lab/TDTR_fitting)), and radiation/convection/melting have been validated via Ansys Fluent. Accuracy depends on spatial and temporal discretization: 
$\Delta r$
,
$\Delta z$
,
$\Delta t$
, and finer discretization is required for large gradients in thermal properties (e.g. systems with interfaces between high and low thermal conductivity materials).

# How do I run it?

An input file defines your system. An example is included in the "inputs" folder. 

The code was written with pump-probe laser experiments in mind, although the code can be used for other cases as well. In a pump-probe experiment, one laser heats the sample ("pump"), and a second laser monitors the temperature rise via the thermoreflectance effect ("probe"). The pump beam is typically modulated (cycled on and off at a specified frequency), allowing lock-in amplification of the low-magnitude thermoreflectance signal. Unlike the analytical model mentioned above, this code solves in the time domain (i.e., calculating flux and updating temperatures across a series of timesteps) meaning single-shot experiments can be easily simulated by simply ensuring the modulation frequency is set to 1 over the time range of interest. Similarly, if the full temperature profile (in time and space: 
$T(x,t)$
) is of interest, then the probe radius does not matter; the calculated probe response is simply the weighted average for the area under the probe beam. 

Basic experimental parameters include: modulation frequency (variable named "fm"), probe radius ("rpr"), pump radius ("rpu"), average pump power ("Po"), modulated waveform ("waveform"), duty cycle ("duty"). 
Basic sample properties are defined via a "properties matrix" ("tp") which consists of heat capacity (C), through-plane thermal conductivity (K), layer thickness (th), radial thermal conductivity (set to "Kz" for isotropic), enthalpy of fusion (h), and melting temperature (Tm) for each layer. Thermal boundary resistance can be defined between each layer. An example for the thermal property matrix for an 80 nm aluminum film on silicon might be:

```
#     C (J/m³/K) , Ky (W/m/K) , d (m)  , Kx (W/m/K) , h (J/m³) , Tm (K)
tp=[[ 2.42e6     , 180        , 80e-9  , "Kz"       , 0        , 0      ], # h,Tm = 0 for non-melting
    [ 10e-9 ],  # TBR in units of m² K / W --> 1e-9 gives us m² K / GW
    [ 1.63e6     , 140        , 1      , "Kz"       , 0        , 0      ]] # thickness of "1" means bulk
```

The spatial grid is defined by a system size (Lx, Ly) and discretization size (dx, dy). The code will assemble the grid (Kx,Ky,C,h,Tm at all points on an NxM grid) based on these parameters and the layer thicknesses provided above. For example:

```
Lx = [5e-6,10e-6,90e-6] ; dx = [.25e-6,2e-6,5e-6] # 3 different resolutions radially: fine-res for the first 5 μm where the heating occurs, medium res for the next 10 μm, and course-res for a large region to ensure semi-infinite boundary conditions
Ly = [ 240e-9, 5e-6, 20e-6, 50e-6 ] ; dy = [ 10e-9, .1e-6, 2e-6, 5e-6 ] # ultra-fine res for thin aluminum film and top of second layer, gradually-coursening resolution deeper
```

Once the system is set up, simulations can be run and analyzed:

```
$ python3 FD3D.py --help
run         - run finite element simulation
resume      - resume an interrupted run
plot        - plot probe-averaged temperature vs time
surface     - plot T(t,r,z=0), surface temperature contour
profile     - plot T(t@Tmax,r,z), temperature contour at hottest timestep
compare     - compare probe T(t) profile to analytical (Cahill) model
drop        - used for fitting melt pool dynamics
options can be strung together: "python3 FD3D.py run,plot,surface inputs/yourInputFile.txt"
```

More advanced functionality, like simulation of non-uniform (but still axisymmetric) films, or least-squares fitting to fit properties from data, should be done via separate python scripts which import the relevant functions from FD3D.py. 

# Credit

Anyone is free to use this code, no citation required. But if you _do_ use this code, I would love to hear about it. Send me your manuscript and I will add it to the list.

# Publication list

- T. W. Pfeifer "Novel Metrologies of Thermophysical Properties on the Nanoscale" [DOI: 10.18130/x1yz-rd38](https://doi.org/10.18130/x1yz-rd38)
- L. Shvilberg, T. W. Pfeifer, C. Zhou, Y. K. Choi, DH. Choe, P. E. Hopkins, J. F. Ihlefeld "Electrode and Microstructure Dependence of Oxygen Diffusion in Ferroelectric Hafnium Zirconium Oxide Thin Films" [DOI: 10.1002/adfm.75835](https://doi.org/10.1002/adfm.75835)
