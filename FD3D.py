# version 0.67
# THIS CODE PROVIDES THE TOOLS FOR A 3D (2D RADIALLY-SYMMETRIC) FINITE DIFFERENCE SOLVER FOR THE HEAT EQUATION, PLUS MELTING
# Example usage can be found in uDSC/testscripts/testing1.py
# "python3 FD3D.py inputs/yourInputFile.txt"
# or:
# from FD3D import *
# 
#
# THE MATH: (See uDSC-v0.40.py for last version with 2D Crank-Nicholson implementation)
#
# C*dT/dt = K*(d²T/dx²+d²T/dy²)
# if α=K/C :
# dT/dt = α*(d²T/dx²+d²T/dy²)
#  dT/dt = ( Tᵢⁿ⁺¹ - Tᵢⁿ ) / Δt				1/Δt * ( Tᵢⁿ⁺¹ - Tᵢⁿ )
#  dT/dx = ( Tᵢ₊₁ⁿ - Tᵢ₋₁ⁿ ) / 2*Δx		or	1/4/Δx * [ ( Tᵢ₊₁ⁿ⁺¹ - Tᵢ₋₁ⁿ⁺¹ ) + ( Tᵢ₊₁ⁿ - Tᵢ₋₁ⁿ ) ]
#  d²T/dx² =  ( Tᵢ₊₁ⁿ - 2Tᵢⁿ + Tᵢ₋₁ⁿ ) / Δx²		1/2/Δx² [ ( Tᵢ₊₁ⁿ⁺¹ - 2Tᵢⁿ⁺¹ + Tᵢ₋₁ⁿ⁺¹ ) + ( Tᵢ₊₁ⁿ - 2Tᵢⁿ + Tᵢ₋₁ⁿ ) ]

import numpy as np
from tqdm import tqdm
from scipy.interpolate import interp1d
import sys,os,shutil,time,copy,glob

sys.path.insert(1,os.path.join(os.path.dirname(__file__),"../niceplot"))
from niceplot import *
from nicecontour import *

# CODE DESIGN COMMENTS:
# setup functions (setupCKK, checkVNS, setupIntensities, setupThermals, preFE, numpy32ize, saveRunGlobals) set up matrices of thermal properties (heat capacity, thermal conductivity, etc), arrays for timesteps and laser intensity at each point in time, etcetera. There are also safety checks (checkVNS checks for stability, see the function itself for an intuitive explanation). all matrices are saved as 32 bit float numpy arrays, since they're "accurate-enough" and faster than 64-bit floats. 
# how does TBR work? we add it as a resistance to Ky: Ky_effective = L/Ky + 1/R. (this is done in the addTBR function)
# the core of the math (C*dT/dt=Kx*d²T/dx²+Ky*d²T/dy²+S or C*dT/dt=1/r*d/dr(r*Kr*dT/dr)+Kz*d²T/dz²+S) for timesteps is implemented in gradXY*. (updates T based on applied flux, C, K, for each node)
# melting is handled by calculating an "effective temperature" which the enthalpy-of-phase-change is equivalent to. in other words, if you add energy to a non-melting material, it increased in temperature based on C, but if you add the same energy to a melting material, if it is undergoing a phase change, the temperature does not change. C=2MJ/m³/K h=200MJ/m³ means the energy absorbed by melting is "equivalent to" a 100K temperature rise. So for each timestep, we check each node: if gradXY put it to a temperature above melting, we conditionally re-adjust the tempersture back down, and tally up the energy that the act of melting would have absorbed during that timestep. the temperature is allowed to pass above melting only after enough energy is absorbed.
# looping function genTvt simply calls gradXY and melt code, and does extra "homework" such as updating temperature-dependent properties, logging, etc
# temperature-dependent thermal properties are handled by 1) reading property-vs-temperature data from a file and creating an interpolation function (setupCKK), then at each timestep, updating our C and K matrices (updateSGK). SETUP: main > setupCKK > create Cs, Ks, add TBR. LOOPING: main > genTvt > updateSKG(i) > conditionally update Cs, Ks, conditionally re-add TBR (only if Ky was overwritten). Also note that grad_XY2 actually doesn't use Kxs Kys matrices directly, but calculated a mean-resistivity between nodes, so grad_XY2s also needs to track if Kxs Kys was updated. 
# we track if and where K has changed (updateSKG), 

def main(inputFile,restartFrom="",resumeFrom=""):
	startTime=time.time()

	global folder,T_surfs,ts_surfs
	print(inputFile)
	fname=inputFile.split(".")[-2]
	print(fname)
	fname=fname.split("/")[-1]
	folder=os.path.join( os.path.dirname(__file__) , "outputs" )+"/"+fname
	print("fname,folder",fname,folder)
	#folder=*folder)
	os.makedirs(folder+"/CN2D_frames",exist_ok=True)
	shutil.copy(inputFile,folder)

	if len(resumeFrom)>3:
		resumeFrom=resumeFrom.split(".")[-2].split("/")[-1]
		print("RESUMING FROM:",resumeFrom)

	print("readRunFile")
	readRunFile(inputFile)			# input file reads in run parameters: thermal properties, heating waveform, etc
	print("setupCKK")
	setupCKK()						# NxM maps of C, Kx, Ky, Tm, h, xs, ys, dx, dy
	print("checkVNS")
	checkVNS()						# Von Neumann stability factor depends on properties (K,C) and spatial resolution. and controls timestep resolution
	print("setupIntensities")
	setupIntensities()				# sets up temporal stuff: laser intensity vs position and time
	print("visualizeCKK")
	visualizeCKK()
	print("setupThermals")
	if len(resumeFrom)>3:
		setupThermals(resumeFrom)	# sets up NxM thermal fields: Temperature, source term (flux), melting map, etc
	else:
		setupThermals(restartFrom)	# sets up NxM thermal fields: Temperature, source term (flux), melting map, etc
	#print("preFE")
	#preFE()						# (even if we use gradXY_2 (finite difference) instead of gradXY_3 (finite element), numpy32ize wants to see FE glos
	#print("numpy32ize")
	#numpy32ize()					# 32 bit floats are twice as fast as default 64 bit floats? wow

	glofile=folder+"/"+fname+".globals"
	saveRunGlobals(glofile)			# saves off glo populated above. this lets a followup user easily reload them via: exec("".join(lines))

	genTvt(resumeFrom)				# updates Ky from TBRs, and cycles through timesteps

	#plot([ts_surfs],[integrateProbe(np.asarray(T_surfs),probeweight,xs)],xlabel="time (s)",ylabel="Temperature (K)",title=folder,filename=folder+"/"+fname+".png")

	print("FD3D.py > main > took "+str(time.time()-startTime)+"s to complete")

# WHAT'S THIS? If your only goal is to calculate the steady-state temperature, in theory there is a system of equations relating each element's temperature and each element's flux (across the wall between any given pair of elements). This code implements that math. For n elements in x and m elements in y, there are n*m elements, and n*m unknown temperatures. there are also n*(m-1)+m*(n-1) fluxes to calculate (both left/right flux, and up/down flux). This means we need n*m + n*(m-1) + (n-1)*m equations for n*m + n*(m-1) + (n-1)*m unknowns, which we can express as a matrix. thermal conductivity conditions provide an equation for each wall, Qᵢⱼ=K*(Tᵢ-Tⱼ), then boundary conditions provide the remaining (e.g. known Q, or known T). To include radiative T⁴ flux, we actually set a "guess" known-T BC, then calculate Q into the given element and Qradiative out, and update the known-T BC if these are not balanced. 
# THE PROBLEM: scaling. double your resolution, 2*n, 2*m, you now have 4x as many nodes, and your giant matrix becomes 16x as large. this method is fast for ultra-small volumes, but merely the act of inverting the matrix takes forever (and np.linalg.solve is better, but not by much). it ends up being faster, for any meaningfully-fine resolution system, to just run timesteps long enough for the system to reach steady state
def mainSS(inputFile):									
	global folder,T_surfs,ts_surfs							# Imagine a 6 element system:
	print(inputFile)										#  ______       ______       ______	Note! there is no 
	fname=inputFile.split(".")[-2]							# |      |     |      |     |      |	Q₀₄ for diagonals,
	print(fname)											# |  T₀  | Q₀₁ |  T₁  | Q₁₂ |  T₂  |	and no Q₀₂ for heat
	fname=fname.split("/")[-1]								# |______|     |______|     |______|	flux skipping cells
	folder=os.path.join( os.path.dirname(__file__) , "outputs" )+"/"+fname		#                                   
	print("fname,folder",fname,folder)						#    Q₀₃          Q₁₄          Q₂₅  	For nx*ny cells, 
	#folder=*folder)										#  ______       ______       ______	there are (nx-1)*ny
	os.makedirs(folder+"/CN2D_frames",exist_ok=True)		# |      |     |      |     |      |	vertical walls or 
	shutil.copy(inputFile,folder)							# |  T₃  | Q₃₄ |  T₄  | Q₄₅ |  T₅  |	right-going flux, 
															# |______|     |______|     |______|	and nx*(ny-1) floors
	print("readRunFile")									# 					
	readRunFile(inputFile)			# reads inthermal properties, heating waveform, etc	# a matrix can represent this:
	print("setupCKK")										# | 0 | = | ...... |   | T₀  |
	setupCKK()						# NxM maps of C, Kx, Ky, Tm, h, xs, ys, dx, dy		# | 0 | = | ...... |   |  .  |
	print("checkVNS")										# | 0 | = | ...... |   |  .  |
	checkVNS()						# Von Neumann stability factor (K,C,Δx,Δy --> Δt)	# | 0 | = | ...... | x | T₅  |
	print("setupIntensities")								# | 0 | = | ...... |   | Q₀₁ |
	setupIntensities()				# temporal stuff: laser intensity vs position and time	# | 0 | = | ...... |   | Q₀₃ |
	print("visualizeCKK")									# | 0 | = | ...... |   | Q₁₂ |
	visualizeCKK()											# | 0 | = | ...... |   | Q₁₄ |
	print("setupThermals")									# | 0 | = | ...... |   | ... |
	setupThermals()											# CONVENTION: Q₀₁ is "heat from 0 to 1", and is the same
	glofile=folder+"/"+fname+".globals"						# variable used everywhere (even when we're looking at 
	saveRunGlobals(glofile)									# cell 1). in cell 0, this is "Q exiting to the right"
	updateSKG(0)											# and for cell 1, this is ""Q entering from the left"
	global Ky_mean,Kx_mean									# meaning cell 1 Qin=Qout is: Q₀₁=Q₁₂+Q₁₄ etc
	#if hasChanged["Kx"]:
	Rx=dx[:,None]/Kxs[:,:] ; Rx_mean=(Rx[:-1,:]+Rx[1:,:])/2 ; dx_mean=(dx[:-1]+dx[1:])/2 ; Kx_mean=dx_mean[:,None]/Rx_mean
	#if hasChanged["Ky"]:
	Ry=dy[None,:]/Kys[:,:] ; Ry_mean=(Ry[:,:-1]+Ry[:,1:])/2 ; dy_mean=(dy[:-1]+dy[1:])/2 ; Ky_mean=dy_mean[None,:]/Ry_mean

	print("attempting to assemble a matrix representation of the volume")
	lookup=[] ; nodeCt=0 ; linkerCt=0
	for i in range(len(xs)):
		for j in range(len(ys)):
			lookup.append( "T-"+str(i)+"-"+str(j) ) ; nodeCt+=1
			if i!=len(xs)-1:
				lookup.append( "Q-"+str(i)+"-"+str(j)+"_"+str(i+1)+"-"+str(j) ) ; linkerCt+=1
			if j!=len(ys)-1:
				lookup.append( "Q-"+str(i)+"-"+str(j)+"_"+str(i)+"-"+str(j+1) ) ; linkerCt+=1
	print(lookup,len(lookup),nodeCt,linkerCt,len(xs),len(ys))

	def getIndex(TorQ,i,j,i2=0,j2=0,warn=True):
		if TorQ=="T":
			return lookup.index( "T-"+str(i)+"-"+str(j) )
		if i>i2 or j>j2 or (i==i2 and j==j2) and warn:
			print("WARNING, YOU'RE CALCULATING HEAT FLOW BACKWARDS",i,j,i2,j2)
		return lookup.index( "Q-"+str(i)+"-"+str(j)+"_"+str(i2)+"-"+str(j2) )

	N=len(lookup) ; ct=0
	M=np.zeros((N,N)) ; R=np.zeros(N)
	print(len(xs),len(ys),N)
	# conductivity horizontally							# | T₃  |
	print("Kx")
	for i in range(len(xs)-1):
		for j in range(len(ys)):
			t1=getIndex("T",i,j) 		; t2=getIndex("T",i+1,j)
			Qr=getIndex("Q",i,j,i+1,j)	#; Qbk=getIndex("Q",i+1,j,i,j)	# 
			KAdx=Kx_mean[i,j]*A_walls[i,j]/(dx[i]/2+dx[i+1]/2)			# see gradXY_3: [ W m⁻¹ K⁻¹ ] [ m² ] [ m⁻¹ ] ( K ) = W
			M[ct,Qr]=-1 ; M[ct,t1]=KAdx ; M[ct,t2]=-KAdx ; ct+=1		# Q₀₁=K*A/dx*(T₀-T₁) --> 0 = K*A/dx*T₀-K*A/dx*T₁-Q₀₁
	# conductivity vertically							# | T₃  |
	print("Ky")
	for i in range(len(xs)):
		for j in range(len(ys)-1):
			t1=getIndex("T",i,j) 		; t2=getIndex("T",i,j+1)
			Qd=getIndex("Q",i,j,i,j+1)	#; Qbk=getIndex("Q",i,j+1,i,j)
			KAdy=Ky_mean[i,j]*A_floors[i,j]/(dy[j]/2+dy[j+1]/2)
			M[ct,Qd]=-1 ; M[ct,t1]=KAdy ; M[ct,t2]=-KAdy ; ct+=1		# Q₀₁=K*A/dx*(T₀-T₁) --> 0 = K*A/dx*T₀-K*A/dx*T₁-Q₀₁
			#M[ct,Qdn]= 1 ; M[ct,Qbk]=1 ; ct+=1							# 0 = Q₀₁+Q₁₀
	print("ct",ct,"( should equal linkerCt",linkerCt,")")
	# all internal elements have net Q=0

	BCS_Q=S[:,:]/dt*A_floors[:,:]
	BCS_T=np.zeros(Ts.shape)
	BCS_T[:,-1]=2000 ; BCS_T[-1,1:]=2000
	BClinestart=ct

	# INITIALIZE THE CALCULATION WITH FIXED-T BCs
	for iteration in tqdm(range(500)):
		ct=BClinestart
		print("Qnet, internal")
		for i in range(len(xs)):
			for j in range(len(ys)):							# Qgen+Qin=Qout --> +Qin -Qout = -Qgen
				if BCS_T[i,j]!=0:
					t=getIndex("T",i,j) ; M[ct,t]=1 ; R[ct]=BCS_T[i,j] ; ct+=1
					continue
				if i>0:
					Ql=getIndex("Q",i-1,j,i,j) ; M[ct,Ql]=1		# Q coming in from the left
				if i<len(xs)-1:
					Qr=getIndex("Q",i,j,i+1,j) ; M[ct,Qr]=-1	# Q going out on the right
				if j>0:
					Qu=getIndex("Q",i,j-1,i,j) ; M[ct,Qu]=1
				if j<len(ys)-1:
					Qd=getIndex("Q",i,j,i,j+1) ; M[ct,Qd]=-1
				if BCS_Q[i,j]!=0:
					R[ct]=-BCS_Q[i,j]
				ct+=1

		print("assembled")
		print("ct",ct)
		print("inverting")
		#TQs=np.matmul(np.linalg.inv(M),R)
		TQs=np.linalg.solve(M,R)

		print("reforming result")
		#if iteration%5==0:
		if iteration==499:
		#if True:
			for i in range(len(xs)):
				for j in range(len(ys)):
					n=getIndex("T",i,j)
					Ts[i,j]=TQs[n]
			contour(Ts.T,xs,ys,xlabel="xs",ylabel="ys",heatOrContour="pix",title="iteration="+str(iteration))


		# UPDATE FIXED-T BCs BASED ON RADIATIVE CONDITION
		# Σ Qₙ = σ * ϵ * A * ( T⁴ - Tₛᵤᵣᵣ⁴ )
		# Q / ( σ * ϵ * A ) =  T⁴ - Tₛᵤᵣᵣ⁴ 
		# Q / ( σ * ϵ * A ) =  T⁴ - Tₛᵤᵣᵣ⁴ 
		sigma=5.67 # W m⁻² cK⁻⁴ (real value is 5.67e-8 W m⁻² K⁻⁴, T⁴ is a recipe for an overflow. scale σ by 1e8, and scale each T by 1e-2
		for i in range(len(xs)):
			for j in range(len(ys)):
				#if BCS_Q[i,j]!=0: # TODO how do we incorporate radiative flux for boundaries that aren't fixed-T BCs?
				#	tq=getIndex("T",i,j)
				#	Qrad=sigma*epsilon*( (TQs[tq]*1e-2)**4 - (T_surroundings*1e-2)**4 )
				#	if j==0 or j==len(ys)-1:
				#		Qrad*=A_floors[i,j]
				#	else:
				#		Qrad*=A_walls[i,j]
				#	BCS_Q[i,j]-=Qrad
				#else:
				if BCS_T[i,j]!=0:
					Qin=0
					if i>0:
						Ql=getIndex("Q",i-1,j,i,j) ; Qin+=TQs[Ql]	# Q coming in from the left
					if i<len(xs)-1:
						Qr=getIndex("Q",i,j,i+1,j) ; Qin-=TQs[Qr]	# Q going out on the right
					if j>0:
						Qu=getIndex("Q",i,j-1,i,j) ; Qin+=TQs[Qu]
					if j<len(ys)-1:
						Qd=getIndex("Q",i,j,i,j+1) ; Qin-=TQs[Qd]
					tq=getIndex("T",i,j)
					Qrad=sigma*epsilon*( (TQs[tq]*1e-2)**4 - (T_surroundings*1e-2)**4 )
					if j==0 or j==len(ys)-1:
						Qrad*=A_floors[i,j]
					else:
						Qrad*=A_walls[i,j]
					Qin-=Qrad
					if Qin>0:
						BCS_T[i,j]+=10
					elif Qin<0:
						BCS_T[i,j]-=10
					print("i,j",i,j,"Qin",Qin,"updating T to",BCS_T[i,j])

def genTvt(resumeFrom=""):
	global T_surfs,ts_surfs ; T_surfs,ts_surfs=[],[] ; warnedBackside=False ; warnedEdge=False
	if len(resumeFrom)>3:
		global Ts,melted
		# TODO: M_xyt.out log file is ONLY used for restoring! should we think about alternatives that don't hog so much disk space
		fout=open(folder+"/T_xt.out",'a') ; print("( appending fileout:",folder+"/T_xt.out",")")
		fout2=open(folder+"/T_xyt.out",'a') ; print("( appending fileout:",folder+"/T_xyt.out",")")
		fout4=open(folder+"/h_xyt.out",'a') ; print("( appending fileout:",folder+"/h_xyt.out",")")
		#os.makedirs(folder+"/T_xyt",exist_ok=True) # TODO might be worth considering putting npy files into subfolders instead of creating
		fout3=open(folder+"/M_xyt.out",'a') ; print("( appending fileout:",folder+"/M_xyt.out",")")	# gargantuan text files
		#os.makedirs(folder+"/M_xyt",exist_ok=True)
		data=np.loadtxt(folder+"/T_xyt.out",delimiter=",")
		tso=data[:,0] #; Tso=data[:,1]
		t0=tso[-1] ; i0=int(t0/dt)
		#print("LAST SAVE:",t0,i0,nt,nt*dt)
		#pltts=[ tso[i*100:(i+1)*100] for i in range(int(len(tso)/100)) ]
		#pltTs=[ Tso[i*100:(i+1)*100] for i in range(int(len(tso)/100)) ]
		#mkrs=rainbow(int(len(tso)/100))
		#plot([ts,[t0]],[Ts,[0]])
		#plot(pltts,pltTs,markers=mkrs)
		
	else:
		t0=0 ; i0=0
		fout=open(folder+"/T_xt.out",'w') ; print("( saving to fileout:",folder+"/T_xt.out",")")
		fout2=open(folder+"/T_xyt.out",'w') ; print("( saving to fileout:",folder+"/T_xyt.out",")")
		fout4=open(folder+"/h_xyt.out",'w') ; print("( saving to fileout:",folder+"/h_xyt.out",")")
		#os.makedirs(folder+"/T_xyt",exist_ok=True)
		fout3=open(folder+"/M_xyt.out",'w') ; print("( saving to fileout:",folder+"/M_xyt.out",")")
		#os.makedirs(folder+"/M_xyt",exist_ok=True)

	# WHY DID I INITIALIZE WITH -1?
	#fout.write("-1,"+",".join([ str(v) for v in Ts[:,iPr] ])+"\n")
	#fout2.write("-1,"+",".join([ str(v) for v in Ts.flat ])+"\n")
	#fout4.write("-1,"+",".join([ str(v) for v in hs.flat ])+"\n")
	#fout3.write("-1,"+",".join([ str(v) for v in melted.flat ])+"\n")




	lastContourPS=-1
	for i in tqdm(range(i0,nt)):
		t=i*dt
		updateSKG(i)		# update source term, thermal properties based on temperature, and add TBC resistance
		#gradXY_2()
		gradXY_3()
		if radiationOn:
			radiate()
		if convectionOn:
			convect()
		if meltingOn:
			melt()			# updates temperatures and melt state

		if ( not warnedBackside ) and ( np.amax(Ts[:,-2])>T_init+5 ) and ( "z=inf" not in radiationFaces ):
			warnedBackside=True
			print("WARNING: BOTTOM ELEMENTS REACHED +5K.","T =",np.amax(Ts[:,-2]),", t =",t,", i =",i)
		if ( not warnedEdge ) and ( np.amax(Ts[-2,:])>T_init+5 ) and ( "r=inf" not in radiationFaces ):
			warnedEdge=True
			print("WARNING: OUTER RADIUS ELEMENTS REACHED +5K.","T =",np.amax(Ts[-2,:]),", t =",t,", i =",i)

		if i%log_Tx==0 or i==nt-1:
			T_surfs.append([v for v in Ts[:,iPr]]) # why the list-comprehension? just using Ts[:,iPr] drops the row object (not a copy)
			ts_surfs.append(t)
		if i%log_Tx==0 or i==nt-1:
			fout.write(str(t)+","+",".join([ str(v) for v in Ts[:,iPr] ])+"\n")
		if i%log_Txy==0 or i==nt-1:
			fout2.write(str(t)+","+",".join([ str(v) for v in Ts.flat ])+"\n")
			fout4.write(str(t)+","+",".join([ str(v) for v in hs.flat ])+"\n")
			#np.save(folder+"/T_xyt/"+str(t)+".npy",Ts)
		if i%log_M==0 or i==nt-1:
			fout3.write(str(t)+","+",".join([ str(v) for v in melted.flat ])+"\n")
			#np.save(folder+"/M_xyt/"+str(t)+".npy",melted)
		#if i%(10*ith)==0:
		ps=int(t*1e12)
		if saveFrames and (ps>lastContourPS and (ps<35 or ps%10==0)):
			lastContourPS=ps

			#overplots=[]
			#for i,x in enumerate(xs):
			#	if i%10!=1:
			#		continue
			#	for j,y in enumerate(ys):
			#		if j%10!=1:
			#			continue
			#		Qx=-dUdx[i,j] ; Qy=-dUdy[i,j]
			#		overplots.append({"xs":[xs[i],xs

		#contour(Ts.T,xs*1e6,ys*1e9,xlabel="r (μm)",ylabel="z (nm)",zlabel="T (K)",title="",flip="y")#,filename=folder+"/CN2D_frames/"+str(int(t*1e12))+"ps.png",ylim=[0,200],xlim=[0,20],flip="y")


def readRunFile(filename):
	# REQUIRED ARGS, WE'LL SCOOP THEM FROM THE INPUT FILE
	global Lx,dx,Ly,dy,nCycles,waveform,Lt,rpu,rpr,Po,tp		
	# OPTIONAL ARGS, WE'LL DEFAULT THEM IN NOW
	global depositAt, measureAt, T_init, pumpShape, probeShape, saveFrames, duty, fitParams, fitMask, radiationOn, radiationFaces, meltingOn, convectionOn, convectionFaces, epsilon, fitstart, SSparam , plateauParam , absorption , f_epsilon , h_conv , customWaveform
	depositAt=0 ; measureAt=0 ; T_init=0 ; meltingOn=True ; radiationOn=True ; epsilon=0 ; fitstart=-np.inf ; plateauParam="h" ; convectionOn=True
	pumpShape="gaussian" ; probeShape="gaussian" ; absorption="epsilon" ; f_epsilon=False
	saveFrames=False ; duty=.5 ; fitParams=[] ; fitMask=[-np.inf,np.inf]
	# process the input file via exec. optional args above and their defaults will be overwritten if included in the input file
	lines=open(filename).readlines()
	exec("".join(lines),globals())

def saveRunGlobals(filename):
	with open(filename,'w') as f:
		for var,val in zip(["Cs","Kxs","Kys","T_melt","hfs","xs","ys","dx","dy","Ts","melted"],[Cs,Kxs,Kys,T_melt,hfs,xs,ys,dx,dy,Ts,melted]):
			f.write(var+"="+str(val.tolist())+"\n")
		for var,val in zip(["rpr","iPr","rpu","dt"],[rpr,iPr,rpu,dt]):
			f.write(var+"="+str(val)+"\n")

# sets up positions and properties, all EXCEPT for TBR. this is done at a later step, to allow for temperature-dependent conductivity, which would later overwrite our TBR updates to certain nodes' conductivity
def setupCKK(saveCKK=False):
	global xs,ys,dx,dy,nx,ny,xpdx

	# STEP 1, INTERPRET LISTS OF REGION SIZES (Lx,Ly) AND RESOLUTIONS (dx,dy) INTO LISTS OF VALUES (xs,ys)
	# e.g. "Lx=[5e-6,25e-6] ; dx=[.1e-6,.5e-6]" means a 5μm region at 0.1μm resolution, and a 25μm region at 0.5μm resolution
	xs=[ np.linspace(0,L,int(round(L/d))+1) for L,d in zip(Lx,dx) ] # linspace 0 to L for each "chunk"
	for i in range(1,len(xs)):		# stack the "chunks"
		xs[i]=xs[i][1:]+xs[i-1][-1] # this "chunk", sans first element, plus the last "chunk"s last value [0,1,2,3],[0,10,20,30] --> [13,23,33]
	xs=[ n for x in xs for n in x ] ; xs=np.asarray(xs,dtype=np.float32) # flatten the list-of-lists into one list of x values

	ys=[ np.linspace(0,L,int(round(L/d))+1) for L,d in zip(Ly,dy) ]
	for i in range(1,len(ys)):
		ys[i]=ys[i][1:]+ys[i-1][-1]
	ys=[ n for y in ys for n in y ] ; ys=np.asarray(ys,dtype=np.float32)

	nx=len(xs) ; ny=len(ys)

	print("nx,ny",nx,ny)

	dx=zeros(nx) ; dx[:-1]=xs[1:]-xs[:-1] ; dx[-1]=dx[-2] # last element for "dx" is 1 (large), allows len(xs) == len(dx)
	dy=zeros(ny) ; dy[:-1]=ys[1:]-ys[:-1] ; dy[-1]=dy[-2]
	xpdx=xs+dx

	# THESE ARE FOR GRADXY_3
	global volumes,A_walls,A_floors
	volumes=( np.pi*(xs[:,None]+dx[:,None])**2-np.pi*(xs[:,None])**2 )*dy[None,:]	# \`````|``|	V = [ π*r₁²-π*r₀² ] * Δz, where r₁=r₀+Δr₀
	A_walls=2*np.pi*(xs[:,None]+dx[:,None])*dy[None,:]				#  \   -  .'    c=2*π*r₁, A=c*Δz
	A_floors=( np.pi*(xs[:]+dx[:])**2-np.pi*(xs[:])**2 )				#   \.' .'
	A_floors=A_floors[:,None]**np.ones(len(ys),dtype=np.float32)[None,:]

	# STEP 2, SET UP ALL NxM MAPS:
	global Kxs,Kys,Cs,T_melt,hfs,propertyFuncs,TBRs,hasChanged#,T_effective,
	hasChanged={"Kx":True,"Ky":True}
	Kxs=zeros((nx,ny)) ; Kys=zeros((nx,ny)) ; Cs=zeros((nx,ny)) ; T_melt=zeros((nx,ny)) ; hfs=zeros((nx,ny)) ; propertyFuncs={} ; TBRs=[]
	depths=[ row[2] for row in tp[::2] ]
	Ky_funcs=[] ; Kx_funcs=[] # a list of [ locationMask,func] pairs which we'll plug in for Kx,Ky at each timestep
	for n in range(len(depths)):
		C,Ky,d,Kx,h,Tm=tp[n*2]	# each layer's thermal properties. thermal properties matrix is set up identically to TDTR_fitting
		d1=sum(depths[:n]) ; d2=sum(depths[:n+1]) # depth for beginning and end of this layer
		mask=zeros((nx,ny))		# use a mask to determine which elements belong to this layer
		mask[:,ys<=d2]=1 ; mask[:,ys<d1]=0 
		
		#Cs[mask==1]=C ; hfs[mask==1]=h ; T_melt[mask==1]=Tm # start with simple "unchanging" thermal props NOPE. this fails for K(T) files etc
		
		if Kx=="Kz":
			Kx=Ky
		def loadFunc(propNxM,val,name):		# either pass in a number for the material property, or a filename for T-dependent props
			if isinstance(val,str):			# filename passed? we'll create an interpolation function
				data=np.loadtxt(val)
				plot([data[:,0]],[data[:,1]],xlabel="T (K)",ylabel=name,filename=folder+"/"+name+"_v_T.png")
				f=interp1d(data[:,0],data[:,1]) # interpolation: interp1d(xs,ys) returns a callable function f(newxs) returning newys
				propertyFuncs[name]=[mask,f] 	# replaced old Ky_func and so on. dict by name stores mask of where the function applies to
				val=f(T_init)					# and even though we have a func, let's initialize to room-temperature properties
			if callable(val):					# Also possible to define a function in your input file! 
				propertyFuncs[name]=[mask,val]
				val=val(T_init)
			propNxM[mask==1]=val
			print("setupCKK >",n,name,val)
		loadFunc(Cs,C,"C")
		loadFunc(hfs,h,"h")
		loadFunc(T_melt,Tm,"Tm")
		loadFunc(Kxs,Kx,"Kx")
		loadFunc(Kys,Ky,"Ky")

		# record TBR values
		if n>0:
			i=np.argmin(np.absolute(ys-d1))-1
			TBRs.append([i,1/tp[n*2-1][0]])
	addTBR()

	# T_effective=hfs/Cs # (J/m³) / (J/m³/K) = K
	

	# STEP 3, CHECK OUR WORK
	#print("y\tC\tKy\tKx")
	#for i,(y,c,ky,kx) in enumerate(zip(ys,Cs,Kys,Kxs)):
	#	print(i,"\t",y,"\t",c,"\t",ky,"\t",kx)

def visualizeCKK():
	#iy=len(ys[ys<=2e-6]) ; ix=len(xs[xs<=2e-6])
	xlim=[0,2e-6] ; ylim=[max(0,np.mean(depositAt)-1e-6),np.mean(depositAt)+1e-6]
	overplot=[]
	for x in xs:
		overplot.append({"kind":"line","xs":[x,x],"ys":[min(ys),max(ys)],"linestyle":":","c":"r"})
	for y in ys:
		overplot.append({"kind":"line","xs":[min(xs),max(xs)],"ys":[y,y],"linestyle":":","c":"b"})
	
	overplot.append({"kind":"line","xs":[min(xs),max(xs)],"ys":[ys[iPr]+dy[iPr]/2,ys[iPr]+dy[iPr]/2],"linestyle":"-","c":"g"})
	overplot.append({"kind":"line","xs":[min(xs),max(xs)],"ys":[ys[iPu]+dy[iPu]/2,ys[iPu]+dy[iPu]/2],"linestyle":"--","c":"c"})
	overplot.append({"kind":"text","xs":np.zeros(len(ys)),"ys":ys+dy/2,"text":list(range(len(ys))),"va":"center"})

	Z,x,y=betterHeatContour(Kxs,xs,ys)
	contour(Z.T, x, y, heatOrContour="heat",title="Kxs", filename=folder+"/Kxs.png",xlim=xlim,ylim=ylim,overplot=overplot)
	Z,x,y=betterHeatContour(Kys,xs,ys)
	contour(Z.T, x, y, heatOrContour="heat",title="Kys", filename=folder+"/Kys.png",xlim=xlim,ylim=ylim,overplot=overplot)
	Z,x,y=betterHeatContour(Cs,xs,ys)
	contour(Z.T, x, y, heatOrContour="heat",title="Cs", filename=folder+"/Cs.png",xlim=xlim,ylim=ylim,overplot=overplot)
	#xi=0 ; xf=np.argmin(np.absolute(xs-2e-6))
	#yi=np.argmin(np.absolute(ys-max(0,depositAt-1e-6))) ; yf=np.argmin(np.absolute(ys-(depositAt+1e-6)))
	#print(xi,xf,yi,yf)
	#print(np.amax(Kxs[xi:xf,yi:yf]),np.amin(Kxs[xi:xf,yi:yf]))
	#contour(Kxs[xi:xf,yi:yf].T, xs[xi:xf], ys[yi:yf], heatOrContour="both",title="Kxs", filename=folder+"/Kxs.png")
	#contour(Kys[xi:xf,yi:yf].T, xs[xi:xf], ys[yi:yf], heatOrContour="both",title="Kys", filename=folder+"/Kys.png")
	#contour(Cs[xi:xf,yi:yf].T, xs[xi:xf], ys[yi:yf], heatOrContour="both",title="Cs", filename=folder+"/Cs.png")

#def preFE(): # these are used by gradXY_3, which is a finite-element (rather than finite-difference) code
#	global volumes,A_walls,A_floors
#	volumes=( np.pi*(xs[:,None]+dx[:,None])**2-np.pi*(xs[:,None])**2 )*dy[None,:]	# \`````|``|	V = [ π*r₁²-π*r₀² ] * Δz, where r₁=r₀+Δr₀
#	A_walls=2*np.pi*(xs[:,None]+dx[:,None])*dy[None,:]				#  \   -   /    c=2*π*r₁, A=c*Δz
#	A_floors=( np.pi*(xs[:]+dx[:])**2-np.pi*(xs[:])**2 )				#   \.'  .'
#	A_floors=A_floors[:,None]**np.ones(len(ys))[None,:]				#    \.-'

def betterHeatContour(Zs,xs,ys):
	Z=np.zeros((2*len(xs)-2,2*len(ys)-2)) ; x=[] ; y=[]
	for i in range(len(xs)-1):
		for j in range(len(ys)-1):
			Z[2*i,2*j]=Zs[i,j] ; Z[2*i+1,2*j]=Zs[i,j] ; Z[2*i,2*j+1]=Zs[i,j] ; Z[2*i+1,2*j+1]=Zs[i,j]
	for i in range(len(xs)-1):
		x.append(xs[i]+dx[i]*.01) ; x.append(xs[i+1]-dx[i]*.01)
	for j in range(len(ys)-1):
		y.append(ys[j]+dy[j]*.01) ; y.append(ys[j+1]-dy[j]*.01)
	return Z,np.asarray(x),np.asarray(y)

def addTBR():
	global Kys
	for n,R in TBRs: # TBRs should be a list of (layerIndex,TBR) pairs
		Reff=dy[n]/Kys[:,n]+R # L/K+1/G # [m]/[W/m/K]+1/[W/m^2/K] = m^2*K/W
		Kys[:,n]=dy[n]/Reff # [m]/[m^2*K/W] = W/m/K

def setupThermals(restartFrom=""): # Initialize empty matrices which we'll use for processing
	global S,Ts,hs,melted,dUdx,dUdy,Qx,Qy,delTdx,delTdy
	S=zeros((nx,ny))
	Ts=zeros((nx,ny))+T_init	# Temperatures are initialized to T_init. all others are zeros
	hs=zeros((nx,ny))
	melted=zeros((nx,ny))
	dUdx=zeros((nx,ny)) ; dUdy=zeros((nx,ny))
	Qx=zeros((nx,ny)) ; Qy=zeros((nx,ny))
	delTdx=zeros((nx,ny)) ; delTdy=zeros((nx,ny))
	if len(restartFrom)>0:
		name=restartFrom
		data=np.loadtxt("outputs/"+name+"/T_xyt.out",delimiter=",")
		Ts+=data[-1,1:].reshape((nx,ny))
		data=np.loadtxt("outputs/"+name+"/h_xyt.out",delimiter=",")
		hs+=data[-1,1:].reshape((nx,ny))
		if os.path.exists("outputs/"+name+"/M_xyt.out"):
			data=np.loadtxt("outputs/"+name+"/M_xyt.out",delimiter=",")
			melted+=data[-1,1:].reshape((nx,ny))

# INTUITIVE EXPLANATION FOR VON NEUMANN STABILITY: 
# at any given timestep, we're effectively calculating (whether we calculate it directly or not) how much energy (Q) exits a given node and enters into another node, summing over each node's neighbor nodes, then we're applying a temperature change (ΔT) based on this energy change.
# But what happens if the ΔT we calculate at a given timestep is too large? this can cause instability: T₁=100, T₂=101 --> calculate Q based on a temperature difference between nodes of 1 --> node 1 should gain heat and node 2 should lose heat --> e.g. ΔT₁=+2 and ΔT₂=-2 --> T₁=102, T₂=99 --> next steps calculated Q is going to be larger, since new temperature difference between nodes is 4!
# So what parameters control this?
# Fourier's Law: Q = - K dT/dx --> implies Q ∝ K (T₁-T₂) / (x₁-x₂), and a high K or small Δx will lead to a large Q
# heat equation: C dT/dt = Q --> ΔT = Q / C / V * dt and a small C or tiny volume (comes from Δx) will lead to a large ΔT
def checkVNS(): # TODO this is inconsistent with gradXY_3. gradXY_3 uses mean K and dx,dy between two elements. technically we should use those for VNS
	# Von Neumann stability factor must be < 0.25 for FD (0.5 for 1D, but for 2D, we have T_new+=K/C*d²T/dx² added *twice*!
	global dt
	#vnsfx=Kxs/Cs*dt/min(dx)**2 ; vnsfy=Kys/Cs*dt/dy**2
	#vnsf_max=max(np.amax(vnsfx),np.amax(vnsfy))
	print(np.amin(Cs),np.amin(dx),np.amin(dy))
	vnsfX=Kxs[:,:]/Cs[:,:]*dt/dx[:,None]**2 ; vnsfY=Kys[:,:]/Cs[:,:]*dt/dy[None,:]**2
	vnsf=np.amax( np.maximum(vnsfX,vnsfY) )
	print("Von Neumann stability factor:",vnsf) 
	if vnsf > 1/6 :
		old_dt=dt
		dtsX=Cs[:,:]*dx[:,None]**2/Kxs[:,:] # (J m⁻³ K⁻¹) (m²) (K m s J⁻¹)
		dtsY=Cs[:,:]*dy[None,:]**2/Kys[:,:]
		dts=np.minimum(dtsX,dtsY)
		#dt=min(np.amin(Cs*min(dx)**2/Kxs),np.amin(Cs*dy**2/Kys))*1/6*.9999 # sometimes, due to float precision, this math gives you a number technically above 1/6th, hence the *0.9999
		dt=np.amin(dts)/6*.9999
		i,j=np.where(dts==np.amin(dts))
		i=i[0] ; j=j[0]
		print("UPDATING dt:",old_dt,"-->",dt, "(",i,j,")")
		i,j=np.where(dtsX==np.amin(dtsX)) ; i=i[0] ; j=j[0]
		print("(dominant cell x:",i,j,"dx",dx[i],"K",Kxs[i,j],"C",Cs[i,j],"dt",dtsX[i,j]/6,")")
		i,j=np.where(dtsY==np.amin(dtsY)) ; i=i[0] ; j=j[0]
		print("(dominant cell y:",i,j,"dy",dy[j],"K",Kys[i,j],"C",Cs[i,j],"dt",dtsY[i,j]/6,")")
		checkVNS()

def gauss(xs,center,w):
	return 1/(2*w)/np.sqrt(2*np.pi)*np.exp(-2*(xs-center)**2/w**2)

#fm=1000 ; duty=.3 ; nCycles=10
def waveformFunc(waveform):
	from scipy.interpolate import interp1d
	global Ifunc
	#Lt=1/fm					# 1 kHz --> 1 ms cycle duration
	if waveform=="CW":
		def Ifunc(t):
			if isinstance(t,(int,float)):
				return 1
			else:
				return np.ones(len(t))
	if waveform=="square":	# if given numpy array, or float, we can do stuff like "if t%Lt<t1" and so on, but interp1d function handles both
		ts=[0] ; Is=[0]
		for i in range(nCycles+1):
			ts.append(.05*Lt+Lt*i) ; Is.append(0)			# square wave at 50% duty cycle: rise at .05 ms, fall .5ms after that
			ts.append(.05*Lt+Lt*i+Lt/1e6) ; Is.append(1/duty)	# square wave, 50% duty cycle (twice the intensity when on)
			ts.append(.05*Lt+Lt*duty+Lt*i) ; Is.append(1/duty)
			ts.append(.05*Lt+Lt*duty+Lt*i+Lt/1e6) ; Is.append(0)
		return interp1d(ts,Is)
	if waveform=="sine":
		def Ifunc(t):
			return -np.cos(np.pi*2*t/Lt)+1 # sinusoid, starting at 0
	if waveform=="triangle":
		ts=[0] ; Is=[0]
		for i in range(nCycles):
			ts.append(Lt*duty+Lt*i) ; Is.append(2)
			ts.append(Lt*(i+1)) ; Is.append(0)
		return interp1d(ts,Is)
	if waveform=="gauss":
		# What happens when a large gaussian-profile beam is chopped? the "rise" and "fall" of beam intensity are the integral of the gaussian, ie, an error-function (scipy.special.erf). What if the beam is SO big as to never be fully-blocked by the blades of the chopper? some of the "previous" opening's light spills through. simply "stitching together" erfs is not sufficient. we need to actually sum them. 
		# Σₙ ∫ F(t,n) dt =  ∫ Σₙ F(t,n) dt where F(t,n) is Gaussian(t-(n+r)*L) for the rise and -Gaussian(t-(n+f)*L) for the fall
		# We can simply sum over erfs up and down. summing over -∞ to ∞ means gauss-tails are allowed to overlap
		# scipy.special.erf has a width of √2/2 and is centered about zero. we may wish to adjust width (divide ts by actual width) and center position (subtract offset). to test width, simply generate any waveform here (e.g. /outputs/Al2O3_SQWvalidation2/It.png) and repeat with TDTR_fitting.py (gui.py > experiment = PWA, set "sq. width %") and overlay outputs in GIMP. 

		from scipy.interpolate import interp1d
		sys.path.insert(1,os.path.join(os.path.dirname(__file__),"../TDTR_fitting"))
		from TDTR_fitting import pumpWaveform,setVar
		setVar("waveformPWA","square-gauss")
		ts_interp=np.linspace(0,Lt,10000) ; Is_interp=pumpWaveform(ts_interp,1/Lt,squarewidth*100,duty*100)
		f_interp=interp1d(ts_interp,Is_interp)
		def Ifunc(t):
			return f_interp((t-Lt/4)%Lt)

			
		#from scipy.special import erf
		#t1=Lt/4 ; t2=t1+Lt*duty
		#def Ifunc(t):
		#	upErfs=np.sum( [ erf((t-(t1+Lt*n))/(Lt*squarewidth*np.sqrt(2)/2)) for n in range(-2,nCycles+2) ],axis=0)
		#	dnErfs=np.sum( [ -erf((t-(t2+Lt*n))/(Lt*squarewidth*np.sqrt(2)/2)) for n in range(-2,nCycles+2) ],axis=0)
		#	return (upErfs+dnErfs)/duty/2
	if waveform=="pulse":
		#sLt=6e-9 # 6ns for time-delayed pulse-pulse
		def Ifunc(t):
			gausses=[ gauss(t,center=10e-12+Lt*n,w=400e-15)/fm for n in range(nCycles) ]
			return np.sum(gausses,axis=0)
			return gauss(t,center=10e-12,w=400e-15)/fm
	if waveform=="custom":
		xs,ys=np.asarray(customWaveform).T # [[t1,P1],[t2,P2],[t3,P3]...]
		Ifunc=interp1d(xs,ys/Po)
	return Ifunc	

# SIZE OF Lt,It,ts GLOBALS CAN BE NUTS. ALSO, C(T) AND K(T) MIGHT MEAN STABILITY dt CHANGES. SO WE MIGHT WANT VARIABLE-dt. 
# original strategy : create linspace timesteps array and intensities array
# alternate strategy : create interpolation function based on arrays
# best strategy(?) : just make the function from the get-go (gauss, square, and only waveform file needs interpolation function)
def setupIntensities():
	# ( as of version 0.49, we no longer create an (enormous) array of timesteps and laser intensities. instead, we create a *function* for intensities based on a time points, and we calculate time based on index*dt )
	global nt,Lt,Itf,Sx,iPu,iPr,dt,probeweight,log_Tx,log_Txy,log_M #,ts_data,P_data,M_data 
	# STEP 1, SET UP LASER INTENSITY VS TIME
	if waveform in ["CW","square","sine","triangle","gauss","pulse","custom"]: # FUNCTION-DEFINED WAVEFORM, I(t)=P*F(t)
		Lt=1/fm
		if waveform=="pulse":
			Lt=5000e-12 # 6ns for time-delayed pulse-pulse
		nPerCyc=int(Lt/dt) ; dt=Lt/nPerCyc
		nt=nPerCyc*nCycles+2 # why plus 2? "for i in range(nt): t=i*dt" --> i=0 means t=0. nt*dt=Lt, but we never hit nt
		log_Tx=max(int(nt/10000),1) ; log_Txy=log_Tx*10 ; log_M=log_Tx*10 # Txy and Mxy files will be bigger, so log 10x less frequently
		print("nt,Lt,dt,nPerCyc,Lt2,log_Tx",nt,Lt,dt,nPerCyc,nt*dt,log_Tx)
		#nt=int(Lt/dt)+1 ; dt=Lt/(nt-1) # "shake" to make sure num-timesteps is an integer. note timestep -1 should be the start of the next cycle
		#ts=np.linspace(0,nt*dt*nCycles,int(nt*nCycles)+1,endpoint=True,dtype=np.float32) ; dt=ts[1]-ts[0] # endpoint=True means our last timestep is *at* N*L, so the last timestep for this run can be picked up as timestep 0 for a followup run
		Ifunc=waveformFunc(waveform)

		def Itf(t):
			if absorption=="epsilon":
				return Ifunc(t)*Po*epsilon # TODO if epsilon is a function (of temperature), then this won't work
			else:
				return Ifunc(t)*Po*absorption

	# CHECK OUR WORK
	print(nt)
	tsp=np.linspace(0,Lt*nCycles,100000) ; Itp=Itf(tsp)
	#tsp=ts[::int(nt/1000)] ; Itp=It[::int(nt/1000)] # don't plot every single datapoint, that's ridiculous. these smaller datasets are used instead
	e=np.log(Lt*nCycles)/np.log(10) ; e*=-1 ; e=max(-1,e) ; e=int(e/3+1) # e.g. 8e-8s duration? e=-8 ; 8 ; 8 ; 3. or 10s duration? 2 ; -2 ; -1; 0
	sct=[1,1e3,1e6,1e9,1e12][e] ; tunit=["s","ms","μs","ns","ps"][e] # determine "order of magnitude" of dataset
	print(tsp,Lt,nCycles,Itp,len(tsp),len(Itp))
	plot([tsp*sct],[Itp],xlabel=tunit,ylabel="P (W)",yltitle=str(np.trapezoid(Itp,x=tsp)/Lt/nCycles),markers=['-'],filename=folder+"/It.png")
	
	if waveform=="gauss":
		sys.path.insert(1,os.path.join(os.path.dirname(__file__),"../TDTR_fitting"))
		from TDTR_fitting import pumpWaveform,setVar
		setVar("waveformPWA","square-gauss")
		It_a=pumpWaveform(tsp,fm,squarewidth*100,duty*100) ; It_a*=np.amax(Itp)/np.amax(It_a)
		plot([(tsp-Lt/4)*sct,tsp*sct],[Itp,It_a],xlabel=tunit,ylabel="P (W)",yltitle=str(np.trapezoid(Itp,x=tsp)/Lt/nCycles),markers=['-','-'],filename=folder+"/It2.png") # PROVES THAT FD3D.py's DEFINITION AND TDTR_fitting.py's DEFINITION OF SQUARE WIDTH ARE THE SAME (SCALED BY 100. TDTR_fitting.py's IS AS A PERCENT, FD3D.py's IS FRACTIONAL. SAME FOR DUTY CYCLE)

	#data=np.zeros((len(tsp),2)) ; data[:,0]=tsp ; data[:,1]=Itp ; np.savetxt(folder+"/It.csv",data,delimiter=';')

	# STEP 2, SET UP SPATIAL INTENSITY DISTRIBUTION
	if pumpShape=="gaussian":
		# Gaussian Pump Intensity = 2*A/π/rₚ² * exp( -2 r² / rₚ² ) Cahill RSI 83.104901 Eq 5
		Sx=2/np.pi/rpu**2*np.exp(-2*xs**2/rpu**2) # UNITS: W/m²
	if probeShape=="gaussian":
		probeweight=2/np.pi/rpr**2*np.exp(-2*xs**2/rpr**2)
	if pumpShape=="tophat":
		Sx=zeros(len(xs)) ; ix=np.argmin(np.absolute(xs-rpu))
		Sx[:ix]=1/np.pi/rpu**2
		remainder=np.trapezoid(Sx*xs,dx=dx[:-1])*2*np.pi # NOTE: just raw scaling Sx by the remainder is bad, since it gives us discretized "jumps"
		Sx[ix]=(1-remainder)/(xs[ix]*dx[ix]*np.pi*2) # when we, for example, fit for spot size! 
	if probeShape=="tophat":
		probeweight=zeros(len(xs)) ; ix=np.argmin(np.absolute(xs-rpr))
		probeweight[:ix]=1/np.pi/rpr**2
		remainder=np.trapezoid(probeweight*xs,dx=dx[:-1])*2*np.pi
		probeweight[ix]=(1-remainder)/(xs[ix]*dx[ix]*np.pi*2)
	plot([xs,xs],[Sx,probeweight],xlabel="x (m)",ylabel="I(x) (-)",labels=["pump="+str(rpu),"probe="+str(rpr)],filename=folder+"/Ix.png",xlim=[0,max(rpu,rpr)*2])

	# CHECK OUR WORK
	print("∫ ∫ Pump(r,θ)*r dr dθ",np.trapezoid(Sx*xs,dx=dx[:-1])*2*np.pi)
	print("∫ ∫ Probe(r,θ)*r dr dθ",np.trapezoid(probeweight*xs,dx=dx[:-1])*2*np.pi)
	print("∫ It(t) dt",np.trapezoid(Itp,x=tsp)*fm/nCycles,"W") # one cycle is on fm-th of a second. we may be summing over multiple cycles

	# FOR NON-SURFACE HEATING/PROBING, FIND INDEX OF NODE
	if isinstance(depositAt,list):
		mask=np.ones(len(ys))
		mask[ys<depositAt[0]]=0 ; mask[ys>depositAt[1]]=0
		iPu=np.where(mask==1)[0]
		def Itf(t):
			return Ifunc(t)*Po/len(iPu)
		#It/=len(iPu)
	else:
		iPu=[ np.argmin(np.absolute(ys-depositAt)) ]
	if isinstance(measureAt,list):
		iPr=[ np.argmin(np.absolute(ys-ma)) for ma in measureAt ]
	else:
		iPr=np.argmin(np.absolute(ys-measureAt))
	print("heat will be deposited/measured at index",iPu,"/",iPr)

Slog=[] ; Tlog=[] ; propertyFuncs={}
# TEMPERATURE-DEPENDENT PROPERTIES, SPEED COMMENTS: see the inputs/AlSi_CKT.txt run. if we add a "continue" for the t-props loop (and comment out addTBR), it'll take 15 hours to run (because of bonkers-low C and bonkers-high K). with T-dependent, it'll take 75 hours to run.
# do we REALLY need to update properties every single iteration? what if T only changed by .01K, properties don't *really* change that much typically, so let's skip the property-updating
Ts_lastupdate=[]
def updateSKG(it):
	global Ts_lastupdate
	if it==0:
		Ts_lastupdate=zeros((nx,ny))+Ts

	global S,Kxs,Kys,Cs,hasChanged
	# UPDATE SOURCE TERM # Sx is 1/m², It is (-), P is J/s, dt is s
	S*=0
	#if isinstance(iPu,list):
	for i in iPu:
		S[:,i]=Sx*Itf(it*dt)*dt # $Sx*It[it]*dt # intensity in time x intensity in space

	# TODO PROBLEM: we currently say, if Kys have been updated, readd TBR. BUT, what if the mask says we didn't update the Ky near the interface? readding TBR means we just drop TBR through the floor! maybe we should update "TBRs" dict and get rid of the indices that aren't inside a Ky mask, so they don't end up getting repeatedly added?

	# UPDATE T-DEPENDENT PROPS
	if len(propertyFuncs)>0 and np.amax(np.absolute(Ts-Ts_lastupdate))>.1: # ONLY DO SO IF ANY GIVE NODE'S TEMPERATURE HAS CHANGED BY MORE THAN 0.1K
		#print("updateSKG: step "+str(it)+", Temperature has changed sufficiently, updating "+",".join(propertyFuncs.keys()))
		for array,name in zip([Kxs,Kys,Cs],["Kx","Ky","C"]):
			if name in propertyFuncs.keys():	# propertyFuncs[nameOfProperty]=[maskWhereTheFunctionApplies,scipyInterpolationFunction]
				mask,fun=propertyFuncs[name]
				#print(name,mask,fun,fun(Ts[0,0]))
				array[mask==1]=fun(Ts[mask==1])
				hasChanged[name]=True
		# UPDATE Ky BASED ON TBR, only if we just updated it above
		if "Ky" in propertyFuncs.keys():
			addTBR()
		Ts_lastupdate*=0 ; Ts_lastupdate+=Ts

	if it%log_Txy==0:
		Slog.append([ v for v in S[:,0]])
		Tlog.append([ v for v in Ts[:,0]])

# considerations for different gradXY functions: (note: only gradXY_2 has been validated against TDTR curves (see outputs/Au-hBN/testing.py)
# Node 1 has conductivity of 100 W/m/K, node 2 is 1 W/m/K. if you base Q_1to2 on node 1's K and Q2from1 on node 2's K, you destroy heat! need to calculate mean of sorts. "correct" is to average resistivities (not conductivities). (e.g. L/K: 10 nm / 100 W/m/K = 1e-10 m2 K / W and 10 nm / 1 W/m/K or 1e-8 m2 K / W. net R across these two nodes: 1.01e-8, whereas averaging K to 50.5 W/m/K would have found a net resistivity of 3.9e-10)
# def gradXY_0(): # DEPRECATED. SEE old/uDSC-v0.46.py
# def gradXY_1(): # DEPRECATED. SEE old/uDSC-v0.46.py
# def gradXY_3(): # DEPRECATED. SEE old/uDSC-v0.46.py

hasChanged={"Kx":True,"Ky":True}
def gradXY_2():
	global hasChanged,Ky_mean,Kx_mean
	if hasChanged["Kx"]:
		#print("gradXY_2: Kx has changed, updating Rx")
		Rx=dx[:,None]/Kxs[:,:] ; Rx_mean=(Rx[:-1,:]+Rx[1:,:])/2 ; dx_mean=(dx[:-1]+dx[1:])/2 ; Kx_mean=dx_mean[:,None]/Rx_mean
	if hasChanged["Ky"]:
		#print("gradXY_2: Ky has changed, updating Ry")
		Ry=dy[None,:]/Kys[:,:] ; Ry_mean=(Ry[:,:-1]+Ry[:,1:])/2 ; dy_mean=(dy[:-1]+dy[1:])/2 ; Ky_mean=dy_mean[None,:]/Ry_mean

	hasChanged["Kx"]=False ; hasChanged["Ky"]=False

	global Ts,dUdx,dUdy#,S,extraE
	global delTdx,delTdy,S

	# LINEAR C*dT/dt = K*(d²T/dx²)
	# RADIAL C*dT/dt=1/r*d/dr(r*Kr*dT/dr) or Kr*(1/r*dT/dr+d²T/dr²) (one additiinal Kr*1/r*dT/dr term)

	Ts[:,:]+=S[:,:]/Cs[:,:]/dy[None,:]

	dUdx[1:,:]=(Ts[1:,:]-Ts[:-1,:])/dx[:-1,None] # slope between "here" and "next" nodes. element 0 is zero, 
	dUdy[:,1:]=(Ts[:,1:]-Ts[:,:-1])/dy[None,:-1] # (insulated BC), and element 1 is slope across nodes 0-1

	#Etot=np.sum(Cs[:,:]*Ts[:,:]*volumes[:,:]) # J/m³/K
	Ts[:,1:] -=1/Cs[:,1:] *dt*( Ky_mean[:,:] * dUdy[:,1:]  ) / dy[None,1:] # "All heat leaving 'this' element into the previous one"
	Ts[:,:-1]+=1/Cs[:,:-1]*dt*( Ky_mean[:,:] * dUdy[:,1:] ) / dy[None,:-1] # "All heat entering 'this' element from the next one"


	Ts[1:,:] -=1/Cs[1:,:] *dt*( Kx_mean[:,:] * dUdx[1:,:]  ) / dx[1:,None] #+ \
		#1/Cs[1:,:]*dt*( Kx_mean[:,:] * dUdx[1:,:] ) / (xs[1:,None]+dx[1:,None]/2)# "All heat leaving 'this' element into the previous one"
	Ts[:-1,:]+=1/Cs[:-1,:]*dt*( Kx_mean[:,:] * dUdx[1:,:] ) / dx[:-1,None] + \
		1/Cs[:-1,:]*dt*( Kx_mean[:,:] * dUdx[1:,:] ) / (xs[:-1,None]+dx[:-1,None]) # "All heat entering 'this' element from the next one"
	# WHY IS FIRST RADIAL EQUATION'S SECOND HALF COMMENTED OUT??? 1/r term comes from a "growing volume" with radius, where circumference scales proportionally with r, which means the volume of the next node vs this node is also scaled with r. in other words, this node loses heat based on the slope here, but the next one gains some lesser amount of heat because it is spread across more volume. 
	# another way to think about it: we could also define Qrad=Kx*dUdx (Q=-k*dT/dx), and ΔT=Q/C*
	# I ACTUALLY DON'T THINK THAT'S RIGHT. "this element loses more temperature because it's smaller" and "that element gains less because it is bigger" are both true. this says both should have it. also also the "size" of the element isn't x+dx, it's x+dx/2. (so yeah, if you "double" one by using x+dx, then doing it for both is "too much"

	# same math as above, but performing a single action at a time, which is somehow faster (see References/performance.txt)
#	dUdx[1:,:]=(Ts[1:,:]-Ts[:-1,:]); dUdx[1:,:]/=dx[:-1,None]
#	dUdy[:,1:]=(Ts[:,1:]-Ts[:,:-1]); dUdy[:,1:]/=dy[None,:-1]
#	delTdx*=0 ; delTdy*=0 ; S/=dt ; dUdy[:,1:]*=Ky_mean[:,:] ; dUdx[1:,:]*=Kx_mean[:,:]
#	delTdy+=S
#	delTdy[:,1:] -=dUdy[:,1:]
#	delTdy[:,:-1]+=dUdy[:,1:]
#	delTdx[1:,:] -=dUdx[1:,:]
#	delTdx[:-1,:]+=dUdx[1:,:]
#	delTdy/=dy[None,:]
#	delTdx/=dx[:,None]
#	delTdy+=delTdx
#	dUdx[1:,:] /= xpdx[:-1,None]
#	delTdy[:-1,:]+=dUdx[1:,:]# / xpdx[:-1,None]
#	delTdy*=dt ; delTdy/=Cs
#	Ts+=delTdy

	# WHY IS FIRST RADIAL EQUATION'S SECOND HALF COMMENTED OUT??? 1/r term comes from a "growing volume" with radius, where circumference scales proportionally with r, which means the volume of the next node vs this node is also scaled with r. in other words, this node loses heat based on the slope here, but the next one gains some lesser amount of heat because it is spread across more volume. 
	# another way to think about it: we could also define Qrad=Kx*dUdx (Q=-k*dT/dx), and ΔT=Q/C*

########################## if each position (xs) is defined as the "inner edge"
#         /''-.			 #  of each radial element, the volume of an element is 
#        /      '.		 # thus [ π*(r+dr)²-π*r² ]* dz, inner wall surface area 
#       /.   Q₂₃  '.	 # is 2*π*r*dz, outer wall surface area 2*π*(r+dr)*dz,
#      /   '/       .	 # floor surface area π*(r+dr)²-π*r². Q=-k*dT/dx still
#     /.   / '.  T₃  \	 # applies. We should define the temperature gradient as
#    /  \  T₂  \      .	 # being from the centers of each element, and Q across
#   / T₁ \      .      . # wall/roof/floor. thus: dT₁₂/dx = (T₂-T₁)/(½Δx₁+½Δx₂)
#  /_____|______|______| # Consider "hot center" case (negative dT/dr), element
#  x     x      x      x # i loses Qᵢ at rᵢ+drᵢ, and gains Qᵢ₋₁ at rᵢ. radial
#    dx     dx     dx	 # heat equation has extra term: even if Qₒᵤₜ₁=Qᵢₙ₂,
########################## but V₁ ≠ V₂, so even with uniform Δx Δz, it's okay
extraE=0
def gradXY_3():
	global hasChanged,Ky_mean,Kx_mean
	if hasChanged["Kx"]:
		Rx=dx[:,None]/Kxs[:,:] ; Rx_mean=(Rx[:-1,:]+Rx[1:,:])/2 ; dx_mean=(dx[:-1]+dx[1:])/2 ; Kx_mean=dx_mean[:,None]/Rx_mean
	if hasChanged["Ky"]:
		Ry=dy[None,:]/Kys[:,:] ; Ry_mean=(Ry[:,:-1]+Ry[:,1:])/2 ; dy_mean=(dy[:-1]+dy[1:])/2 ; Ky_mean=dy_mean[None,:]/Ry_mean
	hasChanged["Kx"]=False ; hasChanged["Ky"]=False
	
	global Ts,dUdx,dUdy,Qx,Qy					#    /'-.	Let's define a radial node as the inner edge of an element. The
	#print("PRE gradXY_3: Tmax, Tmin:",np.amax(Ts),np.amin(Ts))
	Ts[:,:]+=S[:,:]/Cs[:,:]/dy[None,:]				#   /'-.  '.	volume of the element is [ π*(r+dr)²-π*r² ]* dz. We should 
#	Etot=np.sum(Cs[:,:]*Ts[:,:]*volumes[:,:]) # J/m³/K		#  /.   '.  '	define the temperature gradent as from centers of elements, 
	dUdx[:-1,:]=(Ts[1:,:]-Ts[:-1,:])/(dx[1:,None]/2+dx[:-1,None]/2)	# /  \    -  '	(T₁-T₀)/(Δr₀/2+Δr₁/2). Q=-k*dT/dx still applies, but we'll count
	dUdy[:,:-1]=(Ts[:,1:]-Ts[:,:-1])/(dy[None,1:]/2+dy[None,:-1]/2)	#/____|___.__|	this as applying across the wall. consider "hot center" case 
	Qx[:-1,:]=Kx_mean[:,:]*dUdx[:-1,:]*A_walls[:-1,:]		#    r Δr	(negative dT/dr), element i loses Qᵢ at rᵢ+drᵢ, and gains Qᵢ₋₁ 
	Qy[:,:-1]=Ky_mean[:,:]*dUdy[:,:-1]*A_floors[:,:-1]		#		at rᵢ. 

	#dh
	dh=Qx[:-1,:]*dt/volumes[:-1,:]
	Ts[:-1,:] += dh/Cs[:-1,:] ; hs[:-1,:] += dh	# heat escaping to next 	unit checks: Q=[W/m/K]*[K/m]*[m²]=W
	dh=Qx[:-1,:] *dt/volumes[1:,:]
	Ts[1:,:] -= dh/Cs[1:,:] ; hs[1:,:] -= dh	# heat gained from previous		    ΔT=Q/C/V*dt [J/s]*[m³*K/J]*[1/m³]*[s]
	dh=Qy[:,:-1]*dt/volumes[:,:-1]
	Ts[:,:-1] += dh/Cs[:,:-1] ; hs[:,:-1] += dh	# heat escaping to next	(and notice that volumes/A_floors=dy. meaning the y-direction
	dh=Qy[:,:-1]*dt/volumes[:,1:]
	Ts[:,1:] -= dh/Cs[:,1:] ; hs[:,1:] -= dh	# heat gained from previous	equations here are identical to that seen in other gradXY funcs)
#	Etot2=np.sum(Cs[:,:]*Ts[:,:]*volumes[:,:]) # J/m³/K
#	global extraE
#	extraE+=(Etot2-Etot)
	
#	if abs(extraE)>1e-13:
#		#print("FIX: extraE",extraE," vs Etot2",Etot2,", scale by ",(Etot2-extraE)/Etot2)
#		Ts*=(Etot2-extraE)/Etot2
#		Etot3=np.sum(Cs[:,:]*Ts[:,:]*volumes[:,:]) # J/m³/K
#		extraE+=(Etot3-Etot2)
#		#print("new extraE",extraE)
	#print("POST gradXY_3: Tmax, Tmin:",np.amax(Ts),np.amin(Ts))

MELTDAMPING=0 ; MTOL=0

maxTeff=np.nan ; maxh=np.nan ; above=None ; below=None
from scipy.special import erf
from scipy.interpolate import interp1d
erfx=np.linspace(-2,2,100) ; erfy=erf(erfx)
erfy-=np.amin(erfy) ; erfy/=np.amax(erfy) ; erfx/=2 #; erfx+=2 ; erfx/=4
#plot([erfy],[erfx],xlabel="melt",ylabel="Tm")
erfxy=interp1d(erfx,erfy) ; erfyx=interp1d(erfy,erfx)

meltHasPrinted=False
def melt():
	global meltHasPrinted
	if MELTDAMPING==0:
		if not meltHasPrinted:
			print("running meltInner, no scaling, MELTDAMPING==0")
		meltInner()
	else:
		if not meltHasPrinted:
			print("running meltInner, 10x , 1/10th scaling, MELTDAMPING=",MELTDAMPING)
		for n in range(10):
			meltInner(0.1)
	meltHasPrinted=True

def meltInner(scaling=1):
	global meltingOn,Ts,melted,T_melt,maxTeff,maxh,above,below
	if np.amax(hfs)==0 and np.amax(T_melt)==0:
		print("FIRST TIMESTEP, MELTING PARAMETERS ARE ZERO, TURNING MELTING OFF")
		meltingOn=False
		return

	if np.isnan(maxh):
		maxh=np.amax(hfs) ; above=np.zeros(Ts.shape,dtype=int) ; below=np.zeros(Ts.shape,dtype=int)

	# PREVIOUSLY:   .	where gradXY drives T above the abrupt		     |\  how do i (efficiently) find	Considering the edges    .--'
	#              ..	T_melt, we use that T_overage and			     ^ \  the TRUE intersection 		where T v h is      .--'
	#             . . 	T_effective. T_eff is calculated from C/hf, 	 |  \  point? what we currently		steep, getting  .-'   h from 
	#            .  . 	= hf/C	and subtract T_overage (up to T_eff)	 |   \  do is subtract dT based		dT and C    .-'   means you
	# T         .   .   and track melt state as			    | /			 |    V  on starting point 			may      .'   end up farther
	#          .    .    /	m += T_overage/T_effective	    |/ 	      ^	 ^     \  and increment m    /		 |\   .'   from the curve
	#         .|    .   /		  |\   |\                  .'  (1,1) |	 |      \  based on C       /		 | \ /   than where you
	#        . |    .  /		  | \  | \              .-' |        |	 |       \  and dT but    .'		 |  /   started! this leads
	#       .  |    . /			  |  \ |  \        .--'     |	     |			  V  that     .-'  will		 | /  \  to instability. how
	#       ___v_____/ _ T_melt	  |   \|   v .---' ^  |     | 			 ^         \     .--'    be			 |/    x  do we fix this? 
	#  C__ /    hf				  | .  v.--'        \ |     |			 |         .---'      slightly		 /         need a better way
	#  |  /						  | .-'              \|     | 			 |    .--'   \  inaccurate and 		/  to calculate new m and T. 
	#  | /  dT added m, so   (0,0).'________________________| (1,0)	 	 |.-'         V  could cause		  moving by dT/10 ten times,
	#  |/  we subtract Teff		 /				 						.'-->----->-----  	instability?	works, but takes forever. 
	#  /						/ For non-abrupt, we can do the		   /  phony point is okay as approx	
	# /          same h,	except we need an interolation function	  / for small MELTDAMPING but idk.		
	# 		and track melt state. the bounds of the triangle	  	also, the finding needs to be		
	#		containing the erf are 0-1 in both T and h.	 		efficient so we can do all x,y elements		

	above*=0 ; below*=0
	#above=np.zeros(Ts.shape,dtype=int) ; below=np.zeros(Ts.shape,dtype=int)
	if MELTDAMPING!=0:
		if not meltHasPrinted:
			print("USING ERF")
		Tms=T_melt+erfyx(melted)*MELTDAMPING
	else:
		if not meltHasPrinted:
			print("USING TMELT, NO ERF")
		Tms=T_melt

	above[Ts>Tms+MTOL]=1 ; below[Ts<Tms-MTOL]=1
	above[hfs==0]=0 ; below[hfs==0]=0
	above[melted==1]=0 ; below[melted==0]=0

	#if len(np.where(above==1)[0])==0 and len(np.where(below==1)[0])==0:
	if np.count_nonzero(above==1)==0 and np.count_nonzero(below==1)==0:
	#if len(np.bincount(above.flat))==1 and len(np.bincount(below.flat))==1:
	#if len(set(above.flat))==1 and len(set(below.flat))==1:
	#if np.sum(above)==0 and np.sum(below)==0:
		return

	delTavailable=(1-melted)*(hfs/Cs)
	T_over=Ts-Tms ; T_over[above!=1]=0
	dT=np.minimum(delTavailable,T_over)*scaling
	melted[above==1]+=dT[above==1]/(hfs[above==1]/Cs[above==1])
	Ts[above==1]-=dT[above==1]

	delTavailable=(melted)*(hfs/Cs) #T_effective # 100% melted can release full T_effective this time (instead of 0% absorb full T_effective)
	T_under=Tms-Ts ; T_under[below!=1]=0
	dT=np.minimum(delTavailable,T_under)*scaling # partial-resolidification (now Tnew will be below T_melt)
	#delTavailable[Ts>=T_melt]=0 # this time, suppress points not-yet-reached-resolidify-temp
	melted[below==1]-=dT[below==1]/(hfs[below==1]/Cs[below==1])#T_effective[hfs>0] # this time, melted percent is decremented
	Ts[below==1]+=dT[below==1] # and T is added (heat released)

	melted[melted<0]=0 ; melted[melted>1]=1

	# PREVIOUSLY: ABRUPT CHANGES TO MELT STATE
	# Suppose T_effective=50, T_melt=100.
	# 1) ignore points that haven't reached T_melt
	# 2) For an arbitrary fully-unmelted point, 50K is consumable. 
	# 3) Or, consider a point 10% of the way between "solid" and "melted", melted=0.1. it won't consume full 50K! only 45K
	# 4) Or consider a point which wouldn't be heated the full amount this timestep (e.g. Tnew=140). it also won't consume the full 50K (only 40K)
	# 5) Similarly, points which are already-melted mustn't remelt! (caught by (3), if melted=1, 0K is consumable)

	# 2+3+5: "if this cell were to melt, how much T could we subtract" (unmelted --> T_effective consumably by melting. 10% melted -> 90%*T_eff)
	#delTavailable=(1-melted)*(hfs/Cs) # how much each cell *could* lose if it melted
	# 4: "which cells wouldn't be heated the full T_effective" (e.g melted=0,Tnew=140, don't subtract T_effective, that's too cool!)
	#delTavailable=np.minimum(delTavailable,Ts-T_melt)
	# OR: "this cell's height above the melting plateau": simply: T_over=Ts-T_melt
	#     "how much can we subtract": the lesser of delTavailable and T_over: delTavailable=np.minimum(delTavailable,T_over)
	# 1: suppress points that haven't actually reached melting yet! (Tnew=80, we took min(50,80-100)=-20. but it shouldn't even be melting at all)
	#delTavailable[Ts<=T_melt]=0
	# we're going to "melt" by subtracting delTavailable, so "how far along" does that take us through melting?
	# OR: "how has the melt state changed from that energy input" melted+=delT/T_effective, (or hfs/Cs instead of T_effective)
	#melted[hfs>0]+=delTavailable[hfs>0]/(hfs[hfs>0]/Cs[hfs>0])#T_effective[T_effective>0]
	#Ts-=delTavailable

	# NOTE: if horizontally on the plot denotes melted (or h/hf)    /| |\
	# then we technically go up, then down/right 'til we hit the   / | | \
	# curve! only works because we're tracing out a triangle      /  v |  v
	# since gradXY changed the temperature without updating the melt state, 
	# our job here is to update the melt state appropriately

	# need to include resolidification too (all the same steps as melting, but flip the signs of dem bitches
	#delTavailable=(melted)*hfs/Cs #T_effective # 100% melted can release full T_effective this time (instead of 0% absorb full T_effective)
	#delTavailable=np.minimum(delTavailable,T_melt-Ts) # partial-resolidification (now Tnew will be below T_melt)
	#delTavailable[Ts>=T_melt]=0 # this time, suppress points not-yet-reached-resolidify-temp
	#melted[hfs>0]-=delTavailable[hfs>0]/(hfs[hfs>0]/Cs[hfs>0])#T_effective[hfs>0] # this time, melted percent is decremented
	#Ts+=delTavailable # and T is added (heat released)

T_surroundings=300 ; radiationFaces=[] # e.g. "z=0"
def radiate():
	global Ts,epsilon,radiationOn
	if len(radiationFaces)==0:
		print("FIRST TIMESTEP, RADIATION FACES ARE NOT SET, TURNING RADIATION OFF")
		radiationOn=False
	# Q = σ * ϵ * A * T⁴ # https://pressbooks-dev.oer.hawaii.edu/collegephysics/chapter/14-7-radiation/
	# sigma=5.67e-8 # W m⁻² K⁻⁴
	# BEWARE: T^4 is a recipe for an overflow error. let's use centi-Kelvin instead. C * T^4 == ( C*1e8 ) * ( T*1e-2 )^4
	sigma=5.67 # W m⁻² K⁻⁴
	if "z=0" in radiationFaces:
		if f_epsilon:
			epsilon=f_epsilon(Ts[:,0],xs[:],ys[0])
		Qy=sigma*epsilon*A_floors[:,0]*( (Ts[:,0]*1e-2)**4-(T_surroundings*1e-2)**4 )	# [ W m⁻² cK⁻⁴ ] * [ m² ] * [ cK⁴ ] = W
		dh=Qy[:]*dt/volumes[:,0]
		Ts[:,0] -= dh/Cs[:,0] ; hs[:,0] -= dh					# [ J s⁻¹ ] * [ m³ K J⁻¹ ] * [ s ] * [ m⁻³ ] = K
	if "z=inf" in radiationFaces:
		if f_epsilon:
			epsilon=f_epsilon(Ts[:,-1],xs[:],ys[-1])
		Qy=sigma*epsilon*A_floors[:,-1]*( (Ts[:,-1]*1e-2)**4-(T_surroundings*1e-2)**4 )
		dh=Qy[:]*dt/volumes[:,-1]
		Ts[:,-1] -= dh/Cs[:,-1] ; hs[:,-1] -= dh
	if "r=inf" in radiationFaces:
		if f_epsilon:
			epsilon=f_epsilon(Ts[-1,:],xs[-1],ys[:])
		Qx=sigma*epsilon*A_walls[-1,:]*( (Ts[-1,:]*1e-2)**4-(T_surroundings*1e-2)**4 )
		dh=Qx[:]*dt/volumes[-1,:]
		Ts[-1,:] -= dh/Cs[-1,:] ; hs[-1,:] -= dh

h_conv=200 ; convectionFaces=[] # e.g. "z=0"
def convect():
	global Ts,convectionOn
	if len(convectionFaces)==0:
		print("FIRST TIMESTEP, CONVECTION FACES ARE NOT SET, TURNING CONVECTION OFF")
		convectionOn=False
	# Q = h * T
	if "z=0" in convectionFaces:
		Qy=h_conv*A_floors[:,0]*(Ts[:,0]-T_surroundings)			# [ W m⁻² K⁻¹ ] * [ m² ] * [ K ] = W
		dh=Qy[:]*dt/volumes[:,0]
		Ts[:,0] -= dh/Cs[:,0] ; hs[:,0] -= dh					# [ J s⁻¹ ] * [ m³ K J⁻¹ ] * [ s ] * [ m⁻³ ] = K
	if "z=inf" in radiationFaces:
		Qy=h_conv*A_floors[:,0]*(Ts[:,-1]-T_surroundings)
		dh=Qy[:]*dt/volumes[:,-1]
		Ts[:,-1] -= dh/Cs[:,-1] ; hs[:,-1] -= dh
	if "r=inf" in radiationFaces:
		Qx=h_conv*A_walls[-1,:]*(Ts[-1,:]-T_surroundings)
		dh=Qx[:]*dt/volumes[-1,:]
		Ts[-1,:] -= dh/Cs[-1,:] ; hs[-1,:] -= dh

def residual(funcYs,dataYs):
	return np.sqrt( sum( (funcYs-dataYs)**2 ) / sum(funcYs**2) )
def safeResidual(ts1,Ys1,ts2,Ys2,tmin=-np.inf,tmax=np.inf):
	from scipy.interpolate import interp1d
	t0=max(min(ts1),min(ts2),tmin)
	tf=min(max(ts1),max(ts2),tmax)
	dt1=ts1[1:]-ts1[:-1] ; dt2=ts2[1:]-ts2[:-1]
	if min(dt1) < min(dt2): # if dataset 1 has finer resolution, we use it for interpolation
		f=interp1d(ts1,Ys1)
		mask2=zeros(len(ts2)) ; mask2[ts2>=t0]=1 ; mask2[ts2>tf]=0
		F,Y = f(ts2[mask2==1]) , Ys2[mask2==1]
		t=ts2[mask2==1]
	else:
		f=interp1d(ts2,Ys2)
		mask1=zeros(len(ts1)) ; mask1[ts1>=t0]=1 ; mask1[ts1>tf]=0
		F,Y = Ys1[mask1==1] , f(ts1[mask1==1])
		t=ts1[mask1==1]
	#plot([t,t],[F,Y])
	return residual(F,Y)

# use this instead of np.zeros and then numpy32ize (so we don't have to create big objects just to downsize them later. saves on RAM)
# BEWARE: this doesn't 
def zeros(NxM):
	return np.zeros(NxM,dtype=np.float32)

def numpy32ize(): # you can almost double the speed by using 32 bit floats instead of 64 bit! also half the ram
	global Ts,hs,S,Kxs,Kys,Cs,dUdx,dUdy,Qx,Qy,melted,T_melt,xs,ys,dx,dy,volumes,A_walls,A_floors,dt,delTdx,delTdy,xpdx#,T_effective
	Ts=np.asarray(Ts,dtype=np.float32)
	hs=np.asarray(hs,dtype=np.float32)
	S=np.asarray(S,dtype=np.float32)
	Kxs=np.asarray(Kxs,dtype=np.float32)
	Kys=np.asarray(Kys,dtype=np.float32)
	Cs=np.asarray(Cs,dtype=np.float32)
	dUdx=np.asarray(dUdx,dtype=np.float32)
	dUdy=np.asarray(dUdy,dtype=np.float32)
	Qx=np.asarray(Qx,dtype=np.float32)
	Qy=np.asarray(Qy,dtype=np.float32)
	melted=np.asarray(melted,dtype=np.float32)
	#T_effective=np.asarray(T_effective,dtype=np.float32)
	T_melt=np.asarray(T_melt,dtype=np.float32)
	xs=np.asarray(xs,dtype=np.float32)
	ys=np.asarray(ys,dtype=np.float32)
	dx=np.asarray(dx,dtype=np.float32)
	dy=np.asarray(dy,dtype=np.float32)
	#volumes=np.asarray(volumes,dtype=np.float32)
	#A_walls=np.asarray(A_walls,dtype=np.float32)
	#A_floors=np.asarray(A_floors,dtype=np.float32)
	#delTdx=np.asarray(delTdx,dtype=np.float32)
	#delTdy=np.asarray(delTdy,dtype=np.float32)
	xpdx=xs+dx
	#dt=np.float32(dt)

# python variable scope: a module's globals ("from FD3D import *") are not settable/gettable from the importing script (copies are produced at the time of import, but they are not shared). 
tpGlos=["C","K","d","K","h","Tm"]
dimGlos=["Lx","Ly","dx","dy"]
def setGlo(glo,val):
	if glo in tpGlos:
		tp[0][tpGlos.index(glo)]=val
	elif glo in dimGlos:
		globals()[glo][0]=val
	else:
		globals()[glo] = copy.deepcopy(val)
def getGlo(glo):
	if glo in tpGlos:
		return tp[0][tpGlos.index(glo)]
	elif glo in dimGlos:
		return globals()[glo][0]
	else:
		return globals()[glo]

def integrateProbe(Ts,Pr,xs): # 2D list of temperatures T(t,r), 1D list of probe intensities P(r)
	return np.trapezoid(Pr[None,:]*xs[None,:]*Ts[:,:],x=xs,axis=1)*2*np.pi

# Temperature vs time
def easyPlot(inputFiles):
	Xs=[] ; Ys=[] ; Mkrs=[] ; t0=0
	for inputFile in inputFiles:
		name=inputFile.split("/")[-1].replace(".txt","")
		data=np.loadtxt("outputs/"+name+"/T_xt.out",delimiter=",")
		lines=open("outputs/"+name+"/"+name+".globals").readlines()
		global xs,rpr
		exec("".join(lines),globals())
		xs=np.asarray(xs)
		probeweight=2/np.pi/rpr**2*np.exp(-2*xs**2/rpr**2)
		ts=data[:,0]
		X=[ ts ]*len(xs)
		Y=[ data[:,i+1] for i in range(len(xs)) ]
		mkrs=rainbow(len(xs))

		Tt=integrateProbe(data[:,1:],probeweight,xs)
		Y.append(Tt)
		X.append(ts)
		mkrs.append("k-")
		print(len(ts))

		#ts,xu,scale=scaleTime(ts)
		#X=[ x*scale for x in X ]
		#X,xu=scaleTime(

		#plot(X,Y,markers=mkrs,labels=[""]*len(mkrs),xlabel="time ("+xu+")",ylabel="T (K)",title=name)

		X=[x+t0 for x in X] ; t0=X[-1][-1]

		Xs.append(X) ; Ys.append(Y) ; Mkrs.append(mkrs)

	
	Xs=sum(Xs,[]) ; Ys=sum(Ys,[]) ; Mkrs=sum(Mkrs,[])

	Xs,xu,s=scaleUnit(Xs)
			
	plot(Xs,Ys,markers=Mkrs,labels=[""]*len(Mkrs),xlabel="time ("+xu+")",ylabel="T (K)",title=name)#,filename="outputs/"+name+"/easyPlot.svg")

def surfTemp(inputFile):
	name=inputFile.split("/")[-1].replace(".txt","")
	data=np.loadtxt("outputs/"+name+"/T_xt.out",delimiter=",")
	lines=open("outputs/"+name+"/"+name+".globals").readlines()
	global xs,rpr,rpu
	exec("".join(lines),globals())
	xs=np.asarray(xs)
	#probeweight=2/np.pi/rpr**2*np.exp(-2*xs**2/rpr**2)
	ts=data[:,0]
	Ts=data[:,1:]
	mkrs=rainbow(len(ts[::10])) ; labels=[""]*len(ts[::10]) ; labels[0]="t=0" ; labels[-1]="t=end"
	scaled,xu,s=scaleUnit([xs,rpu,rpr],"distance") ; xs,rpu,rpr=scaled #; rpu=rpu[0] ; rpr=rpr[0]
	#	X=[ ts ]*len(xs)
	#	Y=[ data[:,i+1] for i in range(len(xs)) ]
	#	mkrs=rainbow(len(xs))
	#plot([xs]*len(ts[::10]),Ts[::10,:],markers=mkrs,labels=labels,xlim=[0,max(rpr,rpu)*5],xlabel="r ("+xu+")",ylabel="T (K)",title=name)
	print(np.shape(Ts))
	nth = len(ts)//1000
	#contour(Ts[::nth],xs,ts[::nth],xlabel="r ("+xu+")",ylabel="t (s)",heatOrContour="pix,co")
	Tm = np.amax(T_melt)
	contour(Ts[::nth],xs,ts[::nth],xlabel="r ("+xu+")",ylabel="t (s)",heatOrContour="contour,pix",levels=[Tm-.01,Tm+.01])

def peakProfile(inputFile):
	name=inputFile.split("/")[-1].replace(".txt","")
	Ttxy,xs,ys,ts = readTxyt("outputs/"+name+"/T_xyt.out","outputs/"+name+"/"+name+".globals")
	scaled,xu,s=scaleUnit([xs,ys],"distance") ; xs,ys=scaled
	i,j,k = np.where(Ttxy==np.amax(Ttxy))
	i=i[0]
	Tm = np.amax(T_melt)
	contour(Ttxy[i,:,:].T,xs,ys,xlabel="r ("+xu+")",ylabel="z ("+xu+")",heatOrContour="contour,pix",levels=[Tm-.01,Tm+.01])

def scaleUnit(Xs,unit="time"):
	if unit=="time":
		xunit=["s","ms","μs","ns","ps"] ; scale=1
	elif unit=="distance":
		xunit=["m","mm","μm","nm"] ; scale=1
	print(type(Xs[-1]))
	for xu in xunit:
		if isinstance(Xs[-1],(list,np.ndarray)) and max(Xs[-1]*scale)>=1:	# if this is an acceptable unit, exit
			break
		if isinstance(Xs[-1],float) and Xs[-1]*scale>=1:
			break
		#ts*=1e3			# if not, scale time (and then check the next unit in the list)
		scale*=1e3
	print(scale)
	return [ x*scale for x in Xs ],xu,scale
	#return ts*scale,xu,scale

# TODO WHY DOESN'T ALSiO2_TDTRvalidation.txt MATCH UP??? MAYBE WE SHOULD TRY RUNNING TDTR_fitting.py's FITTING AND SEE IF WE CAN NOTICE ANYTHING: IS 
def compare2analytical(inputFile): # TODO WE SHOULD ACTUALLY BE FOLLOWING testscripts/testing2.py INSTEAD OF compare2analytical.py?? IT HAS INTELLIGENT IF/ELSE TO COMPARE PULSE WAVEFORM AGAINST TDTR ETC
	sys.path.insert(1,os.path.join(os.path.dirname(__file__),"../TDTR_fitting"))
	from TDTR_fitting import setVar,setParam,PWAfunc,TDTRfunc,saveGen,knifeEdge

	name=inputFile.split("/")[-1].replace(".txt","")

	print("read run file")
	readRunFile("outputs/"+name+"/"+name+".txt")

	print("read data file(s)")
	# READ OUTPUT DATA FILE, AND GLOBALS FILE, ALLOWING RADIAL INTEGRATION
	data=np.loadtxt("outputs/"+name+"/T_xt.out",delimiter=",")	
	lines=open("outputs/"+name+"/"+name+".globals").readlines()

	global xs,rpr,tp,waveform,rpu,nCycles
	exec("".join(lines),globals())
	#rpr=.1e-6
	xs=np.asarray(xs)

	#Sx=2/np.pi/rpu**2*np.exp(-2*xs**2/rpu**2)

	probeweight=2/np.pi/rpr**2*np.exp(-2*xs**2/rpr**2)
	pumpweight=2/np.pi/rpu**2*np.exp(-2*xs**2/rpu**2)
	#plot([xs,xs,[rpr,rpu]],[probeweight,pumpweight,[max(probeweight)/np.exp(2),max(pumpweight)/np.exp(2)]],markers=['-','-','.'])
	ts=data[:,0]
	Ts=integrateProbe(data[:,1:],probeweight,xs)
	#Ts=data[:,1]

	if waveform=="pulse": # TDTR
		fun=interp1d(ts,Ts) ; ts_exp=np.linspace(200e-12,5e-9,50) ; Ts_exp=fun(ts_exp)
		saveGen([ts_exp,Ts_exp,np.zeros(len(Ts_exp))],"outputs/"+name+"/T_t.txt")
	else:
		fun=interp1d(ts,Ts) ; ts_exp=np.linspace((nCycles-1)*1/fm,nCycles*1/fm,500) ; Ts_exp=fun(ts_exp)
		data_exp=np.zeros((500,2)) ; data_exp[:,0]=ts_exp ; data_exp[:,1]=Ts_exp
		np.savetxt("outputs/"+name+"/T_t.txt",data_exp,delimiter=";")

	data_KEpu=np.zeros((2*len(xs),2)) ; data_KEpr=np.zeros((2*len(xs),2)) ; cumx=np.zeros(2*len(xs))
	cumpu=np.zeros(2*len(xs)) ; cumpr=np.zeros(2*len(xs))
	cumx[:len(xs)]=-xs[::-1] ; cumx[len(xs):]=xs
	cumpu[:len(xs)]=pumpweight[::-1] ; cumpu[len(xs):]=pumpweight
	cumpr[:len(xs)]=probeweight[::-1] ; cumpr[len(xs):]=probeweight
	data_KEpu[:,0]=cumx*1e6 ; data_KEpu[:,1]=np.cumsum(cumpu)
	data_KEpr[:,0]=cumx*1e6 ; data_KEpr[:,1]=np.cumsum(cumpr)
	np.savetxt("outputs/"+name+"/KE_pump.txt",data_KEpu,delimiter=",")
	np.savetxt("outputs/"+name+"/KE_probe.txt",data_KEpr,delimiter=",")
	print("fitted pump:",knifeEdge("outputs/"+name+"/KE_pump.txt",useLast=False)[1]*2)
	print("fitted probe:",knifeEdge("outputs/"+name+"/KE_probe.txt",useLast=False)[1]*2)

	print("setting up TDTR_fitting.py simulation")
	# trim thermal properties matrix (TDTR_fitting's layers have C,Kz,d,Kr whereas FD3D's layers have C,Kz,d,Kr,h,Tm)
	tp=[ t[:4] if i%2==0 else t for i,t in enumerate(tp) ] # every other element is a layer vs interface
	tp[-1][2]=1
	print(tp)
	# set all relevant vars:


	# set all (general) relevant vars
	setVar("tp",tp) ; setParam("rpu",rpu) ; setParam("rpr",rpr) ; setParam("fm",fm)
	setVar("Pow",Po) ; setParam("gamma",1) ; setVar("measureAt",measureAt)
	if isinstance(depositAt,list):
		setVar("depositAt",depositAt[-1])
	else:
		setVar("depositAt",depositAt)
	setVar("dutyCycle",50) ; setVar("normPWA",False) ; setVar("useTBR",False) #; setVar("sumNPWA",20000)
	if waveform=="pulse": # TDTR
		setParam("fm",300) ; setParam("fp",.25e6) ; setVar("fitting","M")
		ts_a=np.linspace(200e-12,5500e-12,50) #; prettyPrint()
		Ts_a=TDTRfunc(ts_a)
		#setVar("waveformPWA","dirac2") ; setVar("sumNPWA",20000)
		#ts_a=np.linspace(-100e-12,5500e-12,5000)
		#Ts_a=PWAfunc(ts_a)
		inorm=np.argmin(np.absolute(ts_a-1e-9)) ; Ts_a/=Ts_a[inorm]
		inorm=np.argmin(np.absolute(ts-1e-9)) ; Ts/=Ts[inorm]
		#Xs.append(ts_tdtr) ; Ys.append(Pr)
		
	else:
		setVar("waveformPWA",waveform)
		ts_a=np.linspace(0,1/fm,10000,endpoint=False)
		Ts_a=PWAfunc(ts_a)
		Lcycle=1/fm
		print(Lcycle,duty)
		mask=np.zeros(len(Ts)) ; mask[ts<Lcycle*.75]=1 ; mask[ts<Lcycle*.25]=0
		T_mid=(np.amax(Ts)+np.amin(Ts))/2
		inorm=np.argmin(np.absolute(Ts[mask==1]-T_mid))
		t_norm=ts[mask==1][inorm]
		ts-=t_norm #; ts+=Lcycle*duty # TODO 50-50 chance we allign a drop with a rise? should do it more intelligently, e.g. check slopes
		#grad=np.gradient(Ts[np.argmin(np.absolute(ts-t_norm))])
		#grad_a=np.gradient(Ts_a[np.argmin(np.absolute(ts-t_norm))])
		#if grad>0 and grad_a<0:
		#	ts+=Lcycle*duty
		
	#waveform={"pulse":"dirac"}.get(waveform,waveform)
	#setVar("verbose",["PWAfunc"])

	# READ INPUT FILE, SO WE CAN ATTEMPT ANALYTICAL REPLICATION
	#lines=open("outputs/"+name+"/"+name+".txt").readlines()
	#global tp,rpu,fm,Po,depositAt,measureAt ; depositAt=0 ; measureAt=0
	#exec("".join(lines),globals())

#	Ts*=1.012

#	chunked=Ts[ts<=1/fm/3] ; midT=(np.amax(Ts)+np.amin(Ts))/2
#	i_rise=np.argmin(np.absolute(chunked-midT))
#	t_rise=ts[i_rise]
#	ts-=t_rise

	# assemble thermal properties matrix

	# normalization
	#Ts/=Ts[np.argmin(np.absolute(ts-Lt/4))]
	#Ts2/=Ts2[np.argmin(np.absolute(ts2-Lt/4))]
	Xs=[ts] ; Ys=[Ts] ; mkrs=['r-']
	for i in range(nCycles):
		Xs.append(ts_a+1/fm*i) ; Ys.append(Ts_a) ; mkrs.append('k-')
	lbs=["CN2D","TDTR_fitting"]+[""]*(len(Xs)-2)

	Xs[0]+=1/fm/2
	#ts,xu,scale=scaleTime(ts)
	#Xs=[x*scale for x in Xs]
	Xs,xu,s=scaleUnit(Xs)

	plot(Xs,Ys,labels=lbs,title=str(tp),markers=mkrs,xlabel="time ("+xu+")",ylabel="T (K)",filename="outputs/"+name+"/compare.svg",figsize=(21,4),ylim=[0,None])
#	from scipy.interpolate import interp1d
#	f=interp1d(ts,Ts)
	#print(min(ts),min(ts2))
#	Ts3=f(ts2+Lt*(nCycles-1))
#	i=np.argmin(np.absolute(ts2-Lt*.3)) ; i2=np.argmin(np.absolute(ts2-Lt*.8))
#	Ts3-=Ts3[i] ; Ts3/=Ts3[i2]
#	Ts2-=Ts2[i] ; Ts2/=Ts2[i2]
#	plot([ts2,ts2],[Ts3,Ts2],labels=lbs,title=str(tp)+","+str(RES(Ts3,Ts2)))#,filename="outputs/compareAnalytical/"+folder+"_2.png")

def readTxt(xtfile,glofile):
	data=np.loadtxt(xtfile,delimiter=",")
	lines=open(glofile).readlines()
	global xs
	exec("".join(lines),globals())
	xs=np.asarray(xs)
	ts=data[:,0] ; Ts=data[:,1:]
	return Ts,ts,xs

def readTxyt(xytfile,glofile):
	data=np.loadtxt(xytfile,delimiter=",")
	lines=open(glofile).readlines()
	global xs,ys
	exec("".join(lines),globals())
	xs=np.asarray(xs) ; ys=np.asarray(ys)
	print(np.shape(data),len(xs),len(ys))
	ts=data[:,0]
	Ts=data[:,1:].reshape((len(ts),len(xs),len(ys)))
	return Ts,xs,ys,ts

def whySharp(inputFile):
	name=inputFile.split("/")[-1].replace(".txt","")
	data=np.loadtxt("outputs/"+name+"/T_xyt.out",delimiter=",")
	lines=open("outputs/"+name+"/"+name+".globals").readlines()
	global xs,ys
	exec("".join(lines),globals())
	#print(np.shape(data),len(xs),len(ys))
	ts=data[:,0]
	Ts=data[:,1:].reshape((len(ts),len(xs),len(ys)))
	
	#print(np.shape(Ts),len(xs),len(ys))
	#n=int(len(ts)/2)
	#contour(Ts[0].T,xs,ys)
	maxpopx=0 ; maxpopy=0
	for i,t in enumerate(ts):					# check each timestep
	#	for x in range(maxpopx+1,len(xs)):			# scan through columns
	#		if max(Ts[i,x,:])>0:				# check max value of each column
	#			maxpopx=x ; print("x",xs[x],t*1e6,"μs")	# if non-zero, record it
		for y in range(maxpopy+1,len(ys)):
			if max(Ts[i,:,y])>0.0001:
				maxpopy=y ; print("y",ys[y],t*1e6,"μs")
		
def gif(inputFile,maxX=20,maxY=20):
	name=inputFile.split("/")[-1].replace(".txt","")
	data=np.loadtxt("outputs/"+name+"/T_xyt.out",delimiter=",")
	lines=open("outputs/"+name+"/"+name+".globals").readlines()
	global xs,ys
	exec("".join(lines),globals())
	xs=np.asarray(xs) ; ys=np.asarray(ys)
	print(np.shape(data),len(xs),len(ys))
	ts=data[:,0]
	Ts=data[:,1:].reshape((len(ts),len(xs),len(ys)))
	[ts],u,s=scaleUnit([ts],unit="time")
	for i,t in enumerate(ts):
		if i%10!=0:
			continue
		contour(Ts[i].T,xs*1e6,ys*1e6,xlabel="x (μm)",ylabel="y (μm)",title=str(np.round(t,5))+u,filename="outputs/"+name+"/CN2D_frames/"+str(i)+".png",zlim=[0,np.ceil(np.amax(Ts))],xlim=[0,float(maxX)],ylim=[0,float(maxY)])

def lastFrame(inputFile):
	name=inputFile.split("/")[-1].replace(".txt","")
	data=np.loadtxt("outputs/"+name+"/T_xyt.out",delimiter=",")
	lines=open("outputs/"+name+"/"+name+".globals").readlines()
	global xs,ys
	exec("".join(lines),globals())
	xs=np.asarray(xs) ; ys=np.asarray(ys)
	print(np.shape(data),len(xs),len(ys))
	ts=data[:,0]
	Ts=data[:,1:].reshape((len(ts),len(xs),len(ys)))
	#[ts],u,s=scaleUnit([ts],unit="time")
	#for i,t in enumerate(ts):
	#	if i%10!=0:
	#		continue
	contour(Ts[-1].T,xs*1e6,ys*1e6,xlabel="x (μm)",ylabel="y (μm)",title="",heatOrContour="pix")


def parameterSearch(inputFile,param,N,vi,vf,nworkers=8):
	N=int(N) ; vi=float(vi) ; vf=float(vf) ; nworkers=int(nworkers)
	name=inputFile.split("/")[-1].replace(".txt","")
	# parse the input file
	print(inputFile)
	lines=open(inputFile,'r').readlines()
	print(lines)
	for l,line in enumerate(lines):			# find which line of the input file has "param=val" in it
		if param in line:
			for c,chunk in enumerate(line.split()): # find which chunk within the line is "param=val"
				if param in chunk:
					break
			break				# e.g. "Po=.5e-3 ; dt=50e-12 # W , s" --> 4th line, 1st chunk
	# created edited copies
	newvals=np.linspace(vi,vf,N)
	print(lines)
	for n,v in enumerate(newvals):
		f=open(inputFile.replace(".txt","_"+str(n)+".txt"),'w')
		for i,line in enumerate(lines):
			if i==l:
				line=line.split() ; line[c]=param+"="+str(v)
				line=" ".join(line)+"\n"
			f.write(line)
		f.close()
	# run multiprocessed workers on each copy
	inputFiles=[ inputFile.replace(".txt","_"+str(n)+".txt") for n in range(N) ]
	#pycommands=[ "python3 FD3D.py run "+f for f in inputFiles ]

	#def run(filename):
	#	c="python3 FD3D.py "+filename
	#	os.system(c)

	global tqdm
	def tqdm2(iterator):
		return iterator
	tqdm=tqdm2

	from multiprocessing import Pool#,set_start_method
	#set_start_method("spawn")
	p=Pool(processes=nworkers)
	with p as pool:
		results=pool.map(main,inputFiles)
		#results=pool.map(run,inputFiles)
		

def scientificNotation(val,decimals=2):
	if val==0.0:
		return "0.0"
	expo=int(np.floor(np.log(abs(val))/np.log(10.))) #express as scientific notation; extract the exponential
	return str(round(val/10.**expo,decimals))+"e"+str(expo)

def stepFunc(x,y1,y2,xstep,stepwidth): # if x < xstep: return y1, if x> xstep: return y2. operates using fermi-dirac equation rather than if statements. 
	FD=1/(np.exp((xstep-x)/stepwidth**2)+1) 	# 0 where x < D, 1 where x > D
	FD=FD*(y2-y1)+y1				# scale by the difference (y2-y1) and shift by the height (y1)
	return FD 					# y1 where x < D, y2 where x > D

def expandTrz(Trz,rs,zs): # given a partially-filled Trz (e.g., populated via TDTR_fitting.py > Tz()), make "sane" approximation to fill it out the rest of the way. (exponential decay in z and r, disallow infinites, etc)
	where=np.where(Trz!=0)
	nr=max(where[0])+1 ; nz=max(where[1])+1
	def expo(xs,A,B,C):
		return A*np.exp(-B*xs)+C
	#contour(Trz.T,rs,zs,title=str(np.amax(Trz)))

	def extrapolate(xs,ys,n,ni=0):
		# expo fit guesses assuming C=0. pick two points, solve for A,B, use these as guesses for scipy.optimize.curve_fit
		xi=xs[ni] ; yi=ys[ni]
		xf=xs[n-1] ; yf=ys[n-1]
		if yf>yi: # if deeper or farther point is higher temperature, we'll fit a positive exponential, and get infinite temp as we extrapolate
			m=yf/(xf-xs[-1]) # y-y1=m*(x-x1)
			ys[n:]+=m*(xs[n:]-xf)+yf
			return
		# y=A*exp(-B*x) --> A=yi*exp(B*xi)=yf*exp(B*xf)
		# B=ln(yi/yf)/(xf-xi)
		B=np.log(yi/yf)/(xf-xi) ; A=yi*np.exp(B*xi)
		p0=(A,B,0)
		try:
			parm,cov=curve_fit(expo,xs[:n],ys[:n],p0=p0)
		except:
			parm=p0
		ys[n:]+=expo(xs[n:],*parm)
		#plot([xs,xs[:n]],[ys,ys[:n]])
	
	for j,z in enumerate(zs[:nz]):
		extrapolate(rs,Trz[:,j],nr,int(nr/2))
	for i,r in enumerate(rs):
		extrapolate(zs,Trz[i,:],nz)

# find time at which Ts(t)=T. use cubic interpolation so we get EXACT time. we'll use this for registering data/model curves
def findtatT(xs,ys,y,show=False):
	from scipy.interpolate import interp1d
	crossovers=[] ; l=len(xs)
	Xs=[] ; Ys=[] ; mkrs=rainbow(10)
	for i in range(10):						# slice the dataset into chunks of 10% the total length. if the dataset 
		i1=i*10*l//100 ; i2=(i+1)*10*l//100 #; print(i1,i2,l)	# crosses y multiple times, we'll catch it. if you don't do the slicing, 
		xt=xs[i1:i2] ; yt=ys[i1:i2]				# your interpolation function will "randomly" zig-zag back-and-forth
		Xs.append(xt) ; Ys.append(yt)
		if min(yt)>y or max(yt)<y:				# between the rise and fall, and your interpolated x position will be 
			continue					# some random point between the rise and fall (not on either)
		f=interp1d(yt,xt)
		crossovers.append(f(y))
	Xs.append(crossovers) ; Ys.append([y]*len(crossovers)) ; mkrs.append("k.")
	if show:
		plot(Xs,Ys,xlabel="",ylabel="",title="findtatT, T="+str(y),labels=[""]*len(Xs),markers=mkrs)
	return crossovers

# These are the basic steps (in order) for fitting a melting plateau: 
# 1. fitSS - fit a paramter ("SSparam" in your input file) such that the steady-state temperature rise (leveling-off before the laser turns off) matches between data and model. e.g. increased pump spot size (rpu) will reduce SS Temp rise
# 2. initialize - create restart files based on an input file (runs until we reach steady state, then save off T(x,y) and Melt(x,y) states)
# 3. fitDrop - import initialize's restart files, turn laser off, to simulate temperature drop. adjust h until plateau is the same size
# deprecated: previous version had "analyticalFit" (fitSS, but uses analytical model TDTR_fitting.py), "analyticalInitialize" (initialize, but uses analytical model TDTR_fitting.py)

def dropFitting(inputFile,step):
	# GENERAL PREP
	global folder,tp,ts_surfs,rpu,Ts,melted,fm,name,scaling,T_max,glofile
	print("process input, read data, find max")
	name=inputFile.split(".")[-2] 	# "inputs/Zirc_01.txt" --> ["inputs/Zirc_01","txt"] --> "inputs/Zirc_01"
	name=name.split("/")[-1]	# "inputs/Zirc_01" --> ["inputs","Zirc_01"] --> "Zirc_01"
	folder="/".join(["outputs",name]) # output folder name
	os.makedirs(folder,exist_ok=True)
	shutil.copy(inputFile,folder)
	readRunFile(folder+"/"+name+".txt")
	glofile=folder+"/"+name+".globals"
	shutil.copy(datafile,folder+"/data.txt")

	# STEP 1, read data
	data=np.loadtxt(folder+"/data.txt")
	ts_data,Ts_data=data.T
	Ts_data=Ts_data[ts_data>=fitstart] ; ts_data=ts_data[ts_data>=fitstart]
	# STEP 2, infer max temp and time of max temp
	curvature=np.gradient(np.gradient(Ts_data))
	i_max=np.argmax(-Ts_data*curvature) # "max value" might not be the drop point. find where the data is high AND curvature is high(ly negative)
	t_max=ts_data[i_max] ; T_max=Ts_data[i_max]
	#plot([td,[tmax]],[Td,[Tmax]])
	dt=t_meltfits[1]-t_meltfits[0] ; dT=T_max-tp[0][5]
	xlim_plateau=[ t_max-10*dt,t_max+10*dt ]
	ylim_plateau=[ T_max-3*dT , T_max+dT ]	

	if "preview" in step:
		Xs=[ts_data,[min(ts_data),max(ts_data)]] #,[t_meltfits[0]]*2,[t_meltfits[1]]*2]
		Ys=[Ts_data,[tp[0][5]]*2]# ,[0,max(Ts_data)],[0,max(Ts_data)]]
		for t in t_meltfits:
			i=np.argmin(np.absolute(ts_data-t))
			Xs.append([ts_data[i]]) ; Ys.append([Ts_data[i]])
		Xs.append(ts_data) ; Ys.append([T_max]*len(ts_data))
		plot(Xs,Ys,xlabel="time (s)",ylabel="Temperature (K)",title="preview",labels=["data","T_melt","window",""],markers=["ko","r:","go","go","g:"])

	# STEP 3, set up a linear-interpolating "minimize" function (tests values, passed to a function, until the return reaches a target value)
	def lazyminimize(fun,guess,target,threshold=.01,maxN=10):# e.g. calling dSSTemp, which updates radius, to try to achieve steady-state Tmax
		v,T=[guess],[fun(guess)] 			# .r1,T1     
		v.append(guess*1.02) ; T.append(fun(v[-1]))	#   \		(y-y1)=m*(x-x1)
		for i in range(maxN):				#    .r2,T2	y is r, x is T
			m=(v[-2]-v[-1])/(T[-2]-T[-1])		#     \		r=m*(T-T1)+r1
			v.append(m*(target-T[-1])+v[-1])	# _____._____ Ttarget
			T.append(fun(v[-1]))			#       \
			plot([v,[min(v),max(v)]],[T,[target,target]],filename=folder+"/lazyminimize_"+str(i)+".png",markers=['ko','r:'],xlim=["nonzero"],ylim=["nonzero"])
			if target*(1-threshold) < T[-1] < target*(1+threshold):
				break
		return v[-1]

	# STEP 4, fit steady-state temperature rise
	if "fitSS" in step:
		print("fitting steady state temperature rise (fitting for "+SSparam+")")
		# STEP 4.a: run fitting, uses loopTilSS (runs a bit, check's temp, run a bit more, checks if temp changes substantially, etc)
		from scipy.optimize import minimize
		foundTs=[] ; paramvals=[]
		def dSSTemp(val):
			#global foundTs,paramvals
			setGlo(SSparam,val)
			loopTilSS(1,.01)
			M1=integrateProbe(np.asarray(T_surfs),probeweight,xs)
			foundTs.append(max(M1)) ; paramvals.append(getGlo(SSparam))
			#return (max(M1)-Tmax)**2
			return max(M1)
		x0=getGlo(SSparam)
		#ret=minimize(dSSTemp,x0=x0,bounds=[[x0*.5,x0*1.3]])
		ret=lazyminimize(dSSTemp,x0,T_max)
		print("FOUND VALUE",SSparam,ret)
		# STEP 4.b, visualize values and SS temps found during minimization algorithm 
		xlim=[min(paramvals),max(paramvals)] 
		plot([paramvals,xlim],[foundTs,[T_max,T_max]],xlabel=SSparam,ylabel="T max",xlim=xlim,ylim=["nonzero"],markers=["k","r:"],filename=folder+"/fitSS_01.png",title=SSparam+"="+str(getGlo(SSparam)))
		# STEP 4.c, also simulate laser turning off, and plot it
		M1=integrateProbe(np.asarray(T_surfs),probeweight,xs) # dSSTemp > loopTilSS > populates globals ts_surfs and T_surfs
		Itf=getGlo("Itf")
		def Itf2(t):
			return 0
		setGlo("Itf",Itf2)
		genTvt()
		M2=integrateProbe(np.asarray(T_surfs),probeweight,xs)
		plot([np.asarray(ts_surfs)-ts_surfs[-1]+t_max,ts_surfs+t_max,ts_data],[M1,M2,Ts_data],title=SSparam+"="+str(getGlo(SSparam)),filename=folder+"/fitSS_02.png")
		plot([np.asarray(ts_surfs)-ts_surfs[-1]+t_max,ts_surfs+t_max,ts_data],[M1,M2,Ts_data],title=SSparam+"="+str(getGlo(SSparam)),filename=folder+"/fitSS_03.png",xlim=xlim_plateau,ylim=xlim_plateau)

	# fit curvature of the temperature rise (if available) to determine the heat capacity
	#if "fitRise" in step:
	#	

	# STEP 5, set up restart files
	if "initialize" in step:
		print("running 'til steady-state, then setting up restart files")
		loopTilSS(1,.01) # WHY ONLY a 2% ASYMTOTE TO SS? look real closely at the data: data is not truly at SS! 
		saveRunGlobals(glofile)
		M1=integrateProbe(np.asarray(T_surfs),probeweight,xs) # loopTilSS > populates globals ts_surfs and T_surfs
		plot([np.asarray(ts_surfs)+t_max-ts_surfs[-1],ts_data],[M1,Ts_data],title=str(np.amax(M1)),filename=folder+"/initialize.png")
		shutil.copy("outputs/"+name+"/T_xyt.out","outputs/"+name+"/T_xyt_restart.out")
		shutil.copy("outputs/"+name+"/M_xyt.out","outputs/"+name+"/M_xyt_restart.out")
		#os.makedirs(folder+"/CN2D_frames",exist_ok=True)
		contour(Ts.T,xs*1e6,ys*1e6,xlabel="r (μm)",ylabel="z (μm)",zlabel="T (K)",title="",filename=folder+"/Txy_01.png",ylim=[0,1000],xlim=[0,2000],flip="y",heatOrContour="both",levels=[tp[0][5]])
		contour(Ts.T,xs*1e6,ys*1e6,xlabel="r (μm)",ylabel="z (μm)",zlabel="T (K)",title="",filename=folder+"/Txy_02.png",flip="y",heatOrContour="both",levels=[tp[0][5]])

	def drop():
		global Ts,melted
		print("importing pre-drop temperatures")
		Txyt,xs,ys,ts=readTxyt("outputs/"+name+"/T_xyt_restart.out",glofile)	# TODO CAN NOT FIT FOR SAMPLE DIMENSIONS FROM DROP? 
		Mxyt,xs,ys,ts=readTxyt("outputs/"+name+"/M_xyt_restart.out",glofile)
		print("DROP",np.amax(Txyt),np.amin(Txyt),np.amax(Mxyt),np.amin(Mxyt))
		setupCKK()
		checkVNS()
		setupIntensities()
		setupThermals()
		numpy32ize()

		Ts=Txyt[-1,:,:]
		melted=Mxyt[-1,:,:]

		Itf=getGlo("Itf")
		def Itf2(t):
			return 0
		setGlo("Itf",Itf2)

		genTvt()
		M3=integrateProbe(np.asarray(T_surfs),probeweight,xs)	# genTvt > populates globals ts_surfs and T_surfs
		return ts_surfs,M3

	def dDropTime(v,returnXY=False):
		from scipy.interpolate import interp1d
		#setGlo("h",h)
		setGlo(plateauParam,v)
		global M3,Ts,melted
		# STEP 6.a, simulates a drop
		ts_m,M3=drop()
		#print("importing pre-drop temperatures")
		#Txyt=readTxyt("outputs/"+name+"/T_xyt_restart.out",glofile)	# TODO CAN NOT FIT FOR SAMPLE DIMENSIONS FROM DROP? 
		#Mxyt=readTxyt("outputs/"+name+"/M_xyt_restart.out",glofile)
		#print(np.amax(Txyt),np.amin(Txyt),np.amax(Mxyt),np.amin(Mxyt))
		#setupCKK()
		#checkVNS()
		#setupIntensities()
		#setupThermals()
		#numpy32ize()

		#Ts=Txyt[-1,:,:]
		#melted=Mxyt[-1,:,:]

		#Itf=getGlo("Itf")
		#def Itf2(t):
		#	return 0
		#setGlo("Itf",Itf2)

		#genTvt()
		#M3=integrateProbe(np.asarray(T_surfs),probeweight,xs)	# genTvt > populates globals ts_surfs and T_surfs

		#plot([ts_m],[M3])
		# STEP 6.b, infer plateau width
		i_di=np.argmin(np.absolute(ts_data-t_meltfits[0]))	# WHICH DATA POINTS ARE AT THE TWO SELECTED TIMES 
		i_df=np.argmin(np.absolute(ts_data-t_meltfits[1]))
		T_i=Ts_data[i_di] ; T_f=Ts_data[i_df]			# WHAT IS THEIR HEIGHT
		# interp function, so we can interpolate: "what *exact* time does the model say we're at Temperature" 
		f=interp1d(M3,ts_surfs)		# (previously, i just found the nearest datapoint, but that leads to a discontinuity in fitting
		t_mi=f(T_i) ; t_mf=f(T_f)	# as we jump from point to point, or make a small change to h and see "zero" change dt)
		dt_i=ts_data[i_di]-t_mi					# WHAT IS THE TIME DIFFERENCE (data vs model) 
		dt_f=ts_data[i_df]-t_mf					# FOR BOTH INITIAL AND FINAL POINTS
		Xs=[ ts_data , np.asarray(ts_surfs) , [ts_data[i_di],ts_data[i_df]] , np.asarray([t_mi,t_mf]) ]
		Ys=[ Ts_data , M3 , [Ts_data[i_di],Ts_data[i_df]] , [T_i,T_f] ]
		tshift=Xs[2][0]-Xs[3][0] ; Xs[1]+=tshift ; Xs[3]+=tshift
		if returnXY:
			return Xs,Ys
		#plot(Xs,Ys,title="tested h = "+str(np.round(tp[0][4]/1e6))+" J cm^-3, dt="+str(dt_f-dt_i),xlabel="time (s)",ylabel="temperature (K)",labels=["data","fit"],markers=['ko','r:','ro',"bo"])
		founddts.append(t_mf-t_mi) ; hfs.append(h)
		return t_mf-t_mi
	dt_target=t_meltfits[1]-t_meltfits[0]

	# STEP 6, fit plateau duration (select points on the drop pre- and post- resolidification. the time span between these points should match)
	if "fitDrop" in step:
		print("fitting plateau size (fitting for h)")
		fm=max(1/(ts_data[-1]-ts_data[0]),fm) # duration = 1/fm. no point simulating a longer duration than there is data! 
		founddts=[] ; hfs=[]
		#dt_target=
		Tm=tp[0][5] ; Tfits=[Tm+50,Tm-150] # HARDCODED FOR NOW
		tf_data=[ findtatT(ts_data[ts_data>t_max],Ts_data[ts_data>t_max],T)[0] for T in Tfits ] 
		dt_target=tf_data[1]-tf_data[0]
		def wrapped(v,ct=[0]):
			setGlo(plateauParam,v)
			ts_m,M3=drop()
			tf_model=[ findtatT(ts_m,M3,T)[0] for T in Tfits ]
			hfs.append(v) ; founddts.append(tf_model[1]-tf_model[0])
			dt=tf_data[0]-tf_model[0] ; ts_m+=dt ; tf_model=np.asarray(tf_model)+dt
			Xs=[ ts_data , ts_m , tf_data , tf_model ] ; Ys=[ Ts_data , M3 , Tfits , Tfits ]
			plot(Xs,Ys,title="tested "+plateauParam+" = "+str(getGlo(plateauParam)),xlabel="time (s)",ylabel="temperature (K)",labels=["data","fit"],markers=['ko','r:','ro','bo'],filename=folder+"/wrapped"+str(ct[0])+".png",xlim=xlim_plateau,ylim=ylim_plateau)
			ct[0]+=1
			return tf_model[1]-tf_model[0]

		# STEP 6.c, visualize h values and plateau sizes found during minimization algorithm 
		#ret=lazyminimize(dDropTime,getGlo("h"),dt_target,threshold=.01)
		#ret=lazyminimize(dDropTime,getGlo(plateauParam),dt_target,threshold=.01)
		ret=lazyminimize(wrapped,getGlo(plateauParam),dt_target,threshold=.01)
		print("DROPFIT FOUND:",ret)
		xlim=[min(hfs),max(hfs)]
		plot([hfs,xlim],[founddts,[dt_target,dt_target]],xlabel="h",ylabel="delt, plateau",xlim=xlim,ylim=["nonzero"],markers=["k","r:"],title="h = "+str(np.round(tp[0][4]/1e6))+" J cm^-3",filename=folder+"/fitDrop_01.png")

		# STEP 6.d, resimulate using same function (easiest way to get time-alligned)
		#Xs,Ys=dDropTime(getGlo(plateauParam),returnXY=True)
		#ts_m,M3=drop() ; tf_model=[ findtatT(ts_m,M3,T) for T in Tfits ]
		#dt=tf_data[0]-tf_model[0] ; ts_m+=dt ; tf_model=np.asarray(tf_model)+dt
		#Xs=[ ts_data , ts_m , tf_data , tf_model ] ; Ys=[ Ts_data , M3 , Tfits , Tfits ]
		#plot(Xs,Ys,title="tested "+plateauParam+" = "+str(getGlo(plateauParam)),xlabel="time (s)",ylabel="temperature (K)",labels=["data","fit"],markers=['ko','r:','ro','bo'],filename=folder+"/fitDrop_02.png",xlim=["nonzero"])
		#plot(Xs,Ys,title="tested "+plateauParam+" = "+str(getGlo(plateauParam)),xlabel="time (s)",ylabel="temperature (K)",labels=["data","fit"],markers=['ko','r:','ro','bo'],filename=folder+"/fitDrop_03.png",xlim=xlim_plateau,ylim=ylim_plateau)

	if "viewDrop" in step:
		#Xs,Ys=dDropTime(getGlo(plateauParam),returnXY=True)
		ts_m,M3=drop() # Xs=[ts_data,ts_m] ; Ys=[Ts_data,M3]
		Tm=tp[0][5] ; Tfits=[Tm+50,Tm-100] # HARDCODED FOR NOW
		tf_data=[ findtatT(ts_data[ts_data>t_max],Ts_data[ts_data>t_max],T)[0] for T in Tfits ] 
		tf_model=[ findtatT(ts_m,M3,T)[0] for T in Tfits ]
		dt=tf_data[0]-tf_model[0] ; ts_m+=dt ; tf_model=np.asarray(tf_model)+dt
		Xs=[ts_data,ts_m,tf_data,tf_model] ; Ys=[Ts_data,M3,Tfits,Tfits]
		plot(Xs,Ys,title="tested h = "+str(np.round(tp[0][4]/1e6))+" J cm^-3",xlabel="time (s)",ylabel="temperature (K)",labels=["data","fit"],markers=['ko','r:','ro','bo'],filename=folder+"/viewDrop_01.png",xlim=["nonzero"])
		plot(Xs,Ys,title="tested h = "+str(np.round(tp[0][4]/1e6))+" J cm^-3",xlabel="time (s)",ylabel="temperature (K)",labels=["data","fit"],markers=['ko','r:','ro','bo'],filename=folder+"/viewDrop_02.png",xlim=xlim_plateau,ylim=ylim_plateau)
		plot(Xs,Ys,title="tested h = "+str(np.round(tp[0][4]/1e6))+" J cm^-3",xlabel="time (s)",ylabel="temperature (K)",labels=["data","fit"],markers=['ko','r:','ro','bo'],filename=folder+"/viewDrop_02.svg",xlim=xlim_plateau,ylim=ylim_plateau)

	# drop-in replacement for "for i in range(len(ys)): for j in range(len(xs)):", but this scans from the center out in a spiral outwards,
	def spiralIterator(zs):		# , instead of rastering by rows. BUT WHY? for contourDrop, each point is plotted, so this means a user
		sy,sx=np.shape(zs) ; i=0; j=0 ; d=0 ; xy=[]	# can supervise and exit before the contour finishes
		for n in range(len(zs.flat)):
			xy.append([i,j])
			didj=[[1,0],[0,1],[-1,0],[0,-1]]
			next_i=i+didj[d][0] ; next_j=j+didj[d][1]
			if [next_i,next_j] in xy or next_i>=sy or next_j>=sx or next_i<0 or next_i<0:
				d+=1 ; d=d%4
				next_i=i+didj[d][0] ; next_j=j+didj[d][1]
			#zs[i,j]=n+1
			#contour(zs,np.arange(15),np.arange(15),heatOrContour="pix")
			i,j=next_i,next_j
		return reversed(xy)

	# SORT OF A BRUTE-FORCE 2D GRADIENT DESCENT: BRUTE SWEEP RANGE OF BOTH PARAMS, PLOT HEATMAP OUTPUT
	def contour2D(fun,xs,ys):
		found=np.zeros((len(ys),len(xs)))
		#for i,x in enumerate(xs):
		#	for j,y in enumerate(ys):
		for j,i in spiralIterator(found):
			x=xs[i] ; y=ys[j]
			try:
				out=fun([x,y])
			except KeyboardInterrupt:
				break
			found[j,i]=np.sqrt(np.sum(out**2))
		np.savetxt("contour2D.npy",found,header="xs: "+str(xs)+" ; ys: "+str(ys))
		contour(found,xs,ys,filename=folder+"/contour2D.png")

	#testedValues = [ [] for p in params ] ; results=[] ; result_ts=[] ; result_Ts=[]
	Tm=tp[0][5]
	#Tfits=[Tm+100,Tm-100,Tm-200,Tm-300] # HARDCODED FOR NOW
	#Tfits=[T_melt+100,T_melt-100,T_melt-200,T_melt-300] # HARDCODED FOR NOW
	#Tfits=[T_melt-100,T_melt-200,T_melt-300] # HARDCODED FOR NOW
	Tfits=[Tm+125,Tm+100,Tm+75,Tm-100,Tm-125,Tm-200,Tm-225,Tm-300] # HARDCODED FOR NOW
	def dropMultiparam(vals,plotout=True,retXY=False,ct=[0]): # TODO multi could easily run fitSS,initialize, THEN drop? (would take substantually longer per cycle tho)
		print("MULTI: try vals",vals) ; ct[0]+=1
		for p,v in zip(params,vals):
			print("setGlo",p,v)
			setGlo(p,v)
		#for i,v in enumerate(vals):
		#	testedValues[i].append(v)
		tf_data=[ findtatT(ts_data[ts_data>t_max],Ts_data[ts_data>t_max],T)[0] for T in Tfits ] 

		if os.path.exists(folder+"/tvM_"+str(ct[0])+".npy"):
			print("DROPMULTI: RELOAD",ct[0])
			ts_m,M3=np.load(folder+"/tvM_"+str(ct[0])+".npy").T
			tf_model=[ findtatT(ts_m,M3,T)[0] for T in Tfits ]
		else:
			print("DROPMULTI: RUN",ct[0])
			ts_m,M3=drop()

			tf_model=[ findtatT(ts_m,M3,T)[0] for T in Tfits ]
			#dt=tf_data[1]-tf_model[1]
			dt=tf_data[2]-tf_model[2]
			ts_m+=dt ; tf_model=np.asarray(tf_model)+dt
		Xs=[ts_data,ts_m,tf_data,tf_model] ; Ys=[Ts_data,M3,Tfits,Tfits]
		#result_ts.append(ts_m) ; result_Ts.append(M3)
		#if retXY:
		#	return Xs,Ys
		if plotout:
			title=", ".join([ p+"="+scientificNotation(v,2) for p,v in zip(params,vals) ])
			plot(Xs,Ys,xlabel="time (s)",ylabel="T (K)",markers=["ko","r:","ro","bo"],xlim=xlim_plateau,ylim=ylim_plateau,filename=folder+"/multi_"+str(ct[0])+".png",title=title,labels=["data","model","Tfits",""])
			out=np.zeros((len(ts_m),2)) ; out[:,0]=ts_m ; out[:,1]=M3 ; np.save(folder+"/tvM_"+str(ct[0])+".npy",out)
			out=np.zeros((len(ts_data),2)) ; out[:,0]=ts_data ; out[:,1]=Ts_data
			if ct[0]<5:
				np.save(folder+"/data_"+str(ct[0])+".npy",out)
		dts = np.asarray(tf_model)-np.asarray(tf_data)
		#return np.sum(dts**2)**.5
		#results.append(dts)
		return dts

	if "contourDrop" in step:
		#params=["K","epsilon"]
		#params=["epsilonA","epsilonB"]
		#params=["epsilon","C"]
		#params=["epsi_D","epsi_H"] ; xc=np.linspace(.1e-3,5e-3,10) ; yc=np.linspace(.3,.65,10)
		params=["epsi_H1","epsi_H2"] ; xc=np.linspace(0.0,.9,30) ; yc=np.linspace(.1,.65,30)
		#xc=np.asarray([9.564e-5*2]) ; yc=np.asarray([0.1824])
		#xc=np.linspace(.075,.15,5) ; yc=np.linspace(.225e-4,.35e-4,5) ; 
		#x,y=2.3779305e-5,0.49284048 ; xc=np.linspace(x*.5,x*1.5,10) ; yc=np.linspace(y*.5,y*1.5,10)
		#xc=np.linspace(.4,.8,10) ; 
		contour2D(dropMultiparam,xc,yc)

	if "fitMultiple" in step:
		from scipy.optimize import minimize,curve_fit
		# generate drop, compare to data
		params=["K","epsilon","C"] ; scaling=[10,.1,1e6]
		#params=["epsilonA","epsilonB"] ; scaling=[1e-4,1]
	
		testedValues = [ [] for p in params ] ; results=[]
		def wrapped(xd,*vals):
			print("wrapped",xd,vals)
			vals=[ v*s for v,s in zip(vals,scaling) ]
			for i,v in enumerate(vals):
				testedValues[i].append(v)
			dts=dropMultiparam(vals)
			print("wrapped:",vals,"-->",np.sqrt(np.sum(dts**2)))
			results.append(np.sqrt(np.sum(dts**2)))
			return dts
		guesses=[ getGlo(p)/s for p,s in zip(params,scaling) ] ; print("GUESSES",guesses)
		bounds=[ [getGlo(p)/s*.5 for p,s in zip(params,scaling) ] , [getGlo(p)/s*1.5 for p,s in zip(params,scaling) ] ]
		bounds=[ [5,.5,3],[15,10,4.7]]
		xd=np.zeros(4) ; yd=np.zeros(4)
		#parm,cov=curve_fit(wrapped,xd,yd,p0=guesses,epsfcn=0.1) #no bounds --> leastsq. epscfcn controls step size?
		parm,cov=curve_fit(wrapped,xd,yd,p0=guesses,bounds=bounds,diff_step=.01) # with bounds --> least_squares. diff_step controls step size instead?
		print(parm)

	#params=["epsilon"] ; scaling=[1] ; bounds=[[.15],[.8]]
	params=["epsilon"] ; scaling=[1] ; bounds=[[.2],[.7]]
	guesses=[ getGlo(p)/s for p,s in zip(params,scaling) ] ; print("GUESSES",guesses)

	def riseAndFall(xd,*vals,ct=[0]):
		print("RISEANDFALL",vals,ct)
		os.makedirs("outputs/"+name+"/"+str(ct[0]),exist_ok=True)

		#import glob,time
		#time.sleep(np.random.random(1)[0]*10)
		#for i in range(100000000):
		#	time.sleep(1)
		#	if not os.path.exists("outputs/"+name+"/"+str(i)):
		#		break
		#os.makedirs("outputs/"+name+"/"+str(i),exist_ok=True)

		# SET DROP PARAMS
		vals=[ v*s for v,s in zip(vals,scaling) ]
		for v,p in zip(vals,params):
			print("SETGLO",p,v)
			setGlo(p,v)
		# FIT SSPARAM FOR SS TEMP
		print("fitting steady state temperature rise (fitting for "+SSparam+")")
		def dSSTemp(val):
			setGlo(SSparam,val)
			loopTilSS(1,.001)
			M1=integrateProbe(np.asarray(T_surfs),probeweight,xs)
			return max(M1)
		x0=getGlo(SSparam)
		ret=lazyminimize(dSSTemp,x0,T_max)
		print("FOUND VALUE",SSparam,ret)
		# INITIALIZE CODE
		saveRunGlobals(glofile)
		shutil.copy("outputs/"+name+"/T_xyt.out","outputs/"+name+"/T_xyt_restart.out")
		shutil.copy("outputs/"+name+"/M_xyt.out","outputs/"+name+"/M_xyt_restart.out")
		# GENERATE DROP AND MEASURE HOW FAR OFF THE CURVE IS
		dts=dropMultiparam(vals,plotout=True,retXY=False,ct=[0])
		outpics=glob.glob("outputs/"+name+"/lazy*.png")+glob.glob("outputs/"+name+"/multi*.png")+glob.glob("outputs/"+name+"/*.npy")
		for op in outpics:
			shutil.move(op,"outputs/"+name+"/"+str(ct[0]))
		with open("outputs/"+name+"/"+str(ct[0])+"/params.txt",'w') as fo:
			fo.write(SSparam+"="+str(getGlo(SSparam))+"\n")
			for p,v in zip(params,vals):
				fo.write(p+"="+str(getGlo(p))+"\n")
		ct[0]+=1
		return dts

	def wrapRiseAndFall(vals):
		if os.path.exists("outputs/"+name+"/"+str(vals[-1])):
			print("SKIP",vals)
			return
		dts=riseAndFall(np.arange(4),*vals[:-1],ct=[vals[-1]])
	#	return np.sqrt( np.sum( dt**2 ) )


	if "123" in step:
		from scipy.optimize import minimize,curve_fit,brute
		#params=["K","epsilon","C"] ; scaling=[10,.1,1e6] ; bounds=[[7.0,1,2.5],[13.0,7.5,5]] # lower,lower, upper,upper
		#params=["K","epsilon"] ; scaling=[10,.1] ; bounds=[[7.0,1],[13.0,7.5]] # lower,lower, upper,upper
		#params=["K","C_A","C_B"] ; scaling=[100,1e6,1e6] ; bounds=[[.7,2,2],[1.4,5,5]] 
		#params=["C_A","C_B","epsilon"] ; scaling=[1e6,1e6,1] ; bounds=[[2,2,.15],[5,5,.8]] 
		#params=["C","K","epsilon"] ; scaling=[1e6,100,1] ; bounds=[[2,.7,.15],[5,1.4,.8]] 
		#xd=np.zeros(len(Tfits)) ; yd=np.zeros(len(Tfits))
		#parm,cov=curve_fit(riseAndFall,xd,yd,p0=guesses,bounds=bounds,diff_step=.01)
		#print(parm,cov)
		#sys.path.insert(1,os.path.join(os.path.dirname(__file__),"../TDTR_fitting")) ; from TDTR_fitting import parallel
		#args=[] ; ct=0
		#for C in np.linspace(bounds[0][0],bounds[1][0],10):
		#	for K in np.linspace(bounds[0][1],bounds[1][1],10):
		#		for e in np.linspace(bounds[0][2],bounds[1][2],10):
		#			args.append([C,K,e,ct]) ; ct+=1
		#print(args)
		#parallel(wrapRiseAndFall,args)
		#for arg in reversed(args[3::4]):
		#	print(arg)
		#	try:
		#		wrapRiseAndFall(arg)
		#	except:
		#		pass
		#it=iter(range(100000000))
		#out=brute(wrapRiseAndFall, np.asarray(bounds).T, args=(it), Ns=10, full_output=0, workers=5)
		#print(out)
		def wrapRiseFall2(val): # scipy curve_fit sucks ass in this situation. let's go back to one-parameter-at-a-time using lazyminimize
			dts=riseAndFall(np.arange(4),val)
			MSE=np.sqrt(np.sum(dts**2)) * np.mean(dts)/abs(np.mean(dts)) # this will explode is mean(dts)==0??
			return 1-MSE # target MSE is zero, BUT, lazyminimize won't target to zero, so offset it by 1
		lazyminimize(wrapRiseFall2,guesses[0],1,threshold=.01,maxN=20)
			
		# STEP 1, fit SS
		# STEP 2, initialize
		# STEP 3, viewDrop, measure dts
		# STEP 4, update dropParams and repeat

	if "sensitivity" in step:
		params=["K","epsilon","C"] ; scaling=[1,1,1]
		xd=np.zeros(len(Tfits)) ; yd=np.zeros(len(Tfits))
		initialValues=[ getGlo(p) for p in params ]
		#riseAndFall(xd,*initialValues)
		#for i,p in enumerate(params):
		#	perturbedVals=[ v for v in initialValues ]
		#	perturbedVals[i]*=1.05
		#	riseAndFall(xd,*initialValues)
		Xs=[] ; Ys=[] ; lbls=[] ; params.insert(0,"reference")
		out=np.load("outputs/"+name+"/0/data_1.npy") ; Xs.append(out[:,0]) ; Ys.append(out[:,1]) ; lbls.append("data")
		for i in range(len(params)):
			out=np.load("outputs/"+name+"/"+str(i)+"/tvM_1.npy")
			Xs.append(out[:,0]) ; Ys.append(out[:,1]) ; lbls.append(params[i])
		plot(Xs,Ys,labels=lbls,xlabel="time (s)",ylabels="T (K)",markers=['-']*(len(params)+1))

# assuming globals are set up (tp, etc), loop (in increments of duration "increment") until steady state is reached. leaves globals populated
def loopTilSS(increment,threshold,inputFile=""):
	if len(inputFile)>1: # usable as an internal function (setup all already run) or external (python3 FD3D.py loopTilSS 1 0.01 inputs/yourfile.txt
		# GENERAL PREP
		global folder,tp,ts_surfs,rpu,Ts,melted,fm
		print("process input file")
		name=inputFile.split(".")[-2] 	# "inputs/Zirc_01.txt" --> ["inputs/Zirc_01","txt"] --> "inputs/Zirc_01"
		name=name.split("/")[-1]	# "inputs/Zirc_01" --> ["inputs","Zirc_01"] --> "Zirc_01"
		folder="/".join(["outputs",name]) # output folder name
		os.makedirs(folder,exist_ok=True)
		shutil.copy(inputFile,folder)
		readRunFile(folder+"/"+name+".txt")
		glofile=folder+"/"+name+".globals"

	increment=float(increment) ; threshold=float(threshold)
	setGlo("fm",increment) ; setGlo("waveform","CW") # 1 second increments, laser always on
	setupCKK()
	checkVNS()
	setupIntensities()
	setupThermals()
	numpy32ize()
	steps=[] ; Ms=[]
	for ct in range(1000000):		# LOOP TO REACH STEADY STATE
		print("loopTilSS")
		genTvt()
		M=integrateProbe(np.asarray(T_surfs),probeweight,xs) # 2D list of temperatures T(t,r), 1D list of probe intensities P(r)
		print("found",M[0],M[-1],"(",abs(M[-1]-M[0])/M[0],", seek",threshold,")")
		steps.append(ct) ; Ms.append(M[0])
		steps.append(ct+1) ; Ms.append(M[-1])
		plot([steps,steps],[Ms,Ms],markers=['-','.'],xlabel="loop count",ylabel="T (K)",ylim=[0,None],filename=folder+"/loopTracker.png")
		if M[0]*(1-threshold) < M[-1] < M[0]*(1+threshold): # if finishes within 0.1% of start, then we've reached steady state
			print("within threshold",threshold)
			break
		print("outside threshold. repeat")
	
	if len(inputFile)>1:
		contour(Ts.T,xs*1e6,ys*1e6,xlabel="r (μm)",ylabel="z (μm)",zlabel="T (K)",title="Steady State Temperature",filename=folder+"/SS.png",flip="y")#,ylim=[0,200],xlim=[0,20])

functionLookup = {
	"run":[main,"run finite element simulation"],
	"resume":[main,"resume an interrupted run"],
	"plot":[easyPlot,"plot probe-averaged temperature vs time"],
	"surface":[surfTemp,"plot T(t,r,z=0), surface temperature contour"],
	"profile":[peakProfile,"plot T(t@Tmax,r,z), temperature contour at hottest timestep"],
	"compare":[compare2analytical,"compare probe T(t) profile to analytical (Cahill) model"],
	"drop":[dropFitting,"used for fitting melt pool dynamics"],
	}

if __name__=='__main__': # only runs if CN2D.py is called directly (not if imported)

	if "--help" in sys.argv:
		for k in functionLookup.keys():
			print(k," "*(10-len(k)),"-",functionLookup[k][1])
		print("options can be strung together: \"python3 FD3D.py run,plot,surface inputs/yourInputFile.txt\"")
		sys.exit()

	# use "keyword in sys.argv[1]" so you can chain: python3 FD3D.py run,plot infile.txt
	if "run" in sys.argv[1] or len(sys.argv)==2: # "python3 FD3D.py run infile.txt" or simply "python3 FD3D.py infile.txt"
		if len(sys.argv)==4:
			main(sys.argv[-2],sys.argv[-1]) # also allow "python3 FD3D.py infile.txt oldRunsName" to pick up where we left off
		else:
			main(sys.argv[-1])
	#if sys.argv[1]=="SS":
	#	loopTilSS(1,.01)
	if "resume" in sys.argv[1]:
		main(sys.argv[-1],resumeFrom=sys.argv[-1])
	if "plot" in sys.argv[1]:			# "python3 FD3D.py plot infile.txt"
		easyPlot(sys.argv[2:])
	if "surface" in sys.argv[1]:
		surfTemp(sys.argv[2])
	if "profile" in sys.argv[1]:
		peakProfile(sys.argv[2])
	if "compare" in sys.argv[1]:		# "python3 FD3D.py compare surfTemp.txt"
		compare2analytical(sys.argv[-1])
	if "drop" in sys.argv[1]:			# dropFitting(inputFile,step)
		dropFitting(sys.argv[-1],sys.argv[-2])	# "python3 FD3D.py drop fitSS surfTemp.txt"
	# because we allow chaining, need to check each keyword individually for our "else" condition:
	keywordsHit = [ s in sys.argv[1] for s in ["run","plot","compare","resume","drop","surface","profile"]]
	if len(sys.argv)>2 and True not in keywordsHit: # "python3 FD3D.py anyOtherFunctionName peakProfile.txt"
		fun=sys.argv[1] ; args=sys.argv[2:]
		print(args)
		c=fun+"(\""+"\",\"".join(args)+"\")"
		print(c)
		exec(c)
		#fun(sys.peakProfile[-1])
#exec(sys.argv[1])

