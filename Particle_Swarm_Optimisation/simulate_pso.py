import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider, CheckButtons
from sklearn.decomposition import PCA
from particle_swarm import ParticleSwarmScheduling

DEFAULT_P = [37,100,22,58,91,54,80,63,87,72,84,57,62,23,69,59,93,90,67,97,28,56,43,60,99,24,77,10,90,81,38,33,31,18,84,29,96,31,15,48,42,83,72,15,36,27,91,56,89,39]
import tkinter as tk
from tkinter import ttk, messagebox
import math


def configure():
    root = tk.Tk()
    root.title("PSO Simulation Settings")
    root.geometry("720x540")
    root.columnconfigure(1, weight=1)
    mode = tk.StringVar(value="Predefined")
    ttk.Label(root, text="PSO Task Scheduling Simulator", font=("Arial", 18, "bold")).grid(row=0,column=0,columnspan=2,pady=15)
    ttk.Label(root,text="Dataset mode").grid(row=1,column=0,sticky="w",padx=15)
    combo=ttk.Combobox(root,textvariable=mode,values=["Predefined","Custom"],state="readonly")
    combo.grid(row=1,column=1,sticky="ew",padx=15)
    ttk.Label(root,text="Job processing times\n(comma or space separated)").grid(row=2,column=0,sticky="w",padx=15)
    jobs=tk.Text(root,height=5,width=45,wrap="word")
    jobs.grid(row=2,column=1,sticky="ew",padx=15,pady=8)
    labels=["Machines","Particles","Iterations","Inertia (w)","Cognitive (c1)","Social (c2)","Random seed (blank = random)"]
    fields=[tk.StringVar() for _ in labels]
    entries=[]
    for row,(label,var) in enumerate(zip(labels,fields),3):
        ttk.Label(root,text=label).grid(row=row,column=0,sticky="w",padx=15,pady=4)
        e=ttk.Entry(root,textvariable=var); e.grid(row=row,column=1,sticky="ew",padx=15,pady=4); entries.append(e)
    def preset(event=None):
        custom=mode.get()=="Custom"
        jobs.configure(state="normal"); jobs.delete("1.0","end")
        jobs.insert("1.0",", ".join(map(str,[8,5,12,7,10,4] if custom else DEFAULT_P)))
        for var,value,e in zip(fields,([3,10,50,.7,1.5,1.5,42] if custom else [4,30,200,.7,1.5,1.5,42]),entries):
            e.configure(state="normal"); var.set(str(value)); e.configure(state="normal" if custom else "readonly")
        jobs.configure(state="normal" if custom else "disabled")
    result=[]
    def start():
        try:
            P=[int(x) for x in jobs.get("1.0","end").replace(","," ").split()]
            M,N,T=map(lambda v:int(v.get()),fields[:3])
            w,c1,c2=map(lambda v:float(v.get()),fields[3:6])
            seed=int(fields[6].get()) if fields[6].get().strip() else None
            if not P or min(P)<=0 or len(P)>500 or not 1<=M<=100 or not 1<=N<=200 or not 1<=T<=2000: raise ValueError("Use 1–500 positive integer jobs, 1–100 machines, 1–200 particles and 1–2000 iterations.")
            if not all(math.isfinite(v) and 0<=v<=5 for v in (w,c1,c2)) or (seed is not None and seed<0): raise ValueError("Coefficients must be between 0 and 5; seed must be nonnegative.")
            if len(P)*N*T>5_000_000: raise ValueError("Configuration too large for interactive playback. Reduce jobs, particles or iterations.")
            result.append((P,M,N,T,seed,w,c1,c2)); root.destroy()
        except ValueError as e: messagebox.showerror("Invalid settings",str(e),parent=root)
    combo.bind("<<ComboboxSelected>>",preset); preset()
    ttk.Button(root,text="Start Simulation",command=start).grid(row=10,column=0,columnspan=2,pady=15)
    root.mainloop()
    return result[0] if result else None

settings=configure()
if settings is None: raise SystemExit
P,M,N,T,SEED,W,C1,C2=settings
LB = max(max(P), int(np.ceil(sum(P)/M)))
pso = ParticleSwarmScheduling(P, num_machines=M, num_particles=N, max_iterations=T, seed=SEED, w=W, c1=C1, c2=C2)
frames = []
for t in range(T):
    fitness = np.empty(N)
    for i in range(N):
        f, schedule, loads = pso.evaluate(pso.positions[i])
        fitness[i] = f
        if f < pso.pbest_fitness[i]:
            pso.pbest_fitness[i] = f
            pso.pbest_positions[i] = pso.positions[i].copy()
        if f < pso.gbest_fitness:
            pso.gbest_fitness = f
            pso.gbest_position = pso.positions[i].copy()
            pso.gbest_schedule = [j.copy() for j in schedule]
    r1 = pso.rng.random(pso.positions.shape)
    r2 = pso.rng.random(pso.positions.shape)
    v = (pso.w*pso.velocities + pso.c1*r1*(pso.pbest_positions-pso.positions)
         + pso.c2*r2*(pso.gbest_position-pso.positions))
    nxt = np.clip(pso.positions+v, 0, 1)
    frames.append(dict(x=pso.positions.copy(), pb=pso.pbest_positions.copy(),
                       gb=pso.gbest_position.copy(), f=fitness.copy(),
                       pf=pso.pbest_fitness.copy(), best=float(pso.gbest_fitness),
                       schedule=[j.copy() for j in pso.gbest_schedule],
                       v=v.copy(), nxt=nxt.copy()))
    pso.velocities = v
    pso.positions = nxt

# One fixed projection for the entire recorded trajectory.
samples=np.concatenate([f['x'] for f in frames])
if min(samples.shape)>=2 and np.any(np.var(samples,axis=0)>0):
    pca=PCA(n_components=2).fit(samples)
    project=pca.transform
    explained=float(pca.explained_variance_ratio_.sum())
else:
    def project(x):
        return np.column_stack((x[:,0],np.zeros(len(x))))
    explained=None
for f in frames:
    for key in ('x','pb','nxt'):
        f[key+'2']=project(f[key])
    f['gb2']=project(f['gb'][None,:])[0]
all_xy = np.concatenate([f[k] for f in frames for k in ('x2','pb2','nxt2')])
lo, hi = all_xy.min(axis=0), all_xy.max(axis=0)
pad = np.maximum((hi-lo)*.08, .01)
history = np.array([f['best'] for f in frames])
fig, axs = plt.subplots(2,2, figsize=(14,8))
fig.subplots_adjust(left=.07,right=.97,top=.88,bottom=.29,wspace=.30,hspace=.48)
ax, conv, fit, load = axs.flat
state = {'t':0,'particle':0,'playing':False,'all_particles':False}

def draw():
    t, i = state['t'], state['particle']
    f = frames[t]
    fig.suptitle(f'PSO scheduling | Iteration {t+1}/{T} | gBest = {f["best"]:.0f} | Lower bound = {LB}',fontsize=15)
    for a in axs.flat: a.clear()
    x, pb, gb = f['x2'], f['pb2'], f['gb2']
    visible = np.arange(N) if state['all_particles'] else np.array([i])
    ax.scatter(x[visible,0],x[visible,1],c='tab:blue',s=25,label='Current particles')
    ax.scatter(pb[visible,0],pb[visible,1],facecolors='none',edgecolors='tab:orange',s=45,label='pBest positions')
    ax.scatter(*gb,marker='*',c='tab:green',s=180,label='gBest',zorder=5)
    ax.scatter(*x[i],facecolors='none',edgecolors='black',s=150,zorder=6,label='Selected particle')
    ax.annotate(f'P{i+1}', x[i], xytext=(8,9), textcoords='offset points',
                fontsize=10, weight='bold', zorder=8)
    if t<T-1:
        d=f['nxt2']-x
        if state['all_particles']:
            others = np.arange(N) != i
            if others.any():
                ax.quiver(x[others,0],x[others,1],d[others,0],d[others,1],angles='xy',scale_units='xy',scale=1,alpha=.25,color='tab:blue')
        ax.quiver(x[i:i+1,0],x[i:i+1,1],d[i:i+1,0],d[i:i+1,1],angles='xy',scale_units='xy',scale=1,alpha=.95,color='tab:blue',zorder=7,label='Next movement')
    if state['all_particles']:
        for k in range(N):
            if k == i: continue
            ax.plot([x[k,0],pb[k,0]],[x[k,1],pb[k,1]],'--',color='tab:orange',lw=.8,alpha=.25)
            ax.plot([x[k,0],gb[0]],[x[k,1],gb[1]],'--',color='tab:green',lw=.8,alpha=.25)
    ax.plot([x[i,0],pb[i,0]],[x[i,1],pb[i,1]],'--',color='tab:orange',lw=2,label='Direction to pBest')
    ax.plot([x[i,0],gb[0]],[x[i,1],gb[1]],'--',color='tab:green',lw=2,label='Direction to gBest')
    ax.set(xlim=(lo[0]-pad[0],hi[0]+pad[0]),ylim=(lo[1]-pad[1],hi[1]+pad[1]),xlabel='PC 1',ylabel='PC 2',title='Particle movement (fixed PCA projection)' if explained is not None else 'Particle movement (first key only)')
    ax.legend(fontsize=7,loc='upper right',ncol=2)
    conv.step(np.arange(1,t+2),history[:t+1],where='post',label='Global best')
    conv.axhline(LB,color='tab:green',ls='--',label='Lower bound')
    conv.set(xlim=(1,max(2,T)),ylim=(LB-1,max(history)+1),xlabel='Iteration',ylabel='Makespan',title='Convergence history')
    conv.legend(fontsize=8)
    ids=np.arange(1,N+1)
    fit.plot(ids,f['f'],'o-',ms=3,label='Current fitness')
    fit.plot(ids,f['pf'],'o-',ms=3,label='Personal best')
    fit.axhline(f['best'],color='tab:green',ls='--',label='Global best')
    fit.axvline(i+1,color='gray',alpha=.5)
    fit.set(xlabel='Particle ID',ylabel='Makespan',title=f'P{i+1}: current={f["f"][i]:.0f}, pBest={f["pf"][i]:.0f}')
    fit.legend(fontsize=8)
    loads=[sum(P[j] for j in jobs) for jobs in f['schedule']]
    bars=load.barh([f'M{k+1}' for k in range(M)],loads,color='tab:blue')
    load.bar_label(bars,fmt='%.0f',padding=3)
    load.axvline(LB,color='tab:green',ls='--')
    load.set(xlim=(0,max(max(history),LB)*1.15),xlabel='Total processing time',title='Global-best machine workloads')
    load.invert_yaxis()
    fig.canvas.draw_idle()

iteration=Slider(fig.add_axes([.23,.19,.65,.025]),'Iteration',1,max(2,T),valinit=1,valstep=1)
particle=Slider(fig.add_axes([.23,.145,.30,.025]),'Select Particle ID',1,max(2,N),valinit=1,valstep=1)
if T==1: iteration.set_active(False)
if N==1: particle.set_active(False)
speed=Slider(fig.add_axes([.72,.145,.16,.025]),'Delay (ms)',50,1500,valinit=400,valstep=50)
checks=CheckButtons(fig.add_axes([.23,.085,.35,.045]), ['Show all particles'], [False])
def toggle_particles(label):
    state['all_particles']=checks.get_status()[0]
    draw()
checks.on_clicked(toggle_particles)
buttons=[]
for x,label in zip([.17,.31,.45,.59],['Play / Pause','Previous','Next','Reset']):
    buttons.append(Button(fig.add_axes([x,.025,.12,.045]),label))
timer=fig.canvas.new_timer(interval=400)
def tick():
    if state['playing']:
        if state['t']>=T-1:
            state['playing']=False
        else: iteration.set_val(state['t']+2)

def change_iteration(val):
    state['t']=min(T,int(val))-1; draw()
def change_particle(val):
    state['particle']=min(N,int(val))-1; draw()
def toggle(event):
    if state['t']==T-1 and not state['playing']: iteration.set_val(1)
    state['playing']=not state['playing']
def move(delta):
    state['playing']=False
    iteration.set_val(int(np.clip(state['t']+1+delta,1,T)))
def reset(event):
    state['playing']=False; iteration.set_val(1)
iteration.on_changed(change_iteration)
particle.on_changed(change_particle)
speed.on_changed(lambda val: setattr(timer,'interval',int(val)))
buttons[0].on_clicked(toggle)
buttons[1].on_clicked(lambda e: move(-1))
buttons[2].on_clicked(lambda e: move(1))
buttons[3].on_clicked(reset)
timer.add_callback(tick)
timer.start()
print(f'Initial best: {history[0]:.0f}; final best: {history[-1]:.0f}; lower bound: {LB}')
print('PCA explained variance:', explained)
draw()
plt.show()
