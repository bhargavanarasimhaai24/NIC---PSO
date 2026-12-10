import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import tkinter as tk
from tkinter import ttk, messagebox


from algorithms import GeneticAlgorithmScheduling

DEFAULT_P = [37,100,22,58,91,54,80,63,87,72,84,57,62,23,69,59,93,90,67,97,28,56,43,60,99,24,77,10,90,81,38,33,31,18,84,29,96,31,15,48,42,83,72,15,36,27,91,56,89,39]

def configure():
    root = tk.Tk()
    root.title('GA Simulation Settings')
    root.geometry('720x540')
    root.columnconfigure(1, weight=1)
    ttk.Label(root, text='GA Task Scheduling Simulator', font=('Arial',18,'bold')).grid(row=0,column=0,columnspan=2,pady=15)
    mode = tk.StringVar(value='Predefined')
    ttk.Label(root,text='Dataset mode').grid(row=1,column=0,padx=15,sticky='w')
    combo=ttk.Combobox(root,textvariable=mode,values=['Predefined','Custom','Faculty demo'],state='readonly')
    combo.grid(row=1,column=1,sticky='ew',padx=15)
    ttk.Label(root,text='Job processing times').grid(row=2,column=0,padx=15,sticky='w')
    jobs=tk.Text(root,height=5,width=45,wrap='word'); jobs.grid(row=2,column=1,padx=15,pady=8,sticky='ew')
    labels=['Machines','Population size','Generations','Crossover probability','Mutation probability','Elite size','Random seed (blank = random)']
    fields=[tk.StringVar() for _ in labels]; entries=[]
    for row,(label,var) in enumerate(zip(labels,fields),3):
        ttk.Label(root,text=label).grid(row=row,column=0,sticky='w',padx=15,pady=4)
        e=ttk.Entry(root,textvariable=var); e.grid(row=row,column=1,sticky='ew',padx=15); entries.append(e)
    def preset(event=None):
        custom=mode.get()=='Custom'; demo=mode.get()=='Faculty demo'
        jobs.configure(state='normal'); jobs.delete('1.0','end'); jobs.insert('1.0',', '.join(map(str,DEFAULT_P if not(custom or demo) else [8,5,12,7,10,4])))
        values=[3,4,2,.8,.1,2,42] if demo else ([3,30,200,.8,.1,2,42] if custom else [4,30,200,.8,.1,2,42])
        for var,v,e in zip(fields,values,entries):
            e.configure(state='normal'); var.set(str(v)); e.configure(state='normal' if custom else 'readonly')
        jobs.configure(state='normal' if custom else 'disabled')
    result=[]
    def start():
        try:
            P=[int(x) for x in jobs.get('1.0','end').replace(',',' ').split()]
            M,N,T=map(lambda v:int(v.get()),fields[:3]); pc,pm=map(lambda v:float(v.get()),fields[3:5]); E=int(fields[5].get()); seed=int(fields[6].get()) if fields[6].get().strip() else None
            if not P or min(P)<=0 or len(P)>500 or not 1<=M<=100 or not 2<=N<=200 or not 1<=T<=2000 or not 0<=E<N or not 0<=pc<=1 or not 0<=pm<=1 or (seed is not None and seed<0):
                raise ValueError('Use positive job times, 1–100 machines, 2–200 chromosomes, 1–2000 generations, probabilities 0–1 and 0 <= elites < population.')
            if len(P)*N*T>5_000_000: raise ValueError('Configuration too large for interactive playback.')
            result.append((P,M,N,T,pc,pm,E,seed)); root.destroy()
        except ValueError as e: messagebox.showerror('Invalid settings',str(e),parent=root)
    combo.bind('<<ComboboxSelected>>',preset); preset()
    ttk.Button(root,text='Start Simulation',command=start).grid(row=10,column=0,columnspan=2,pady=15)
    root.mainloop(); return result[0] if result else None

def record(P,M,N,T,pc,pm,E,seed):
    ga=GeneticAlgorithmScheduling(P,num_machines=M,population_size=N,max_generations=T,crossover_prob=pc,mutation_prob=pm,elite_size=E,seed=seed)
    ga.initialize_population(); frames=[]; best=float('inf'); best_schedule=None; best_loads=None; best_seq=None
    for t in range(T):
        pop=np.array(ga.population); evaluations=[ga.evaluate(c) for c in pop]; fitness=np.array([v[0] for v in evaluations]); order=np.argsort(fitness); k=order[0]
        if fitness[k]<best:
            best=float(fitness[k]); best_schedule=[list(j) for j in evaluations[k][1]]; best_loads=np.array(evaluations[k][2]); best_seq=pop[k].copy()
        weights=np.arange(N,0,-1); probs=weights/weights.sum(); probability=np.empty(N); probability[order]=probs
        frame=dict(pop=pop,fitness=fitness,best=best,loads=best_loads.copy(),schedule=best_schedule,seq=best_seq.copy(),prob=probability,elite=order[:E],pairs=[])
        frames.append(frame)
        if t==T-1: break
        new=[pop[i].copy() for i in order[:E]]
        while len(new)<N:
            a=int(ga.rng.choice(order,p=probs))
            # Exclude all copies of the first parent's permutation.
            eligible=np.array([not np.array_equal(pop[idx],pop[a]) for idx in order])
            identical_fallback=not eligible.any()
            if identical_fallback:
                # A fully converged population has no distinct permutation.
                eligible=order!=a
            second_probs=probs*eligible; second_probs/=second_probs.sum()
            b=int(ga.rng.choice(order,p=second_probs))
            p1,p2=pop[a],pop[b]; cuts=None
            if ga.rng.random()<=pc and len(P)>=2:
                # Demo preference: usually choose two interior cuts, retaining random selection.
                n_jobs=len(P)
                pool=np.arange(1,n_jobs-1) if n_jobs>=4 and ga.rng.random()<0.85 else np.arange(n_jobs)
                l,r=sorted(ga.rng.choice(pool,size=2,replace=False)); cuts=(int(l),int(r))
                def ox(x,y):
                    n=len(x); c=np.full(n,-1,dtype=int); c[l:r+1]=x[l:r+1]; used=set(c[l:r+1]); vals=[y[(r+1+i)%n] for i in range(n) if y[(r+1+i)%n] not in used]; pos=[(r+1+i)%n for i in range(n) if c[(r+1+i)%n]==-1]; c[pos]=vals; return c
                children=[ox(p1,p2),ox(p2,p1)]
            else: children=[p1.copy(),p2.copy()]
            pair=[]
            for j,c in enumerate(children):
                assert np.array_equal(np.sort(c),np.arange(len(P))), "Invalid OX child"
                before=c.copy(); swap=None
                if len(P)>=2 and ga.rng.random()<pm:
                    u,v=ga.rng.choice(len(P),size=2,replace=False); c[u],c[v]=c[v],c[u]; swap=(int(u),int(v))
                assert np.array_equal(np.sort(c),np.arange(len(P))), "Invalid mutated child"
                target=len(new) if len(new)<N else None
                pair.append(dict(a=a,b=b,source=j,before=before,after=c.copy(),cuts=cuts,swap=swap,target=target,second_prob=float(second_probs[np.where(order==b)[0][0]]),identical_fallback=identical_fallback))
                if target is not None: new.append(c.copy())
            frame['pairs'].append(pair)
        ga.population=new
    return frames

def show(P,M,N,T,pc,pm,E,seed):
    frames=record(P,M,N,T,pc,pm,E,seed); LB=max(max(P),(sum(P)+M-1)//M); history=np.array([f['best'] for f in frames]); state=dict(t=0,i=0,o=0,page=0,playing=False)
    fig=plt.figure(figsize=(16,10))
    gs=fig.add_gridspec(2,3,left=.065,right=.96,top=.90,bottom=.34,wspace=.38,hspace=.65,height_ratios=[1.65,1])
    wheel=fig.add_subplot(gs[0,0]); ops=fig.add_subplot(gs[0,1:]); fit=fig.add_subplot(gs[1,0]); conv=fig.add_subplot(gs[1,1]); load=fig.add_subplot(gs[1,2])
    axes=[wheel,ops,fit,conv,load]
    def draw():
        t,i=state['t'],state['i']; f=frames[t]; pairs=f['pairs']; o=min(state['o'],max(0,len(pairs)-1))
        for ax in axes: ax.clear()
        fig.suptitle(f'GA scheduling | Generation {t+1}/{T} | Best = {f["best"]:.0f} | Lower bound = {LB}',fontsize=15)
        ops.set_title('Genetic operations (selected parent pair)'); ops.axis('off')
        order=np.argsort(f['fitness']); probabilities=f['prob'][order]
        palette=plt.get_cmap('tab20')
        colors=[palette(k%20) for k in range(N)]
        selected=[pairs[o][0]['a'],pairs[o][0]['b']] if pairs else []
        wedges,_=wheel.pie(probabilities,colors=colors,startangle=90,counterclock=False,wedgeprops=dict(edgecolor='white',linewidth=.5),radius=1)
        for k,(w,idx) in enumerate(zip(wedges,order)):
            if idx in selected:
                w.set_edgecolor('black'); w.set_linewidth(2.5)
            if N<=12 or k<5 or idx in selected:
                angle=np.deg2rad((w.theta1+w.theta2)/2)
                wheel.text(.78*np.cos(angle),.78*np.sin(angle),f'C{idx+1}',ha='center',va='center',fontsize=7)
        wheel.set_title('Rank-based roulette selection',fontsize=11)
        if selected:
            for j,idx in enumerate(selected):
                k=int(np.where(order==idx)[0][0]); w=wedges[k]; angle=np.deg2rad((w.theta1+w.theta2)/2)
                x,y=np.cos(angle),np.sin(angle)
                wheel.annotate(f'P{j+1}',xy=(x,y),xytext=((1.32+.15*j)*x,(1.32+.15*j)*y),ha='center',va='center',fontsize=9,weight='bold',arrowprops=dict(arrowstyle='->',color='black'))
            wheel.text(.5,-.12,f'P1: C{selected[0]+1} ({f["prob"][selected[0]]:.1%})  |  P2: C{selected[1]+1} ({pairs[o][0]["second_prob"]:.1%} conditional)',transform=wheel.transAxes,ha='center',fontsize=8)
        else:
            wheel.text(.5,-.12,'Final generation: no parent selection',transform=wheel.transAxes,ha='center',fontsize=8)
        wheel.set_xlim(-1.5,1.5); wheel.set_ylim(-1.35,1.35)
        if pairs:
            q1,q2=pairs[o]; a,b=q1['a'],q1['b']; cuts=q1['cuts']; n=len(P)
            # Show all 50 jobs across blocks of up to 25; larger inputs can be paged.
            limit=min(n,50); start=min(state['page']*50,max(0,n-1)); end=min(start+limit,n)
            rows=[(f'Parent 1: C{a+1}',f['pop'][a],0,None,None),(f'Parent 2: C{b+1}',f['pop'][b],1,None,None),('Child 1: OX',q1['before'],0,q1,None),('Child 2: OX',q2['before'],1,q2,None),('Child 1: mutation',q1['after'],0,q1,q1['swap']),('Child 2: mutation',q2['after'],1,q2,q2['swap'])]
            blocks=[list(range(k,min(k+25,end))) for k in range(start,end,25)]
            for bi,positions in enumerate(blocks):
                top=.95-bi*.45; step=.052 if len(blocks)>1 else .10
                for j,k in enumerate(positions):
                    x=.24+j*.75/max(1,len(positions)); ops.text(x,top,str(k+1),transform=ops.transAxes,ha='center',fontsize=6,color='gray')
                for r,(label,seq,source,q,swap) in enumerate(rows):
                    y=top-(r+1)*step; ops.text(0,y,label,transform=ops.transAxes,fontsize=7,va='center')
                    for j,k in enumerate(positions):
                        inside=r<2 and cuts is not None and cuts[0]<=k<=cuts[1]
                        color='#a9dfb5' if inside else '#e5e7eb'
                        if swap and k in swap: color='#f6d29a'
                        ops.text(.24+j*.75/max(1,len(positions)),y,str(seq[k]+1),transform=ops.transAxes,ha='center',va='center',fontsize=7,bbox=dict(boxstyle='square,pad=.12',fc=color,ec='#267341' if inside and k in cuts else 'none',lw=1.2))
            def info(q):
                swap=q['swap']; target=q['target']; return f"swap {tuple(x+1 for x in swap) if swap else 'skipped'}; " + (f"next C{target+1}" if target is not None else 'not retained')
            ops.text(0,.035,f"OX cuts: {tuple(x+1 for x in cuts) if cuts else 'skipped'} (inclusive) | Child 1: {info(q1)} | Child 2: {info(q2)}",transform=ops.transAxes,fontsize=8)
            if q1['identical_fallback']: ops.text(0,.105,'Population converged: no distinct parent sequences available.',transform=ops.transAxes,fontsize=8,color='darkred')
            ops.text(0,-.035,f'Positions {start+1}–{end} of {n} | Green: parent crossover segment; orange: child mutation; grey: other genes',transform=ops.transAxes,fontsize=8)
        else: ops.text(.5,.5,'Final generation\nNo further reproduction',ha='center',va='center',transform=ops.transAxes)
        conv.step(np.arange(1,t+2),history[:t+1],where='post',marker='o',ms=3,label='Best so far'); conv.axhline(LB,ls='--',color='tab:green',label='Lower bound'); conv.set(xlim=(1,max(2,T)),ylim=(LB-1,max(history)+1),xlabel='Generation',ylabel='Makespan',title='Convergence history'); conv.legend(fontsize=8)
        ids=np.arange(1,N+1); colors=['tab:green' if k in f['elite'] else 'tab:blue' for k in range(N)]; fit.bar(ids,f['fitness'],color=colors); fit.axhline(f['best'],ls='--',color='black',label='Overall best'); fit.axvline(i+1,color='tab:orange',lw=2,label='Selected'); fit.set(xlabel='Chromosome ID',ylabel='Makespan',title=f'C{i+1}: fitness {f["fitness"][i]:.0f} | chance {f["prob"][i]*100:.1f}%'); fit.legend(fontsize=7)
        bars=load.barh([f'M{k+1}' for k in range(M)],f['loads']); load.bar_label(bars,fmt='%.0f',padding=3,fontsize=8); load.axvline(LB,color='tab:green',ls='--'); load.set(xlim=(0,max(history)*1.2),xlabel='Total processing time',title='Overall-best machine workloads'); load.invert_yaxis()
        seq=f['pop'][i]; status.set_text('Selected C'+str(i+1)+': '+', '.join('J'+str(j+1) for j in seq[:12])+(' ...' if len(seq)>12 else '')+'\nGreen bars: elites (top ranked). Wheel slices: first-parent rank probabilities; second parent excludes identical sequences when possible.')
        fig.canvas.draw_idle()
    status=fig.text(.065,.265,'',fontsize=9,va='top')
    gen=Slider(fig.add_axes([.24,.195,.64,.025]),'Generation',1,max(2,T),valinit=1,valstep=1)
    chrom=Slider(fig.add_axes([.24,.145,.28,.025]),'Chromosome ID',1,N,valinit=1,valstep=1)
    off=Slider(fig.add_axes([.70,.145,.18,.025]),'Parent pair',1,max(2,(N-E+1)//2),valinit=1,valstep=1)
    speed=Slider(fig.add_axes([.24,.095,.28,.025]),'Delay (ms)',50,1500,valinit=400,valstep=50)
    if T==1: gen.set_active(False)
    if (N-E+1)//2==1: off.set_active(False)
    def change(key,val,limit): state[key]=min(limit,int(val))-1; draw()
    gen.on_changed(lambda v:change('t',v,T)); chrom.on_changed(lambda v:change('i',v,N)); off.on_changed(lambda v:change('o',v,(N-E+1)//2))
    page=Slider(fig.add_axes([.70,.095,.18,.025]),'Job page',1,max(2,(len(P)+49)//50),valinit=1,valstep=1)
    if len(P)<=50: page.set_active(False)
    page.on_changed(lambda v:change('page',v,(len(P)+49)//50))
    timer=fig.canvas.new_timer(interval=400); speed.on_changed(lambda v:setattr(timer,'interval',int(v)))
    def tick():
        if state['playing']:
            if state['t']>=T-1: state['playing']=False
            else: gen.set_val(state['t']+2)
    def toggle(e):
        if not state['playing'] and state['t']==T-1: gen.set_val(1)
        state['playing']=not state['playing']
    def move(d): state['playing']=False; gen.set_val(int(np.clip(state['t']+1+d,1,T)))
    buttons=[]
    for x,label,cb in zip([.17,.32,.47,.62],['Play / Pause','Previous','Next','Reset'],[toggle,lambda e:move(-1),lambda e:move(1),lambda e:move(-T)]):
        b=Button(fig.add_axes([x,.025,.13,.045]),label); b.on_clicked(cb); buttons.append(b)
    timer.add_callback(tick); timer.start(); draw()
    print(f'Initial best: {history[0]:.0f}; final best: {history[-1]:.0f}; lower bound: {LB}')
    for k,jobs in enumerate(frames[-1]['schedule']): print(f'Machine {k+1}: {["J"+str(j+1) for j in jobs]} | Load = {frames[-1]["loads"][k]}')
    plt.show()

if __name__=='__main__':
    settings=configure()
    if settings is not None: show(*settings)

