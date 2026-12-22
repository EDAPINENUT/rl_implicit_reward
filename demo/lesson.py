"""Animate the worked examples in Algorithms 3, 4, 7 and 8 and Section 4.1. Run from any directory with
python demo/lesson.py [dpok | flowgrpo | art | fdfo | compare ...]. See LESSONS.md.
The geometric layers use actual coordinates, and the math layer uses LaTeX.
"""
from pathlib import Path
from functools import lru_cache
from types import SimpleNamespace
from PIL import Image, ImageDraw, ImageFont
import subprocess, tempfile, math, json, sys, time
import numpy as np
import av

if __package__:
    from . import lesson_dynamics as dynamics
else:
    import lesson_dynamics as dynamics

BASE = Path(__file__).resolve().parent
OUT = BASE.parent / 'materials'
W,H = 1920,1080
FPS = 24
METHODS = ['dpok','flowgrpo','art','fdfo']
NAMES = ['DPOK','Flow-GRPO','DiffusionART','FDFO']
CHAPTERS = ['Points','Advantage','Loss inputs','Loss','Directions','Next step','Dynamics']
# Times in the exported films. Animation cues retain the original storyboard coordinates.
TIMES = [0,11,21,34,48,60,70,70+dynamics.METHOD_SECONDS]
CUE_ORIGIN = 3
CUES = [t+CUE_ORIGIN for t in TIMES[:-1]]
BG = '#FFFFFF'; FG = '#192C3B'; MUT = '#40596D'; SUB = '#496176'; LINE = '#CCDDE9'
ACCENT = '#165893'; POS = '#007656'; NEG = '#BD3344'
SKY = '#EBF5FF'; MARK = '#9B3022'
COL = ['#00768D','#B45909','#7244B0','#C03561']
TONES = [ACCENT, ACCENT, ACCENT, ACCENT]
PW,PH = 870,672
PX,PY = 70,212
def frac(x): return min(1.,max(0.,x))
def smooth(t,a,b):
    z=frac((t-a)/(b-a))
    return z*z*(3-2*z)
def rgb(c): return bytes.fromhex(c.lstrip('#')) if isinstance(c,str) else c
def blend(c1,c2,p):
    p=frac(p)
    return tuple(round(a+(b-a)*p) for a,b in zip(rgb(c1),rgb(c2)))
def signed(v,p=3):
    if abs(v)<.5*10**-p:return f"{0:.{p}f}"
    return f"{v:+.{p}f}".replace('-','−')
def num(v,p=3):
    if abs(v)<.5*10**-p:v=0
    return f"{v:.{p}f}".replace('-','−')
def vec(v,p=2):
    return '('+', '.join(num(x,p) for x in v)+')'
def tn(v,p=3):
    return num(v,p).replace('−','-')
def tv(v,p=3):
    return r'\left('+r',\,'.join(tn(x,p) for x in v)+r'\right)'
def dot_sym(v):
    return ACCENT if v==0 else (POS if v>0 else NEG)

@lru_cache(None)
def font(size,style='reg'):
    base=Path('/System/Library/Fonts')
    name,idx={'reg':('HelveticaNeue',0),'bold':('HelveticaNeue',10),'heavy':('HelveticaNeue',1),
              'mono':('Menlo',0),'monob':('Menlo',1),'serif':('Supplemental/Charter',3),
              'italic':('Supplemental/Charter',1)}[style]
    path=base/(name+'.ttc')
    if path.exists(): return ImageFont.truetype(str(path),int(size),index=idx)
    from matplotlib import font_manager as fm
    family='DejaVu Sans Mono' if 'mono' in style else 'DejaVu Serif' if style in ('serif','italic') else 'DejaVu Sans'
    return ImageFont.truetype(fm.findfont(fm.FontProperties(family=family,weight='bold' if style in ('bold','heavy','monob','serif') else 'normal')),int(size))

def txt(im,xy,s,size,c=FG,style='reg',anchor='lm',maxw=1800):
    f=font(size,style)
    if f.getlength(str(s))>maxw:
        size=max(1,int(size*maxw/f.getlength(str(s))))
        f=font(size,style)
    ImageDraw.Draw(im).text(tuple(round(z) for z in xy),str(s),font=f,fill=c,anchor=anchor)
def center(im,x,y,s,size=34,c=FG,style='reg',maxw=1780):
    txt(im,(x,y),s,size,c,style,'mm',maxw)
def line(im,p,q,c=LINE,w=2): ImageDraw.Draw(im).line([tuple(p),tuple(q)],fill=c,width=w)
def circ(im,p,r,c,o=None,w=1):
    x,y=p
    ImageDraw.Draw(im).ellipse((round(x-r),round(y-r),round(x+r),round(y+r)),fill=c,outline=o,width=w)
def chip(im,x,y,tag,col,rad=21):
    circ(im,(x,y),rad,col)
    center(im,x,y+1,tag,int(rad*1.32),BG,'heavy')
def arrow(im,p,q,col,w=5,head=16):
    p,q=np.asarray(p,float),np.asarray(q,float)
    delta=q-p
    size=np.linalg.norm(delta)
    if size<1.5:return
    u=delta/size
    h=min(head,size*.63)
    norm=h*.52*np.array([-u[1],u[0]])
    root=q-h*u
    line(im,p,root+2*u,col,w)
    ImageDraw.Draw(im).polygon([tuple(q),tuple(root+norm),tuple(root-norm)],col)
def cross(im,p,c,r=10):
    line(im,(p[0]-r,p[1]-r),(p[0]+r,p[1]+r),c,4)
    line(im,(p[0]-r,p[1]+r),(p[0]+r,p[1]-r),c,4)

class Math:
    """A single DVI document for all formulas. Typeset at 2x for antialiasing."""
    def __init__(self):
        self.keys={}; self.masks={}; self.inks={}
    def compile(self):
        pre=r"""\documentclass[10pt]{article}
\usepackage{amsmath,amssymb,bm}
\usepackage{lmodern}
\usepackage[T1]{fontenc}
\pagestyle{empty}
\setlength{\textwidth}{60in}
\setlength{\textheight}{18in}
\begin{document}
"""
        doc=pre+r'\newpage '.join(r'\noindent \hbox{$\displaystyle '+s+'$}' for s in self.keys)+r'\end{document}'
        with tempfile.TemporaryDirectory() as td:
            Path(td,'film.tex').write_text(doc)
            for cmd in [['latex','-no-shell-escape','-halt-on-error','-interaction=nonstopmode','film.tex'],
                        ['dvipng','-q','-D','900','-T','tight','-bg','Transparent','-o','eq%d.png','film.dvi']]:
                r=subprocess.run(cmd,cwd=td,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                if r.returncode: raise RuntimeError(r.stdout.decode(errors='replace')[-1700:])
            for i,s in enumerate(self.keys,1):
                self.masks[s]=Image.open(Path(td,f'eq{i}.png')).convert('RGBA').getchannel('A')
    def __call__(self,im,x,y,s,sz=46,c=FG,width=840,anchor='c'):
        self.keys[s]=1
        if not self.masks:return
        k=(s,sz,c,width)
        if k not in self.inks:
            a=self.masks[s]
            factor=min(width/a.width,sz/124.53)
            if 124.53*factor < 28:print('small equation',round(124.53*factor),s,flush=True)
            mask=a.resize((round(a.width*factor),round(a.height*factor)),Image.Resampling.LANCZOS)
            colored=Image.new('RGBA',mask.size,c); colored.putalpha(mask)
            self.inks[k]=colored
        g=self.inks[k]
        im.paste(g,(round(x-(.5 if anchor=='c' else 0)*g.width),round(y-.5*g.height)),g)

# The scalar field is evaluated directly from the two Gaussians in toy.Reward.
# The cached, high resolution texture keeps contour boundaries stable while zooming.
TERRAIN_COLORS = np.array([[249,252,255],[240,248,255],[231,244,255],[221,239,254],[211,234,252],[198,227,251],
                  [183,219,250],[168,211,248],[152,202,245],[134,191,240],[115,180,234]],np.float32)

@lru_cache(None)
def terrain():
    peaks=np.asarray(json.loads((BASE/'lesson_data.json').read_text())['dpok']['peaks'])
    size=4200
    out=Image.new('RGB',(size,size))
    grid=np.linspace(-5.,5.,size,dtype='f',endpoint=False)+5/size
    lut=TERRAIN_COLORS
    for y in range(0,size,100):
        a=-grid[y:y+100,None]
        val=sum(amp*np.exp(-2*((grid-x0)**2+(a-y0)**2)) for (x0,y0),amp in zip(peaks.astype('f'),(1.,.5)))
        z=val*10; ix=np.floor(z).astype(int)
        edge=np.minimum(z-ix,ix+1-z)
        edge=np.maximum(0,1-edge/(.018+.015*val))*(val>.05)
        colors=lut[ix]-edge[...,None]*np.array([43,30,18],np.float32)
        out.paste(Image.fromarray(colors.clip(0,255).astype('uint8')),(0,y))
    return out
@lru_cache(10)
def chart_bg(cx,cy,scale):
    # Render all moving geometry at double resolution.
    w,h=2*PW,2*PH
    s=scale*2
    pix=terrain().width/10
    l,t=(cx+5)*pix-w/2*pix/s,(5-cy)*pix-h/2*pix/s
    im=terrain().transform((w,h),Image.Transform.AFFINE,(pix/s,0,l,0,pix/s,t),Image.Resampling.BILINEAR,fillcolor='#F9FCFF')
    d=ImageDraw.Draw(im,'RGBA')
    step=1. if scale<245 else .5
    for i in range(-10,11):
        j=i*step
        x,y=w/2+(j-cx)*s,h/2-(j-cy)*s
        if 0<x<w:
            d.line((x,0,x,h),fill=(56,110,156,36),width=2)
            if 124<x<w-60:txt(im,(x,h-34),f'{j:g}',43,'#506D84','mono','mm')
        if 0<y<h:
            d.line((0,y,w,y),fill=(56,110,156,36),width=2)
            if 45<y<h-90:txt(im,(20,y),f'{j:g}',43,'#506D84','mono')
    return im
def camera(a,b,f):
    return (a[0]*(1-f)+b[0]*f,1/((1-f)/a[1]+f/b[1]))
def badge_positions(points,obstacles):
    # Choose a collision-free position with short leaders, stable over the hold.
    choices=[]; occupied=list(obstacles)
    for p in points:
        candidates=[]
        for radius in [89,132,174]:
            for i in [1,3,5,7,0,2,4,6]:
                angle=math.pi/4*i
                a=p+radius*np.array([math.cos(angle),-math.sin(angle)])
                room=min(a[0]-130,2*PW-68-a[0],a[1]-60,2*PH-116-a[1])
                dist=min(np.linalg.norm(q-a) for q in occupied)
                cost=max(0,-room)*8+max(0,94-dist)*3+radius*.18
                candidates.append((cost,a))
        a=min(candidates,key=lambda v:v[0])[1]; occupied.append(a);choices.append(a)
    return choices

class Plane:
    def __init__(self,camera):
        self.center,self.s=camera
        self.im=chart_bg(*self.center,self.s).copy()
    def xy(self,v):return (np.array(v)-self.center)*[2*self.s,-2*self.s]+[PW,PH]
    def labels(self,points,tags,block=None,appear=None):
        pp=self.xy(points)
        locations=badge_positions(pp,self.xy(block) if block is not None else pp)
        for i,(p,q) in enumerate(zip(pp,locations)):
            show=appear[i] if appear is not None else 1.
            if show<.05:continue
            dest=p+(q-p)*show
            v=(q-p)/np.linalg.norm(q-p)
            if show>.45:line(self.im,p+v*20,dest-v*30,COL[i],3)
            chip(self.im,*dest,tags[i],COL[i],max(3,int(37*show)))
    def dots(self,pts,filled=True,rad=21):
        for i,p in enumerate(self.xy(pts)):
            circ(self.im,p,rad,COL[i] if filled else BG, BG if filled else COL[i],5)
    def paste(self,im): 
        im.paste(self.im.resize((PW,PH),Image.Resampling.LANCZOS),(PX,PY))
        ImageDraw.Draw(im).rectangle((PX,PY,PX+PW,PY+PH),outline='#C6DAEC',width=2)
def plot_caption(im,s):center(im,PX+PW/2,921,s,28,MUT,'reg',PW+10)
def note(im,s):
    d=ImageDraw.Draw(im)
    d.rounded_rectangle((66,956,1854,1065),radius=11,fill=SKY)
    d.rounded_rectangle((66,956,74,1065),radius=4,fill='#82B7E7')
    center(im,960,1010,s,37,'#163F61','reg',1720)
def label(im,x,y,s,c=SUB):
    txt(im,(x,y),s,27,c,'bold','lm',865)
def show(im,p,fn):
    if p<=0:return
    if p>=1:fn(im);return
    other=im.copy()
    fn(other)
    im.paste(Image.blend(im,other,p))
def bar(im,x,y,v,maxval,color,length=130):
    line(im,(x-length,y),(x+length,y),LINE,3)
    line(im,(x,y-18),(x,y+18),SUB,2)
    end=x+length*v/max(maxval,1e-8)
    if abs(end-x)>1:
        line(im,(x,y),(end,y),color,12)
        circ(im,(end,y),6,color)


class Film:
    times = TIMES
    poster = 57
    chapters = CHAPTERS
    previews = [0,4,9,17,25,31,46,57,64,69,71,76,82,89,93,97]
    def __init__(self,m):
        self.m=m; self.idx=METHODS.index(m);self.name=NAMES[self.idx]
        self.sample=self.idx<2; self.pair=m=='fdfo'
        self.tags=['+','−'] if self.pair else list('ABCD')
        self.tone=TONES[self.idx]
        self.eq=Math()
        self.algo=[3,4,7,8][self.idx]
        raw=json.loads((BASE/'lesson_data.json').read_text())[m]
        self.a=SimpleNamespace(**{k:np.array(v) if type(v)==list else v for k,v in raw.items()})
        self.a.n=len(self.a.r)
        self.focus=0 if self.pair else 2
        self.mode='Sample-wise' if self.sample else 'Group-wise'
        self.kicker=self.mode+' update    /    Algorithm '+str(self.algo)
        self.wide=(np.array([0.,.03]),144.)
        self.zoom=(np.array([-.64,.93]),472.) if not self.pair else (np.array([-.43,.89]),514.)
        self.pred=(np.array([-.56,.93]),457.) if not self.pair else (np.array([-.48,.9]),490.)
        self._from_at=-1
        self.us=['One peak, four rewards','One peak, four rewards',
                 'One peak, four rewards','Two branches around one reward peak'][self.idx]
        self.titles=[self.us,['What did the value network expect?','Which points beat the group average?',
             'Center each reward on the group mean','Turn a reward gap into two advantages'][self.idx],
             ['Score a stored DDIM transition','Score a stored SDE transition',
             'Average the weighted offsets','Turn the branch gap into a direction'][self.idx],
             'How much does each point add to the loss?',
             'Each prediction gets its own direction' if self.sample else 'Every prediction gets the same direction',
             'Where would the points move next?']
    def heading(self,im,stage,title=None):
        txt(im,(72,56),self.name,37,MARK,'heavy')
        offset=72+font(37,'heavy').getlength(self.name)
        line(im,(offset+29,39),(offset+29,73),LINE,2)
        txt(im,(offset+56,57),self.kicker,30,MUT,'bold')
        txt(im,(1847,56),f'{stage+1:02d}    {self.chapters[stage].upper()}',28,self.tone,'bold','rm')
        # Preserve the original progress marks. The extra mark opens with Dynamics.
        count = max(len(self.chapters)-1, stage+1)
        for k in range(count):
            x=1513-45*(count-1-k)
            line(im,(x,56),(x+32,56),self.tone if k<=stage else LINE,5)
        txt(im,(69,140),title or self.titles[stage],62,FG,'heavy',maxw=1780)
    def header_row(self,im,yy,labels,xs,r=1848,l=995):
        ImageDraw.Draw(im).rounded_rectangle((l,yy-32,r,yy+34),7,fill='#F1F7FD')
        for x,s in zip(xs,labels):center(im,x,yy,s,28,MUT,'bold')
        line(im,(l,yy+35),(r,yy+35),LINE,2)
    def row_y(self,i,top=453,dy=91):
        return top+i*dy if not self.pair else top+dy*(.5+i*1.7)
    def left_points(self,im,t,stage):
        a=self.a
        z=smooth(t,4.3,7.55) if stage==0 else 1.
        plot=Plane(camera(self.wide,self.zoom,z))
        peak=plot.xy(a.peak)
        if t<6.0:
            for s in range(2):
                f=(max(0,t-3)*.6+s*.5)%1
                circ(plot.im,peak,47+f*167,None,blend('#B4D6EE',ACCENT,1-f),5)
        if stage==0:pop=[smooth(t,6.15+i*.83,6.7+i*.83) for i in range(a.n)]
        else:pop=[1]*a.n
        for i,p in enumerate(plot.xy(a.x)):
            circ(plot.im,p,12+8*pop[i],COL[i],BG,5)
            if stage==1 and t>=17 and t<22:
                g=smooth(t,17+i*.56,17.7+i*.56)
                if g: circ(plot.im,p,22+31*g,None,dot_sym(a.A[i]),4)
        plot.labels(a.x,self.tags,appear=pop)
        plot.paste(im)
        if stage==0:
            plot_caption(im,'Staircase reward   ·   Each contour adds 0.1')
        else:
            plot_caption(im,'Green rings show positive advantages. Red rings show negative ones.' if 17<=t<22 else 'Each color follows one point.')
    def points(self,im,t):
        a=self.a
        self.left_points(im,t,0)
        label(im,996,247,'ILLUSTRATIVE ENDPOINTS     /     '+('TWO BRANCHES' if self.pair else 'ONE PROMPT'))
        self.eq(im,1420,336,r'r(x)=\frac{\lfloor 10\,R_{\mathrm{smooth}}(x)\rfloor}{10}',52)
        self.header_row(im,448,['Point','Position','Reward'],[1054,1370,1743])
        for i in range(a.n):
            y=self.row_y(i,536,86)
            p=smooth(t,6.15+.83*i,6.7+.83*i)
            chip(im,1054,y,self.tags[i],COL[i],24)
            center(im,1370,y,vec(a.x[i]),39,FG,'mono')
            if p>0:
                center(im,1743,y,num(a.r[i],1),43,blend(BG,ACCENT,p),'monob')
            else:
                line(im,(1727,y),(1759,y),LINE,3)
        line(im,(995,844),(1848,844))
        show(im,smooth(t,9.55,10.15),lambda g:self.eq(g,1420,895,
              r'\bar r='+ (r'(0.9+0.2)/2' if self.pair else r'(0.9+0.7+0.4+0.2)/4')+r'=0.55',40,self.tone))
        note(im, ('Start with a pair that split from the same state.' if self.pair else
                  'Zoom in on the higher peak and follow four points on different reward levels.') if t<7.5 else
                 ('The two branches share a starting state. Their final rewards differ by 0.7.' if self.pair else
                  'Watch point C. Its reward is 0.4. Whether that is good depends on the baseline.'))
    def advantage(self,im,t):
        a=self.a; j=self.focus; E=self.eq
        self.left_points(im,t,1)
        formulas=[r'A_i=r_i-V_\omega(x_t^{(i)},t)',
                  r'A_i=\frac{r_i-\bar r}{\operatorname{std}(r)+10^{-6}}',
                  r'A_i=r_i-\bar r', r'A_\pm=r_\pm-\bar r=\pm\frac{\Delta r}{2}']
        E(im,1420,277,formulas[self.idx],52)
        caption=['Use the given value predictions at t = 0.5.',
                 'Group mean  0.55     /     Population SD  0.2693',
                 'The four advantages sum to zero.',
                 'A and D form the + and − branches. Their mean is 0.55.'][self.idx]
        center(im,1420,380,caption,32,MUT,'reg',842)
        self.header_row(im,458,['Point','Reward','Value' if self.m=='dpok' else 'Mean','Advantage'],
                        [1044,1198,1377,1658])
        for i in range(a.n):
            y=self.row_y(i,541,74)
            chip(im,1044,y,self.tags[i],COL[i],21)
            center(im,1198,y,num(a.r[i],1),35,FG,'mono')
            center(im,1377,y,num(a.V[i] if self.m=='dpok' else a.rbar,2),35,MUT,'mono')
            p=smooth(t,16.5+i*.56,17.12+i*.56)
            c=dot_sym(a.A[i])
            if p>0:
                bar(im,1575,y,a.A[i]*p,max(abs(a.A)),c,82)
                center(im,1760,y,signed(a.A[i]),35,blend(BG,c,p),'monob')
        line(im,(995,814),(1848,814))
        example=[r'A_{\mathrm C}=0.40-0.28=+0.12',
                 r'A_{\mathrm C}=\frac{0.40-0.55}{0.2693+10^{-6}}\simeq-0.557',
                 r'A_{\mathrm C}=0.40-0.55=-0.15',
                 r'A_+=+0.35,\qquad A_-=-0.35'][self.idx]
        show(im,smooth(t,19,19.7),lambda g:E(g,1420,882,example,42,COL[j]))
        note(im,(['Compare each reward with what the value network predicted at its own state.',
                  'Subtract the group mean, then divide by the population standard deviation.',
                  'Weight each position by how far its reward lies above or below the group mean.',
                  'Swapping the branch labels flips both signs.'][self.idx] if t<19 else
                 ['C beats its own prediction, so its sampled transition gets positive weight.',
                  'C falls below the group mean. The other rewards set the scale of its penalty.',
                  'C has a negative advantage, but it will still help choose the direction for every point.',
                  'Each branch contributes half the reward gap, with opposite signs.'][self.idx]))
    def input_plot(self,im,t):
        a=self.a
        plot=Plane(self.pred if self.sample else self.zoom)
        if self.sample:
            j=self.focus
            focus=(np.array([-.974,.777]),880.)
            f=smooth(t,24.3,26.7)
            plot=Plane(camera(self.pred,focus,f))
            for i in range(a.n):
                c=COL[i] if i==j else blend(COL[i],'#D0E2F3',.78)
                p=plot.xy(a.mu[i]); q=plot.xy(a.x_s[i])
                if i==j:
                    k=smooth(t,26.9,28.3)
                    h=plot.xy(a.x_t[i])
                    if k<1:
                        circ(plot.im,h,20,BG,MUT,6)
                        txt(plot.im,(h[0]+43,h[1]-20),'Stored state',49,FG,'bold')
                    if 0<k and t<29.4:arrow(plot.im,h,h+k*(p-h),blend('#DCEBF7',MUT,1-smooth(t,28.6,29.4)),7,30)
                    if k>.6:
                        circ(plot.im,p,27,BG,c,9)
                        txt(plot.im,(p[0]-40,p[1]+76),'Mean',52,FG,'bold','mm')
                    u=smooth(t,28.9,30.4)
                    if u>0:arrow(plot.im,p+(q-p)*.07,p+(q-p)*u,c,10,38)
                    if u>.9:
                        circ(plot.im,q,24,c,BG,6)
                        txt(plot.im,(q[0]+40,q[1]-13),'Sample',52,FG,'bold')
                    if u==1:
                        chip(plot.im,q[0],q[1]-82,'C',c,35)
                else:
                    circ(plot.im,p,18,BG,c,5)
                    circ(plot.im,q,16,c)
            cap='Point C   ·   The colored arrow is the sampled residual.' if t>29.3 else 'Point C   ·   Predict the mean from the stored state.'
        elif not self.pair:
            f=smooth(t,24.35,25.15)
            ctr=plot.xy(a.xbar)
            for i,p in enumerate(plot.xy(a.x)):
                k=smooth(t,25.6+i*.53,26.45+i*.53)
                if k>0:
                    line(plot.im,ctr,ctr+k*(p-ctr),blend('#F0F7FE',COL[i],.68),5)
            # The signed, centered contributions converge to their average.
            k=smooth(t,27.7,29.1); g=smooth(t,30.4,32.4)
            if k:
                for i,d in enumerate(a.contrib):
                    vec_d=(1-g)*d+g*a.C
                    q=ctr+vec_d*[1820,-1820]*k
                    arrow(plot.im,ctr,q,blend(COL[i],ACCENT,g),10,36)
            plot.dots(a.x)
            plot.labels(a.x,self.tags)
            if f:
                cross(plot.im,ctr,FG,round(17*f))
            cap=('The cross marks the mean of the four positions.' if t<27.7 else 'Each arrow shows one advantage times its offset.' if t<31 else 'The blue arrow is the average of all four contributions.')
        else:
            p,q=plot.xy(a.x)
            arrow(plot.im,q,q+smooth(t,25.3,27.85)*(p-q),ACCENT,10,43)
            plot.dots(a.x);plot.labels(a.x,self.tags)
            cap='The position difference points from the − branch to the + branch.'
        plot.paste(im);plot_caption(im,cap)
    def inputs(self,im,t):
        self.input_plot(im,t)
        a=self.a; j=self.focus
        E=self.eq
        def reveal(time,y,s,sz=44,c=FG):
            show(im,smooth(t,time,time+.54),lambda g:E(g,1420,y,s,sz,c,838))
        if self.sample:
            label(im,995,237,'POINT C     /     '+('DDIM    η = 0.75' if self.m=='dpok' else 'SDE    η² = 1/8')+'     /     t = 0.50   to   s = 0.25',COL[2])
            E(im,1420,316,r'\mu_i=\alpha x_t^{(i)}-\beta v_\theta(x_t^{(i)},t)',47)
            reveal(24.55,402,r'\alpha\simeq '+tn(a.alpha,4)+r',\quad\beta\simeq '+tn(a.b,4)+r',\quad\sigma^2=\tfrac{1}{32}',38,MUT)
            reveal(25.5,481,r'x_t^{(\mathrm C)}='+tv(a.x_t[j],2)+r',\quad v_{\mathrm C}\simeq '+tv(a.v[j],3),38)
            reveal(27.35,561,r'\mu_{\mathrm C}='+tv(a.mu[j],2)+r',\quad x_s^{(\mathrm C)}='+tv(a.x_s[j],2),39,FG)
            reveal(29.0,642,r'\delta_{\mathrm C}=x_s^{(\mathrm C)}-\mu_{\mathrm C}='+tv(a.delta[j],2),43,COL[j])
            if t>=30.55:line(im,(994,695),(1848,695))
            reveal(30.55,770,r'\log p_{\mathrm C}=-\frac{\|\delta_{\mathrm C}\|^2}{2\sigma^2}',44)
            reveal(32.1,877,r'=-\frac{0.10^2+0.20^2}{2/32}='+tn(a.logp[j],2),44,ACCENT)
            note(im,'At the stored state, the model predicts the mean of the next transition.' if t<28.95 else
                 'Subtract that mean from the observed next state. Keep the sample fixed.' if t<31.3 else
                 'The Gaussian log density drops with squared distance. We omit its constant term.')
        elif not self.pair:
            label(im,995,237,'COVARIANCE     /     FOUR ENDPOINTS')
            E(im,1420,315,r'\bar C=\tfrac14\sum\nolimits_{j=1}^4 A_j(x_j-\bar x)',47)
            reveal(24.65,413,r'\bar x='+tv(a.xbar,3),40,MUT)
            reveal(26.4,501,r'A_{\mathrm C}(x_{\mathrm C}-\bar x)=-0.15\, '+tv(a.x[j]-a.xbar,3),38,COL[j])
            reveal(27.7,578,r'\simeq '+tv(a.contrib[j],5),42,COL[j])
            reveal(29.1,670,r'\bar C\simeq '+tv(a.C,5),42)
            reveal(30.15,759,r'\operatorname{RMS}(\bar C)\simeq '+tn(a.rms,5),41,MUT)
            reveal(31.55,869,r'G=\frac{\bar C}{\operatorname{RMS}(\bar C)}\simeq '+tv(a.G,3),46,ACCENT)
            note(im,'Measure every endpoint from the same center, then weight its offset by its advantage.' if t<27.7 else
                 'C lies below and left of the mean. Its negative advantage reverses that offset.' if t<31.55 else
                 'Average all four weighted offsets and normalize once. Every prediction will use this G.')
        else:
            label(im,995,237,'PAIR DIFFERENCES     /     TWO DIMENSIONS')
            E(im,1420,318,r'\Delta r=r_+-r_-=0.90-0.20=0.70',44)
            reveal(25.7,414,r'\Delta x=x_+-x_-='+tv(a.dx,2),44)
            reveal(27.55,526,r'Z=\frac{\|\Delta x\|^2}{2}+4\times 10^{-6}',45)
            reveal(28.65,641,r'=\frac{0.66^2+0.62^2}{2}+4\times10^{-6}',42,MUT)
            reveal(29.75,735,r'='+tn(a.Z,6),44,FG)
            reveal(31,858,r'H=\frac{\Delta r\,\Delta x}{Z}\simeq '+tv(a.H,3),48,ACCENT)
            note(im,'Subtract the lower-scoring position from the higher-scoring one.' if t<27.5 else
                 'The denominator is the mean squared coordinate gap plus a small stabilizer.' if t<31 else
                 'Swapping the labels reverses both differences, so their product stays the same.')


    def loss(self,im,t):
        a=self.a; j=self.focus; E=self.eq
        ex='+' if self.pair else r'\mathrm{C}'
        line(im,(955,225),(955,911))
        label(im,76,250,'ONE STORED STEP     /     t = 0.50')
        label(im,1001,250,'EACH TERM IN THE MEAN')
        def rev(u,y,s,sz=46,c=FG):
            show(im,smooth(t,u,u+.5),lambda img:E(img,505,y,s,sz,c,835))
        if self.sample:
            rev(36,351,r'\ell_i=-\operatorname{sg}(A_i)\log p_i',54)
            rev(37.65,456,r'\log p_i=-\frac{\|x_s^{(i)}-\mu_i\|^2}{2\sigma^2}',45,MUT)
            rev(39,579,r'\ell_{\mathrm C}\simeq -('+tn(a.A[j],4)+r')\,(-0.80)',46,COL[j])
            rev(40.5,670,r'\ell_{\mathrm C}\simeq '+tn(a.ell[j],5),49,COL[j])
        else:
            sym='H' if self.pair else 'G'
            rev(36,334,r'\mu_i=\mu_0^{(i)}=x_t^{(i)}-t\,v_\theta(x_t^{(i)},t)',46)
            rev(37.45,419,r'\mu_{'+ex+'}='+tv(a.x_t[j],2)+r'-0.5\, '+tv(a.v[j],2),39,MUT)
            fac=r'-\frac{1}{t}' if self.pair else '-'
            rev(38.75,520,r'\ell_i='+fac+r'\langle\mu_i,\operatorname{sg}('+sym+r')\rangle',48)
            rev(40.2,624,r'\ell_{'+ex+'}='+('-2' if self.pair else '-')+r'\langle '+tv(a.mu[j],2)+r',\,'+sym+r'\rangle',42,COL[j])
            rev(41.05,698,r'\simeq '+tn(a.ell[j],5),45,COL[j])
        line(im,(73,752),(894,752))
        rev(44.65,848,(r'L=\tfrac12(\ell_+ +\ell_-)\simeq ' if self.pair else r'L=\frac{1}{4}\sum_{i=1}^{4}\ell_i\simeq ')+tn(a.L,5),54,ACCENT)
        xs=[1042,1220,1480,1743] if self.sample else [1042,1285,1554,1754]
        ImageDraw.Draw(im).rounded_rectangle((994,303,1848,385),7,fill='#F1F7FD')
        for x,eq in zip(xs,(['i','A_i',r'\log p_i',r'\ell_i'] if self.sample else
                        ['i',r'\mu_i',r'\mu_i\!\cdot\!H' if self.pair else r'\mu_i\!\cdot\!G',r'\ell_i'])):
            E(im,x,345,eq,42,MUT)
        line(im,(994,386),(1848,386))
        for i in range(a.n):
            y=self.row_y(i,449,103)
            if i==j:
                ImageDraw.Draw(im).rounded_rectangle((991,y-42,1851,y+42),10,SKY)
            chip(im,xs[0],y,self.tags[i],COL[i],21)
            val1=signed(a.A[i],3) if self.sample else vec(a.mu[i])
            val2=num(a.logp[i],2) if self.sample else num(a.dot[i],3)
            center(im,xs[1],y,val1,36 if self.sample else 32,FG,'mono',290)
            center(im,xs[2],y,val2,35,FG,'mono',162)
            p=smooth(t,(40.1 if self.sample else 40.8) if i==j else 41.8+.68*i,
                     (40.65 if self.sample else 41.35) if i==j else 42.35+.68*i)
            if p>0:center(im,xs[3],y,signed(a.ell[i],4),35,blend(BG,ACCENT,p),'monob',196)
        line(im,(994,821),(1848,821))
        show(im,smooth(t,44.65,45.2),lambda g:center(g,1422,881,
              'Sum  '+num(a.ell.sum(),5)+'    ÷    '+str(a.n)+'    ≈    '+num(a.L,5),36,ACCENT,'bold',823))
        note(im,(('Multiply each log probability by its own frozen advantage and change the sign.' if self.sample else
                  'In two dimensions the factor 2 / D is one. The shared vector stays fixed during differentiation.')
                 if t<41.6 else
                 ('The advantage is a weight. The model changes the probability of that one transition.' if self.sample else
                  'The shared vector stays fixed. The loss differs because each prediction starts in a different place.')
                 if t<45.3 else
                 'Average the terms, then differentiate the loss with respect to each prediction.'))
    def directions(self,im,t):
        a=self.a; E=self.eq
        lengths=np.linalg.norm(a.d,axis=1)
        scale=.25/lengths.max()
        target=a.mu+scale*a.d
        plot=Plane((np.array([-.51,.90]),432.))
        mus=plot.xy(a.mu); dest=plot.xy(target)
        if self.sample:
            for i,p in enumerate(plot.xy(a.x_s)):
                line(plot.im,mus[i],p,blend('#F7FAFF',COL[i],.51),4)
                cross(plot.im,p,COL[i],14)
        for i in range(a.n):
            start=53.4+(i*.79 if self.sample else 0)
            u=smooth(t,start,start+1.25)
            arrow(plot.im,mus[i],mus[i]+u*(dest[i]-mus[i]),COL[i] if self.sample else ACCENT,11,39)
        plot.dots(a.mu,False,22)
        block=np.vstack((a.mu,target,a.x_s)) if self.sample else np.vstack((a.mu,target))
        plot.labels(a.mu,self.tags,block)
        plot.paste(im)
        plot_caption(im,'Rings mark predictions. Crosses mark next states.' if self.sample else
                     'The arrows start at the clean predictions.')
        eq=[r'-\nabla_{\mu_i}\ell_i=\frac{A_i}{\sigma^2}\,(x_s^{(i)}-\mu_i)']*2+[
            r'-\nabla_{\mu_i}\ell_i=G',r'-\nabla_{\mu_i}\ell_i=\frac{H}{t}=2H']
        E(im,1420,287,eq[self.idx],51)
        f=['W = I    /    Only the matching transition contributes.']*2+[
           'W = U    /    Each row uses all four endpoints.','W = U    /    Both rows use the same pair.']
        center(im,1420,401,f[self.idx],31,self.tone,'bold',847)
        self.header_row(im,483,['Point','Advantage','Descent vector'],[1050,1282,1632])
        for i in range(a.n):
            y=self.row_y(i,566,76)
            chip(im,1050,y,self.tags[i],COL[i],21)
            center(im,1282,y,signed(a.A[i]),35,dot_sym(a.A[i]),'mono')
            start=53.4+(i*.79 if self.sample else 0)
            p=smooth(t,start,start+.86)
            if p>0:center(im,1632,y,vec(a.d[i],3),36,blend(BG,COL[i] if self.sample else ACCENT,p),'mono',410)
        line(im,(998,847),(1846,847))
        center(im,1420,900,'All arrows use one display scale within this plot.',30,MUT,'reg',841)
        note(im,(['Positive advantages pull means toward their samples. Negative ones push them away.']*2+
                 ['All four predictions receive G, including the ones with negative advantages.',
                  'The positive and negative branches get the same vector, scaled by the inverse time.'])[self.idx]
              if t<57.65 else
              ['C moves toward its sampled next state. D moves away from its own sample.',
               'The rewards are standardized together, yet C still moves away from its own sampled transition.',
               'C has a negative advantage. Its prediction still moves up and left with the group.',
               'Both branches move in the direction from the lower reward to the higher one.'][self.idx])
    def next_step(self,im,t):
        a=self.a; E=self.eq
        j=self.focus; tag='+' if self.pair else r'\mathrm C'
        # Output step and endpoint illustration are separate. Do not integrate a new trajectory.
        first=t<67.65
        old,new=(a.mu,a.mu_new) if first else (a.x,a.x_new)
        p=smooth(t,64.15,66.35) if first else smooth(t,68,70.1)
        zoom=[7.,1.,6.,1.4][self.idx]
        plot=Plane((np.array([-.64,.96]),433.))
        shown=old+zoom*(new-old)
        for i,(u,v) in enumerate(zip(plot.xy(old),plot.xy(shown))):
            q=u+p*(v-u)
            arrow(plot.im,u,q,COL[i] if self.sample else ACCENT,10,32)
            circ(plot.im,u,20,BG,COL[i],6)
            if p>.14:circ(plot.im,q,12,COL[i],BG,3)
        plot.labels(old,self.tags,np.concatenate([old,shown]))
        plot.paste(im)
        plot_caption(im,('Predicted means' if first else 'Illustrative endpoints')+
                     '   ·   '+(f'Displacements enlarged ×{zoom:g}' if zoom!=1 else 'True displacement scale'))
        label(im,995,238,'ONE OUTPUT STEP     /     INDEPENDENT MEANS' if first else 'ENDPOINT EXAMPLE     /     FIXED OFFSETS')
        if first:
            E(im,1420,333,r"\mu_i'=\mu_i+\frac{0.08}{"+str(a.n)+r"}\left(-\nabla_{\mu_i}\ell_i\right)",47)
        else:
            E(im,1420,333,r"x_i'=x_i+(\mu_i'-\mu_i)",50)
        self.header_row(im,451,['Point','Start','After one step'],[1048,1287,1651])
        for i in range(a.n):
            y=self.row_y(i,533,75)
            chip(im,1048,y,self.tags[i],COL[i],21)
            center(im,1285,y,vec(old[i],2),33,MUT,'mono',284)
            if p>0:center(im,1650,y,vec(new[i],3),35,blend(BG,COL[i],p),'monob',383)
        line(im,(998,825),(1848,825))
        if first:
            show(im,smooth(t,65.1,65.65),lambda g:E(g,1420,888,r"L:\quad "+tn(a.L,5)+r"\ \longrightarrow\ "+tn(a.L_new,5),44,ACCENT))
        else:
            show(im,smooth(t,69.6,70.2),lambda g:E(g,1420,887,
                 r"\Delta x_{"+tag+r"}\simeq "+tv(a.update[j],4),43,ACCENT))
        note(im,('Take a gradient step on each mean. The loss average contributes the factor 1 / '+str(a.n)+'.') if first else
             'Hold the offset from prediction to endpoint fixed. A shared network can move these points differently.')
    def scene(self,t):
        idx=min(len(self.chapters)-1, int(np.searchsorted(CUES,t,side='right'))-1)
        im=Image.new('RGB',(W,H),BG)
        self.heading(im,idx)
        [self.points,self.advantage,self.inputs,self.loss,self.directions,self.next_step][idx](im,t)
        return im
    def prepare(self):
        for t in [13,22,36,50,62,67,72]:
            self.scene(t)
        self.eq.compile()
        self.dynamics = Dynamics(self)
    def frame(self,seconds):
        if seconds >= self.times[-2]:
            return self.dynamics.frame(seconds - self.times[-2])
        t=seconds+CUE_ORIGIN
        # Preserve the time for transitions, use cached stills for comfortable reading pauses.
        for a,b in [(10.25,14),(19.88,22),(22.15,24),(33,37),(45.42,51),
                    (58.05,63),(66.58,67.65),(70.33,73)]:
            if a<=t<b:t=a;break
        if getattr(self,'_prev',-1)==t:return self._saved
        im=self.scene(t)
        for start in [*CUES[1:-1],67.65]:
            if start<=t<start+.32:
                if self._from_at!=start:
                    self._from_at=start;self._from=self.scene(start-.01)
                im=Image.blend(self._from,im,smooth(t,start,start+.32))
        self._prev,self._saved=t,im
        return im
    def encode(self,out=None):
        self._from_at=-1
        stem='flow_'+self.m
        dst=(out or OUT); dst.mkdir(parents=True,exist_ok=True)
        self.prepare()
        # A still from the direction chapter gives a faithful page preview.
        self.frame(self.poster).save(dst/(stem+'.jpg'),quality=95,subsampling=0)
        encode_frames(dst / (stem + ".mp4"), self.times[-1], self.frame, self.times)


class Comparison(Film):
    """An independent worked example of the weight matrix in Section 4.1."""
    chapters = ['Four points','Weights','Directions','One step','Dynamics']
    times = [0,9,19,29,40,40+dynamics.COMPARISON_SECONDS]
    poster = 26
    previews = [0,4,8,10,14,18,20,23,26,30,33,36,39,41,50,54,62,66,70]
    def __init__(self):
        self.m='compare'
        self.name='Sample-wise vs. group-wise'
        self.kicker='Section 4.1    /    Equation (25)'
        self.tone=ACCENT
        self.titles=['What changes when we switch only the weights?',
                     'Which samples contribute to each update?',
                     'Watch the direction at point C',
                     'Where does one step take the four points?']
        raw=json.loads((BASE/'lesson_data.json').read_text())['compare']
        self.c=SimpleNamespace(**{k:np.array(v) if isinstance(v,list) else v for k,v in raw.items()})
        self.eq=Math()
        self._from_at=-1
        self.sides=[('Sample-wise','#006B72','I'),('Group-wise',ACCENT,'U')]
        self.mag=80

    def inputs(self,im,t):
        c=self.c; E=self.eq
        plot=Plane((np.array([-.64,.93]),465.))
        pp=plot.xy(c.x)
        ref=plot.xy(c.xbar)
        for i,end in enumerate(pp):
            g=smooth(t,.42+i*.83,1.20+i*.83)
            if g:
                color=blend('#F2F8FE',COL[i],.74-.52*smooth(t,4.5,5.1))
                arrow(plot.im,ref,ref+g*(end-ref),color,7,30)
        if t>4.8:
            q=plot.xy(c.x[2]+1.60*c.d[2]*smooth(t,4.8,5.95))
            arrow(plot.im,pp[2],q,COL[2],13,40)
        circ(plot.im,ref,18,BG,FG,4)
        cross(plot.im,ref,FG,10)
        plot.dots(c.x)
        plot.labels(c.x,'ABCD',np.vstack((c.x,c.xbar)))
        if t>=4.5:
            r=smooth(t,4.5,5.1)
            circ(plot.im,pp[2],24+31*r,None,COL[2],5)
        plot.paste(im)
        plot_caption(im,'The cross marks the shared reference. Lines show offsets.' if t<4.65 else 'The purple arrow at C shows its weighted direction.')
        E(im,1420,265,r'A_j=r_j-\bar r,\qquad d_j=A_j(x_j-\bar x)',44)
        E(im,1420,358,r'\bar r=0.55,\qquad\bar x=(-0.625,\,0.925)',40,MUT)
        self.header_row(im,456,['Point','Reward','Advantage','Local vector'],[1047,1184,1380,1680])
        for i in range(4):
            y=535+i*77
            if i==2 and t>=4.5:
                ImageDraw.Draw(im).rounded_rectangle((993,y-34,1849,y+34),8,blend(BG,'#F2EEFB',smooth(t,4.5,5.1)))
            chip(im,1047,y,'ABCD'[i],COL[i])
            center(im,1184,y,num(c.r[i],2),33,FG,'mono')
            center(im,1380,y,signed(c.A[i],2),33,dot_sym(c.A[i]),'monob')
            g=smooth(t,.58+.83*i,1.33+.83*i)
            if g:center(im,1680,y,vec(c.d[i],5),30,blend(BG,COL[i],g),'mono',339)
        line(im,(997,824),(1847,824))
        show(im,smooth(t,4.8,5.28),lambda layer:E(layer,1420,883,
             r'd_{\rm C}=(-0.15)\,(-0.675,\,-0.145)',43,COL[2]))
        note(im,'Keep the four endpoints, centered rewards and reference fixed on both sides.' if t<4.5 else
             'C scores below the mean. Its negative advantage reverses the offset, pointing up and right.')

    def divider(self,im):
        line(im,(76,306),(1845,306))
        line(im,(959,327),(959,922))
        for j,(title,col,key) in enumerate(self.sides):
            mid=502+j*917
            center(im,mid-117,359,title,46,col,'bold')
            self.eq(im,mid+183,359,r'W=I_4' if j==0 else r'W=U',43,col,265)

    def weights(self,im,t):
        E=self.eq
        E(im,960,242,r'h_i(W)=\sum\nolimits_{j=1}^{4} w_{ij}\,d_j,\qquad d_j=A_j\,(x_j-\bar x)',44,FG,1730)
        self.divider(im)
        for side,(_,col,key) in enumerate(self.sides):
            mid=502+917*side; mx=mid-259
            mat=getattr(self.c,'W_'+key)
            ds=getattr(self.c,key)
            for k in range(4):
                center(im,mx+68*k,437,'ABCD'[k],30,COL[k],'bold')
            center(im,mid+235,437,'Output direction',28,MUT,'bold')
            for i in range(4):
                y=511+78*i
                start=9.72+1.08*i
                g=smooth(t,start,start+.53)
                h=smooth(t,start+.36,start+1.03)
                emphasis=smooth(t,14.7,15.3)
                if i==2 and emphasis>0:
                    ImageDraw.Draw(im).rounded_rectangle((mid-393,y-37,mid+415,y+37),9,blend(BG,'#F3F0FB',emphasis))
                for k in range(4):
                    x=mx+68*k
                    alpha=(.18 if side else .27)*g
                    if i==2:alpha+=.18*emphasis
                    fill=blend('#F1F6FB',col,alpha) if mat[i,k] else '#F1F6FB'
                    ImageDraw.Draw(im).rounded_rectangle((x-29,y-29,x+29,y+29),6,fill)
                    center(im,x,y,'¼' if side else str(int(mat[i,k])),33,FG if mat[i,k] else '#687C90','bold')
                center(im,mx-69,y,'ABCD'[i],32,COL[i],'heavy')
                if h:
                    arrow(im,(mid-6,y),(mid-6+57*h,y),col,5,15)
                    center(im,mid+234,y,vec(ds[i],5),31,blend(BG,(ACCENT if side else COL[i]),h),'monob',352)
            eq=r'h_{\rm C}(I)=d_{\rm C}' if not side else r'h_{\rm C}(U)=\tfrac14(d_{\rm A}+d_{\rm B}+d_{\rm C}+d_{\rm D})'
            E(im,mid,869,eq,42,col,801)
        note(im,'Read across a row. The identity picks one vector. Uniform weights average all four.' if t<14.7 else
             'Read row C. On the left, C gets its own vector. On the right, C gets the same average as A, B and D.')

    def geometry(self,im,t,step):
        E=self.eq; c=self.c
        if step:
            E(im,960,243,r'\Delta x_i=\Delta\mu_i=\frac{0.08}{4}\,h_i(W),\qquad x_i^\prime=x_i+\Delta x_i\qquad\mathrm{(motion}\ \times 80\mathrm{)}',43,FG,1720)
        else:
            E(im,960,243,r'h_i(I)=d_i,\qquad h_i(U)=\tfrac14\sum\nolimits_{j=1}^4 d_j,\qquad -\nabla_{\mu_i}L_W=\tfrac14 h_i(W)',42,FG,1740)
        self.divider(im)
        for side,(_,col,key) in enumerate(self.sides):
            mid=502+917*side
            x=c.x
            delta=getattr(c,'step_'+key)
            direction=getattr(c,key)
            pane=Plane((np.array([-.635,.93]),426.))
            target=x+self.mag*delta
            # Arrows are translated to the endpoints for identification. Both sides
            # use identical axes, scales and step sizes at every frame.
            for i in range(4):
                start=19.6+(.64*i if not side else 1.65)
                grow=1. if step else smooth(t,start,start+1.1)
                origin=pane.xy(x[i])
                tip=pane.xy(x[i]+grow*(target[i]-x[i]))
                ink=COL[i] if not side else ACCENT
                if step:ink=blend(ink,'#EAF3FA',.49*smooth(t,29.55,30.43))
                if grow>0:arrow(pane.im,origin,tip,ink,13,41)
            pane.dots(x,False,21)
            pane.labels(x,'ABCD',np.vstack((x,target)))
            if not step and t>23.:
                pulse=smooth(t,23.,23.6)
                circ(pane.im,pane.xy(x[2]),23+19*pulse,None,COL[2],5)
            if step:
                travel=smooth(t,30.65,34.1)
                for i in range(4):
                    pos=pane.xy(x[i]+travel*(target[i]-x[i]))
                    circ(pane.im,pos,20,COL[i],BG,4)
                    if t>34.5 and i==2:
                        circ(pane.im,pos,23+14*smooth(t,34.5,35.1),None,COL[i],5)
            left=mid-306
            im.paste(pane.im.resize((612,473),Image.Resampling.LANCZOS),(left,405))
            ImageDraw.Draw(im).rectangle((left,405,left+612,878),outline='#C6DAEC',width=2)
            eq=(r'\Delta x_{\rm C}='+tv(delta[2],6)) if step else (r'h_{\rm C}='+tv(direction[2],5))
            E(im,mid,916,eq,37,COL[2] if not side else ACCENT,797)
        if step:
            note(im,'Step each prediction independently. Hold the offset from each prediction to its endpoint fixed.' if t<34.6 else
                 'On the left, the spacing changes. On the right, all four points shift together by the same amount.')
        else:
            note(im,'Place each direction at its endpoint. The arrows on both sides use the same scale.' if t<23. else
                 'C points up and right on its own. Averaging the four vectors turns it up and left.')

    def scene(self,t):
        stage=min(3,int(np.searchsorted(self.times,t,side='right'))-1)
        im=Image.new('RGB',(W,H),BG)
        self.heading(im,stage)
        if stage==0:self.inputs(im,t)
        elif stage==1:self.weights(im,t)
        else:self.geometry(im,t,stage==3)
        return im

    def prepare(self):
        for t in [8,18,27,38]:self.scene(t)
        self.eq.compile()
        self.dynamics = Dynamics(self)

    def frame(self,t):
        if t >= self.times[-2]:
            return self.dynamics.frame(t - self.times[-2])
        for a,b in [(6.0,9),(15.32,19),(23.62,29),(35.12,40)]:
            if a<=t<b:t=a;break
        if getattr(self,'_prev',-1)==t:return self._saved
        im=self.scene(t)
        for start in self.times[1:-2]:
            if start<=t<start+.31:
                if self._from_at!=start:
                    self._from_at=start
                    self._from=self.scene(start-.01)
                im=Image.blend(self._from,im,smooth(t,start,start+.31))
        self._prev,self._saved=t,im
        return im


# ── Dynamics: exact iterates on the original landscape ──────────────────────────
def graph(im, rect, curves, xticks, yticks, xlim, ylim, *, marker=None, band=None, decimals=2):
    """Plot samples at their true horizontal coordinates. Lines just join observations."""
    x0, y0, x1, y1 = rect
    def x(value):
        return x0 + (x1-x0)*(value-xlim[0])/(xlim[1]-xlim[0])
    def y(value):
        return y1 - (y1-y0)*(value-ylim[0])/(ylim[1]-ylim[0])
    if band is not None:
        ImageDraw.Draw(im).rectangle((round(x(band[0])), y0, round(x(band[1])), y1), fill=SKY)
    for val in yticks:
        line(im, (x0, y(val)), (x1, y(val)), '#D6E4EF', 2)
        txt(im, (x0-15, y(val)), f'{val:.{decimals}f}'.replace('-', '−'), 26, MUT, 'mono', 'rm')
    for val in xticks:
        line(im, (x(val), y1), (x(val), y1+7), '#ABC4D8', 2)
        center(im, x(val), y1+31, str(val), 25, MUT, 'mono')
    if marker is not None:
        line(im, (x(marker), y0), (x(marker), y1), '#83AED1', 3)
    # Draw the polylines on a separate high-resolution transparent layer.
    pad = 15
    points = Image.new('RGBA', (2*(x1-x0+2*pad), 2*(y1-y0+2*pad)))
    draw = ImageDraw.Draw(points)
    for xs, ys, color in curves:
        coords = [(round(2*(x(u)-x0+pad)), round(2*(y(v)-y0+pad))) for u,v in zip(xs,ys)]
        if not coords:
            continue
        if len(coords)>1:
            draw.line(coords, fill=color, width=10, joint='curve')
        if len(coords)<=36:
            for pt in coords:
                circ(points, pt, 8, color)
        circ(points, coords[-1], 17, color, BG, 4)
    points = points.resize((points.width//2,points.height//2), Image.Resampling.LANCZOS)
    im.paste(points, (x0-pad,y0-pad), points)


def state_plane(trace, count, view, tags, offsets, *, focus=None, halo=0.):
    """Accumulate real positions, interpolating only along each successive update."""
    plane = Plane(view)
    n = min(int(count),trace.steps)
    current = trace.x[n] + (count-n)*trace.delta[n]
    for i, p in enumerate(plane.xy(current)):
        start = plane.xy(trace.x[0,i])
        path = plane.xy(trace.x[:n+1,i])
        # Stationary tails can share the same final vertex.
        if trace.fixed_at is not None and n>trace.fixed_at:
            path=path[:trace.fixed_at+1]
        path = [tuple(pt) for pt in path]+[tuple(p)]
        ink = COL[i]
        d = ImageDraw.Draw(plane.im)
        d.line(path, fill=BG, width=15, joint='curve')
        d.line(path, fill=ink, width=9, joint='curve')
        stride = {'dpok': 5, 'flowgrpo': 2, 'art': 4, 'fdfo': 1, 'I': 50, 'U': 100}[trace.method]
        for pt in path[stride:-1:stride]:
            circ(plane.im, pt, 8, ink, BG, 2)
        circ(plane.im, start, 18, BG, ink, 5)
        q = p + np.asarray(offsets[i], dtype=float)
        q = np.clip(q, (86,60), (2*PW-56,2*PH-110))
        line(plane.im, p, q, ink, 3)
        if (focus is None or focus == i) and halo > 0:
            circ(plane.im, p, 31+halo*12, None, ink, 4)
        circ(plane.im, p, 23, ink, BG, 5)
        chip(plane.im, *q, tags[i], ink, 36)
    return plane


def readings(im, values, tags, left, right, row, *, prefix=''):
    """Color is reinforced with point IDs in every row."""
    if prefix:
        txt(im, (left,row), prefix, 28, MUT, 'bold')
        left += 162
    dx = (right-left)/len(tags)
    for i,(tag,value) in enumerate(zip(tags, values)):
        mid = left + (i+.5)*dx
        chip(im,mid-46,row,tag,COL[i],20)
        center(im,mid+27,row+1,num(value,2),33,FG,'monob',103)


class Dynamics:
    """Track only the original points, first at full scale and then near the limit."""
    RULES = {
        'dpok': r'\Delta x_i=\frac{0.08}{4}\,(r_i-V_i)\frac{\delta_i}{\sigma^2}',
        'flowgrpo': r'\Delta x_i=\frac{0.08}{4}\,\frac{r_i-\bar r}{\operatorname{std}(r)+10^{-6}}\frac{\delta_i}{\sigma^2}',
        'art': r'\Delta x_i=\frac{0.08}{4}\,\frac{\bar C}{\operatorname{RMS}(\bar C)}',
        'fdfo': r'\Delta x_{\pm}=\frac{0.08}{2}\,\frac{(r_+-r_-)(x_+-x_-)}{t\,Z}',
        'compare': r'\Delta x_i=\frac{0.08}{4}\sum_j w_{ij}\,(r_j-\bar r)\,(x_j-\bar x)',
    }
    CONCLUSIONS = {
        'dpok': r'x_i^{(100)}=x_i^{(90)}\quad\text{for all four points}',
        'flowgrpo': r'r_i=\bar r=0\quad\Longrightarrow\quad A_i=0\quad\Longrightarrow\quad \Delta x_i=0',
        'art': r'\|\Delta x_i\|_2=\frac{0.08}{4}\sqrt{2}\simeq 0.0283',
        'fdfo': r'r_+=r_-=0.60\quad\Longrightarrow\quad H=0',
    }
    def __init__(self, film):
        self.film = film
        self.m = film.m
        self.eq = Math()
        self.previous = None
        data = json.loads((BASE/'lesson_data.json').read_text())
        self.eq.keys[self.RULES[self.m]] = 1
        if self.m == 'compare':
            self.traces = [dynamics.simulate(data, key) for key in ('I','U')]
            for s in (r'W=I_4',r'W=U'):
                self.eq.keys[s] = 1
        else:
            self.trace = dynamics.simulate(data, self.m)
            self.eq.keys[self.CONCLUSIONS[self.m]] = 1
        self.eq.compile()

    def canvas(self, title):
        im = Image.new('RGB', (W,H), BG)
        self.film.heading(im, len(self.film.chapters)-1, title)
        return im

    def method_step(self,t):
        # Every step is computed. Slow down at the first few steps and near ties.
        timeline = {
            'dpok': ([0,2.8,4.3,5.7,8.6,11.5,14.1,16], [1,1,2,3,15,34,69,80]),
            'flowgrpo': ([0,2.8,4.3,5.7,11.5,15,17.2,20], [1,1,2,3,12,17,17,100]),
            'art': ([0,2.8,4.3,5.7,9.2,11.2,16], [1,1,2,3,14,22,80]),
            'fdfo': ([0,2.8,4.3,5.7,8.5,11.4,14.5,17.2,20], [1,1,2,3,4,5,6,6,100]),
        }
        tx,ns = timeline[self.m]
        # The first increments have an explicit pause to read the new numbers.
        n = float(np.interp(t,tx,ns))
        if n < 3 or (self.m == 'fdfo' and n < 6):
            return int(n) + smooth(n-int(n), .11, .64)
        return n

    def trajectory(self, im, t, count):
        idx = self.film.idx
        views = [(-.68,1.15,398),(-.65,.12,131),(-.70,1.10,415),(-.56,.94,480)]
        cx,cy,s = views[idx]
        zoom = smooth(t,4.3,12.) if idx==1 else smooth(t,0,2.5)
        view = camera((np.array([-.64,.96]),433.),(np.array([cx,cy]),s),zoom)
        offsets = [
            [(71,71),(38,-96),(-97,-26),(-77,-72)],
            [(78,65),(-80,-66),(-84,-52),(-50,87)],
            [(-80,-92),(98,-60),(-81,-93),(98,-63)],
            [(-84,-66),(72,-82)],
        ][idx]
        plane=state_plane(self.trace,count,view,self.film.tags,offsets,
                          focus=2 if idx==0 else None,halo=smooth(t,16.15,16.85))
        plane.paste(im)
        plot_caption(im,'Open circles mark the start. Trails show actual displacements.')

    def early_table(self, im, n):
        tr, a, tags = self.trace, self.film.a, self.film.tags
        r = tr.reward[n]
        adv = r-r.mean()
        if self.m == 'dpok':
            adv = r-a.V
        if self.m == 'flowgrpo':
            adv = adv/(r.std()+a.eps)
        self.film.header_row(im,439,['Point','Reward','Advantage','Next displacement'],
                             [1055,1190,1385,1670])
        for i,tag in enumerate(tags):
            y = self.film.row_y(i,538,85)
            chip(im,1055,y,tag,COL[i],22)
            center(im,1190,y,num(r[i],2),35,FG,'mono')
            center(im,1385,y,signed(adv[i],3),33,dot_sym(adv[i]),'mono')
            center(im,1670,y,vec(tr.delta[n,i],3),32,COL[i] if self.film.sample else ACCENT,'monob',352)
        line(im,(995,853),(1848,853))
        center(im,1420,906,'Mean reward   '+num(tr.mean[n],3),33,ACCENT,'bold')

    def running_graph(self, im, n):
        tr = self.trace
        pair = self.film.pair
        readings(im, tr.reward[n], self.film.tags, 1002,1846,458,prefix='Rewards')
        line(im,(995,517),(1848,517))
        series = tr.reward[:,0]-tr.reward[:,1] if pair else tr.mean
        label(im,995,579,'Reward gap' if pair else 'Mean reward')
        txt(im,(1848,579),num(series[n],3),39,ACCENT,'monob','rm')
        # A fixed axis makes the slope comparable as the step counter speeds up.
        limit = tr.steps
        ticks = [0,25,50,75,100]
        graph(im, (1089,649,1806,837), [(range(n+1),series[:n+1],ACCENT)], ticks,
              [0.,.2,.4,.6,.8],(0,limit),(0.,.8),marker=n,decimals=1)
        center(im,1448,917,'Output step',27,MUT,'bold')

    def running_graph_on_blank(self,im,n):
        ImageDraw.Draw(im).rectangle((982,400,1854,945),fill=BG)
        self.running_graph(im,n)

    def method_scene(self,t):
        f, tr = self.film,self.trace
        idx = f.idx
        count = self.method_step(t)
        n = int(count)
        title = ['Follow the four points with fixed noise', 'Follow the four points with fixed noise',
                 'Follow the same group as its direction changes', 'Follow the two branches as the gap closes'][idx]
        im = self.canvas(title)
        self.trajectory(im,t,count)
        label(im,995,238,'INDEPENDENT OUTPUTS')
        txt(im,(1848,238),f'Step {n} / {tr.steps}',36,ACCENT,'bold','rm')
        self.eq(im,1420,332,self.RULES[self.m],45,FG,834)
        if t < 6:
            self.early_table(im,n)
            show(im,smooth(t,5.65,6),lambda g:self.running_graph_on_blank(g,n))
        else:
            self.running_graph(im,n)
        if t<2.9:
            text = 'Start at step 1 at true scale. Keep the offset from each prediction to its endpoint fixed.'
        elif t<6:
            text = ['Rescore each endpoint. Keep its value estimate and DDIM noise fixed.',
                    'Rescore all four points. Recompute the group mean and standard deviation with the same SDE noise.',
                    'Recompute the covariance from the new rewards. All four points still share one direction.',
                    'Measure the new reward gap. It sets the length of the next step for both branches.'][idx]
        elif t<[12.0,15.,11.,14.5][idx]:
            text = ['C first gains reward, then loses it as it moves past the high-reward region.',
                    'C moves away from the upper peak. Each point keeps its own noise direction.',
                    'The whole group translates. Its shape stays fixed even as its average reward changes.',
                    'Both endpoints move together. As the reward gap closes, both steps get shorter.'][idx]
        else:
            text = ['C reverses direction as its reward crosses the fixed value estimate of 0.28.',
                    'All four scores reach zero at step 17. More steps leave the points in place.',
                    'Normalizing the covariance keeps the step length constant as the direction turns.',
                    'From step 6 onward both rewards stay at 0.60. The pair stops moving.'][idx]
        note(im,text)
        return im

    @lru_cache(maxsize=4)
    def detail(self, i, zoom):
        """Resample the reward field at the close-up scale, including fine stair edges."""
        a = self.film.a
        points = self.trace.x[80:, i]
        origin = (points.min(0) + points.max(0)) / 2
        # Same magnification on both axes, relative to the full-scale view.
        scale = 2 * zoom * (398 if self.m == 'dpok' else 415)
        w, h = PW - 14, PH - 14
        x = origin[0] + (np.arange(w) + .5 - w/2) / scale
        y = origin[1] - (np.arange(h)[:,None] + .5 - h/2) / scale
        r = sum(v * np.exp(-((x-x0)**2 + (y-y0)**2)/(2*a.width**2))
                for (x0,y0),v in zip(a.peaks, a.amplitudes))
        levels = np.floor(r*a.levels).astype(int)
        color = TERRAIN_COLORS[levels].copy()
        edges = (np.diff(levels,axis=0,prepend=levels[:1]) != 0) | (np.diff(levels,axis=1,prepend=levels[:,:1]) != 0)
        lines = edges.copy()
        for shift in (1,2):
            lines[shift:] |= edges[:-shift]
            lines[:,shift:] |= edges[:,:-shift]
        color[lines] = [124,169,206]
        bg = Image.fromarray(color.astype('uint8'))
        xy = (points - origin)*[scale,-scale] + [w/2,h/2]
        return bg, xy

    def closeups(self, im, count):
        zoom = 40 if self.m == 'dpok' else 12
        n = int(count) - 80
        u = count - int(count)
        for i, tag in enumerate(self.film.tags):
            base, xy = self.detail(i, zoom)
            tile = base.copy()
            color = COL[i]
            p = xy[n] if n == 20 else xy[n] + u*(xy[n+1] - xy[n])
            trail = [tuple(q) for q in xy[max(0,n-4):n+1]] + [tuple(p)]
            d = ImageDraw.Draw(tile)
            d.line(trail, fill=BG, width=15, joint='curve')
            d.line(trail, fill=blend(color, BG, .35), width=8, joint='curve')
            for prev in trail[:-1]:
                circ(tile, prev, 10, color, BG, 3)
            circ(tile,p,31,color,BG,6)
            chip(tile,72,72,tag,color,41)
            pos = (PX+(i%2)*442,PY+(i//2)*343)
            im.paste(tile.resize((tile.width//2,tile.height//2),Image.Resampling.LANCZOS),pos)
            ImageDraw.Draw(im).rectangle((*pos,pos[0]+tile.width//2,pos[1]+tile.height//2),outline='#C6DAEC',width=2)
        plot_caption(im,f'Each point at {zoom}× magnification   ·   Steps 80–100 in slow motion')

    def outcome(self,t):
        f, tr = self.film,self.trace
        idx = f.idx
        title = ['The group enters a 10-step cycle','Equal rewards stop this group at step 17',
                 'The group oscillates in a small region','The pair stops at step 6'][idx]
        im = self.canvas(title)
        if tr.fixed_at is None:
            # Every one of these last twenty moves gets at least eight frames.
            step = 80 + 20*frac((t-17)/7)
            count = int(step) + smooth(step-int(step), .14, .84)
            n = int(count)
            if t < 25:
                self.closeups(im,count)
                show(im,smooth(t,24.48,25),lambda g:self.trajectory_view(g,t,n))
            else:
                self.trajectory(im,t,n)
        else:
            n = tr.steps
            self.trajectory(im,t,n)
        label(im,995,238,'INDEPENDENT OUTPUTS')
        txt(im,(1848,238),f'Step {n} / {tr.steps}',36,ACCENT,'bold','rm')
        readings(im,tr.reward[n],f.tags,1002,1846,317,prefix='Rewards')
        line(im,(995,373),(1848,373))
        what = ['Mean reward over two cycles','Mean reward through step 20',
                'Horizontal position of the group center','Reward of each branch'][idx]
        label(im,995,430,what)
        if idx == 0:
            lo,hi = 80,100
            series = [(tr.mean,ACCENT)]
            ticks = [.425,.450,.475]
            kind = (.415,.485)
            decimals=3
        elif idx == 1:
            lo,hi = 0,20
            series = [(tr.mean,ACCENT)]
            ticks = [0,.2,.4,.6]
            kind = (0,.6)
            decimals=1
        elif idx == 2:
            lo,hi = 80,100
            series = [(tr.x.mean(1)[:,0],ACCENT)]
            ticks = [-.73,-.70,-.67]
            kind = (-.735,-.665)
            decimals=2
        else:
            lo,hi = 0,12
            series = [(tr.reward[:,i],COL[i]) for i in range(2)]
            ticks = [.2,.4,.6,.8]
            kind = (.15,.95)
            decimals=1
        end = n if tr.fixed_at is None else round(hi*frac((t-20.3)/3.5))
        graph(im,(1113,493,1806,684),[(range(lo,end+1),v[lo:end+1],c) for v,c in series],
              range(lo,hi+1,(hi-lo)//4),ticks,(lo,hi),kind,decimals=decimals,
              band=[(90,100),(17,20),None,(6,12)][idx])
        center(im,1460,763,'Output step',26,MUT,'bold')
        line(im,(995,801),(1848,801))
        self.eq(im,1420,875,self.CONCLUSIONS[self.m],43,ACCENT,838)
        if idx == 0 and t < 21:
            text = 'B stops when its reward matches its value estimate. A, C and D keep crossing reward boundaries.'
        else:
            text = ['The second cycle repeats the first. Every point returns to its position ten steps earlier.',
                    'All four advantages vanish. Reusing the same noise can leave the group far from the peak.',
                    'The group changes direction but keeps the same step length. The spacing stays fixed.',
                    'Equal rewards make the update zero. The two positions remain distinct.'][idx]
        note(im,text)
        return im

    def trajectory_view(self,im,t,n):
        ImageDraw.Draw(im).rectangle((PX-10,PY-1,PX+PW+10,951),fill=BG)
        self.trajectory(im,t,n)

    def comparison(self,t):
        close = 21. <= t < 28.
        final = t >= 28.
        count = float(np.interp(t, [0,3,5,7,11,13,15,18,19.5],
                                  [1,1,12,80,276,276,500,1300,2000]))
        n = int(count)
        title = 'Can the points still move at step 2,000?' if close else 'Repeat the same rule with two weight matrices'
        if final:
            title = 'The left group stops. The right group still moves.'
        im = self.canvas(title)
        if close:
            center(im,960,241,'Distance of C from its position at step 1,900   ·   Same vertical scale on both sides',
                   37,MUT,'bold')
        elif final:
            center(im,960,241,'Step 2,000    ·    Open circles mark the start. Filled circles mark the current positions.',
                   37,MUT,'bold')
        else:
            self.eq(im,785,241,self.RULES['compare'],42,FG,1300)
            txt(im,(1847,241),f'Step {n:,} / 2,000',37,ACCENT,'bold','rm')
        line(im,(76,306),(1845,306))
        line(im,(959,330),(959,927))
        for side,(title,col,key) in enumerate(self.film.sides):
            tr = self.traces[side]
            mid = 502 + 917*side
            center(im,mid-117,359,title,46,col,'bold')
            self.eq(im,mid+183,359,r'W=I_4' if side==0 else r'W=U',43,col,265)
            if not close:
                plane = state_plane(tr,count,(np.array([-.70,1.10]),428.),'ABCD',
                                    [(-84,-64),(98,-23),(-76,-61),(84,-62)])
                left = mid-306
                im.paste(plane.im.resize((612,473),Image.Resampling.LANCZOS),(left,405))
                ImageDraw.Draw(im).rectangle((left,405,left+612,878),outline='#C6DAEC',width=2)
                readings(im,tr.reward[n],'ABCD',mid-404,mid+404,919,prefix='Rewards')
            else:
                p = tr.x[-101:,2]
                dist = np.linalg.norm(p-p[0],axis=1)
                last = 1+int(100*frac((t-21.45)/2.9))
                graph(im,(mid-280,460,mid+356,693),
                      [(np.arange(1900,1900+last),dist[:last],col)], [1900,1950,2000],
                      [0,.0002,.0004], (1900,2000),(0,.00043), decimals=4)
                center(im,mid+38,775,'Output step',27,MUT,'bold')
                line(im,(mid-406,814),(mid+400,814))
                center(im,mid,868,'All four rewards equal 0.70' if not side else 'All four points still move together',
                       36,col,'bold',808)
                center(im,mid,920,'No motion after step 276' if not side else f'Largest distance for C   {dist.max():.6f}',
                       30,MUT,'reg',808)
        if t<3:
            text = 'Undo the 80× magnification. The dots now show the step 1 positions at true scale.'
        elif t<7.4:
            text = 'At each step, recompute the rewards and group center on each side. Only the weighting rule differs.'
        elif t<11:
            text = 'On the left, the spacing changes. On the right, all four points keep their original spacing.'
        elif t<14:
            text = 'At step 276 the left group reaches four scores of 0.70. All four centered advantages vanish.'
        elif t<21:
            text = 'The left group has stopped. On the right, the common direction still changes as the group moves.'
        elif final:
            text = 'With identity weights the points stop at step 276. With uniform weights they still oscillate together.'
        else:
            text = 'The right group looks still at full scale. The last 100 updates reveal small oscillations.'
        note(im,text)
        return im

    def frame(self,t):
        """Step counters index the data. Crossfades separate different views of the same points."""
        if self.m == 'compare':
            current = self.comparison(t)
            for switch in (21.,28.):
                if switch <= t < switch+.32:
                    current = Image.blend(self.comparison(switch-.01), current, smooth(t,switch,switch+.32))
        else:
            switch = 20. if self.trace.fixed_at is not None else 16.
            if t < switch:
                current = self.method_scene(t)
            else:
                current = self.outcome(t)
                if t < switch+.32:
                    current = Image.blend(self.method_scene(switch), current, smooth(t,switch,switch+.32))
        if t < .32:
            if self.previous is None and self.film.eq.masks:
                self.previous = self.film.frame(self.film.times[-2]-1/FPS)
            if self.previous is not None:
                current = Image.blend(self.previous,current,smooth(t,0,.32))
        return current


def encode_frames(path, seconds, scene, starts):
    """Use identical H.264 parameters for standalone builds and appended chapters."""
    start = time.monotonic()
    intra = {s * FPS for s in starts}
    with av.open(str(path), 'w', options={'movflags': '+faststart'}) as box:
        stream = box.add_stream('libx264', rate=FPS)
        codec = stream.cctx if hasattr(stream, 'cctx') else stream.codec_context
        codec.width, codec.height, codec.pix_fmt = W, H, 'yuv420p'
        codec.thread_count = 4
        codec.options = {'crf': '15', 'preset': 'veryfast', 'tune': 'animation', 'threads': '4'}
        for k in range(FPS * seconds):
            if k % (FPS * 10) == 0:
                print(path.stem, k // FPS, 's', round(time.monotonic()-start, 1), 'elapsed', flush=True)
            frame = av.VideoFrame.from_image(scene(k / FPS))
            frame.pts = k
            if k in intra:
                frame.pict_type = av.video.frame.PictureType.I
            for packet in stream.encode(frame):
                box.mux(packet)
        for packet in stream.encode():
            box.mux(packet)


def join_chapters(original, tail, result, cut, end):
    """Copy packets, preserving the original prefix even when replacing an earlier tail."""
    with av.open(str(original)) as source, av.open(str(tail)) as extra:
        if any(len(c.streams) != 1 or len(c.streams.video) != 1 for c in (source, extra)):
            raise ValueError("Expected two silent video streams")
        a, b = source.streams.video[0], extra.streams.video[0]
        if (a.codec_context.extradata != b.codec_context.extradata or a.time_base != b.time_base
                or a.average_rate != FPS or b.average_rate != FPS or a.frames < cut*FPS):
            raise ValueError("Incompatible video streams. Keep the original or use a fresh full build.")
        with av.open(str(result), 'w', options={'movflags': '+faststart'}) as box:
            out = box.add_stream_from_template(a)
            tick = int(1 / (FPS * a.time_base))
            for clip, stream, seconds, offset in ((source, a, cut, 0), (extra, b, end-cut, cut)):
                count = 0
                for packet in clip.demux(stream):
                    if packet.pts is None:
                        continue
                    if count == seconds * FPS:
                        if not packet.is_keyframe or packet.pts != count*tick:
                            raise ValueError("The existing chapter does not start on a keyframe")
                        break
                    if not 0 <= packet.pts < seconds * FPS * tick:
                        raise ValueError("A frame crosses the chapter boundary")
                    packet.pts += offset * FPS * tick
                    packet.dts += offset * FPS * tick
                    packet.stream = out
                    box.mux(packet)
                    count += 1
                if count != seconds*FPS:
                    raise ValueError("Incomplete video chapter")
    with av.open(str(result)) as clip:
        if clip.duration != end * av.time_base or clip.streams.video[0].frames != FPS * end:
            raise ValueError("Unexpected duration after joining the chapters")


def extend(method, folder=OUT):
    """Render only Dynamics. Do not re-encode the earlier lesson or change its cover."""
    film = make_film(method)
    cut, end = film.times[-2:]
    original = folder / f'flow_{method}.mp4'
    if not original.is_file():
        raise FileNotFoundError(original)
    stamp = original.stat()
    with tempfile.TemporaryDirectory(dir=folder) as directory:
        tail = Path(directory) / f'{method}-dynamics.mp4'
        joined = Path(directory) / original.name
        chapter = Dynamics(film)
        # Match the transition style of the first chapters without rendering them again.
        with av.open(str(original)) as src:
            stream = src.streams.video[0]
            stamp_pts = int((cut*FPS-1)/(FPS*stream.time_base))
            src.seek(stamp_pts,stream=stream)
            for frame in src.decode(stream):
                if frame.pts == stamp_pts:
                    chapter.previous = frame.to_image()
                    break
        encode_frames(tail, end-cut, chapter.frame, [0])
        join_chapters(original, tail, joined, cut, end)
        if original.stat().st_mtime_ns != stamp.st_mtime_ns:
            raise RuntimeError(f"{original.name} changed while rendering")
        joined.replace(original)
    print("Updated", original, f"({end} s)", flush=True)


def make_film(method):
    return Comparison() if method == "compare" else Film(method)

def render(method,folder=None):
    make_film(method).encode(folder)

if __name__=='__main__':
    all_films=METHODS+["compare"]
    args=sys.argv[1:] or all_films
    if '--preview' in args:
        folder=Path('previews');folder.mkdir(exist_ok=True)
        for method in args[1:] or all_films:
            film=make_film(method);film.prepare()
            for t in film.previews:
                im=film.frame(t)
                im.resize((1152,648),Image.Resampling.LANCZOS).save(folder/f'{method}-{int(t)}.png')
    elif args[0] == '--extend':
        for method in args[1:] or all_films:
            extend(method)
    else:
        for method in args:render(method)

