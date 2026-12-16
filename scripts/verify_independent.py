"""Supplementary high-precision checks. Run with Python 3.12:
python scripts/verify_independent.py
CompletePGF 0624bd15f99ab8aadfc13c428e8da97fdc2b66c3
Dependencies: numpy, scipy, mpmath. No reference calls CompletePGF.
"""
from pathlib import Path
import sys,csv,itertools,functools
from mpmath import mp as m
sys.path.insert(0,str(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[1]))
from completepgf import pgf_lgf as p
offsets=['0.0137','0.137','0.318','0.827']
def test_values():
    opt=p.SumOptions(tol=1e-14,max_terms=600)
    k=1-.1j
    return [p.pgf_1d_axis(float(x),1,k,.3,options=opt) for x in offsets]+[
        p.pgf_1d_self(1,k,.3,options=opt),
        p.pgf_2d_ewald_self(1,2,k,.3,.7,options=opt),
        p.pgf_3d_self(1,2,3,k,.3,.7,.4,options=opt),
        p.lgf_1d_self(1,options=opt),p.lgf_2d_self(1,2,options=opt),
        p.lgf_3d_ewald_self(1,2,3,options=opt)]
def refs(dps,M,T):
    m.dps=dps
    pi=m.pi
    k=m.mpc(1,'-0.1')
    a,b,c=map(m.mpf,['0.3','0.7','0.4'])
    def image(x):
        return m.fsum(m.exp(-1j*(a*i+k*abs(x-i)))/abs(x-i)
                      for i in range(-M,M+1) if i!=x)/(4*pi)
    def integral(x):
        # Integrate the two half-lattices after a Laplace transform of 1/r.
        def f(t):
            u=t+1j*k
            return (m.exp(-u*x)/(1-m.exp(-u+1j*a))+
                    m.exp(-u*(1-x)-1j*a)/(1-m.exp(-u-1j*a)))
        return m.quad(f,[0,1,10,100,m.inf])/(4*pi)
    ax=[integral(m.mpf(x)) for x in offsets]
    dif=max(abs(y-image(m.mpf(x))) for x,y in zip(offsets,ax))
    print('quadrature vs images',dps,m.nstr(dif,6),flush=True)
    assert dif<m.mpf('1e-32')
    # 3D Ewald with E=1, radial truncation R<=T and |G+kB|<=2T.
    @functools.lru_cache(None)
    def spatial(r2):
        r=m.sqrt(r2)
        return sum(m.exp(s*1j*k*r)*m.erfc(r+s*1j*k/2) for s in (-1,1))/(8*pi*r)
    def ew3(L,z):
        v=2*L
        result=(1j*k*m.erfc(1j*k/2)-2*m.exp(k*k/4)/m.sqrt(pi))/(4*pi)
        for i,j,l in itertools.product(*(range(-T//d,T//d+1) for d in (1,2,L))):
            r2=i*i+4*j*j+L*L*l*l
            if 0<r2<=T*T:
                result+=m.cos(a*i+2*b*j+z*L*l)*spatial(r2)
        freq=[]
        for d,phase in zip((1,2,L),(a,b,z)):
            n=int(m.ceil(T*d/pi))+1
            freq.append([(2*pi*i/d+phase)**2 for i in range(-n,n+1)])
        for x2,y2,z2 in itertools.product(*freq):
            t=x2+y2+z2
            if t<=4*T*T:
                result+=m.exp((k*k-t)/4)/(v*(t-k*k))
        return result
    # Subtract all noncentral planes of an auxiliary 3D lattice.
    # Static mode handled analytically for the zero-mean 3D convention.
    def layers(L,static):
        val=m.mpf(L)/24 if static else 0
        for i,j in itertools.product(range(-T,T+1),range(-2*T,2*T+1)):
            if static and i==j==0: continue
            u=m.sqrt((2*pi*i+(0 if static else a))**2+
                     (pi*j+(0 if static else b))**2-(0 if static else k*k))
            val+=1/(2*u*m.expm1(L*u))
        return val
    def static2():
        val=-1/(2*pi**m.mpf('1.5'))-1/(4*m.sqrt(pi))
        for i,j in itertools.product(range(-T,T+1),repeat=2):
            if i==j==0: continue
            r=m.sqrt(i*i+4*j*j)
            g=pi*m.sqrt(4*i*i+j*j)
            val+=m.erfc(r)/(4*pi*r)+m.erfc(g/2)/(4*g)
        return val
    q=static2()
    return ax+[image(0),ew3(4,0)-layers(4,False),ew3(3,c),
               (m.euler-m.log(2))/(2*pi),q,q+layers(3,True)]
if __name__=='__main__':
    got=test_values()
    low=refs(55,900,10)
    high=refs(80,1400,14)
    out=Path(__file__).resolve().parent/'results'/'independent_check.csv'
    out.parent.mkdir(exist_ok=True)
    with out.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['case','computed_real','computed_imag','reference_real','reference_imag','absolute_error','relative_error','reference_change'])
        for name,x,y,z in zip(['axis '+s for s in offsets]+['PGF1','PGF2','PGF3','LGF1','LGF2','LGF3'],got,low,high):
            x=m.mpc(complex(x))
            row=[m.nstr(t,52) for t in (x.real,x.imag,z.real,z.imag,abs(x-z),abs(x-z)/abs(z),abs(y-z))]
            w.writerow([name]+row)
            print(name,*[m.nstr(t,6) for t in (abs(x-z),abs(x-z)/abs(z),abs(y-z))])
            assert abs(y-z)<m.mpf('1e-32')

