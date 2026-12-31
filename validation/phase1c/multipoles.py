"""Dissertation Eq. 5.4–5.6 in dimensionless aperture coordinates."""
import numpy as np
from scipy.ndimage import map_coordinates

def spectrum(theta, ex, ey, r, rp, nmax=14):
    """Returns A_n - i B_n, where both coefficients have field units."""
    theta=np.asarray(theta); e=np.asarray(ex)-1j*np.asarray(ey)
    orders=np.arange(nmax)
    assert len(theta)>=2*nmax and r>0 and rp>0
    return (np.exp(-1j*orders[:,None]*theta)@e)/len(theta)*(rp/r)**orders

def ring(x,y,ex,ey,r,rp,n=1024,order=1,nmax=14):
    theta=2*np.pi*np.arange(n)/n
    coord=np.array([(r*np.cos(theta)-x[0])/(x[1]-x[0]),(r*np.sin(theta)-y[0])/(y[1]-y[0])])
    fx=map_coordinates(ex,coord,order=order,mode="nearest")
    fy=map_coordinates(ey,coord,order=order,mode="nearest")
    return spectrum(theta,fx,fy,r,rp,nmax),theta,fx,fy

def ratios(b):
    return b.real/b[1].real,-b.imag/b[1].real

def analytic_checks():
    rp=.00055
    b=np.zeros(14,complex); b[[0,1,5,9,13]]=[.2-.13j,7-.4j,-.025+.007j,.003-.002j,-.0006-.0001j]
    for r in [.44e-3,.53e-3]:
        for n in [64,128,1024]:
            th=2*np.pi*np.arange(n)/n
            u=r/rp*np.exp(1j*th)
            e=np.polynomial.polynomial.polyval(u,b)
            got=spectrum(th,e.real,-e.imag,r,rp)
            np.testing.assert_allclose(got,b,rtol=1e-10,atol=3e-13)
    # Independently integrate a known separable longitudinal envelope, then project.
    z=np.linspace(-3,3,601); h=1-z*z/9
    th=2*np.pi*np.arange(128)/128
    e=np.polynomial.polynomial.polyval(.8*np.exp(1j*th),b)
    from scipy.integrate import simpson
    f=simpson(h[:,None]*e[None,:],x=z,axis=0)/4
    np.testing.assert_allclose(spectrum(th,f.real,-f.imag,.8*rp,rp),b,atol=3e-13,rtol=1e-10)
    return True
if __name__=="__main__":
    print("Analytical signed normal/skew and longitudinal tests:",analytic_checks())
