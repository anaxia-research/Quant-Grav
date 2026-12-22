import sympy as sp
x1,x2,k=sp.symbols('x1 x2 kappa',real=True)
r=sp.sqrt(x1**2+x2**2)
# metric on p (d=2) in exponential coordinates: dr^2 + (sinh(k r)/k)^2 dphi^2, with <X,X>=x1^2+x2^2
# components: g = (x x^T)/r^2 + (sinh(kr)/(k r))^2 (I - x x^T/r^2)
s=(sp.sinh(k*r)/(k*r))**2
X=sp.Matrix([x1,x2]); P=X*X.T/r**2
g=P+s*(sp.eye(2)-P)
e=sp.Matrix([1,0]); f=sp.Matrix([0,1])
th_e=(g*e); th_f=(g*f)   # one-forms theta_e = g(e,.)
def d1(th):  # d theta as 2-form coefficient (dx1^dx2)
    return sp.diff(th[1],x1)-sp.diff(th[0],x2)
# beta = 1/2 (i_f d th_e - i_e d th_f); for 2-form w dx1^dx2: i_f w = w*(f1 dx2 - f2 dx1)
we=d1(th_e); wf=d1(th_f)
beta=sp.Rational(1,2)*sp.Matrix([ -we*f[1] + wf*e[1],  we*f[0] - wf*e[0] ])
h=sp.simplify(sp.diff(beta[1],x1)-sp.diff(beta[0],x2))
rr=sp.symbols('r',positive=True)
hr=sp.simplify(h.subs({x1:rr,x2:0}))
print('h(r) =',hr)
print('series', sp.series(hr,rr,0,4))
print('check rotation invariance', sp.simplify(h.subs({x1:rr/sp.sqrt(2),x2:rr/sp.sqrt(2)})-hr))
