"""Theorem G phase S_L(w) = Gamma(iw)Gamma(L+1-iw)/(Gamma(-iw)Gamma(L+1+iw)).  Modular-time delay of angular
momentum L at modular frequency w: tau_L(w) = -d/dw arg S_L(w).  Compare with 2 log L."""
import mpmath as mp
def argS(L, w):
    return mp.arg(mp.gamma(1j*w)) * 2 - 2 * mp.im(mp.loggamma(L + 1 + 1j*w))
for w in (0.5, 2.0):
    for L in (2, 10, 100, 1000, 10000):
        h = mp.mpf('1e-6')
        tau = -(2*mp.im(mp.loggamma(1j*(w+h))) - 2*mp.im(mp.loggamma(L+1+1j*(w+h))) - 2*mp.im(mp.loggamma(1j*(w-h))) + 2*mp.im(mp.loggamma(L+1+1j*(w-h))))/(2*h)
        print(f"w = {w}  L = {L:6d}:  delay = {float(tau): .5f}   2 log L = {float(2*mp.log(L)): .5f}   difference = {float(tau - 2*mp.log(L)): .5f}")
