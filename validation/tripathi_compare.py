# Compare scan-kit's extrapolated ICRU inelastic (reaction) cross-sections
# against the Tripathi96 parameterization Geant4 implements — independent
# ground truth fitted to measurements across the whole energy range.
import re, math

MP = 938.272  # proton mass MeV

def tripathi96_sigmaR(E_lab, Ap, Zp, At, Zt):
    """Total reaction cross-section in barns for projectile on stationary target."""
    Mt = At * 931.494  # target mass approx MeV
    # proper E_cm available energy
    s = MP**2 + Mt**2 + 2*Mt*(E_lab + MP)
    Ecm = math.sqrt(s) - Mt - MP
    if Ecm <= 0:
        return 0.0
    r_p = 1.29*0.6*1.36*Ap**(1/3)/1.1
    r_t = 1.29*0.6*1.36*At**(1/3)/1.1
    Radius = r_p + r_t + 1.2*(At**(1/3) + Ap**(1/3))/Ecm**(1/3)
    B = 1.44*Zp*Zt/Radius
    E = E_lab/Ap
    D = 2.05
    C_E = D*(1-math.exp(-E/40)) - 0.292*math.exp(-E/792)*math.cos(0.229*E**0.453)
    S = Ap**(1/3)*At**(1/3)/(Ap**(1/3)+At**(1/3))
    deltaE = 1.85*S + 0.16*S/Ecm**(1/3) - C_E + 0.91*(At-2*Zt)*Zp/(At*Ap)
    sigma_fm2 = math.pi*1.1**2*(Ap**(1/3)+At**(1/3)+deltaE)**2*(1-B/Ecm)
    return max(sigma_fm2, 0.0)/100.0  # fm^2 -> barn (1 barn = 100 fm^2)

def icru_inelastic(elem):
    txt = open(f'third_party/mcsquare-extended/Materials/{elem}/ICRU_Nuclear_inelastic.dat',
               encoding='utf-8', errors='replace').read()
    pairs = []
    cur = None
    for ln in txt.splitlines():
        m = re.match(r'Energy\s+([\d.]+)', ln)
        if m: cur = float(m.group(1))
        m2 = re.match(r'Cross_section\s+([\d.eE+-]+)', ln)
        if m2 and cur is not None:
            pairs.append((cur, float(m2.group(1)))); cur = None
    return dict(pairs)

ELEMENTS = {'carbon': (12, 6), 'nitrogen': (14, 7), 'oxygen': (16, 8), 'aluminium': (27, 13),
            'phosphorus': (31, 15), 'calcium': (40, 20), 'copper': (64, 29)}
print(f"{'element':<12} {'E':>4} {'ICRU-ext':>9} {'Tripathi':>9} {'ratio':>6}")
for elem, (At, Zt) in ELEMENTS.items():
    data = icru_inelastic(elem)
    for E in [200, 250, 270, 300, 330]:
        icru = data.get(float(E))
        if icru is None: continue
        tri = tripathi96_sigmaR(E, 1, 1, At, Zt)
        print(f"{elem:<12} {E:>4} {icru:>9.4f} {tri:>9.4f} {icru/tri:>6.2f}")
    print()
