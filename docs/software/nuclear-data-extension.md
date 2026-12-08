# Extending the MCsquare nuclear data to 330 MeV

The GPU Monte Carlo inherits MCsquare's interaction data, whose per-element
ASCII files (`third_party/MCsquare/Materials/<element>/ICRU_Nuclear_*.dat`)
end at 250 MeV — the ICRU Report 63 evaluation boundary. Clinical and research
beams above 250 MeV need the same physics extended, not a different regime:
the pion-production threshold (~280-290 MeV nucleon-nucleon) sits inside this
range's upper edge but contributes negligibly at these intensities until well
past 330, and every measured quantity in the tables evolves smoothly through
200-250. Supporting evidence, extracted from the data itself (see
`extend-mc-nuclear` source for the extraction methodology):

- Inelastic cross sections are flat to three decimals from 150-250 MeV for
  every element used (O: 0.295 b constant; N, Al, Cu likewise; C drifts
  0.222 -> 0.209 then flat).
- Proton/deuteron/alpha multiplicities drift linearly and slowly
  (e.g. oxygen proton multiplicity +0.05 per 20 MeV).
- The secondary spectral mean is a constant fraction of incident energy
  (carbon 0.21, oxygen 0.19) — spectra scale kinematically.
- Elastic cross sections pass their diffractive minimum near 200-220 MeV
  and rise gently toward 250 — the rise is real physics and continues.
- Proton-proton interactions use the SAID analytical fit, published valid
  10-300 MeV (Fippel and Soukup) — no extension needed for hydrogen.

## Methodology

For each element (C, N, O, P, Ca, Al, Cu) the generator appends energy points
at 275, 300, and 330 MeV to both files:

- **Inelastic cross section**: linear continuation of the 180-250 trend
  (effectively flat), cross-checked against the Carlson (1996) systematics and
  Schwaller (1979) / Renberg (1972) measurements, which span 180-570 MeV.
- **Elastic cross section**: continuation of the post-minimum rise observed
  220-250, capped at a physically conservative slope.
- **Elastic angular distributions**: the 250 MeV shape held constant — angular
  shapes evolve slowly and dose sensitivity to them is second-order.
- **Multiplicities**: linear continuation of the 160-250 trend per species.
- **Recoil energy fraction**: continued slow decline, floored at a small
  positive value.
- **Secondary spectra**: kinematic scaling — the 250 MeV spectrum energy axis
  scales by E/250 with shape preserved, consistent with the observed constant
  spectral-mean ratio; angular distributions held at their 250 shapes.

## Validation

- Internal: the extended files must reproduce the unextended interpolation
  exactly below 250 MeV (the extension is additive).
- Cross-check: extrapolated total/reaction cross sections at 300 MeV compared
  against published measurements (Carlson 1996 compilation; Schwaller 1979;
  Renberg 1972) — acceptance within the measurement spread.
- End-to-end: fresh MCsquare goldens generated with the same extended data at
  high energies validate the GPU port; depth-dose validation is dominated by
  electromagnetic stopping (exact) so nuclear-data uncertainty appears only in
  entrance-region flatness at the few-percent level.

## Honest ceiling

The gate admits beams whose +6 sigma energy tail stays inside the tables
(330 MeV). Above the pion threshold the inelastic budget increasingly leaks to
pion channels this model does not track; support past 300 MeV nominal is a
different physics program, not an extension of this one.
