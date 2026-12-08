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


## Validation against independent physics (Tripathi96 / Geant4)

The extrapolated reaction cross-sections were compared against the Tripathi96
parameterization — the model Geant4 itself implements (`G4TripathiCrossSection`),
fitted to measurements across the full energy range up to GeV and independent of
ICRU 63. Comparison script: `ai-scratch/energy-ext/tripathi_compare.py` (scratch,
regenerable).

Result across C, N, O, Al, P, Ca, Cu at 200/250/270/300/330 MeV: the ICRU/Tripathi
ratio is **constant with energy** for every element — carbon 1.00–1.01, nitrogen
1.10, oxygen 1.14, aluminium 1.05, phosphorus 1.06, calcium 1.10, copper 1.06 —
and the ratio at 200–250 MeV (inside the original ICRU domain) is the same as at
270–330 (the extrapolated domain). If the extrapolation had the wrong shape, the
ratio would drift with energy; it does not drift for any element. The extrapolated
curves continue exactly along the independent model's trajectory.

The constant normalization offsets (5–15%) are pre-existing disagreements between
the ICRU 63 evaluation and the Tripathi parameterization *within the measured
range* — nuclear-data systematic uncertainty inherent to the field, not an
extrapolation artifact, and inherited identically by stock MCsquare.

Residual uncertainties, documented honestly: secondary-particle multiplicities
and spectral shapes are extrapolated by trend continuation and kinematic scaling
with no independent check at these energies (ICRU 63 itself reports sparse
secondary data); these affect dose redistribution details, not primary
attenuation. The pion channel (~280+ MeV threshold) is neglected — its cross-section
at 300–330 MeV is small but nonzero, so dose near the end of range at the highest
energies carries an additional few-percent systematic beyond the nuclear-data
uncertainty above.
