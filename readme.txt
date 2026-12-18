The catalog was generated using a single automated pipeline comprising seven sequential steps, Code released with the dataset (Code availability) covers steps(3)-(7).
(3) Phase-level quality control through the application of phase-specific epicentral-distance windows, followed by robust regression of travel time against epicentral distance and residual-based screening. 
(3)Phase-level quality control.zip include shuanxuan.py and figure3_redraw.py.
(4) Event-level quality control to retain events satisfying Nₚ + Nₛ ≥ 8 and Nₛ ≥ 2, where Nₚ and Nₛ denote the numbers of retained P- and S-wave arrivals, respectively. 
4) Event-level quality control.zip include the code of filter_data.py.
(5) Subdivision of the study region into 900 overlapping boxes and generation of differential travel-time files using ph2dt. 
(6) Relocation of events in each box using tomoDD in location-only mode, with the velocity model held fixed throughout the inversion, followed by merging of the box-specific solutions. 
(5)(6)Subdivision of the study region.zip include config.py.
(7) Assessment of location uncertainties and validation of the relocated catalog. 
(7)Assessment of location uncertainties.zip include ResidBootstrapHypoDD.py.